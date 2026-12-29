"""DeepSeek-V4.1-Flash on Iluvatar, raw FP8 checkpoint.

The text backbone (``IluDeepseekV41ForCausalLM``) is wrapped by
``vl_model.IluDeepseekV41VLForCausalLM`` for vision checkpoints. Text-only
checkpoints reach this class through that wrapper with the tower stubbed out.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from contextlib import ExitStack, nullcontext
from copy import copy
from functools import partial
from itertools import islice
from typing import Any

import torch
from torch import nn
from vllm import envs
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
)
from vllm.model_executor.offloader import get_offloader
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.skip_layers import (
    producer_kv_only_layer,
    producer_last_layer,
)
from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (  # noqa: E501
    clear_activation_prequant,
    register_activation_prequant,
    unregister_activation_prequant,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    _DECODE_EP_BACKEND,
    IluFusedMoEEP,
    decode_graph_token_capacities,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (
    maybe_run_packed_prefill_experts,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
    enable_ixmm_ll_decode,
    is_target_backbone_moe_layer,
)
from vllm_iluvatar.models.deepseek_v4.model import (
    IluDeepseekV4Fp8ForCausalLM,
    IluDeepseekV4Fp8MLP,
    IluDeepseekV4Fp8Model,
    _make_fp8_weights_mapper,
)
from vllm_iluvatar.models.deepseek_v41 import mhc
from vllm_iluvatar.models.deepseek_v41.attention import (
    Fp8QueryScratch,
    IluDeepseekV41Attention,
)
from vllm_iluvatar.models.deepseek_v41.common.moe import make_moe_gate
from vllm_iluvatar.models.deepseek_v41.engram import (
    EngramLayout,
    IluEngram,
    NgramHashState,
    _window_metadata,
    build_compressed_token_map,
    compute_hash_multipliers,
)
from vllm_iluvatar.models.deepseek_v41.pp_plan import build_rank_plan, local_kv_source


def _dp8_perf_active() -> bool:
    return is_ivcore30() and bool(ilu_envs.VLLM_ILU_DSV41_PERF)


def dp8_getenv(name: str, default: Any = None) -> Any:
    if not _dp8_perf_active():
        return default
    return os.environ.get(name, default)


def dp8_option_set(name: str) -> bool:
    return _dp8_perf_active() and name in os.environ


def dp8_option_value(name: str) -> str:
    if not _dp8_perf_active():
        raise KeyError(name)
    return os.environ[name]


class _LazyDp8FastOps:
    """Defer importing ``perf.ivcore30.dp8_fast_ops`` until TG300 perf mode is active."""

    def _mod(self):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
            dp8_fast_ops as _mod,
        )

        return _mod

    def __getattr__(self, name: str) -> Any:
        if not _dp8_perf_active():
            if name.startswith("FAST_"):
                return False
            if name == "FfnStripOutput":
                return _NeverFfnStripOutput
            raise AttributeError(name)
        return getattr(self._mod(), name)


class _NeverFfnStripOutput:
    """Sentinel type for ``isinstance(..., dp8_fast_ops.FfnStripOutput)`` when DP8 perf is off."""


dp8_fast_ops: Any = _LazyDp8FastOps()


def _get_dp8_placement():
    if not _dp8_perf_active():
        return None
    from .perf.ivcore30.dp8_static_placement import get_placement

    return get_placement()


def embed_repeat4_norm_fp8_sqrsum(*args, **kwargs):
    return dp8_fast_ops.embed_repeat4_norm_fp8_sqrsum(*args, **kwargs)


def mhc_post_collapse_norm(*args, **kwargs):
    return dp8_fast_ops.mhc_post_collapse_norm(*args, **kwargs)


def mhc_sinkhorn_only(*args, **kwargs):
    return dp8_fast_ops.mhc_sinkhorn_only(*args, **kwargs)


def prefill_chunks(*args, **kwargs):
    from .perf.ivcore30.prefill_chunks import prefill_chunks as _prefill_chunks

    return _prefill_chunks(*args, **kwargs)


_DP8_MIXED_PREFILL_PACKED = dp8_getenv("DP8_MIXED_PREFILL_PACKED", "0") == "1"
_DP8_REPLAY_PACKED = dp8_getenv("DP8_REPLAY_PACKED", "0") == "1"
_DP8_REPLAY_PACKED_MAX = int(dp8_getenv("DP8_REPLAY_PACKED_MAX", "1024"))
_DP8_REPLAY_PACKED_STAGED = dp8_getenv("DP8_REPLAY_PACKED_STAGED", "0") == "1"
_DP8_REPLAY_COMPACT_MOE = dp8_getenv("DP8_REPLAY_COMPACT_MOE", "0") == "1"

logger = init_logger(f"vllm.{__name__}")


def _ll_shared_dispatch_overlap_enabled() -> bool:
    """Decode NVSM/LL: overlap shared MLP on the auxiliary stream. Default off."""
    return ilu_envs.VLLM_ILU_V41_LL_SHARED_DISPATCH_OVERLAP


def _allreduce_mhc_post_supported(config, tp_size: int) -> bool:
    return (
        envs.VLLM_ILU_V41_ALLREDUCE_MHC_POST
        and tp_size in (2, 4, 8)
        and getattr(config, "hidden_size", None) in (4096, 5120, 7168)
        and getattr(config, "hc_mult", None) == 4
    )


# Engram tables are loaded from mmap, not the vLLM weight iterator.
_ENGRAM_SKIP = re.compile(r"(^|\.)engram\.")

# ``kDeadId`` in the hash kernel (``engram_hash_out`` pad argument),
# ``DEAD_ID`` in community ``deepseek_v41/common/engram.py``: the token-cache
# value that stops an n-gram. Only reachable through ``token_map``.
_ENGRAM_DEAD_ID = -1


def _image_dead_token_id(hf_config) -> int | None:
    """The token id whose positions are dead for n-gram hashing, if any.

    Vision checkpoints fill every image-span position with ``image_token_id``
    (community ``deepseek_v41/common/mm_preprocess.py``), and those positions
    must not enter an n-gram. Text-only checkpoints have no such id.
    """
    if not getattr(hf_config, "vision_n_layers", 0):
        return None
    image_token_id = getattr(hf_config, "image_token_id", None)
    if image_token_id is None:
        raise ValueError(
            "config declares a vision tower but no image_token_id; engram "
            "hashing needs it to recognize image-span positions"
        )
    return int(image_token_id)


def default_aux_hidden_state_layers(hf_config) -> tuple[int, ...]:
    """Aux capture layers for a V4.1 DSpark draft."""
    return tuple(getattr(hf_config, "dspark_target_layer_ids", None) or ())


def _make_weights_mapper() -> WeightsMapper:
    return _make_fp8_weights_mapper()


class IluDeepseekV41MoE(nn.Module, IluFusedMoEEP):
    """V4.1 routed FFN.

    V4.1 has no hash-routed layers, so this owns its routing construction
    instead of relying on the V4 class and its ``num_hash_layers`` contract.
    """

    _supports_agrs_tp1_rs = True

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config
        tp_size = get_tensor_model_parallel_world_size()
        self._chunked_ce = (
            dp8_getenv("DP8_T3_MULTISIZE") == "1" and dp8_getenv("DP8_T3_CE_AG") == "1"
        )
        self._pad_mixed_ce = dp8_getenv("DP8_T3_PAD_MIXED") == "1"
        self._mid_schedule = int(dp8_getenv("DP8_8K_LOGICAL_SPLIT", "0"))
        self._large_schedule = int(dp8_getenv("DP8_LARGE_LOGICAL_SPLIT", "0"))
        self._small_schedule = int(dp8_getenv("DP8_SMALL_LOGICAL_SPLIT", "0"))
        self._gpu_rows_small = dp8_getenv("DP8_T3_DEVICE_ROWS_SMALL") == "1"
        self._chunks_16k: tuple[int, ...] = ()
        self._small_mode = dp8_getenv("DP8_T3_4K_MODE", "one")
        self._fixed_pct = 0
        self._max_chunk = 0
        self._single_large = False
        self._h1_w13_parts = 1
        self._h0_ring = ""
        self._pair_8k = False
        self._plan_4k = ""
        self._small_bound = 0
        self._trim_replay_2k = False
        self._replay_shared_aux = False
        self._small_full = False
        self._prefetch_small_layout = False
        self._prefetch_mid_layout = False
        if self._chunked_ce:
            self._chunks_16k = tuple(
                int(n) for n in dp8_getenv("DP8_T3_CHUNKS_16K", "7168,9216").split(",")
            )
            if (
                sum(self._chunks_16k) != 16384
                or len(self._chunks_16k) < 2
                or any(n < 1024 or n % 256 or n > 10496 for n in self._chunks_16k)
                or self._small_mode not in ("one", "two", "legacy")
            ):
                raise ValueError("Invalid DP8 CE prefill chunk configuration")
            budget = vllm_config.scheduler_config.max_num_batched_tokens
            if budget == 4096:
                self._plan_4k = dp8_getenv("DP8_4K_EXPERT_PLAN", "")
                if self._plan_4k not in ("", "split44", "split50", "exact50", "exact1"):
                    raise ValueError("Unknown 4K expert plan")
                if self._plan_4k == "exact1":
                    self._small_mode = "one"
            self._prefetch_small_layout = (
                budget <= 2560 and dp8_getenv("DP8_2K_PREFETCH_LAYOUT") == "1"
            )
            self._prefetch_mid_layout = (
                budget == 8192 and dp8_getenv("DP8_8K_PREFETCH_LAYOUT") == "1"
            )
            if budget == 2048:
                self._small_bound = int(dp8_getenv("DP8_2K_BOUND_PERCENT", "0"))
                self._trim_replay_2k = dp8_getenv("DP8_2K_REPLAY_TRIM_GEMM") == "1"
            self._small_full = (
                budget <= 2560 and dp8_getenv("DP8_SMALL_W2_MODE") == "full"
            )
            if budget == 16384:
                self._replay_shared_aux = dp8_getenv("DP8_16K_REPLAY_SHARED_AUX") == "1"
                self._fixed_pct = int(dp8_getenv("DP8_16K_FIXED_ROW_CAP_PCT", "0"))
                self._row_census_layer = extract_layer_index(prefix)
                self._preserve_row_arena = bool(self._fixed_pct)
                if self._row_census_layer >= 20:
                    self._fixed_pct = 0

                if self._fixed_pct and not 100 <= self._fixed_pct <= 800:
                    raise ValueError("16K row cap percentage must be in [100,800]")
                self._h1_w13_parts = int(dp8_getenv("DP8_H1_W13_PARTS", "1"))
                if self._h1_w13_parts not in (1, 2, 4, 8):
                    raise ValueError("Invalid H1 expert launch count")
                self._h0_ring = dp8_getenv("DP8_H0_RING_MODE", "")
                if self._h0_ring not in (
                    "",
                    "group",
                    "gather",
                    "first",
                    "second",
                    "priority",
                ):
                    raise ValueError(f"Unknown first-half ring mode {self._h0_ring}")
            self._single_large = (
                budget == 16384 and dp8_getenv("DP8_LARGE_SINGLE") == "1"
            )
            self._pair_8k = budget == 16384 and dp8_getenv("DP8_PAIRED_8K") == "1"
            if self._pair_8k:
                self._chunks_16k = (3584, 4608, 3584, 4608)
            self._max_chunk = (
                16384
                if self._single_large
                else (max(self._chunks_16k) if budget > 8192 else min(budget, 4608))
            )
        self._dp8_prefill_packed = dp8_getenv("DP8_PREFILL_PACKED") == "1"

        self.gate = make_moe_gate(config, prefix)
        self.gate.tid2eid = None
        self.gate.e_score_correction_bias = None
        self.gate.bias_vl = None
        if getattr(config, "topk_method", None) == "noaux_tc":
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
        from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

        self.image_sentinel_lo = 0
        if getattr(config, "vision_n_layers", 0) > 0:
            # Vision checkpoints route image sentinel tokens with bias_vl
            # instead of e_score_correction_bias. Created on every MoE layer.
            self.gate.bias_vl = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
            self.image_sentinel_lo = IMAGE_SENTINEL_BASE_ID

        if config.n_shared_experts is None:
            self.shared_experts = None
        else:
            self.shared_experts = IluDeepseekV4Fp8MLP(
                hidden_size=config.hidden_size,
                intermediate_size=(
                    config.moe_intermediate_size * config.n_shared_experts
                ),
                hidden_act=config.hidden_act,
                swiglu_limit=config.swiglu_limit,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy import (
                is_tg300_dp8_offload_producer,
            )

            # The certified DP8/EP8 offload prefill keeps the shared-expert
            # SwiGLU that produced its reference logits. Mainline fusion stays
            # enabled for the other KV-producer prefill shapes.
            self.shared_experts.fuse_prefill_activation = (
                tp_size == 1
                and vllm_config.lora_config is None
                and vllm_config.kv_transfer_config is not None
                and vllm_config.kv_transfer_config.kv_role == "kv_producer"
                and not is_tg300_dp8_offload_producer(vllm_config)
            )

        from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
            IluW4A8NNMoEMethod,
        )
        from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
            IluW8A8Int8LinearBackend,
        )

        if self.shared_experts is not None and isinstance(
            getattr(self.shared_experts.down_proj, "scheme", None),
            IluW8A8Int8LinearBackend,
        ):
            self.shared_experts.act_fn.enable_fuse_quant()

        eplb_config = parallel_config.eplb_config
        placement = _get_dp8_placement()
        n_physical_experts = config.n_routed_experts + eplb_config.num_redundant_experts
        if placement is not None and config.n_routed_experts == 384:
            assert (
                not parallel_config.enable_eplb
                and eplb_config.num_redundant_experts == 0
            )
            # Storage uses physical slots; gate and Top6 remain logical.
            # DSpark draft layers are numbered from 40 and keep their layout.
            layer_idx = int(prefix.split("layers.")[1].split(".")[0])
            if layer_idx < 40:
                placement.ensure_layer(layer_idx)
                n_physical_experts = placement.physical_experts[layer_idx]
        if n_physical_experts % tp_size != 0:
            raise ValueError(
                f"n_physical_experts={n_physical_experts} must be divisible "
                f"by tp_size={tp_size}"
            )
        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=(
                n_physical_experts if placement is not None else config.n_routed_experts
            ),
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=getattr(config, "scoring_func", "sqrtsoftplus"),
            routed_scaling_factor=getattr(config, "routed_scaling_factor", 1.0),
            e_score_correction_bias=self.gate.e_score_correction_bias,
            hash_indices_table=None,
            bias_vl=self.gate.bias_vl,
            image_sentinel_lo=self.image_sentinel_lo,
            swiglu_limit=config.swiglu_limit,
            router_logits_dtype=torch.float32,
            enable_eplb=parallel_config.enable_eplb,
            num_redundant_experts=eplb_config.num_redundant_experts,
        )
        # DP ranks jointly form the expert-parallel group.  The generic
        # FusedMoE runner alone does not dispatch/combine activations across
        # that group on Iluvatar; the platform mixin owns that collective.
        self.init_ep()
        if placement is not None:
            from .perf.ivcore30.dp8_static_placement import bind_router

            bind_router(self, prefix)
        quant = self.experts._quant_method
        quant = getattr(quant, "old_quant_method", quant)
        parallel = self.experts.moe_config.moe_parallel_config
        self._use_moe_runner = (
            isinstance(quant, IluW4A8NNMoEMethod)
            and not _DECODE_EP_BACKEND
            and parallel.all2all_backend
            in ("allgather_reducescatter", "ag-rs", "ag_rs")
        )
        self.reuse_norm_quant = (
            self._use_moe_runner
            and envs.VLLM_ILU_FUSE_NORM_QUANT
            and (
                self.shared_experts is None
                or isinstance(
                    getattr(self.shared_experts.gate_up_proj, "scheme", None),
                    IluW8A8Int8LinearBackend,
                )
            )
        )
        routed_experts = getattr(self.experts, "routed_experts", None)
        if routed_experts is not None:
            routed_experts._ilu_v41_skip_sort_supported = True
            routed_experts.ilu_quantize_before_expand = (
                os.getenv("IXFORMER_V41_PREFILL_MOE_QUANT_ONCE") == "1"
            )
            moe_cfg = self.experts.moe_config
            if (
                self._uses_forward_dp_ep()
                and ilu_envs.VLLM_ILU_DISABLE_DEEPEP
                and (
                    _DECODE_EP_BACKEND == "deepep_low_latency"
                    or (
                        _DECODE_EP_BACKEND is None
                        and moe_cfg.moe_parallel_config.all2all_backend
                        == "deepep_low_latency"
                    )
                )
                and parallel_config.enable_expert_parallel
                and moe_cfg.ep_size in (2, 4, 8, 16)
                and moe_cfg.pcp_size == 1
                and parallel_config.expert_placement_strategy == "linear"
                and not parallel_config.use_ubatching
                and not parallel_config.enable_eplb
                and is_target_backbone_moe_layer(prefix, config)
                and self.shared_experts is not None
            ):
                enable_ixmm_ll_decode(
                    routed_experts,
                    decode_graph_token_capacities(vllm_config, tp_size),
                )

    def forward_dp_ep_naive(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        shared_gate_up_input: (
            tuple[torch.Tensor, torch.Tensor, torch.dtype] | None
        ) = None,
    ) -> torch.Tensor:
        from vllm.forward_context import get_forward_context

        _h1_mhc_cb = getattr(self, "_pending_h1_mhc_cb", None)
        _h1_mhc_t0 = getattr(self, "_pending_h1_mhc_t0", 0)
        self._pending_h1_mhc_cb = None
        self._pending_h1_mhc_t0 = 0

        def _flush_h1_mhc() -> None:
            nonlocal _h1_mhc_cb
            if _h1_mhc_cb is not None:
                _cb = _h1_mhc_cb
                _h1_mhc_cb = None
                _cb()

        ctx = get_forward_context()
        if self._fixed_pct and not getattr(self, "_fixed_reserved", False):
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
                _CompactArena,
                get_w2_strips,
            )

            from .perf.ivcore30.fixed_rows import reserve

            method = self.experts._quant_method
            weights = getattr(method, "_runtime_weights", None)
            strips = get_w2_strips(weights) if weights is not None else None
            if strips:
                reserve(
                    _CompactArena,
                    dp8_fast_ops,
                    method._compute,
                    weights,
                    strips,
                    hidden_states.device,
                    self._chunks_16k,
                    self._fixed_pct,
                )
                self._fixed_reserved = True
                logger.info_once(
                    "16K fixed MoE arena reserved before serving; chunks=%s pct=%d",
                    self._chunks_16k,
                    self._fixed_pct,
                )
        # Profiling can route every dummy token to the same experts. Its
        # expanded rows can exceed the compact arena; use the chunked path.
        if (
            not dp8_fast_ops.compact_moe_enabled()
            or torch.cuda.is_current_stream_capturing()
            or ctx.attn_metadata is None
        ):
            _flush_h1_mhc()
            return super().forward_dp_ep_naive(
                hidden_states, input_ids, shared_gate_up_input
            )
        nsplit_raw = (
            dp8_getenv("DP8_P1_NSPLIT_W2") or dp8_getenv("P1_NSPLIT_W2") or "0"
        ).strip()
        widths_env = (
            dp8_getenv("DP8_P1_NSPLIT_WIDTHS")
            or dp8_getenv("P1_NSPLIT_WIDTHS")
            or "2048,1792,1280"
        ).strip()
        if nsplit_raw == "0" or widths_env == "0":
            nsplit = 0
        elif widths_env:
            nsplit = len([x for x in widths_env.split(",") if x.strip()])
        else:
            nsplit = int(nsplit_raw) if nsplit_raw else 3
        if nsplit not in (2, 3) or shared_gate_up_input is not None:
            _flush_h1_mhc()
            return super().forward_dp_ep_naive(
                hidden_states, input_ids, shared_gate_up_input
            )

        runner = self.experts
        moe_config = runner.moe_config
        quant_method = runner._quant_method
        compute = getattr(quant_method, "_compute", None)
        runtime_weights = getattr(quant_method, "_runtime_weights", None)
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
            _CompactArena,
            get_p1_comm_ctx,
            get_t3_ce_comm,
            get_w2_strips,
        )

        strips = get_w2_strips(runtime_weights) if runtime_weights is not None else None
        if not (
            self._dp8_prefill_packed
            and strips is not None
            and type(quant_method).__name__ == "IluMxfp4MoEMethod"
            and getattr(compute, "name", None) == "ixmm_fp4fp8"
            and getattr(compute, "supports_prequantized_fp8", False)
            and compute.local_num_experts <= 128
            and compute.limit is not None
            and compute.config.activation
            not in ("swiglustep", "swigluoai_uninterleave")
            and moe_config.tp_size == 1
            and moe_config.dp_size == 8
            and moe_config.ep_size == 8
            and moe_config.pcp_size == 1
            and not moe_config.is_sequence_parallel
            and moe_config.moe_parallel_config.all2all_backend
            == "allgather_reducescatter"
            and moe_config.hidden_dim == 5120
            and moe_config.experts_per_token == 6
            and runner.routed_input_transform is None
            and runner.routed_output_transform is None
            and runner.routed_experts.custom_routing_function is None
            and not runner._fused_output_is_reduced
            and not runner._ilu_elastic_ep
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[-1] == 5120
        ):
            _flush_h1_mhc()
            return super().forward_dp_ep_naive(
                hidden_states, input_ids, shared_gate_up_input
            )

        from vllm.distributed import get_dp_group

        # Pre-initialize T3 CE IPC ring during profile_run (before determine_available_memory
        # sizes KV cache), so vLLM accounts for the 324 MiB CE IPC + peer mappings up front
        # and Chunk 1 has zero lazy-init stall. All 8 DP ranks enter forward_dp_ep_naive in lockstep.
        if dp8_getenv("DP8_T3_CE_AG", "0") == "1":
            _dg = get_dp_group()
            _ec = getattr(_dg, "device_communicator", None)
            if (
                _ec is not None
                and getattr(_ec, "use_vllm_comm", False)
                and getattr(_ec, "ixfd_group", None) is not None
            ):
                get_t3_ce_comm(_dg, _ec, hidden_states.device, self._max_chunk)

        dp_metadata = ctx.dp_metadata
        if dp_metadata is None or dp_metadata.all_ranks_decode_only:
            _flush_h1_mhc()
            return super().forward_dp_ep_naive(
                hidden_states, input_ids, shared_gate_up_input
            )
        raw_sizes = None
        with dp_metadata.sp_local_sizes(moe_config.sp_size):
            raw_sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
            if raw_sizes is not None and len(raw_sizes) == 8:
                tile = raw_sizes[0]
                mixed = any(n != tile for n in raw_sizes)
                padded = (
                    self._chunked_ce
                    and self._pad_mixed_ce
                    and mixed
                    and min(raw_sizes) >= 1024
                    and 8192 < max(raw_sizes) <= 16384
                )
                if padded:
                    tile = (max(raw_sizes) + 31) // 32 * 32
                chunks = (
                    prefill_chunks(tile, self._chunks_16k, self._small_mode)
                    if self._chunked_ce
                    else ()
                )
                if self._single_large and 1024 <= tile <= 16384 and tile % 32 == 0:
                    # Every aligned size in this service uses one AG. A two-half
                    # consumer must never share this single physical staging slot.
                    chunks = (tile,)
            else:
                chunks, padded, mixed = (), False, False
            if (
                raw_sizes is None
                or len(raw_sizes) != 8
                or (mixed and not padded)
                or not (chunks or 4096 <= raw_sizes[0] <= 8192)
            ):
                sizes = None
            else:
                sizes = raw_sizes
        if sizes is None:
            _flush_h1_mhc()
            if (
                _DP8_REPLAY_COMPACT_MOE
                and getattr(ctx, "_dp8_replay_tail", False)
                and raw_sizes is not None
                and len(raw_sizes) == 8
                and min(raw_sizes) >= 1
                and max(raw_sizes) <= 1024
                and dp8_fast_ops.compact_moe_enabled()
            ):
                dist_group = get_dp_group()
                ep_comm = getattr(dist_group, "device_communicator", None)
                if (
                    ep_comm is not None
                    and getattr(ep_comm, "use_vllm_comm", False)
                    and getattr(ep_comm, "ixfd_group", None) is not None
                ):
                    return self._dp8_forward_replay_compact(
                        hidden_states=hidden_states,
                        input_ids=input_ids,
                        raw_sizes=raw_sizes,
                        strips=strips,
                        compute=compute,
                        runtime_weights=runtime_weights,
                        dist_group=dist_group,
                        ep_comm=ep_comm,
                        gate_pad=getattr(ctx, "_dp8_replay_gate_pad", None),
                    )
            if raw_sizes is not None and sum(raw_sizes) >= 4096:
                if not getattr(ctx, "_dp8_fallback_synced", False):
                    torch.cuda.current_stream(hidden_states.device).synchronize()
                    if (
                        not getattr(self, "_preserve_row_arena", False)
                        and _CompactArena._cache
                    ):
                        _CompactArena.clear_device(hidden_states.device)
                    torch.cuda.empty_cache()
                    ctx._dp8_fallback_synced = True
                elif (
                    not getattr(self, "_preserve_row_arena", False)
                    and _CompactArena._cache
                ):
                    _CompactArena.clear_device(hidden_states.device)
            return super().forward_dp_ep_naive(
                hidden_states, input_ids, shared_gate_up_input
            )

        dist_group = get_dp_group()
        ep_comm = getattr(dist_group, "device_communicator", None)
        if (
            ep_comm is None
            or not getattr(ep_comm, "use_vllm_comm", False)
            or getattr(ep_comm, "ixfd_group", None) is None
        ):
            _flush_h1_mhc()
            return super().forward_dp_ep_naive(
                hidden_states, input_ids, shared_gate_up_input
            )

        import ixformer.distributed as ixfd
        import ixformer.inference.functions as ops

        org_shape = hidden_states.shape
        hs = hidden_states.reshape(-1, 5120).contiguous()
        flat_input_ids = self._flatten_input_ids_for_moe(input_ids, org_shape)
        t_local = hs.shape[0]
        assert t_local == sizes[dist_group.rank_in_group]
        t_glob = t_local * 8

        runner.routed_experts._ensure_moe_quant_config_init()
        self._dp8_route_sizes = None
        self._dp8_route_source_rank = -1

        def _select_local_experts(hs_in, logits_in, ids_in):
            self._dp8_route_sizes = tuple(sizes)
            self._dp8_route_source_rank = dist_group.rank_in_group
            try:
                return runner.router.select_experts(
                    hidden_states=hs_in,
                    router_logits=logits_in,
                    topk_indices_dtype=torch.int32,
                    input_ids=self._router_input_ids(runner, ids_in),
                )
            finally:
                self._dp8_route_sizes = None
                self._dp8_route_source_rank = -1

        gate = runner.gate if runner.gate is not None else self.gate
        shared_experts = runner.shared_experts
        shared_fn = shared_experts._layer if shared_experts is not None else None
        emit_sh_pq = (
            dp8_fast_ops.FAST_SHARED_PREQUANT
            and shared_fn is not None
            and getattr(getattr(shared_fn, "gate_up_proj", None), "weight", None)
            is not None
            and shared_fn.gate_up_proj.weight.dtype == torch.float8_e4m3fn
        )
        device = hs.device
        if getattr(self, "_row_census_layer", -1) >= 20:
            compute._cq_row_origin = (self._row_census_layer, dist_group.rank_in_group)
        fixed_pct = (
            self._fixed_pct
            if not mixed and t_local == 16384 and len(chunks) == 2
            else 0
        )
        h0_ring = (
            self._h0_ring if not mixed and t_local == 16384 and len(chunks) == 2 else ""
        )
        if h0_ring:
            logger.info_once("DP8_H0_RING_ACTIVE mode=%s chunks=%s", h0_ring, chunks)
        comm_ctx = (
            get_p1_comm_ctx(device, priority=-1)
            if h0_ring == "priority"
            or (fixed_pct and dp8_getenv("DP8_16K_NATIVE_BULK") == "1")
            else get_p1_comm_ctx(device)
        )
        compute_stream = torch.cuda.current_stream(device)
        comm_stream = comm_ctx["stream"]

        use_t3 = (
            dp8_getenv("DP8_T3_CE_AG", "0") == "1"
            and (padded or t_local % 32 == 0)
            and (chunks or 4096 <= t_local <= 8192)
        )
        ce_comm = (
            get_t3_ce_comm(dist_group, ep_comm, device, self._max_chunk)
            if use_t3
            else None
        )

        large_legacy = (
            t_local > 8192
            and not mixed
            and len(chunks) == 2
            and getattr(self, "_row_census_layer", 0) < 20
            and dp8_getenv("DP8_LARGE_LEGACY") == "1"
        )
        _split_pre_ag0 = (
            _h1_mhc_cb is not None
            and large_legacy
            and ce_comm is not None
            and t_local == 16384
            and len(chunks) == 2
            and chunks[0] == _h1_mhc_t0
            and hs.data_ptr() == hidden_states.data_ptr()
            and not self._pair_8k
            and dp8_getenv("DP8_T3_DIAG", "0") != "1"
        )
        if not _split_pre_ag0:
            _flush_h1_mhc()
            logits, _ = gate(hs)
            weights, ids = _select_local_experts(hs, logits, flat_input_ids)
        if self._pair_8k and ce_comm is not None and not mixed and t_local == 16384:
            from .perf.ivcore30.paired_prefill import paired_prefill

            deferred = getattr(self, "_pending_deferred_mhc_cb", None)
            self._pending_deferred_mhc_cb = None
            logger.info_once("DP8_PAIRED_8K_ACTIVE full=16384 passes=2 split=3584,4608")
            result = paired_prefill(
                hs,
                weights,
                ids,
                strips,
                compute,
                runtime_weights,
                runner.routed_experts.expert_map,
                ep_comm.ixfd_group,
                ce_comm,
                comm_ctx,
                shared_fn,
                emit_sh_pq,
                register_activation_prequant,
                unregister_activation_prequant,
                deferred,
                org_shape,
            )
            if (
                len(strips) == 3
                and dp8_fast_ops.FAST_MHC_STRIPS
                and not getattr(runner, "zero_expert_num", 0)
                and len(org_shape) == 2
            ):
                return result
            return runner._maybe_add_zero_expert_output(result.materialize()).view(
                org_shape
            )

        if chunks and ce_comm is not None and not large_legacy:
            offsets = [0]
            for width in chunks:
                offsets.append(offsets[-1] + width)
            weights_f32 = weights.float().contiguous()
            ids_i32 = ids.int().contiguous()

            large_pair = offsets[-1] > 8192 and len(chunks) == 2
            prepack_pair = (
                large_pair
                and not padded
                and emit_sh_pq
                and dp8_getenv("DP8_PREPACK_SHARED") == "1"
            )
            prefetch_routes = (
                large_pair
                and dp8_getenv("DP8_PREFETCH_LAYOUT") == "1"
                or self._prefetch_small_layout
                and len(chunks) == 1
                and offsets[-1] >= 1024
            )
            if self._plan_4k == "exact1" and t_local == 4096:
                prefetch_routes = True
            if fixed_pct:
                prefetch_routes = False
            if self._prefetch_small_layout and prefetch_routes:
                logger.info_once(
                    "DP8 exact layout prefetch active in the small one-chunk path"
                )
            layouts = {}

            def prefetch(k, handle):
                if prefetch_routes:
                    from .perf.ivcore30.prefetch_layout import prepare_chunk

                    layouts[k] = prepare_chunk(
                        ce_comm,
                        handle,
                        k,
                        runner.routed_experts.expert_map,
                        compute.local_num_experts,
                        ops.moe_ep_unpack_fp8_routed_meta,
                    )

            use_prequant = (
                (prepack_pair or len(chunks) == 1) and not padded and emit_sh_pq
            )
            if use_prequant:
                q_shared = dp8_fast_ops.get_scratch(
                    device, "t3_q_sh", (t_local, 5120), torch.float8_e4m3fn
                )
                s_shared = dp8_fast_ops.get_scratch(
                    device, "t3_s_sh", (t_local,), torch.float32
                )

            def pack_chunk(k):
                lo, hi = offsets[k : k + 2]
                staged = ce_comm.prepare_next_ag_input(
                    (hi - lo, 5184), torch.int8, stream=compute_stream
                )
                live = max(0, min(hi, t_local) - lo)
                if live < hi - lo:
                    # Zero weights and mark each padding route invalid. The
                    # receiver can reuse its ordinary device layout and GEMM.
                    tail = staged[live:]
                    tail.zero_()
                    tail[:, 5120 + 16 + 4 * 6 : 5120 + 16 + 8 * 6].fill_(-1)
                if live:
                    ops.moe_ep_pack_fp8_routed(
                        hs[lo : lo + live],
                        weights_f32[lo : lo + live],
                        ids_i32[lo : lo + live],
                        pack_out=staged[:live],
                        emit_shared_prequant=use_prequant,
                        q_shared_out=q_shared[lo : lo + live] if use_prequant else None,
                        s_shared_out=s_shared[lo : lo + live] if use_prequant else None,
                    )
                return staged

            def launch_chunk(k, staged=None):
                if staged is None:
                    staged = pack_chunk(k)
                return ce_comm.launch_ag_zero_copy(
                    staged, stream=compute_stream, input_is_staged=True
                )

            tail_pct = int(dp8_getenv("DP8_T3_SHARED_PCT", "100"))
            share_tail = (
                (
                    dp8_getenv("DP8_RS2_DIRECT") == "1"
                    or (fixed_pct and dp8_getenv("DP8_16K_MULTI_TAIL") == "1")
                )
                and len(chunks) > 1
                and offsets[-1] > 8192
                and shared_fn is not None
                and 0 < tail_pct < 100
                and t_local >= 32
            )
            pivot = max(16, t_local * tail_pct // 1600 * 16) if share_tail else t_local
            shared_end = None
            handle = launch_chunk(0)
            prefetch(0, handle)
            second = pack_chunk(1) if prepack_pair else None
            if use_prequant:
                register_activation_prequant(hs, q_shared, s_shared)
            try:
                shared = (
                    shared_fn(hs[:pivot] if share_tail else hs)
                    if shared_fn is not None
                    else None
                )
            finally:
                if use_prequant:
                    unregister_activation_prequant(hs)
            deferred = getattr(self, "_pending_deferred_mhc_cb", None)
            self._pending_deferred_mhc_cb = None
            if deferred is not None and not share_tail:
                deferred()
            gathered = ce_comm.wait_ag_zero_copy(handle, stream=compute_stream)
            outputs = []
            for _, _, _, width in strips:
                outputs.append(
                    dp8_fast_ops.get_scratch(
                        device,
                        f"t3_chunk_rs_{len(outputs)}",
                        (offsets[-1], width),
                        hs.dtype,
                    )
                )
            large_step = offsets[-1] > 8192
            disjoint = large_step and dp8_getenv("PREFILL_DUAL_COMBINE") == "1"
            for k, width in enumerate(chunks):
                next_handle_box: list[object] = [None]

                def start_next(_k=k, _box=next_handle_box):
                    # A terminal W2 can overlap the previous ixccl when the
                    # combine slots differ and there is no further CE AG.
                    if _k and (_k + 1 < len(chunks) or not disjoint):
                        for event in comm_ctx["ev_rs"][: len(strips)]:
                            compute_stream.wait_event(event)
                    if _k + 1 < len(chunks):
                        _box[0] = launch_chunk(_k + 1, second if _k == 0 else None)
                        prefetch(_k + 1, _box[0])

                def join_next(_box=next_handle_box):
                    nonlocal gathered
                    gathered = ce_comm.wait_ag_zero_copy(
                        _box[0],
                        stream=compute_stream,
                    )

                # AG1 overlaps all of chunk 0. Later AGs start only after the
                # preceding RS finishes, while the current chunk runs its W2.
                if k == 0:
                    start_next()
                prepared = layouts.pop(k, None)
                if prepared is not None:
                    gw, gi = prepared.weights, prepared.ids
                else:
                    gw, gi = ops.moe_ep_unpack_fp8_routed_meta(gathered, 5120, 6)
                schedule = nullcontext()
                logical_schedule = (
                    self._small_schedule
                    if t_local <= 2560 and len(chunks) == 1
                    else self._large_schedule
                    if large_step
                    else 0
                )
                if self._plan_4k == "exact1" and t_local == 4096:
                    logical_schedule = 2 * 256 + 2
                if logical_schedule:
                    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.small_schedule import (
                        small_schedule,
                    )

                    schedule = small_schedule(logical_schedule)
                one_full = (
                    self._small_full
                    and len(chunks) == 1
                    and runtime_weights.w2_weight is not None
                )
                from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
                    DP8MoEExtension,
                )

                with schedule:
                    _, shared_end = DP8MoEExtension.run_compact_nsplit_rs(
                        compute,
                        gathered_fp8=gathered.view(torch.float8_e4m3fn),
                        topk_weights=gw,
                        topk_ids=gi,
                        weights=runtime_weights,
                        expert_map=runner.routed_experts.expert_map,
                        workspace=None,
                        comm_ctx=comm_ctx,
                        ixfd_group=ep_comm.ixfd_group,
                        t_local=width,
                        output_dtype=hs.dtype,
                        chunk_outputs=[
                            out[offsets[k] : offsets[k + 1]] for out in outputs
                        ],
                        last_rs2_comm=(
                            ce_comm
                            if k > 0
                            and k == len(chunks) - 1
                            and (
                                dp8_getenv("PREFILL_H1_RS2_FP32") == "1"
                                or dp8_getenv("DP8_RS2_MIXED") in ("last", "all")
                            )
                            else None
                        ),
                        tiered=large_step and dp8_option_set("DP8_TIERED_KIND"),
                        combine_slot=k % 2 if disjoint else None,
                        h0_mode=h0_ring if k == 0 else "",
                        w13_parts=(
                            self._h1_w13_parts
                            if k == 1
                            and not mixed
                            and t_local == 16384
                            and len(chunks) == 2
                            else 1
                        ),
                        prior_rs=(
                            comm_ctx["ev_rs"][int(h0_ring == "second")]
                            if k == 1 and h0_ring in ("first", "second")
                            else None
                        ),
                        prefetched_layout=prepared,
                        fixed_pct=fixed_pct,
                        bounded_pct=(
                            int(dp8_getenv("DP8_LARGE_BOUNDED_PCT", "0"))
                            if large_step
                            else self._small_bound
                        ),
                        full_first=(
                            one_full
                            or (
                                k + 1 < len(chunks)
                                and runtime_weights.w2_weight is not None
                                and large_step
                                and dp8_getenv("DP8_LARGE_W2_VIEW") == "1"
                            )
                        ),
                        bulk=(
                            k + 1 < len(chunks)
                            and large_step
                            and dp8_getenv("PREFILL_BULK_RS") == "1"
                        ),
                        shared_fn=(
                            shared_fn if share_tail and k + 1 == len(chunks) else None
                        ),
                        shared_tail=(
                            hs[pivot:] if share_tail and k + 1 == len(chunks) else None
                        ),
                        deferred_cb=(
                            deferred if share_tail and k + 1 == len(chunks) else None
                        ),
                        before_w2=start_next if k else None,
                        before_rs=(
                            join_next
                            if k + 1 < len(chunks)
                            else (lambda: None)
                            if one_full
                            else None
                        ),
                        max_chunk=max(chunks),
                        worst_case_rows=(
                            (self._gpu_rows_small and offsets[-1] <= 4608)
                            or dp8_getenv("PREFILL_GPU_ROWS_LARGE") == "1"
                        ),
                    )
            for event in comm_ctx["ev_rs"][: len(strips)]:
                compute_stream.wait_event(event)
            route = (tuple(chunks), padded)
            if not hasattr(self, "_logged_chunk_plans"):
                self._logged_chunk_plans = set()
            if (
                route not in self._logged_chunk_plans
                and len(self._logged_chunk_plans) < 64
            ):
                logger.info(
                    "T3_CE_CHUNKS_ACTIVE layer=%s chunks=%s padded=%s sizes=%s",
                    runner.layer_name,
                    chunks,
                    padded,
                    sizes,
                )
                self._logged_chunk_plans.add(route)
            result = dp8_fast_ops.FfnStripOutput(
                rs_strips=[out[:t_local] for out in outputs] if padded else outputs,
                shared0=shared,
                shared1=shared_end,
                t_split=pivot,
                t_local=t_local,
                hidden=5120,
                org_shape=org_shape,
                dtype=hs.dtype,
                device=device,
            )
            if (
                len(strips) == 3
                and dp8_fast_ops.FAST_MHC_STRIPS
                and not getattr(runner, "zero_expert_num", 0)
                and len(org_shape) == 2
            ):
                return result
            return runner._maybe_add_zero_expert_output(result.materialize()).view(
                org_shape
            )

        if ce_comm is not None:
            _t3_diag = dp8_getenv("DP8_T3_DIAG", "0") == "1"
            if _t3_diag:
                import time as _time

                _diag_st = getattr(ce_comm, "_diag_state", None)
                if _diag_st is None:
                    _diag_st = {
                        "evs": [
                            (
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                            )
                            for _ in range(20)
                        ],
                        "prev_evs": [
                            (
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                            )
                            for _ in range(20)
                        ],
                        "layer_idx": 0,
                        "step": 0,
                        "has_prev": False,
                        "fence_ns_start": 0,
                        "cpu_ns_start": 0,
                        "prev_fence_ms": 0.0,
                        "prev_cpu_ms": 0.0,
                    }
                    ce_comm._diag_state = _diag_st
                _li = _diag_st["layer_idx"]
                if _li == 0:
                    if _diag_st["has_prev"] and ce_comm.rank == 0:
                        pe = _diag_st["prev_evs"]
                        try:
                            moe_ms = sum(
                                pe[k][0].elapsed_time(pe[k][3]) for k in range(20)
                            )
                            ag0_w_ms = sum(
                                pe[k][1].elapsed_time(pe[k][2]) for k in range(20)
                            )
                            non_moe_ms = sum(
                                pe[k][3].elapsed_time(pe[k + 1][0]) for k in range(19)
                            )
                            span_ms = pe[0][0].elapsed_time(pe[19][3])
                            logger.info(
                                "T3_DIAG step=%d span_gpu=%.2fms moe_gpu=%.2fms non_moe_gpu=%.2fms ag0_wait=%.2fms fence_cpu=%.2fms cpu_launch=%.2fms",
                                _diag_st["step"],
                                span_ms,
                                moe_ms,
                                non_moe_ms,
                                ag0_w_ms,
                                _diag_st["prev_fence_ms"],
                                _diag_st["prev_cpu_ms"],
                            )
                        except Exception:
                            pass
                    _diag_st["fence_ns_start"] = ce_comm.ag_fence.diag_wait_ns
                    _diag_st["cpu_ns_start"] = _time.perf_counter_ns()
                _ev_s, _ev_a0, _ev_a1, _ev_e = _diag_st["evs"][_li]
                _ev_s.record(compute_stream)

            split_pct = int(dp8_getenv("DP8_T3_SPLIT_PCT", "44"))
            if t_local == 4096 and self._plan_4k in ("split50", "exact50"):
                split_pct = 50
            align_tok = 256 if t_local >= 4096 and (t_local % 256 == 0) else 16
            t0 = ((t_local * split_pct // 100) // align_tok) * align_tok
            t0 = max(1024, min(5120, t0))
            t1 = t_local - t0
            if t1 < 1024 or t1 > 5120:
                t0 = ((t_local // 2) // 16) * 16
                t1 = t_local - t0

            if large_legacy:
                t0, t1 = chunks
            pct = int(dp8_getenv("DP8_T3_SHARED_PCT", "100"))
            if large_legacy and dp8_option_set("DP8_16K_SHARED_PCT"):
                pct = int(dp8_option_value("DP8_16K_SHARED_PCT"))
                if not 0 < pct <= 100:
                    raise ValueError("Invalid 16K shared expert split")
            mhc_s0 = large_legacy and dp8_getenv("DP8_T3_MHC_S0", "0") == "1"
            t_split = (
                t_local if pct >= 100 else max(16, ((t_local * pct // 100) // 16) * 16)
            )

            if emit_sh_pq:
                q_sh = dp8_fast_ops.get_scratch(
                    device, "t3_q_sh", (t_local, 5120), torch.float8_e4m3fn
                )
                s_sh = dp8_fast_ops.get_scratch(
                    device, "t3_s_sh", (t_local,), torch.float32
                )
            else:
                q_sh = None
                s_sh = None

            if _split_pre_ag0:
                hs0 = hs[:t0]
                logits0, _ = gate(hs0)
                self._dp8_route_row_offset = 0
                weights0, ids0 = _select_local_experts(
                    hs0,
                    logits0,
                    flat_input_ids[:t0] if flat_input_ids is not None else None,
                )
                p0_view = ce_comm.prepare_next_ag_input(
                    (t0, 5184), torch.int8, stream=compute_stream
                )
                ops.moe_ep_pack_fp8_routed(
                    hs0,
                    weights0.float().contiguous(),
                    ids0.int().contiguous(),
                    pack_out=p0_view,
                    emit_shared_prequant=emit_sh_pq,
                    q_shared_out=q_sh[:t0] if emit_sh_pq else None,
                    s_shared_out=s_sh[:t0] if emit_sh_pq else None,
                )
                ag0_h = ce_comm.launch_ag_zero_copy(
                    p0_view, stream=compute_stream, input_is_staged=True
                )
                early_layouts = None
                if not fixed_pct and dp8_getenv("DP8_16K_NATIVE_LAYOUT") == "1":
                    from .perf.ivcore30.prefetch_layout import prepare_chunk

                    def stage_metadata(handle, slot):
                        return prepare_chunk(
                            ce_comm,
                            handle,
                            slot,
                            runner.routed_experts.expert_map,
                            compute.local_num_experts,
                            ops.moe_ep_unpack_fp8_routed_meta,
                        )

                    early_layouts = [stage_metadata(ag0_h, 0)]
                # Overlap H1 wo_b + H1 mhc_post_collapse_norm + H1 router + H1 pack
                # directly behind Zero-SM CE AG(Half 0)!
                _flush_h1_mhc()
                hs1 = hs[t0:]
                logits1, _ = gate(hs1)
                self._dp8_route_row_offset = t0
                try:
                    weights1, ids1 = _select_local_experts(
                        hs1,
                        logits1,
                        flat_input_ids[t0:] if flat_input_ids is not None else None,
                    )
                finally:
                    self._dp8_route_row_offset = 0
                p1_view = ce_comm.prepare_next_ag_input(
                    (t1, 5184), torch.int8, stream=compute_stream
                )
                ops.moe_ep_pack_fp8_routed(
                    hs1,
                    weights1.float().contiguous(),
                    ids1.int().contiguous(),
                    pack_out=p1_view,
                    emit_shared_prequant=emit_sh_pq,
                    q_shared_out=q_sh[t0:] if emit_sh_pq else None,
                    s_shared_out=s_sh[t0:] if emit_sh_pq else None,
                )
                logger.info_once("DP8_16K_SPLIT_PRE_AG0_ACTIVE t0=%d t1=%d", t0, t1)
            else:
                weights_f32 = weights.float().contiguous()
                ids_i32 = ids.int().contiguous()

                # Stage 0: Zero-copy split-pack directly into CE AG IPC ring slots!
                p0_view = ce_comm.prepare_next_ag_input(
                    (t0, 5184), torch.int8, stream=compute_stream
                )
                ops.moe_ep_pack_fp8_routed(
                    hs[:t0],
                    weights_f32[:t0],
                    ids_i32[:t0],
                    pack_out=p0_view,
                    emit_shared_prequant=emit_sh_pq,
                    q_shared_out=q_sh[:t0] if emit_sh_pq else None,
                    s_shared_out=s_sh[:t0] if emit_sh_pq else None,
                )
                ag0_h = ce_comm.launch_ag_zero_copy(
                    p0_view, stream=compute_stream, input_is_staged=True
                )

                early_layouts = None
                exact_4k = t_local == 4096 and self._plan_4k == "exact50"
                if not fixed_pct and (
                    exact_4k
                    or (self._prefetch_mid_layout and t_local > 4608)
                    or (large_legacy and dp8_getenv("DP8_16K_NATIVE_LAYOUT") == "1")
                ):
                    logger.info_once(
                        "DP8 exact layout prefetch active in the 8K two-half path"
                    )
                    from .perf.ivcore30.prefetch_layout import prepare_chunk

                    def stage_metadata(handle, slot):
                        return prepare_chunk(
                            ce_comm,
                            handle,
                            slot,
                            runner.routed_experts.expert_map,
                            compute.local_num_experts,
                            ops.moe_ep_unpack_fp8_routed_meta,
                        )

                    early_layouts = [stage_metadata(ag0_h, 0)]

                # Pack Half 1 + run SharedExperts[:t_split] IN PARALLEL with Zero-SM AG(Half 0)!
                p1_view = ce_comm.prepare_next_ag_input(
                    (t1, 5184), torch.int8, stream=compute_stream
                )
                ops.moe_ep_pack_fp8_routed(
                    hs[t0:],
                    weights_f32[t0:],
                    ids_i32[t0:],
                    pack_out=p1_view,
                    emit_shared_prequant=emit_sh_pq,
                    q_shared_out=q_sh[t0:] if emit_sh_pq else None,
                    s_shared_out=s_sh[t0:] if emit_sh_pq else None,
                )

            shared_out_0 = None
            shared_tail = None
            shared_tail_fn = shared_fn
            if shared_fn is not None:

                def _run_shared_with_pq_t3(x_in, q_in, s_in):
                    if q_in is not None and s_in is not None:
                        register_activation_prequant(x_in, q_in, s_in)
                        try:
                            return shared_fn(x_in)
                        finally:
                            unregister_activation_prequant(x_in)
                    return shared_fn(x_in)

                if t_split >= t_local:
                    shared_out_0 = _run_shared_with_pq_t3(hs, q_sh, s_sh)
                    shared_tail = None
                else:
                    shared_out_0 = _run_shared_with_pq_t3(
                        hs[:t_split],
                        q_sh[:t_split] if q_sh is not None else None,
                        s_sh[:t_split] if s_sh is not None else None,
                    )
                    shared_tail = hs[t_split:]
                    if q_sh is not None and s_sh is not None:
                        q_t = q_sh[t_split:]
                        s_t = s_sh[t_split:]
                        shared_tail_fn = (
                            lambda x_t, _q=q_t, _s=s_t: _run_shared_with_pq_t3(
                                x_t, _q, _s
                            )
                        )

            deferred_cb = getattr(self, "_pending_deferred_mhc_cb", None)
            self._pending_deferred_mhc_cb = None
            if mhc_s0 and deferred_cb is not None:
                deferred_cb()
                deferred_cb = None

            if _t3_diag:
                _ev_a0.record(compute_stream)
            g0 = ce_comm.wait_ag_zero_copy(ag0_h, stream=compute_stream)
            if _t3_diag:
                _ev_a1.record(compute_stream)
            ag1_h = ce_comm.launch_ag_zero_copy(
                p1_view, stream=compute_stream, input_is_staged=True
            )

            if early_layouts is not None:
                early_layouts.append(stage_metadata(ag1_h, 1))
            schedule = nullcontext()
            logical_schedule = (
                self._large_schedule
                if t_local > 8192
                else self._mid_schedule
                if t_local > 4608
                else 0
            )
            if self._plan_4k and t_local == 4096:
                logical_schedule = 2 * 256 + 2
                logger.info_once(
                    "DP8 4K expert plan %s uses halves %d/%d", self._plan_4k, t0, t1
                )
            if logical_schedule:
                from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.small_schedule import (
                    small_schedule,
                )

                schedule = small_schedule(logical_schedule)
            _defer_h1 = (
                bool(getattr(self, "_defer_h1_wait", False))
                and t_local >= 8192
                and dp8_fast_ops.FAST_MHC_STRIPS
                and len(strips) == 3
                and getattr(runner, "zero_expert_num", 0) == 0
                and len(org_shape) == 2
                and (t_split >= t_local or t_split == t0)
                and not _t3_diag
            )
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
                DP8MoEExtension,
            )

            self._defer_h1_wait = False
            with schedule:
                rs_s, shared_out_1 = DP8MoEExtension.run_t3_ce_2half_rs(
                    compute,
                    g0_int8=g0,
                    ag1_handle=ag1_h,
                    early_layouts=early_layouts,
                    fixed_pct=fixed_pct,
                    ce_comm=ce_comm,
                    t0=t0,
                    t1=t1,
                    topk=6,
                    weights=runtime_weights,
                    expert_map=runner.routed_experts.expert_map,
                    comm_ctx=comm_ctx,
                    ixfd_group=ep_comm.ixfd_group,
                    t_local=t_local,
                    shared_fn=shared_tail_fn,
                    shared_tail=shared_tail,
                    deferred_cb=deferred_cb,
                    output_dtype=hs.dtype,
                    defer_h1_wait=_defer_h1,
                )

            if _t3_diag:
                _ev_e.record(compute_stream)
                if _li == 19:
                    _diag_st["prev_fence_ms"] = (
                        ce_comm.ag_fence.diag_wait_ns - _diag_st["fence_ns_start"]
                    ) / 1e6
                    _diag_st["prev_cpu_ms"] = (
                        _time.perf_counter_ns() - _diag_st["cpu_ns_start"]
                    ) / 1e6
                    _diag_st["evs"], _diag_st["prev_evs"] = (
                        _diag_st["prev_evs"],
                        _diag_st["evs"],
                    )
                    _diag_st["layer_idx"] = 0
                    _diag_st["step"] += 1
                    _diag_st["has_prev"] = True
                else:
                    _diag_st["layer_idx"] = _li + 1

            if not getattr(self, "_p1p2_nsplit_logged", False):
                self._p1p2_nsplit_logged = True
                logger.info(
                    "T3_CE_2HALF_ACTIVE layer=%s: t0=%d t1=%d h0_full=%d nsplit=%d widths=%s shared_pct=%d mhc_s0=%d strip_asc=%s h0_defer_rs=%s rs2=%s h2r=%s",
                    runner.layer_name,
                    t0,
                    t1,
                    int(runtime_weights.w2_weight is not None),
                    nsplit,
                    [s[3] for s in strips],
                    pct,
                    int(mhc_s0),
                    dp8_getenv("DP8_T3_STRIP_ASC", "1"),
                    dp8_getenv("DP8_T3_H0_DEFER_RS", "1"),
                    dp8_getenv("DP8_T3_CE_RS2", "0"),
                    ce_comm.h2r,
                )

            if (
                dp8_fast_ops.FAST_MHC_STRIPS
                and len(strips) == 3
                and getattr(runner, "zero_expert_num", 0) == 0
                and len(org_shape) == 2
            ):
                _pend = getattr(compute, "_last_t3_pending", None)
                compute._last_t3_pending = None
                if _pend is not None:
                    _p_evs, _p_t0, _p_h0, _p_h1 = _pend
                else:
                    _p_evs, _p_t0, _p_h0, _p_h1 = (), 0, None, None
                return dp8_fast_ops.FfnStripOutput(
                    rs_strips=rs_s,
                    shared0=shared_out_0,
                    shared1=shared_out_1,
                    t_split=t_split,
                    t_local=t_local,
                    hidden=5120,
                    org_shape=org_shape,
                    dtype=hs.dtype,
                    device=device,
                    pending_h1_events=_p_evs,
                    pending_t0=_p_t0,
                    h0_strips=_p_h0,
                    h1_strips=_p_h1,
                )

            final_out = torch.empty((t_local, 5120), device=device, dtype=hs.dtype)
            off = 0
            for strip_rs in rs_s:
                w = strip_rs.shape[-1]
                if shared_out_0 is not None and shared_out_1 is not None:
                    torch.add(
                        strip_rs[:t_split],
                        shared_out_0[:, off : off + w],
                        out=final_out[:t_split, off : off + w],
                    )
                    torch.add(
                        strip_rs[t_split:],
                        shared_out_1[:, off : off + w],
                        out=final_out[t_split:, off : off + w],
                    )
                elif shared_out_0 is not None:
                    torch.add(
                        strip_rs,
                        shared_out_0[:, off : off + w],
                        out=final_out[:, off : off + w],
                    )
                elif shared_out_1 is not None:
                    torch.add(
                        strip_rs,
                        shared_out_1[:, off : off + w],
                        out=final_out[:, off : off + w],
                    )
                else:
                    final_out[:, off : off + w].copy_(strip_rs)
                off += w
            return runner._maybe_add_zero_expert_output(final_out).view(org_shape)

        packet, q_sh, s_sh = ops.moe_ep_pack_fp8_routed(
            hs,
            weights.float().contiguous(),
            ids.int().contiguous(),
            emit_shared_prequant=emit_sh_pq,
        )

        buf_ag = _CompactArena.get_storage(
            device, "p1_ag", t_glob * packet.shape[1] + 4096
        )
        gathered, _ = _CompactArena.view_at(
            buf_ag, 0, (t_glob, packet.shape[1]), packet.dtype
        )

        # Launch FP8 AllGather asynchronously on comm_stream
        packet.record_stream(comm_stream)
        comm_ctx["ev_pack"].record(compute_stream)
        comm_stream.wait_event(comm_ctx["ev_pack"])
        with torch.cuda.stream(comm_stream):
            ixfd.all_gather_into_tensor(
                gathered, packet, group=ep_comm.ixfd_group, async_op=True
            )
        comm_ctx["ev_ag"].record(comm_stream)

        # Overlap first part of shared experts with AllGather, tail with final RS!
        pct = 25
        t_split = ((t_local * pct // 100) // 16) * 16
        shared_out_0 = None
        shared_tail = None
        shared_tail_fn = shared_fn
        if shared_fn is not None:

            def _run_shared_with_pq(x_in, q_in, s_in):
                if q_in is not None and s_in is not None:
                    register_activation_prequant(x_in, q_in, s_in)
                    try:
                        return shared_fn(x_in)
                    finally:
                        unregister_activation_prequant(x_in)
                return shared_fn(x_in)

            if t_split >= t_local:
                shared_out_0 = _run_shared_with_pq(hs, q_sh, s_sh)
                shared_tail = None
            elif t_split <= 0:
                shared_out_0 = None
                shared_tail = hs
                if q_sh is not None and s_sh is not None:
                    shared_tail_fn = lambda x_t, _q=q_sh, _s=s_sh: _run_shared_with_pq(
                        x_t, _q, _s
                    )
            else:
                hs_0 = hs[:t_split]
                shared_out_0 = _run_shared_with_pq(
                    hs_0,
                    q_sh[:t_split] if q_sh is not None else None,
                    s_sh[:t_split] if s_sh is not None else None,
                )
                shared_tail = hs[t_split:]
                if q_sh is not None and s_sh is not None:
                    q_t = q_sh[t_split:]
                    s_t = s_sh[t_split:]
                    shared_tail_fn = lambda x_t, _q=q_t, _s=s_t: _run_shared_with_pq(
                        x_t, _q, _s
                    )

        # Run deferred pre-FFN mHC mix in the AllGather idle gap on compute_stream
        # (independent of AllGather output) so it does not contend with ReduceScatter.
        deferred_cb = getattr(self, "_pending_deferred_mhc_cb", None)
        self._pending_deferred_mhc_cb = None
        if deferred_cb is not None:
            deferred_cb()
            deferred_cb = None

        # Wait for AllGather, then unpack metadata and run compact64k + N-split W2 || RS!
        compute_stream.wait_event(comm_ctx["ev_ag"])
        g_weights, g_ids = ops.moe_ep_unpack_fp8_routed_meta(gathered, 5120, 6)

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
            DP8MoEExtension,
        )

        rs_s, shared_out_1 = DP8MoEExtension.run_compact_nsplit_rs(
            compute,
            gathered_fp8=gathered.view(torch.float8_e4m3fn),
            topk_weights=g_weights,
            topk_ids=g_ids,
            weights=runtime_weights,
            expert_map=runner.routed_experts.expert_map,
            workspace=None,
            comm_ctx=comm_ctx,
            ixfd_group=ep_comm.ixfd_group,
            t_local=t_local,
            shared_fn=shared_tail_fn,
            shared_tail=shared_tail,
            deferred_cb=deferred_cb,
            output_dtype=hs.dtype,
        )

        if (
            dp8_fast_ops.FAST_MHC_STRIPS
            and len(strips) == 3
            and getattr(runner, "zero_expert_num", 0) == 0
            and len(org_shape) == 2
        ):
            if not getattr(self, "_p1p2_nsplit_logged", False):
                self._p1p2_nsplit_logged = True
                logger.info(
                    "P1P2_FAST_ACTIVE layer=%s: nsplit=%d widths=%s shared_pct=%d t_local=%d fast_strips=1",
                    runner.layer_name,
                    nsplit,
                    [s[3] for s in strips],
                    pct,
                    t_local,
                )
            return dp8_fast_ops.FfnStripOutput(
                rs_strips=rs_s,
                shared0=shared_out_0,
                shared1=shared_out_1,
                t_split=t_split,
                t_local=t_local,
                hidden=5120,
                org_shape=org_shape,
                dtype=hs.dtype,
                device=device,
            )

        # Assemble N-split RS outputs + shared_out directly into final [t_local, 5120]
        final_out = torch.empty((t_local, 5120), device=device, dtype=hs.dtype)
        off = 0
        for strip_rs in rs_s:
            w = strip_rs.shape[-1]
            if shared_out_0 is not None and shared_out_1 is not None:
                torch.add(
                    strip_rs[:t_split],
                    shared_out_0[:, off : off + w],
                    out=final_out[:t_split, off : off + w],
                )
                torch.add(
                    strip_rs[t_split:],
                    shared_out_1[:, off : off + w],
                    out=final_out[t_split:, off : off + w],
                )
            elif shared_out_0 is not None:
                torch.add(
                    strip_rs,
                    shared_out_0[:, off : off + w],
                    out=final_out[:, off : off + w],
                )
            elif shared_out_1 is not None:
                torch.add(
                    strip_rs,
                    shared_out_1[:, off : off + w],
                    out=final_out[:, off : off + w],
                )
            else:
                final_out[:, off : off + w].copy_(strip_rs)
            off += w

        final_out = runner._maybe_add_zero_expert_output(final_out).view(org_shape)
        if not getattr(self, "_p1p2_nsplit_logged", False):
            self._p1p2_nsplit_logged = True
            logger.info(
                "P1P2_NSPLIT_ACTIVE layer=%s: nsplit=%d widths=%s shared_pct=%d high_prio=%d t_local=%d",
                runner.layer_name,
                nsplit,
                [s[3] for s in strips],
                pct,
                0,
                t_local,
            )
        return final_out

    def _dp8_forward_replay_compact(
        self,
        *,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        raw_sizes: list[int],
        strips,
        compute,
        runtime_weights,
        dist_group,
        ep_comm,
        gate_pad: torch.Tensor | None = None,
    ):
        import ixformer.distributed as ixfd
        import ixformer.inference.functions as ops

        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
            _CompactArena,
            get_p1_comm_ctx,
        )

        runner = self.experts
        org_shape = hidden_states.shape
        hs = hidden_states.reshape(-1, 5120).contiguous()
        flat_input_ids = self._flatten_input_ids_for_moe(input_ids, org_shape)
        t_local = hs.shape[0]
        assert t_local == raw_sizes[dist_group.rank_in_group]
        tile = max(raw_sizes)
        t_glob = tile * 8
        padded = t_local < tile
        device = hs.device

        runner.routed_experts._ensure_moe_quant_config_init()
        self._dp8_route_sizes = tuple(raw_sizes)
        self._dp8_route_source_rank = dist_group.rank_in_group

        _moe_ev = getattr(self, "_diag_moe_ev_sink", None)
        if _moe_ev is not None:
            _e0 = torch.cuda.Event(enable_timing=True)
            _e0.record(torch.cuda.current_stream(device))
        gate = runner.gate if runner.gate is not None else self.gate
        _diag_t = (
            self._diag_sub_times
            if getattr(self, "_diag_sub_times", None) is not None
            else None
        )
        if _diag_t is not None:
            import time as _time

            _t0 = _time.perf_counter_ns()
        gate_input = hs
        if gate_pad is not None and t_local <= 512 < sum(raw_sizes):
            gate_input = gate_pad
            gate_input[:t_local].copy_(hs)
        logits, _ = gate(gate_input)
        if gate_input is not hs:
            logits = logits[:t_local]
        weights, ids = runner.router.select_experts(
            hidden_states=hs,
            router_logits=logits,
            topk_indices_dtype=torch.int32,
            input_ids=self._router_input_ids(runner, flat_input_ids),
        )
        _dump_routes = dp8_getenv("DP8_REPLAY_DUMP_ROUTES", "")
        if _dump_routes:
            import json as _json
            from pathlib import Path as _Path

            _lidx = extract_layer_index(runner.layer_name)
            if _lidx >= 20:
                _cnt = (
                    torch.bincount(ids.reshape(-1).long(), minlength=384).cpu().tolist()
                )
                _rp = _Path(_dump_routes)
                _rp.mkdir(parents=True, exist_ok=True)
                with (_rp / f"rank{dist_group.rank_in_group}.jsonl").open("a") as _rf:
                    _rf.write(
                        _json.dumps([_lidx, int(t_local), _cnt], separators=(",", ":"))
                        + "\n"
                    )
        if _diag_t is not None:
            _t1 = _time.perf_counter_ns()
            _diag_t["gate"] = (_t1 - _t0) / 1e6
            _t0 = _t1

        shared_experts = runner.shared_experts
        shared_fn = shared_experts._layer if shared_experts is not None else None
        emit_sh_pq = (
            dp8_fast_ops.FAST_SHARED_PREQUANT
            and t_local > 16
            and shared_fn is not None
            and getattr(getattr(shared_fn, "gate_up_proj", None), "weight", None)
            is not None
            and shared_fn.gate_up_proj.weight.dtype == torch.float8_e4m3fn
        )

        # Reuse L0-19's already-allocated p1_comb buffer (0 extra HBM!).
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
            get_t3_ce_comm,
            resolve_replay_rs_widths,
        )

        rcfg = getattr(self, "_dp8_replay_cfg", None)
        if rcfg is None:
            rcfg = (
                dp8_getenv("DP8_REPLAY_CE_AG", "0") == "1",
                dp8_getenv("DP8_REPLAY_CE_RS2", "0") == "1",
                dp8_getenv("DP8_T3_CE_AG", "0") == "1",
                int(dp8_getenv("DP8_REPLAY_EXACT_COLLECTIVE", "1")),
                dp8_getenv("DP8_REPLAY_FULL_W2", "0") == "1",
                int(dp8_getenv("DP8_REPLAY_COMM_PRIO", "0")),
                int(dp8_getenv("DP8_REPLAY_SHARED_PCT", "100")),
            )
            self._dp8_replay_cfg = rcfg
        (
            want_ce_ag,
            want_ce_rs2,
            has_t3_ce_ag,
            _exact_mode_cfg,
            want_full_w2,
            comm_prio,
            pct,
        ) = rcfg
        ce_comm = (
            get_t3_ce_comm(dist_group, ep_comm, device, self._max_chunk)
            if ((want_ce_ag or want_ce_rs2) and has_t3_ce_ag)
            else None
        )
        use_ce_ag = (
            want_ce_ag and ce_comm is not None and tile * 5184 <= ce_comm.ag_shard_cap
        )
        out_elem_sz = hs.element_size()
        _has_full_w2 = (
            runtime_weights.w2_weight is not None
            and runtime_weights.w2_weight_scale is not None
        )
        _rs_widths = (
            resolve_replay_rs_widths(t_glob, out_elem_sz, 5120)
            if (_exact_mode_cfg == 3 and _has_full_w2)
            else None
        )
        use_full_w2 = (
            want_full_w2
            or (_rs_widths is not None and len(_rs_widths) == 1)
            or (
                _exact_mode_cfg == 3
                and _rs_widths is None
                and t_glob * strips[0][3] * out_elem_sz < 4_500_000
            )
        ) and _has_full_w2

        rows = t_glob * 6
        w13_k = compute.config.w13_k
        w13_n = 2 * compute.intermediate
        fp8_w = max(compute._w2_padded_k(runtime_weights), compute.intermediate)
        max_sw = (
            5120
            if use_full_w2
            else (
                max(_rs_widths)
                if _rs_widths is not None
                else (
                    max(strips[0][3], strips[1][3] + strips[2][3])
                    if (_exact_mode_cfg == 3 and len(strips) == 3 and _has_full_w2)
                    else max(w for _, _, _, w in strips)
                )
            )
        )
        comb_offset = 0 if use_ce_ag else ((t_glob * 5184 + 255) // 256) * 256
        peak_b = comb_offset + rows * (w13_k + w13_n * out_elem_sz) + 16384
        peak_d = (
            rows * fp8_w
            + t_glob * 5120 * out_elem_sz
            + rows * max_sw * out_elem_sz
            + 16384
        )
        buf_comb = _CompactArena.get_storage(device, "p1_comb", max(peak_b, peak_d))

        comm_ctx = (
            get_p1_comm_ctx(device, priority=comm_prio)
            if comm_prio != 0
            else get_p1_comm_ctx(device)
        )
        compute_stream = torch.cuda.current_stream(device)
        comm_stream = comm_ctx["stream"]

        if use_ce_ag:
            packet = ce_comm.prepare_next_ag_input(
                (tile, 5184), torch.int8, stream=compute_stream
            )
            gathered = None
        else:
            gathered, _ = _CompactArena.view_at(buf_comb, 0, (t_glob, 5184), torch.int8)
            packet, _ = _CompactArena.view_at(
                buf_comb, comb_offset, (tile, 5184), torch.int8
            )

        if emit_sh_pq:
            q_sh = dp8_fast_ops.get_scratch(
                device, "t3_q_sh", (t_local, 5120), torch.float8_e4m3fn
            )
            s_sh = dp8_fast_ops.get_scratch(
                device, "t3_s_sh", (t_local,), torch.float32
            )
        else:
            q_sh = None
            s_sh = None

        _w_f32 = (
            weights
            if (weights.dtype == torch.float32 and weights.is_contiguous())
            else weights.float().contiguous()
        )
        _ids_i32 = (
            ids
            if (ids.dtype == torch.int32 and ids.is_contiguous())
            else ids.int().contiguous()
        )
        ops.moe_ep_pack_fp8_routed(
            hs,
            _w_f32,
            _ids_i32,
            pack_out=packet[:t_local],
            emit_shared_prequant=emit_sh_pq,
            q_shared_out=q_sh,
            s_shared_out=s_sh,
        )
        if padded:
            tail = packet[t_local:]
            tail.zero_()
            tail[:, 5120 + 16 + 4 * 6 : 5120 + 16 + 8 * 6].fill_(-1)

        if _diag_t is not None:
            _t1 = _time.perf_counter_ns()
            _diag_t["pack"] = (_t1 - _t0) / 1e6
            _t0 = _t1
        if _moe_ev is not None:
            _e1 = torch.cuda.Event(enable_timing=True)
            _e1.record(compute_stream)
        if use_ce_ag:
            ag_handle = ce_comm.launch_ag_zero_copy(
                packet, stream=compute_stream, input_is_staged=True
            )
        else:
            comm_ctx["ev_pack"].record(compute_stream)
            comm_stream.wait_event(comm_ctx["ev_pack"])
            with torch.cuda.stream(comm_stream):
                ixfd.all_gather_into_tensor(
                    gathered, packet, group=ep_comm.ixfd_group, async_op=True
                )
            comm_ctx["ev_ag"].record(comm_stream)
        if _diag_t is not None:
            _t1 = _time.perf_counter_ns()
            _diag_t["ag"] = (_t1 - _t0) / 1e6
            _t0 = _t1

        t_split = (
            t_local
            if pct >= 100
            else (((t_local * pct // 100) // 16) * 16 if pct > 0 else 0)
        )
        shared_out_0 = None
        shared_tail = None
        shared_tail_fn = shared_fn
        shared_ready = None
        if shared_fn is not None:

            def _run_shared_with_pq(x_in, q_in, s_in):
                if q_in is not None and s_in is not None:
                    register_activation_prequant(x_in, q_in, s_in)
                    try:
                        return shared_fn(x_in)
                    finally:
                        unregister_activation_prequant(x_in)
                return shared_fn(x_in)

            if t_split >= t_local:
                if (
                    self._replay_shared_aux
                    and _exact_mode_cfg == 3
                    and pct == 100
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    from .perf.ivcore30.dp8_compact_replay import run_shared_aux

                    shared_out_0, shared_ready = run_shared_aux(
                        comm_ctx, compute_stream, _run_shared_with_pq, hs, q_sh, s_sh
                    )
                else:
                    shared_out_0 = _run_shared_with_pq(hs, q_sh, s_sh)
                shared_tail = None
            elif t_split <= 0:
                shared_out_0 = None
                shared_tail = hs
                if q_sh is not None and s_sh is not None:
                    shared_tail_fn = lambda x_t, _q=q_sh, _s=s_sh: _run_shared_with_pq(
                        x_t, _q, _s
                    )
            else:
                shared_out_0 = _run_shared_with_pq(
                    hs[:t_split],
                    q_sh[:t_split] if q_sh is not None else None,
                    s_sh[:t_split] if s_sh is not None else None,
                )
                shared_tail = hs[t_split:]
                if q_sh is not None and s_sh is not None:
                    q_t = q_sh[t_split:]
                    s_t = s_sh[t_split:]
                    shared_tail_fn = lambda x_t, _q=q_t, _s=s_t: _run_shared_with_pq(
                        x_t, _q, _s
                    )

        deferred_cb = getattr(self, "_pending_deferred_mhc_cb", None)
        self._pending_deferred_mhc_cb = None
        if deferred_cb is not None and shared_tail is None:
            deferred_cb()
            deferred_cb = None

        if _diag_t is not None:
            _t1 = _time.perf_counter_ns()
            _diag_t["shared"] = (_t1 - _t0) / 1e6
            _t0 = _t1
        if use_ce_ag:
            gathered = ce_comm.wait_ag_zero_copy(ag_handle, stream=compute_stream).view(
                t_glob, 5184
            )
        else:
            compute_stream.wait_event(comm_ctx["ev_ag"])
        if _moe_ev is not None:
            _e2 = torch.cuda.Event(enable_timing=True)
            _e2.record(compute_stream)
        g_weights, g_ids = ops.moe_ep_unpack_fp8_routed_meta(gathered, 5120, 6)

        _mid_ev = torch.cuda.Event(enable_timing=True) if _moe_ev is not None else None
        if _mid_ev is not None:
            compute._diag_mid_ev = _mid_ev
        _exact_coll = _exact_mode_cfg >= 1
        _shared_pre = (
            shared_out_0
            if (_exact_coll and shared_out_0 is not None and shared_tail is None)
            else None
        )
        _defer_h1_wait = bool(getattr(self, "_defer_h1_wait", False))
        self._defer_h1_wait = False
        rs_s, shared_out_1 = compute.run_compact_replay(
            gathered_fp8=gathered.view(torch.float8_e4m3fn),
            topk_weights=g_weights,
            topk_ids=g_ids,
            weights=runtime_weights,
            expert_map=runner.routed_experts.expert_map,
            comm_ctx=comm_ctx,
            ixfd_group=ep_comm.ixfd_group,
            tile=tile,
            buf_comb=buf_comb,
            comb_offset=comb_offset,
            shared_fn=shared_tail_fn,
            shared_tail=shared_tail,
            deferred_cb=deferred_cb,
            output_dtype=hs.dtype,
            ce_comm=ce_comm,
            raw_sizes=raw_sizes,
            rank=dist_group.rank_in_group,
            shared_out_pre=_shared_pre,
            defer_h1_wait=_defer_h1_wait,
            trim_gemm=self._trim_replay_2k,
            shared_ready=shared_ready,
        )
        _xl_pending = getattr(compute, "_pending_xlayer_rs", None)
        compute._pending_xlayer_rs = None
        if _shared_pre is not None:
            shared_out_0 = None
        if _moe_ev is not None:
            compute._diag_mid_ev = None
            _e4 = torch.cuda.Event(enable_timing=True)
            _e4.record(compute_stream)
            _moe_ev.append(("moe_gate_pack", _e0, _e1))
            _moe_ev.append(("moe_ag_sh0", _e1, _e2))
            _moe_ev.append(("moe_w13_swiglu", _e2, _mid_ev))
            _moe_ev.append(("moe_w2_rs", _mid_ev, _e4))
        if _diag_t is not None:
            _t1 = _time.perf_counter_ns()
            _diag_t["compact"] = (_t1 - _t0) / 1e6
            _t0 = _t1
        if _xl_pending is not None:
            _p_t0, _p_h0, _p_h1, _p_evs = _xl_pending
            if padded:
                _p_h1 = [s[: t_local - _p_t0] for s in _p_h1]
        else:
            _p_t0, _p_h0, _p_h1, _p_evs = 0, None, None, ()
            if padded:
                rs_s = [s[:t_local] for s in rs_s]

        if not getattr(self, "_dp8_replay_compact_logged", False):
            self._dp8_replay_compact_logged = True
            logger.info(
                "DP8_REPLAY_COMPACT_MOE_ACTIVE layer=%s sizes=%s tile=%d padded=%s shared_pct=%d ce_ag=%d full_w2=%d xlayer_t0=%d",
                runner.layer_name,
                tuple(raw_sizes),
                tile,
                padded,
                pct,
                int(use_ce_ag),
                int(use_full_w2),
                _p_t0,
            )

        if len(rs_s) == 1 and not (
            dp8_fast_ops.FAST_MHC_STRIPS
            and t_local > 16
            and getattr(runner, "zero_expert_num", 0) == 0
            and len(org_shape) == 2
        ):
            rs_full = rs_s[0]
            final_out = torch.empty((t_local, 5120), device=device, dtype=hs.dtype)
            if shared_out_0 is not None and shared_out_1 is not None:
                torch.add(rs_full[:t_split], shared_out_0, out=final_out[:t_split])
                torch.add(rs_full[t_split:], shared_out_1, out=final_out[t_split:])
            elif shared_out_0 is not None:
                torch.add(rs_full, shared_out_0, out=final_out)
            elif shared_out_1 is not None:
                torch.add(rs_full, shared_out_1, out=final_out)
            else:
                final_out.copy_(rs_full)
            return runner._maybe_add_zero_expert_output(final_out).view(org_shape)

        result = dp8_fast_ops.FfnStripOutput(
            rs_strips=rs_s,
            shared0=shared_out_0,
            shared1=shared_out_1,
            t_split=t_split,
            t_local=t_local,
            hidden=5120,
            org_shape=org_shape,
            dtype=hs.dtype,
            device=device,
            pending_h1_events=_p_evs,
            pending_t0=_p_t0,
            h0_strips=_p_h0,
            h1_strips=_p_h1,
        )
        if (
            dp8_fast_ops.FAST_MHC_STRIPS
            and 1 <= len(rs_s) <= 4
            and t_local > 16
            and getattr(runner, "zero_expert_num", 0) == 0
            and len(org_shape) == 2
        ):
            return result
        return runner._maybe_add_zero_expert_output(result.materialize()).view(
            org_shape
        )

    def _dp8_agrs_routed_experts(
        self, hidden_states, input_ids, ctx, dist_group, sizes
    ):
        # Preserve the model's existing shared-expert execution and BF16
        # combine; replace only its gathered routed-expert input path.
        runner = self.experts
        config = runner.moe_config
        compute = getattr(runner._quant_method, "_compute", None)
        replay_packed = (
            _DP8_REPLAY_PACKED
            and getattr(ctx, "_dp8_packed_replay", False)
            and len(sizes) == 8
            and all(1 <= n <= _DP8_REPLAY_PACKED_MAX for n in sizes)
        )
        if not (
            self._dp8_prefill_packed
            and type(runner._quant_method).__name__ == "IluMxfp4MoEMethod"
            and getattr(compute, "supports_prequantized_fp8", False)
            and config.tp_size == 1
            and config.dp_size == 8
            and config.ep_size == 8
            and config.pcp_size == 1
            and not config.is_sequence_parallel
            and config.moe_parallel_config.all2all_backend == "allgather_reducescatter"
            and ctx.dp_metadata is not None
            and not ctx.dp_metadata.all_ranks_decode_only
            # Keep decode, dummy and unvalidated tails on the original path.
            # Local4K..8K gates and TopK match gathered routing on real L0-19 inputs.
            and len(sizes) == 8
            and (
                all(n == 8192 for n in sizes)
                or (_DP8_MIXED_PREFILL_PACKED and all(4096 <= n <= 8192 for n in sizes))
                or replay_packed
            )
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[-1] == 5120
            and config.experts_per_token == 6
            and runner.routed_input_transform is None
            and runner.routed_experts.custom_routing_function is None
            and not runner._ilu_elastic_ep
        ):
            self._dp8_route_sizes = tuple(sizes)
            self._dp8_route_source_rank = -1  # Fallback router sees gathered rows.
            try:
                return super()._agrs_routed_experts(
                    hidden_states, input_ids, ctx, dist_group, sizes
                )
            finally:
                self._dp8_route_sizes = None
                self._dp8_route_source_rank = -1
        import ixformer.inference.functions as ops

        assert hidden_states.shape[0] == sizes[dist_group.rank_in_group]
        if replay_packed:
            assert input_ids is None or input_ids.numel() == hidden_states.shape[0]
            assert (
                ctx.is_padding is None
                or ctx.is_padding.numel() == hidden_states.shape[0]
            )
        hidden_states = hidden_states.contiguous()
        gate = runner.gate if runner.gate is not None else self.gate
        gate_input = hidden_states
        if replay_packed and hidden_states.shape[0] <= 512 < sum(sizes):
            # The gathered BF16 gate switches accumulation kernels above 512
            # rows. Match its arithmetic without gathering hidden states.
            gate_input = ctx._dp8_replay_gate_pad
            gate_input[: hidden_states.shape[0]].copy_(hidden_states)
        logits, _ = gate(gate_input)
        if gate_input is not hidden_states:
            logits = logits[: hidden_states.shape[0]]
        self._dp8_route_sizes = tuple(sizes)
        self._dp8_route_source_rank = dist_group.rank_in_group
        try:
            weights, ids = runner.router.select_experts(
                hidden_states=hidden_states,
                router_logits=logits,
                topk_indices_dtype=torch.int32,
                input_ids=self._router_input_ids(runner, input_ids),
            )
        finally:
            self._dp8_route_sizes = None
            self._dp8_route_source_rank = -1
        stage = (
            getattr(ctx, "_dp8_replay_packet_workspace", None)
            if replay_packed
            else None
        )
        comm = (
            getattr(dist_group, "device_communicator", None)
            if stage is not None
            else None
        )
        staged = (
            stage is not None
            and getattr(comm, "use_vllm_comm", False)
            and max(sizes) <= stage.capacity
            and min(sizes) != max(sizes)
        )
        packet, _, _ = ops.moe_ep_pack_fp8_routed(
            hidden_states,
            weights.float().contiguous(),
            ids.int().contiguous(),
            stage.packet_for(self._dp8_route_sizes, dist_group.rank_in_group)
            if staged
            else None,
            emit_shared_prequant=False,
        )
        gathered = (
            stage.gather(comm)
            if staged
            else dist_group.all_gatherv(packet, dim=0, sizes=sizes)
        )
        weights, ids = ops.moe_ep_unpack_fp8_routed_meta(gathered, 5120, 6)
        result = runner.routed_experts.forward_modular(
            x=(gathered.view(torch.float8_e4m3fn), 5120, hidden_states.dtype),
            topk_weights=weights,
            topk_ids=ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        if not getattr(self, "_dp8_prefill_logged", False):
            self._dp8_prefill_logged = True
            logger.info(
                "DP8_PREFILL_PACKED_ACTIVE layer=%s: model-side local router; native 5184-byte FP8 packet; unchanged shared experts and BF16 combine",
                runner.layer_name,
            )
        return result

    def _uses_forward_dp_ep(self) -> bool:
        return not self._use_moe_runner and self._should_use_forward_dp_ep()

    def _agrs_routed_experts(self, hidden_states, input_ids, ctx, dist_group, sizes):
        if self._dp8_prefill_packed or _get_dp8_placement() is not None:
            return self._dp8_agrs_routed_experts(
                hidden_states, input_ids, ctx, dist_group, sizes
            )
        if envs.VLLM_ILU_V41_PACKED_PREFILL_DISPATCH:
            output = maybe_run_packed_prefill_experts(
                self, hidden_states, input_ids, ctx, dist_group, sizes
            )
            if output is not None:
                return output
        return super()._agrs_routed_experts(
            hidden_states, input_ids, ctx, dist_group, sizes
        )

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.gate.bias_vl is not None and input_ids is None:
            raise ValueError("DeepSeek V4.1 vision MoE routing requires input_ids.")
        router_input = (
            hidden_states[-1] if isinstance(hidden_states, tuple) else hidden_states
        )
        shape = router_input.shape
        if self._uses_forward_dp_ep():
            out = self.forward_dp_ep(hidden_states, input_ids)
            if isinstance(out, dp8_fast_ops.FfnStripOutput):
                return out
            return out.view(shape)
        return self.experts(
            hidden_states=hidden_states,
            router_logits=router_input,
            input_ids=input_ids,
        ).view(shape)


def _model_prefill_scratch_eligible(config: VllmConfig) -> bool:
    parallel = config.parallel_config
    kv = config.kv_transfer_config
    return (
        is_ivcore30()
        and parallel.enable_expert_parallel
        and (
            parallel.data_parallel_size,
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
        )
        == (8, 1, 1)
        and not parallel.use_ubatching
        and config.compilation_config.mode == CompilationMode.NONE
        and config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
        and (
            kv is None
            or (
                kv.kv_connector == "OffloadingConnector"
                and kv.is_kv_producer
                and not kv.is_kv_consumer
            )
        )
    )


def _model_fp8_query_scratch(config: VllmConfig) -> Fp8QueryScratch | None:
    # Allocate one set per model and query shape for the sequential eager path.
    # Each layer finishes reading its Q on the compute stream before the next
    # layer writes. Ubatching and graph execution have different lifetimes.
    if not (
        ilu_envs.VLLM_ILU_V41_SHARE_FP8_QUERY_SCRATCH
        or dp8_getenv("DP8_SHARE_PREFILL_SCRATCH") == "1"
    ):
        return None
    if _model_prefill_scratch_eligible(config):
        return {}
    return None


class IluDeepseekV41DecoderLayer(nn.Module):
    """Independent V4.1 decoder layer with optional Engram write."""

    _fuse_attn_allreduce_post = False
    _fuse_ffn_post_pre = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        *,
        is_kv_forwarder: bool = False,
        is_kv_sender: bool = False,
        kv_source_override: int | None = None,
        fp8_query_scratch: Fp8QueryScratch | None = None,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.layer_id = extract_layer_index(prefix)
        self.producer_kv_only = producer_kv_only_layer(vllm_config) == self.layer_id
        self._reuse_attn_for_ffn = (
            dp8_getenv("DP8_FFN_ATTN_SCRATCH") == "1"
            and vllm_config.scheduler_config.max_num_batched_tokens == 16384
            and not vllm_config.parallel_config.use_ubatching
        )
        tp_size = get_tensor_model_parallel_world_size()
        self._fuse_attn_allreduce_post = _allreduce_mhc_post_supported(config, tp_size)
        self.attn = IluDeepseekV41Attention(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            is_kv_forwarder=is_kv_forwarder,
            is_kv_sender=is_kv_sender,
            kv_source_override=kv_source_override,
            defer_o_proj_reduce=self._fuse_attn_allreduce_post,
            fp8_query_scratch=fp8_query_scratch,
        )
        self.ffn = (
            PPMissingLayer()
            if self.producer_kv_only
            else IluDeepseekV41MoE(vllm_config, prefix=f"{prefix}.ffn")
        )
        if self.producer_kv_only:
            logger.info(
                "DeepSeek V4.1 PD terminal layer %s runs cache writes only; "
                "index selection, attention output and FFN are skipped; "
                "FFN weights are not allocated",
                self.layer_id,
            )
        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)

        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.empty((mix_hc, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(mix_hc, dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(3, dtype=torch.float32), requires_grad=False
        )
        # Set by IluDeepseekV41Model for the engram layers only.
        self.engram: IluEngram | None = None
        self._hc_fn_io_cache: dict[str, torch.Tensor] = {}
        self._fuse_ffn_post_pre = (
            tp_size == 1
            and is_ivcore30()
            and self.hidden_size == 5120
            and self.hc_mult == 4
            and self.hc_sinkhorn_iters == 20
            and self.hc_eps == 1e-6
            and vllm_config.model_config.dtype == torch.bfloat16
            and vllm_config.model_config.quantization == "deepseek_v41_fp8"
            and envs.VLLM_ILU_V41_MHC_FUSE_REDUCTIONS
            and hasattr(torch.ops._ixformer_C, "mhc_post_pre_bf16")
        )

    def _hc_weights(self, name, weights, dtype):
        cached = self._hc_fn_io_cache.get(name)
        if cached is None or cached.dtype != dtype:
            cached = weights.to(dtype).contiguous()
            self._hc_fn_io_cache[name] = cached
        return cached

    def _hc_pre_mixes(
        self,
        x: torch.Tensor,
        name: str,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_mix_in: torch.Tensor,
        sqrsum: torch.Tensor | None = None,
        norm: torch.nn.Module | None = None,
        want_fp8: bool = False,
        want_int8: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        cached = self._hc_weights(name, hc_fn, x.dtype)
        can_fold = norm is not None and sqrsum is not None and not want_int8
        post, comb, h, pre, h_fp8, h_scale = mhc.hc_pre_mixes(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            pre_mix_in,
            norm_eps=self.rms_norm_eps,
            hc_mult=self.hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            hc_eps=self.hc_eps,
            post_mult=self.hc_post_alpha,
            hc_fn_io=cached,
            sqrsum=sqrsum,
            layer_norm_weight=norm.weight if can_fold else None,
            layer_norm_eps=self.rms_norm_eps,
            want_fp8=want_fp8 and can_fold,
        )
        if want_int8:
            import ixformer.inference.functions as ixfops

            if norm is None:
                raise ValueError("INT8 Norm reuse requires RMSNorm weights")
            h_quant, h, _, h_scale = ixfops.residual_rmsnorm_with_quant(
                h, norm.weight, eps=self.rms_norm_eps, return_normed=True
            )
            return post, comb, h, pre, h_quant, h_scale
        if norm is not None and not can_fold:
            h = norm(h)
        return post, comb, h, pre, h_fp8, h_scale

    def _run_mhc_mix_sinkhorn(
        self,
        residual: torch.Tensor,
        name: str,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        sqrsum: torch.Tensor,
        *,
        post_out: torch.Tensor | None = None,
        comb_out: torch.Tensor | None = None,
        pre_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._hc_fn_io_cache.get(name)
        if cached is None or cached.dtype != residual.dtype:
            cached = hc_fn.to(residual.dtype).contiguous()
            self._hc_fn_io_cache[name] = cached
        t = residual.shape[0]
        mixes = torch.empty(
            (t, cached.shape[0]), device=residual.device, dtype=residual.dtype
        )
        torch.ops._ixformer_C.linear_ixmm(
            residual.view(t, self.hc_mult * self.hidden_size),
            cached,
            -1,
            None,
            mixes,
            None,
        )
        if pre_out is None:
            pre_out = torch.empty(
                (t, self.hc_mult), device=residual.device, dtype=torch.float32
            )
        if post_out is None:
            post_out = torch.empty(
                (t, self.hc_mult), device=residual.device, dtype=torch.float32
            )
        if comb_out is None:
            comb_out = torch.empty(
                (t, self.hc_mult, self.hc_mult),
                device=residual.device,
                dtype=torch.float32,
            )
        mhc_sinkhorn_only(
            mixes,
            sqrsum,
            hc_scale,
            hc_base,
            pre_out,
            post_out,
            comb_out,
            self.hidden_size,
            float(self.rms_norm_eps),
            float(self.hc_eps),
            float(self.hc_eps),
            float(self.hc_post_alpha),
            int(self.hc_sinkhorn_iters),
        )
        return post_out, comb_out, pre_out

    def _refresh_empty_replay_source(
        self, scoped, rows, x, positions, pre, post, mix, residual
    ):
        # The compact BF16 path rounds its norm and K projections at the
        # compact batch shape. Its writes are observable by later requests.
        with override_forward_context(scoped):
            x, positions, pre, post, mix, residual = [
                t.index_select(0, rows)
                for t in (x, positions, pre, post, mix, residual)
            ]
            residual, sumsq = mhc.hc_post_sqrsum(x, residual, post, mix)
            _, _, h, _, quant, scales = self._hc_pre_mixes(
                residual,
                "attn",
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                pre,
                sumsq,
                self.attn_norm,
                want_fp8=self.attn.fused_wqa_wkv.weight.dtype == torch.float8_e4m3fn,
            )
            if quant is not None:
                register_activation_prequant(h, quant, scales)
            try:
                self.attn.refresh_empty_replay_keys(h, positions)
            finally:
                if quant is not None:
                    unregister_activation_prequant(h)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        *,
        ffn_rows: tuple[int, ...] | None = None,
        cache_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(x, residual, post_mix, res_mix, ffn_pre)``; FFN post is delayed."""
        try:
            valid_prefix = get_forward_context().additional_kwargs.get(
                "prefix_decode_tokens"
            )
        except AssertionError:
            valid_prefix = None

        _pending_pre = getattr(self, "_pending_compact_pre_attn", None)
        if _pending_pre is not None:
            self._pending_compact_pre_attn = None

        if _pending_pre is not None and not cache_only:
            residual, sqrsum, h, h_fp8, h_scale = _pending_pre
            t_cur = h.shape[0]
            x_dtype = h.dtype
            x_device = h.device
            use_fast_mhc = True
            split_attn_done = False
            _t0_pre_ag0 = 0
            attn_post, attn_comb, attn_pre = self._run_mhc_mix_sinkhorn(
                residual,
                "attn",
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                sqrsum,
            )
            _fast_mhc_precomputed = True
        else:
            is_strips = isinstance(x, dp8_fast_ops.FfnStripOutput)
            t_cur = x.t_local if is_strips else x.shape[0]
            x_dtype = x.dtype
            x_device = x.device

            use_fast_mhc = (
                dp8_fast_ops.FAST_MHC
                and t_cur > 16
                and x_dtype == torch.bfloat16
                and self.hc_mult == 4
                and self.hidden_size % 2 == 0
                and valid_prefix is None
                and not self._fuse_attn_allreduce_post
                and self.attn.fused_wqa_wkv.weight.dtype == torch.float8_e4m3fn
                and not torch.cuda.is_current_stream_capturing()
            )

            split_attn_done = False
            _t0_pre_ag0 = 0
            _fast_mhc_precomputed = False
        if use_fast_mhc and not _fast_mhc_precomputed:
            if (
                dp8_getenv("DP8_16K_SPLIT_PRE_AG0") == "1"
                and dp8_fast_ops.FAST_MHC_DEFER
                and t_cur == 16384
                and ffn_rows is None
                and not cache_only
                and not getattr(self, "producer_kv_only", False)
                and not getattr(self.ffn, "reuse_norm_quant", False)
                and getattr(self.ffn, "_chunked_ce", False)
                and len(getattr(self.ffn, "_chunks_16k", ())) == 2
                and dp8_getenv("DP8_LARGE_LEGACY") == "1"
                and not getattr(self.ffn, "_pair_8k", False)
                and not getattr(self.ffn, "_single_large", False)
                and int(dp8_getenv("DP8_MHC_POST_ROWS", "0")) == 0
                and not torch.is_grad_enabled()
            ):
                _fc_pre = get_forward_context()
                _dpm_pre = _fc_pre.dp_metadata
                if (
                    _fc_pre.attn_metadata is not None
                    and _dpm_pre is not None
                    and not _dpm_pre.all_ranks_decode_only
                    and _dpm_pre.num_tokens_across_dp_cpu is not None
                    and len(_dpm_pre.num_tokens_across_dp_cpu) == 8
                    and all(
                        int(_n) == 16384
                        for _n in _dpm_pre.num_tokens_across_dp_cpu.tolist()
                    )
                ):
                    _t0_pre_ag0 = int(self.ffn._chunks_16k[0])
            skip_bf16 = (
                dp8_fast_ops.FAST_MHC_SKIP_BF16
                and self.attn.compressor is None
                and self.attn.indexer is None
                and not cache_only
                and not self.producer_kv_only
            )
            has_engram = self.engram is not None and self.engram._rows is not None
            if residual is None and not has_engram:
                # L0 fast path: embed [T, H] -> residual [T, 4, H], sqrsum, h, h_fp8, h_scale
                embed_2d = x if x.dim() == 2 else x[:, 0, :].contiguous()
                residual = torch.empty(
                    (t_cur, 4, self.hidden_size), device=x_device, dtype=x_dtype
                )
                sqrsum = torch.empty((t_cur,), device=x_device, dtype=torch.float32)
                h_fp8 = torch.empty(
                    (t_cur, self.hidden_size),
                    device=x_device,
                    dtype=torch.float8_e4m3fn,
                )
                h_scale = torch.empty((t_cur,), device=x_device, dtype=torch.float32)
                h_out = (
                    None
                    if skip_bf16
                    else torch.empty(
                        (t_cur, self.hidden_size), device=x_device, dtype=x_dtype
                    )
                )
                embed_repeat4_norm_fp8_sqrsum(
                    embed_2d.contiguous(),
                    self.attn_norm.weight.contiguous(),
                    residual,
                    sqrsum,
                    h_out,
                    h_fp8,
                    h_scale,
                    float(self.rms_norm_eps),
                )
                h = (
                    dp8_fast_ops.get_scratch(
                        x_device, "dummy_h", (t_cur, self.hidden_size), x_dtype
                    )
                    if skip_bf16
                    else h_out
                )
                attn_post, attn_comb, attn_pre = self._run_mhc_mix_sinkhorn(
                    residual,
                    "attn",
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    sqrsum,
                )
            elif has_engram and not self.engram._shard_keys:
                # L1 & L14 Engram fast path: overlap engram KV projection (independent of x/residual)
                # behind deferred Layer L-1 H1 RS before waiting on pending_h1_events!
                precomputed_kv = None
                if is_strips and x.pending_h1_events:
                    precomputed_kv = self.engram.prepare_kv(
                        self.engram._hash_ids, self.engram._token_mask
                    )
                    logger.info_once("DP8_16K_CROSS_LAYER_ENGRAM_ACTIVE T=%d", t_cur)
                if is_strips:
                    x = x.materialize()
                reuse_post = False
                if residual is None:
                    residual = (
                        x
                        if x.dim() == 3
                        else x.unsqueeze(-2).repeat(1, 4, 1).contiguous()
                    )
                else:
                    reuse_post = (
                        t_cur > 8192
                        and not torch.is_grad_enabled()
                        and dp8_getenv("DP8_ENGRAM_TILE_POST") == "1"
                    )
                    if reuse_post:
                        input_storage = {
                            z.untyped_storage().data_ptr() for z in (x, residual)
                        }
                    residual, _ = mhc.hc_post_sqrsum(x, residual, post_mix, res_mix)
                    if reuse_post:
                        reuse_post = (
                            residual.untyped_storage().data_ptr() not in input_storage
                        )
                residual, sqrsum, h_out, h_fp8, h_scale = self.engram.forward_fused_mhc(
                    residual,
                    self.engram._hash_ids,
                    self.engram._token_mask,
                    pre_mix,
                    self.attn_norm.weight,
                    self.rms_norm_eps,
                    skip_bf16_out=skip_bf16,
                    reuse_owned_post=reuse_post,
                    precomputed_kv=precomputed_kv,
                )
                h = (
                    dp8_fast_ops.get_scratch(
                        x_device, "dummy_h", (t_cur, self.hidden_size), x_dtype
                    )
                    if skip_bf16
                    else h_out
                )
                attn_post, attn_comb, attn_pre = self._run_mhc_mix_sinkhorn(
                    residual,
                    "attn",
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    sqrsum,
                )
            elif residual is not None and not has_engram:
                # Normal layer fast path (17/20 layers): fused post(+strips) + collapse + norm + fp8
                res_out = torch.empty_like(residual)
                sqrsum = torch.empty((t_cur,), device=x_device, dtype=torch.float32)
                h_fp8 = torch.empty(
                    (t_cur, self.hidden_size),
                    device=x_device,
                    dtype=torch.float8_e4m3fn,
                )
                h_scale = torch.empty((t_cur,), device=x_device, dtype=torch.float32)
                h_out = (
                    None
                    if skip_bf16
                    else torch.empty(
                        (t_cur, self.hidden_size), device=x_device, dtype=x_dtype
                    )
                )
                if (
                    is_strips
                    and x.pending_h1_events
                    and x.h0_strips is not None
                    and x.h1_strips is not None
                    and 0 < x.pending_t0 < t_cur
                ):
                    t0 = int(x.pending_t0)
                    res_c = residual.contiguous()
                    post_c = post_mix.contiguous()
                    comb_c = res_mix.contiguous()
                    pre_c = pre_mix.contiguous()
                    norm_c = self.attn_norm.weight.contiguous()
                    h = (
                        dp8_fast_ops.get_scratch(
                            x_device, "dummy_h", (t_cur, self.hidden_size), x_dtype
                        )
                        if skip_bf16
                        else h_out
                    )
                    attn_post = torch.empty(
                        (t_cur, self.hc_mult), device=x_device, dtype=torch.float32
                    )
                    attn_comb = torch.empty(
                        (t_cur, self.hc_mult, self.hc_mult),
                        device=x_device,
                        dtype=torch.float32,
                    )
                    attn_pre = torch.empty(
                        (t_cur, self.hc_mult), device=x_device, dtype=torch.float32
                    )
                    sh0_a = None if x.shared0 is None else x.shared0[:t0]
                    sh0_b = (
                        x.shared1
                        if x.shared1 is not None
                        else (None if x.shared0 is None else x.shared0[t0:])
                    )

                    # Phase A [0:t0]: runs on compute_stream CONCURRENTLY with Layer L H1 RS!
                    mhc_post_collapse_norm(
                        None,
                        x.h0_strips,
                        sh0_a,
                        None,
                        t0,
                        res_c[:t0],
                        post_c[:t0],
                        comb_c[:t0],
                        pre_c[:t0],
                        norm_c,
                        res_out[:t0],
                        sqrsum[:t0],
                        None if h_out is None else h_out[:t0],
                        h_fp8[:t0],
                        h_scale[:t0],
                        float(self.rms_norm_eps),
                    )
                    self._run_mhc_mix_sinkhorn(
                        res_out[:t0],
                        "attn",
                        self.hc_attn_fn,
                        self.hc_attn_scale,
                        self.hc_attn_base,
                        sqrsum[:t0],
                        post_out=attn_post[:t0],
                        comb_out=attn_comb[:t0],
                        pre_out=attn_pre[:t0],
                    )
                    split_attn_ctx = self.attn.begin_prefill_split_prepare(
                        t_cur,
                        positions,
                        cache_only=(
                            cache_only or getattr(self, "producer_kv_only", False)
                        ),
                    )
                    if split_attn_ctx is not None:
                        self.attn.run_prefill_split_slice(
                            split_attn_ctx,
                            0,
                            t0,
                            h[:t0],
                            h_fp8[:t0],
                            h_scale[:t0],
                            positions[:t0],
                        )

                    # Sync: wait for Layer L H1 RS before consuming [t0:t_cur]
                    x.wait_pending()

                    # Phase B [t0:t_cur]
                    mhc_post_collapse_norm(
                        None,
                        x.h1_strips,
                        sh0_b,
                        None,
                        t_cur - t0,
                        res_c[t0:],
                        post_c[t0:],
                        comb_c[t0:],
                        pre_c[t0:],
                        norm_c,
                        res_out[t0:],
                        sqrsum[t0:],
                        None if h_out is None else h_out[t0:],
                        h_fp8[t0:],
                        h_scale[t0:],
                        float(self.rms_norm_eps),
                    )
                    residual = res_out
                    self._run_mhc_mix_sinkhorn(
                        residual[t0:],
                        "attn",
                        self.hc_attn_fn,
                        self.hc_attn_scale,
                        self.hc_attn_base,
                        sqrsum[t0:],
                        post_out=attn_post[t0:],
                        comb_out=attn_comb[t0:],
                        pre_out=attn_pre[t0:],
                    )
                    if split_attn_ctx is not None:
                        self.attn.run_prefill_split_slice(
                            split_attn_ctx,
                            t0,
                            t_cur,
                            h[t0:],
                            h_fp8[t0:],
                            h_scale[t0:],
                            positions[t0:],
                        )
                        self.attn._defer_wo_b_t0 = _t0_pre_ag0
                        self.attn._deferred_wo_b_tail = None
                        try:
                            h = self.attn.finish_prefill_split_attn(
                                split_attn_ctx, h, positions
                            )
                        finally:
                            self.attn._defer_wo_b_t0 = 0
                        split_attn_done = True
                    logger.info_once(
                        "DP8_16K_CROSS_LAYER_RS_ACTIVE t0=%d t1=%d split_attn=%s h1_strips=%d",
                        t0,
                        t_cur - t0,
                        split_attn_done,
                        len(x.h1_strips),
                    )
                else:
                    if is_strips:
                        x.wait_pending()
                        mhc_post_collapse_norm(
                            None,
                            x.rs_strips,
                            x.shared0,
                            x.shared1,
                            int(x.t_split),
                            residual.contiguous(),
                            post_mix.contiguous(),
                            res_mix.contiguous(),
                            pre_mix.contiguous(),
                            self.attn_norm.weight.contiguous(),
                            res_out,
                            sqrsum,
                            h_out,
                            h_fp8,
                            h_scale,
                            float(self.rms_norm_eps),
                        )
                    else:
                        mhc_post_collapse_norm(
                            x.contiguous(),
                            [],
                            None,
                            None,
                            0,
                            residual.contiguous(),
                            post_mix.contiguous(),
                            res_mix.contiguous(),
                            pre_mix.contiguous(),
                            self.attn_norm.weight.contiguous(),
                            res_out,
                            sqrsum,
                            h_out,
                            h_fp8,
                            h_scale,
                            float(self.rms_norm_eps),
                        )
                    residual = res_out
                    h = (
                        dp8_fast_ops.get_scratch(
                            x_device, "dummy_h", (t_cur, self.hidden_size), x_dtype
                        )
                        if skip_bf16
                        else h_out
                    )
                    attn_post, attn_comb, attn_pre = self._run_mhc_mix_sinkhorn(
                        residual,
                        "attn",
                        self.hc_attn_fn,
                        self.hc_attn_scale,
                        self.hc_attn_base,
                        sqrsum,
                    )
            else:
                use_fast_mhc = False

        if use_fast_mhc:
            if cache_only or getattr(self, "producer_kv_only", False):
                if not split_attn_done:
                    register_activation_prequant(h, h_fp8, h_scale)
                    try:
                        h = self.attn(positions, h, None, cache_only=True)
                    finally:
                        clear_activation_prequant()
                _cap_batch = getattr(self, "_capture_compact_pre_attn", None)
                if _cap_batch is not None and not skip_bf16 and residual is not None:
                    self._captured_compact_pre_attn = (
                        _cap_batch.select(residual),
                        _cap_batch.select(sqrsum),
                        _cap_batch.select(h),
                        _cap_batch.select(h_fp8),
                        _cap_batch.select(h_scale),
                    )
                return h, residual, attn_post, attn_comb, attn_pre

            if not split_attn_done:
                register_activation_prequant(h, h_fp8, h_scale)
                self.attn._defer_wo_b_t0 = _t0_pre_ag0
                self.attn._deferred_wo_b_tail = None
                try:
                    h = self.attn(positions, h, None)
                finally:
                    self.attn._defer_wo_b_t0 = 0
                    clear_activation_prequant()

            _wo_b_tail = getattr(self.attn, "_deferred_wo_b_tail", None)
            self.attn._deferred_wo_b_tail = None

            reuse_ffn_quant = (
                getattr(self.ffn, "reuse_norm_quant", False) and ffn_rows is None
            )
            if not reuse_ffn_quant:
                # The fast attention branches above each produce a privately
                # owned residual: fresh embedding/post storage, or the Engram
                # post whose exclusive storage is checked before reuse.
                post_rows = (
                    int(dp8_getenv("DP8_MHC_POST_ROWS", "0"))
                    if t_cur > 8192 and not torch.is_grad_enabled()
                    else 0
                )
                res_out = residual if post_rows > 0 else torch.empty_like(residual)
                attn_sqrsum = torch.empty(
                    (t_cur,), device=x_device, dtype=torch.float32
                )
                h_ffn = torch.empty(
                    (t_cur, self.hidden_size), device=x_device, dtype=x_dtype
                )
                _h1_mhc_refs = None
                _finish_h1_mhc = None
                if (
                    _t0_pre_ag0 > 0
                    and post_rows == 0
                    and (
                        (_wo_b_tail is not None and h.shape[0] == _t0_pre_ag0)
                        or (_wo_b_tail is None and h.shape[0] == t_cur)
                    )
                ):
                    mhc_post_collapse_norm(
                        h[:_t0_pre_ag0].contiguous(),
                        [],
                        None,
                        None,
                        0,
                        residual[:_t0_pre_ag0].contiguous(),
                        attn_post[:_t0_pre_ag0].contiguous(),
                        attn_comb[:_t0_pre_ag0].contiguous(),
                        attn_pre[:_t0_pre_ag0].contiguous(),
                        self.ffn_norm.weight.contiguous(),
                        res_out[:_t0_pre_ag0],
                        attn_sqrsum[:_t0_pre_ag0],
                        h_ffn[:_t0_pre_ag0],
                        None,
                        None,
                        float(self.rms_norm_eps),
                    )
                    _h1_mhc_refs = [
                        h if _wo_b_tail is None else None,
                        _wo_b_tail,
                        residual,
                        attn_post,
                        attn_comb,
                        attn_pre,
                    ]
                    _wo_b_tail = None
                    h = None

                    def _finish_h1_mhc() -> None:
                        if not _h1_mhc_refs:
                            return
                        _h_full, _tail_proj, _res_old, _ap, _ac, _apr = _h1_mhc_refs
                        _h1_mhc_refs.clear()
                        if _tail_proj is not None:
                            _h1 = self.attn.wo_b(_tail_proj)
                            del _tail_proj
                        else:
                            _h1 = _h_full[_t0_pre_ag0:]
                        mhc_post_collapse_norm(
                            _h1.contiguous(),
                            [],
                            None,
                            None,
                            0,
                            _res_old[_t0_pre_ag0:].contiguous(),
                            _ap[_t0_pre_ag0:].contiguous(),
                            _ac[_t0_pre_ag0:].contiguous(),
                            _apr[_t0_pre_ag0:].contiguous(),
                            self.ffn_norm.weight.contiguous(),
                            res_out[_t0_pre_ag0:],
                            attn_sqrsum[_t0_pre_ag0:],
                            h_ffn[_t0_pre_ag0:],
                            None,
                            None,
                            float(self.rms_norm_eps),
                        )

                    self.ffn._pending_h1_mhc_cb = _finish_h1_mhc
                    self.ffn._pending_h1_mhc_t0 = _t0_pre_ag0
                elif post_rows > 0:
                    if _wo_b_tail is not None:
                        h = torch.cat((h, self.attn.wo_b(_wo_b_tail)), dim=0)
                        _wo_b_tail = None
                    from .perf.ivcore30.mhc_post_rows import into_owned_residual

                    logger.info_once("DP8_MHC_POST_ROWS_ACTIVE rows=%d", post_rows)
                    into_owned_residual(
                        h.contiguous(),
                        residual,
                        attn_post.contiguous(),
                        attn_comb.contiguous(),
                        attn_pre.contiguous(),
                        self.ffn_norm.weight.contiguous(),
                        attn_sqrsum,
                        h_ffn,
                        float(self.rms_norm_eps),
                        post_rows,
                    )
                else:
                    if _wo_b_tail is not None:
                        h = torch.cat((h, self.attn.wo_b(_wo_b_tail)), dim=0)
                        _wo_b_tail = None
                    mhc_post_collapse_norm(
                        h.contiguous(),
                        [],
                        None,
                        None,
                        0,
                        residual.contiguous(),
                        attn_post.contiguous(),
                        attn_comb.contiguous(),
                        attn_pre.contiguous(),
                        self.ffn_norm.weight.contiguous(),
                        res_out,
                        attn_sqrsum,
                        h_ffn,
                        None,
                        None,
                        float(self.rms_norm_eps),
                    )
                residual = res_out
                run_ffn = self.ffn
                if (
                    self._reuse_attn_for_ffn
                    and ffn_rows is None
                    and hasattr(self.attn, "_q_fp8_pt")
                    and not torch.is_grad_enabled()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    from .perf.ivcore30.ffn_attention_scratch import lend

                    def run_ffn(value, ids):
                        with lend(self.attn._q_fp8_pt, self.attn._attn_out):
                            return self.ffn(value, ids)

                    logger.info_once(
                        "DP8_FFN_ATTN_SCRATCH active after attention output projection"
                    )
                if dp8_fast_ops.FAST_MHC_DEFER and ffn_rows is None:
                    ffn_mix_box: dict[
                        str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
                    ] = {}

                    def _deferred_ffn_mix() -> None:
                        ffn_mix_box["res"] = self._run_mhc_mix_sinkhorn(
                            residual,
                            "ffn",
                            self.hc_ffn_fn,
                            self.hc_ffn_scale,
                            self.hc_ffn_base,
                            attn_sqrsum,
                        )

                    self.ffn._pending_deferred_mhc_cb = _deferred_ffn_mix
                    h = run_ffn(h_ffn, input_ids)
                    if _h1_mhc_refs:
                        self.ffn._pending_h1_mhc_cb = None
                        _finish_h1_mhc()
                    if "res" not in ffn_mix_box:
                        self.ffn._pending_deferred_mhc_cb = None
                        _deferred_ffn_mix()
                    ffn_post, ffn_comb, ffn_pre = ffn_mix_box["res"]
                else:
                    ffn_post, ffn_comb, ffn_pre = self._run_mhc_mix_sinkhorn(
                        residual,
                        "ffn",
                        self.hc_ffn_fn,
                        self.hc_ffn_scale,
                        self.hc_ffn_base,
                        attn_sqrsum,
                    )
                    if ffn_rows is None:
                        h = run_ffn(h_ffn, input_ids)
                    else:
                        h = self._forward_tail_ffn(h_ffn, input_ids, ffn_rows)
                return h, residual, ffn_post, ffn_comb, ffn_pre

            # INT8 reuse fallback
            residual, attn_sqrsum = mhc.hc_post_sqrsum(
                h, residual, attn_post, attn_comb
            )
            ffn_post, ffn_comb, h, ffn_pre, h_quant, h_scale = self._hc_pre_mixes(
                residual,
                "ffn",
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                attn_pre,
                attn_sqrsum,
                self.ffn_norm,
                want_int8=True,
            )
            h = self.ffn((h_quant, h_scale, h), input_ids)
            return h, residual, ffn_post, ffn_comb, ffn_pre

        if is_strips:
            x = x.materialize()
        # Each post hands the pre that follows it the sum of squares of the
        # residual it just wrote, so the pre can stream instead of reducing it
        # again. sqrsum stays None wherever that chain is broken: the first
        # layer has no post, and engram rewrites the residual after one.
        sqrsum = None
        if residual is None:
            residual = x if x.dim() == 3 else x.unsqueeze(-2).repeat(1, self.hc_mult, 1)
        else:
            residual, sqrsum = mhc.hc_post_sqrsum(x, residual, post_mix, res_mix)
        if self.engram is not None and self.engram._rows is not None:
            if valid_prefix is None:
                residual, sqrsum = self.engram(
                    residual, self.engram._hash_ids, self.engram._token_mask
                )
            elif valid_prefix:
                mask = self.engram._token_mask
                prefix_residual, _ = self.engram(
                    residual[:valid_prefix],
                    self.engram._hash_ids[:valid_prefix],
                    mask[:valid_prefix] if mask is not None else None,
                )
                residual[:valid_prefix].copy_(prefix_residual)
                sqrsum = None
            else:
                sqrsum = None

        attn_post, attn_comb, h, attn_pre, h_fp8, h_scale = self._hc_pre_mixes(
            residual,
            "attn",
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            pre_mix,
            sqrsum,
            self.attn_norm,
            want_fp8=self.attn.fused_wqa_wkv.weight.dtype == torch.float8_e4m3fn,
        )
        if cache_only or getattr(self, "producer_kv_only", False):
            # Only a discarded producer token consumes this placeholder. Keep
            # the delayed-post contract so PP/sampling/connector completion is
            # unchanged, without executing the terminal layer's FFN. Padded
            # ranks still skip cache writes for rows that have no local request.
            if valid_prefix is None:
                if h_fp8 is not None:
                    register_activation_prequant(h, h_fp8, h_scale)
                try:
                    h = self.attn(positions, h, None, cache_only=True)
                finally:
                    if h_fp8 is not None:
                        clear_activation_prequant()
            elif valid_prefix:
                h[:valid_prefix].copy_(
                    self.attn(
                        positions[:valid_prefix],
                        h[:valid_prefix],
                        None,
                        cache_only=True,
                    )
                )
            return h, residual, attn_post, attn_comb, attn_pre
        # The fused_wqa_wkv fp8 GEMM reads this exact normed ``h``; hand it the
        # per-token quant the pre-norm kernel already produced so it skips its own.
        if valid_prefix is None:
            if h_fp8 is not None:
                register_activation_prequant(h, h_fp8, h_scale)
            try:
                h = self.attn(positions, h, None)
            finally:
                if h_fp8 is not None:
                    clear_activation_prequant()
        else:
            # Padded ranks still participate in MoE collectives, but never issue
            # attention/cache writes for rows that have no local request.
            if valid_prefix:
                h[:valid_prefix].copy_(
                    self.attn(positions[:valid_prefix], h[:valid_prefix], None)
                )
            h[valid_prefix:].zero_()
        if (
            self._fuse_ffn_post_pre
            and valid_prefix is None
            and ffn_rows is None
            and 96 <= h.shape[0] <= 128
            and not getattr(self.ffn, "reuse_norm_quant", False)
        ):
            residual, post, comb, hidden, pre = mhc.ffn_post_pre(
                h,
                residual,
                attn_post,
                attn_comb,
                attn_pre,
                self._hc_weights("ffn", self.hc_ffn_fn, h.dtype),
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.ffn_norm.weight,
                self.rms_norm_eps,
            )
            logger.info_once("Using fused BF16 attention post and FFN pre mHC.")
            return self.ffn(hidden, input_ids), residual, post, comb, pre

        if self._fuse_attn_allreduce_post:
            residual, attn_sqrsum = mhc.allreduce_hc_post(
                h,
                residual,
                attn_post,
                attn_comb,
                group=get_tp_group().device_group,
            )
        else:
            residual, attn_sqrsum = mhc.hc_post_sqrsum(
                h, residual, attn_post, attn_comb
            )

        reuse_ffn_quant = (
            getattr(self.ffn, "reuse_norm_quant", False) and ffn_rows is None
        )
        ffn_post, ffn_comb, h, ffn_pre, h_quant, h_scale = self._hc_pre_mixes(
            residual,
            "ffn",
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            attn_pre,
            attn_sqrsum,
            self.ffn_norm,
            want_int8=reuse_ffn_quant,
        )
        if ffn_rows is None:
            h = self.ffn((h_quant, h_scale, h) if reuse_ffn_quant else h, input_ids)
        else:
            h = self._forward_tail_ffn(h, input_ids, ffn_rows)
        return h, residual, ffn_post, ffn_comb, ffn_pre

    def _forward_tail_ffn(self, h, input_ids, rows):
        if rows is None:
            return self.ffn(h, input_ids)
        if not rows:
            return torch.zeros_like(h)
        # Fresh pinned storage is stream-owned during the asynchronous copy;
        # a mutable persistent host index buffer could race the next PP step.
        indices = torch.tensor(
            rows, dtype=torch.int64, device="cpu", pin_memory=h.is_cuda
        ).to(device=h.device, non_blocking=h.is_cuda)
        selected = h.index_select(0, indices)
        selected_ids = None if input_ids is None else input_ids.index_select(0, indices)
        context = get_forward_context()
        mask = getattr(context, "is_padding", None)
        scoped = copy(context) if mask is not None else context
        if mask is not None:
            scoped.is_padding = mask.index_select(0, indices)
        try:
            with override_forward_context(scoped):
                output = self.ffn(selected, selected_ids)
        finally:
            if scoped is not context:
                context.moe_layer_index = scoped.moe_layer_index
        result = torch.zeros_like(h)
        result.index_copy_(0, indices, output)
        return result


class IluDeepseekV41Model(IluDeepseekV4Fp8Model, EagleModelMixin):
    """V4.1 backbone: V4.1 attention, the engram layers, and the pipeline cut.

    ``supports_aux_hidden_states_over_pp`` is the contract the V2 runner checks
    before a DSpark draft. Capture stays ``idx + 1`` (the id V4.1 stores), which
    is what ``EagleModelMixin._cache_aux_pp_layout`` counts with ``bisect_right``.
    Aux captured on an earlier PP rank is packed into the intermediate tensors
    and concatenated on the last rank, where the drafter runs.

    The constructor is V4.1's own rather than the V4 parent's, because the
    layer list is where the pipeline plan has to be applied: which layer
    replicates a stranded KV group, which one mirrors its records for the next
    rank, and which cache every consumer should read. Weight loading is still
    the parent's -- the FP8 checkpoint layout is identical and there is nothing
    to gain from a second copy of it.
    """

    decoder_layer_cls = IluDeepseekV41DecoderLayer
    supports_aux_hidden_states_over_pp = True
    main_kv_scale_width = 0
    main_kv_scale_rows = None

    # Shared-expert gate_up, plus attention's wq_a/wkv (both read the same normed
    # hidden state, so they are one GEMM), plus the compressor's wkv/wgate, which
    # both read the layer's hidden state.
    stacked_params_mapping = [
        ("gate_up_proj", "w1", 0),
        ("gate_up_proj", "w3", 1),
        ("attn.fused_wqa_wkv", "attn.wq_a", 0),
        ("attn.fused_wqa_wkv", "attn.wkv", 1),
        ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
        ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
    ]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)

        if is_ivcore30() and ilu_envs.VLLM_ILU_DSV41_PERF:
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_extensions import (
                register_dp8_extensions,
            )

            register_dp8_extensions()

        config = vllm_config.model_config.hf_config
        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = vllm_config.quant_config
        self.parallel_config = vllm_config.parallel_config
        self._producer_ffn_layer = (
            producer_last_layer(vllm_config)
            if envs.VLLM_ILU_DS41_PRODUCER_TAIL_FFN
            and self.parallel_config.tensor_parallel_size == 1
            and self.parallel_config.data_parallel_size == 1
            else None
        )
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.device = current_platform.device_type
        # V4.1 has no global MHC head and no MTP draft, so neither the
        # ``hc_head_*`` parameters nor the residual buffer the V4 parent
        # allocates for one exist here.
        self._mtp_hidden_buffer = None
        # Filled by the inherited load_weights, read by the load verifier.
        self.consumed_ckpt_names: set[str] = set()
        # Set by IluDeepseekV41ForCausalLM.set_aux_hidden_state_layers when a
        # DSpark draft is active.
        self.aux_hidden_state_layers: tuple[int, ...] = ()

        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.full(
            (max_tokens, config.index_topk), -1, dtype=torch.int32, device=self.device
        )
        if (
            _DP8_REPLAY_PACKED or dp8_getenv("DP8_REPLAY_COMPACT_MOE", "0") == "1"
        ) and config.hidden_size == 5120:
            # Shared by sequential compact suffix layers. Touch before KV sizing.
            self._replay_gate_pad = torch.zeros(
                (513, 5120), dtype=torch.bfloat16, device=self.device
            )
            if (
                _DP8_REPLAY_PACKED
                and _DP8_REPLAY_PACKED_STAGED
                and _DP8_REPLAY_PACKED_MAX > 0
                and self.parallel_config.data_parallel_size == 8
                and not self.parallel_config.enable_dbo
            ):
                from .prefill_replay import ReplayPacketWorkspace

                self._replay_packet_workspace = ReplayPacketWorkspace(
                    min(_DP8_REPLAY_PACKED_MAX, 1024), self.device
                )
        self._initial_pre_mix = torch.zeros(
            max_tokens,
            self.hc_mult,
            dtype=torch.float32,
            device=self.device,
        )
        self._initial_pre_mix[:, 0] = 1.0

        pp = get_pp_group()
        if pp.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
            self.embed_tokens = get_offloader().wrap_modules(
                iter([self.embed_tokens]), prefix=f"{prefix}.embed_tokens"
            )[0]
        else:
            self.embed_tokens = PPMissingLayer()
            from ._prefill_pp_codec import configure_receiver

            configure_receiver(pp)

        self._build_layers(vllm_config, prefix, pp)
        self._build_transfer_buffers(max_tokens)

        if pp.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self._bind_index_buffers(max_tokens)

        disable_engram = ilu_envs.VLLM_ILU_V41_DISABLE_ENGRAM
        self.engram_layer_ids = (
            []
            if disable_engram
            else list(getattr(config, "engram_layer_ids", ()) or ())
        )
        if disable_engram:
            logger.info(
                "DeepSeek V4.1 Engram disabled for migration step one "
                "(VLLM_ILU_V41_DISABLE_ENGRAM=1)"
            )
        self.engram_layout: EngramLayout | None = None
        self.engram_hash: NgramHashState | None = None
        self.image_dead_token_id = _image_dead_token_id(config)
        if self.engram_layer_ids:
            model_config = vllm_config.model_config
            self.model_path = model_config.model
            self._build_engram(config, model_config)
        # Flipped at the end of load_weights. The listener is up before that,
        # and it refuses a snapshot until this is set.
        self._weights_ready = False

    # ---- construction -----------------------------------------------------

    def _build_layers(self, vllm_config: VllmConfig, prefix: str, pp) -> None:
        """The local layers, each told what the pipeline cut made of it."""
        config = self.config
        kv_sources = tuple(getattr(config, "kv_source_layer_ids", None) or ())
        index_sources = tuple(getattr(config, "index_source_layer_ids", None) or ())
        compress_ratios = tuple(
            int(r) for r in (getattr(config, "compress_ratios", None) or ())
        )
        plan = build_rank_plan(
            config.num_hidden_layers,
            kv_sources,
            index_sources,
            compress_ratios,
            pp.rank_in_group,
            pp.world_size,
            # -1 unless a shortlist is actually allocated, so the plan and
            # ``_bind_index_buffers`` cannot disagree about whether there is
            # anything to carry.
            candidate_source=(
                int(getattr(config, "candidate_source_layer_id", -1))
                if int(getattr(config, "candidate_topk_blocks", 0)) > 0
                else -1
            ),
            last_layer=producer_last_layer(vllm_config),
        )
        self.pp_plan = plan
        self.start_layer, self.end_layer = plan.start_layer, plan.end_layer

        # Only the last KV source on this rank has to mirror its records, and
        # only when the next rank is actually stranded: an earlier source's
        # mirror would be overwritten before the rank finishes anyway, and a
        # mirror nobody receives is pure cost.
        local_sources = [
            s for s in kv_sources if plan.start_layer <= s < plan.end_layer
        ]
        self.kv_sender_layer = (
            max(local_sources) if local_sources and plan.sends_kv else None
        )
        # With no local source to refill it, the outgoing buffer is whatever
        # arrived, so a group spanning three or more ranks needs this rank to
        # pass it along.
        self.relays_kv = plan.sends_kv and self.kv_sender_layer is None

        make_layer = self.decoder_layer_cls
        if make_layer is IluDeepseekV41DecoderLayer:
            scratch = _model_fp8_query_scratch(vllm_config)
            if scratch is not None:
                make_layer = partial(make_layer, fp8_query_scratch=scratch)

        def build(layer_id: int) -> nn.Module:
            real_source = None
            if (
                layer_id < len(compress_ratios)
                and compress_ratios[layer_id] > 0
                and kv_sources
            ):
                eligible = [s for s in kv_sources if s <= layer_id]
                real_source = max(eligible) if eligible else None
            return make_layer(
                vllm_config,
                prefix=f"{prefix}.layers.{layer_id}",
                topk_indices_buffer=self.topk_indices_buffer,
                is_kv_forwarder=layer_id == plan.forwarder,
                is_kv_sender=layer_id == self.kv_sender_layer,
                kv_source_override=local_kv_source(layer_id, real_source, plan),
            )

        self.layers = nn.ModuleList(
            [PPMissingLayer() for _ in range(plan.start_layer)]
            + get_offloader().wrap_modules(
                build(layer_id) for layer_id in range(plan.start_layer, plan.end_layer)
            )
            + [
                PPMissingLayer()
                for _ in range(plan.end_layer, config.num_hidden_layers)
            ]
        )

        last_layer = producer_last_layer(vllm_config)
        if last_layer is not None:
            logger.info(
                "DeepSeek V4.1 PD prefiller stops after layer %s (last kv "
                "source); rank %s/%s runs [%s, %s)",
                last_layer,
                pp.rank_in_group,
                pp.world_size,
                plan.start_layer,
                plan.end_layer,
            )

        if plan.recvs_kv or plan.sends_kv or plan.recvs_candidates:
            logger.info(
                "DeepSeek V4.1 pipeline rank %s/%s owns layers [%s, %s); "
                "kv forwarder=%s (replicating source %s), kv sender=%s, "
                "relays=%s; receives kv=%s topk=%s candidates=%s; "
                "sends kv=%s topk=%s candidates=%s",
                pp.rank_in_group,
                pp.world_size,
                plan.start_layer,
                plan.end_layer,
                plan.forwarder,
                plan.forwarded_kv_source,
                self.kv_sender_layer,
                self.relays_kv,
                plan.recvs_kv,
                plan.recvs_topk,
                plan.recvs_candidates,
                plan.sends_kv,
                plan.sends_topk,
                plan.sends_candidates,
            )

    def _build_transfer_buffers(self, max_tokens: int) -> None:
        """Dense per-token record buffers for the hop out of this rank.

        Only a rank that sends records allocates them: the local kv source
        mirrors into them, or -- for a group spanning three or more ranks --
        the forwarder relays into them what it received. The receiving side
        needs no buffer of its own, because the receive allocates from the
        sender's metadata; it does need the record geometry, which is why that
        is read off a layer whether or not anything is allocated here.
        """
        self.main_kv_rows: torch.Tensor | None = None
        self.main_kv_scale_rows: torch.Tensor | None = None
        self.indexer_kv_rows: torch.Tensor | None = None
        self.main_kv_record: tuple[int, torch.dtype] | None = None
        self.indexer_kv_record: tuple[int, torch.dtype] | None = None
        sample = self.layers[self.start_layer].attn
        self.main_kv_scale_width = sample.main_scale_transfer_width
        self.main_kv_record = (sample.main_transfer_width, sample.main_transfer_dtype)
        self.indexer_kv_record = (
            sample.indexer_transfer_width,
            sample.indexer_transfer_dtype,
        )
        if not self.pp_plan.sends_kv:
            return
        assert self.kv_sender_layer is not None or self.pp_plan.recvs_kv, (
            f"rank bounds [{self.start_layer}, {self.end_layer}) have to send "
            "kv records but own no source and receive none to relay"
        )

        main_width, main_dtype = self.main_kv_record
        indexer_width, indexer_dtype = self.indexer_kv_record
        self.main_kv_rows = torch.empty(
            max_tokens, main_width, dtype=main_dtype, device=self.device
        )
        if self.main_kv_scale_width:
            self.main_kv_scale_rows = torch.empty(
                max_tokens,
                self.main_kv_scale_width,
                dtype=torch.float16,
                device=self.device,
            )
        self.indexer_kv_rows = torch.empty(
            max_tokens, indexer_width, dtype=indexer_dtype, device=self.device
        )
        if self.kv_sender_layer is not None:
            sender = self.layers[self.kv_sender_layer].attn
            sender.main_kv_rows = self.main_kv_rows
            sender.main_kv_scale_rows = self.main_kv_scale_rows
            assert sender.indexer is not None, (
                f"layer {self.kv_sender_layer} is a kv source and must own an "
                "indexer to mirror its index keys"
            )
            sender.indexer.k_row_buffer = self.indexer_kv_rows

    def _bind_index_buffers(self, max_tokens: int) -> None:
        """Preallocate the selection buffers the indexers share across layers.

        ``topk_lens`` because V4.1's selection is ragged and our kernels take
        the count explicitly, and the candidate list because the indexer at
        ``candidate_source_layer_id`` publishes a block mask that the ratio-1
        indexers above it score against.

        Allocating once is not only about the per-step cost: an indexer writing
        into a buffer of a fixed address is what lets the selection cross layers
        without any layer holding a reference to another layer's tensor.
        """
        config = self.config
        device = self.topk_indices_buffer.device
        self.topk_lens_buffer = torch.zeros(
            max_tokens, dtype=torch.int32, device=device
        )
        blocks = getattr(config, "candidate_topk_blocks", 0)
        if getattr(config, "candidate_source_layer_id", -1) >= 0 and blocks > 0:
            self.candidate_idxs_buffer = torch.full(
                (max_tokens, blocks), -1, dtype=torch.int32, device=device
            )
            self.candidate_lens_buffer = torch.zeros(
                max_tokens, dtype=torch.int32, device=device
            )
        else:
            self.candidate_idxs_buffer = None
            self.candidate_lens_buffer = None

        for layer in self.layers:
            attn = getattr(layer, "attn", None)
            if attn is not None:
                attn.bind_index_buffers(
                    self.topk_lens_buffer,
                    self.candidate_idxs_buffer,
                    self.candidate_lens_buffer,
                )

    def _build_engram(self, config, model_config) -> None:
        """Create the shared token history and one IluEngram per engram layer.

        The compressed token map is derived from the tokenizer (about 5 s for
        129280 ids) and asserted against ``engram_compressed_vocab_size``: every
        hash multiplier is derived from that number, so a mismatch would silently
        rehash all 189 GiB of tables.
        """
        local_ids = [
            lid
            for lid in self.engram_layer_ids
            if not isinstance(self.layers[lid], PPMissingLayer)
        ]
        if not local_ids:
            return

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_config.tokenizer,
            trust_remote_code=model_config.trust_remote_code,
        )
        token_map, compressed_vocab = build_compressed_token_map(tokenizer)
        expected = config.engram_compressed_vocab_size
        if compressed_vocab != expected:
            raise ValueError(
                f"engram compressed vocab is {compressed_vocab} but the config "
                f"declares {expected}; every hash multiplier derives from this "
                "number, so the tables would be rehashed incorrectly"
            )
        if self.image_dead_token_id is not None:
            token_map[self.image_dead_token_id] = _ENGRAM_DEAD_ID

        layout = EngramLayout.from_config(config)
        assert layout is not None
        self.engram_layout = layout
        multipliers = compute_hash_multipliers(
            self.engram_layer_ids, config.engram_max_ngram_size, compressed_vocab
        )
        swa = self.layers[local_ids[0]].attn.swa_cache_layer
        self.engram_hash = NgramHashState(
            layout,
            swa,
            token_map,
            multipliers,
            token_map[config.engram_pad_token_id],
            self.device,
        )
        object.__setattr__(swa, "_engram_hash_state", self.engram_hash)
        self._engram_dummy = torch.full(
            (self.topk_indices_buffer.shape[0], layout.n_hash_cols),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        prefetch_stream = torch.cuda.Stream(device=self.device)
        engram_kv_scratch = (
            {}
            if dp8_getenv("DP8_SHARE_PREFILL_SCRATCH") == "1"
            and _model_prefill_scratch_eligible(self.vllm_config)
            else None
        )
        for layer_id in self.engram_layer_ids:
            if layer_id not in local_ids:
                continue
            self.layers[layer_id].engram = IluEngram(
                config,
                layer_id,
                layout.primes[layout.layer_ids.index(layer_id)],
                multipliers[layout.layer_ids.index(layer_id)],
                token_map[config.engram_pad_token_id],
                self.device,
                prefetch_stream=prefetch_stream,
                kv_scratch=engram_kv_scratch,
            )

    # ---- pipeline ---------------------------------------------------------

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        """The posted multi-stream hidden states, the leftover ``pre_mix``, and
        whatever the hop into this rank carries.

        This is exactly ``recvs_*``, no wider: the runner copies the keys it
        received into these buffers and then hands the model *these* keys, so a
        key declared here that rank-1 never sends would reach the layers
        holding the previous step's rows rather than raising.
        """
        tensors = {
            "hidden_states": torch.zeros(
                (batch_size, self.hc_mult, self.config.hidden_size),
                dtype=dtype,
                device=device,
            ),
            "pre_mix": torch.zeros(
                (batch_size, self.hc_mult),
                dtype=torch.float32,
                device=device,
            ),
        }
        try:
            is_first_rank = get_pp_group().is_first_rank
        except AssertionError:
            is_first_rank = True
        if not is_first_rank:
            tensors["input_ids"] = torch.zeros(
                (batch_size,), dtype=torch.int32, device=device
            )
        if self.pp_plan.recvs_kv:
            assert self.main_kv_record is not None
            assert self.indexer_kv_record is not None
            main_width, main_dtype = self.main_kv_record
            indexer_width, indexer_dtype = self.indexer_kv_record
            tensors["main_kv"] = torch.zeros(
                (batch_size, main_width), dtype=main_dtype, device=device
            )
            if self.main_kv_scale_width:
                tensors["main_kv_scales"] = torch.zeros(
                    (batch_size, self.main_kv_scale_width),
                    dtype=torch.float16,
                    device=device,
                )
            tensors["indexer_kv"] = torch.zeros(
                (batch_size, indexer_width), dtype=indexer_dtype, device=device
            )
        if self.pp_plan.recvs_topk:
            tensors["topk"] = torch.zeros(
                (batch_size, self.config.index_topk),
                dtype=torch.int32,
                device=device,
            )
        if self.pp_plan.recvs_candidates:
            assert self.candidate_idxs_buffer is not None
            tensors["candidates"] = torch.zeros(
                (batch_size, self.candidate_idxs_buffer.shape[1]),
                dtype=torch.int32,
                device=device,
            )
        return IntermediateTensors(tensors)

    def _accept_remote_kv(
        self,
        intermediate_tensors: IntermediateTensors,
        positions: torch.Tensor,
    ) -> None:
        """Hand a stranded group's records to this rank's forwarder."""
        if not self.pp_plan.recvs_kv:
            return
        forwarder = self.pp_plan.forwarder
        assert forwarder is not None
        main_rows = intermediate_tensors["main_kv"]
        indexer_rows = intermediate_tensors["indexer_kv"]
        topk_rows = intermediate_tensors["topk"] if self.pp_plan.recvs_topk else None
        self.layers[forwarder].attn.accept_remote_kv(
            main_rows,
            indexer_rows,
            topk_rows,
            positions,
            main_scale_rows=(
                intermediate_tensors["main_kv_scales"]
                if self.main_kv_scale_width
                else None
            ),
        )
        if self.relays_kv:
            # No local source will refill the outgoing buffer, so the group
            # continues past this rank only if we pass on what we received.
            assert self.main_kv_rows is not None
            assert self.indexer_kv_rows is not None
            num_tokens = main_rows.shape[0]
            self.main_kv_rows[:num_tokens].copy_(main_rows)
            if self.main_kv_scale_width:
                assert self.main_kv_scale_rows is not None
                self.main_kv_scale_rows[:num_tokens].copy_(
                    intermediate_tensors["main_kv_scales"]
                )
            self.indexer_kv_rows[:num_tokens].copy_(indexer_rows)

    def _accept_remote_candidates(
        self, intermediate_tensors: IntermediateTensors
    ) -> None:
        """Take over the shortlist published on an earlier rank.

        Done by every rank the shortlist reaches, forwarder or not and reader
        or not: a rank with no index source of its own still has to hand it to
        the next one, and copying into the local buffer is what makes the send
        at the end of :meth:`forward` pick it up.
        """
        if not self.pp_plan.recvs_candidates:
            return
        assert self.candidate_idxs_buffer is not None
        rows = intermediate_tensors["candidates"]
        num_tokens = rows.shape[0]
        self.candidate_idxs_buffer[:num_tokens].copy_(rows)

    def _engram_layers(self):
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            engram = getattr(layer, "engram", None)
            if engram is not None:
                yield engram

    def _prepare_engram(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> None:
        """Hash once, then prefetch local heads or synchronously gather across DP.

        Across-DP lookups are collectives. A replica that skips the real hash still
        submits dead ids so the other replicas' rows, which live on this rank's
        shard, are still read.
        """
        self._mark_batch_image_tokens(input_ids)
        ready = (
            input_ids is not None
            and self.engram_hash is not None
            and self.engram_hash.ensure_cache()
        )
        md = _window_metadata() if ready else None
        if ready and md is not None and md.slot_mapping is not None:
            n = min(input_ids.size(0), positions.size(0))
            hashes = self.engram_hash(
                input_ids[:n], positions[:n], md, lookback_token_ids
            )
            keep = md.is_valid_token[:n]
            if self.image_dead_token_id is not None:
                keep = keep & (input_ids[:n] != self.image_dead_token_id)
            for engram in self._engram_layers():
                engram.prepare_embeddings(hashes[:, engram.layer_hash_index])
                engram._token_mask = keep
            return
        if self.engram_layout is None or not any(
            engram.embed._dp_group is not None for engram in self._engram_layers()
        ):
            return
        t = 0 if input_ids is None else input_ids.size(0)
        dummy = self._engram_dummy[:t]
        dummy.fill_(-1)
        for engram in self._engram_layers():
            engram.prepare_embeddings(dummy)
            engram._rows = None

    def _mark_batch_image_tokens(self, input_ids: torch.Tensor | None) -> None:
        # Leave the predicate on the device. ``.any().item()`` would sync the
        # compute stream here, while the previous step's CUDA graph may still
        # be running. The first MoE op reads it after this forward has queued
        # more launches.
        pred = None
        if (
            self.image_dead_token_id is not None
            and input_ids is not None
            and input_ids.numel() > 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            pred = (input_ids == self.image_dead_token_id).any()
        try:
            ctx = get_forward_context()
            # Reset the resolved flag together with the predicate so a reader
            # that runs before the first MoE layer cannot see the previous
            # step's answer. False is the conservative default.
            ctx.ilu_v41_has_image_tokens = False
            ctx.ilu_v41_image_token_pred = pred
        except AssertionError:
            # ``get_forward_context`` asserts when no forward context is set
            # (tests, capture setup). Engram image masking does not use this
            # flag: ``_prepare_engram`` still ANDs ``input_ids != dead_id``.
            logger.debug("V4.1 image-token flag skipped: forward context is not set")

    prefill_replay = None
    producer_prefix_state = None
    consumer_prefix_state = None

    def _compressed_kv_workspace(self):
        if self.start_layer >= self.end_layer:
            return None
        attn = getattr(self.layers[self.start_layer], "attn", None)
        return getattr(attn, "compressed_kv_workspace", None)

    def compressed_kv_forward_scope(self):
        """Scope the complete local forward, including producer-prefix replay."""
        workspace = self._compressed_kv_workspace()
        return nullcontext() if workspace is None else workspace.forward_scope()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        with self.compressed_kv_forward_scope():
            context = self.consumer_prefix_state
            if context is not None:
                return context.forward(
                    self._forward,
                    input_ids,
                    positions,
                    intermediate_tensors,
                    inputs_embeds,
                    lookback_token_ids,
                )
            return self._forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                lookback_token_ids,
            )

    def _forward_full(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        """Embed -> local layers -> leftover FFN post -> collapse or PP send.

        Returns ``(hidden_states, aux)`` instead of a bare tensor when a DSpark
        draft asked for aux layers. Aux captured on an earlier PP rank is packed
        into the intermediate tensors and concatenated on the last rank, which
        is where the drafter runs. PP=1 leaves the packed keys empty and returns
        only this rank's captures.
        """
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            if not (
                dp8_fast_ops.FAST_MHC
                and hidden_states.dim() == 2
                and hidden_states.shape[0] > 16
                and hidden_states.dtype == torch.bfloat16
                and self.hc_mult == 4
            ):
                hidden_states = hidden_states.unsqueeze(-2).repeat(1, self.hc_mult, 1)
            pre_mix = self._initial_pre_mix[: hidden_states.shape[0]]
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            pre_mix = intermediate_tensors["pre_mix"]
            input_ids = intermediate_tensors["input_ids"]
            # Before any layer runs: the stranded group's caches have to hold
            # this step's rows by the time the first consumer reads them.
            self._accept_remote_kv(intermediate_tensors, positions)
            self._accept_remote_candidates(intermediate_tensors)

        self._prepare_engram(input_ids, positions, lookback_token_ids)
        residual = post_mix = res_mix = None
        aux_hidden_states: list[torch.Tensor] = []
        ffn_rows = None
        source_layer = getattr(self, "_producer_ffn_layer", None)
        if (
            source_layer is not None
            and self.end_layer == source_layer + 1
            and source_layer + 1 not in self.aux_hidden_state_layers
            and self.producer_prefix_state is not None
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        ):
            ffn_rows = self.producer_prefix_state.tail_ffn_rows(positions.shape[0])
        replay = self.prefill_replay
        full_size = hidden_states.shape[0]
        batch, tail_context = None, None
        _xlayer_rs = dp8_getenv("DP8_16K_CROSS_LAYER_RS") == "1"
        with ExitStack() as stack:
            for idx, layer in enumerate(
                islice(self.layers, self.start_layer, self.end_layer), self.start_layer
            ):
                if replay is not None and idx == replay.cut:
                    batch, tail_context = replay.context(
                        get_forward_context(),
                        self.parallel_config,
                        full_size,
                        can_skip_empty_tail=(
                            replay.skip_empty_tail
                            and get_pp_group().is_last_rank
                            and not self.aux_hidden_state_layers
                            and self.producer_prefix_state is None
                        ),
                    )
                if tail_context is not None and idx == replay.cut:
                    skip_tail = getattr(tail_context, "_replay_skip_tail", False)
                    if skip_tail and isinstance(
                        hidden_states, dp8_fast_ops.FfnStripOutput
                    ):
                        hidden_states = hidden_states.materialize()
                    if batch is not None:
                        # Write this source's KV for the whole chunk before narrowing
                        # the attention queries, delayed mHC state, and routing IDs.
                        # Keeping FfnStripOutput unmaterialized here preserves L19->L20
                        # cross-layer H1 RS overlap during L20 cache_only Phase A.
                        source_scope = nullcontext()
                        if skip_tail:
                            source = copy(get_forward_context())
                            source.additional_kwargs = dict(source.additional_kwargs)
                            source.additional_kwargs["refresh_empty_replay_source"] = (
                                partial(
                                    layer._refresh_empty_replay_source,
                                    tail_context,
                                    batch.rows,
                                    hidden_states,
                                    positions,
                                    pre_mix,
                                    post_mix,
                                    res_mix,
                                    residual,
                                )
                            )
                            source_scope = override_forward_context(source)
                        _want_l20_pre = (
                            not skip_tail
                            and len(batch.rows) > 16
                            and dp8_getenv("DP8_REPLAY_L20_REUSE_PRE_ATTN", "1") == "1"
                        )
                        layer._capture_compact_pre_attn = (
                            batch if _want_l20_pre else None
                        )
                        layer._captured_compact_pre_attn = None
                        try:
                            with source_scope:
                                layer(
                                    hidden_states,
                                    positions,
                                    input_ids,
                                    pre_mix,
                                    post_mix,
                                    res_mix,
                                    residual,
                                    cache_only=True,
                                )
                        finally:
                            layer._capture_compact_pre_attn = None
                    if skip_tail:
                        replay.skipped_steps += 1
                        if replay.skipped_steps == 1 or replay.skipped_steps % 32 == 0:
                            logger.info(
                                "DP8_REPLAY_SKIP_EMPTY_TAIL_ACTIVE rank=%d skipped_steps=%d",
                                self.parallel_config.data_parallel_rank,
                                replay.skipped_steps,
                            )
                        # The runner gathers logits_indices into a new tensor and
                        # discards partial-prefill samples. A single read-only row
                        # preserves the full output shape without a full-size buffer.
                        return torch.zeros(
                            (1, self.config.hidden_size),
                            dtype=hidden_states.dtype,
                            device=hidden_states.device,
                        ).expand(full_size, -1)
                    if batch is not None:
                        _l20_pre_attn = getattr(
                            layer, "_captured_compact_pre_attn", None
                        )
                        layer._captured_compact_pre_attn = None
                        if (
                            dp8_getenv("DP8_REPLAY_L20_SKIP_DUP_CACHE", "0") == "1"
                            and layer.attn.compress_ratio == 1
                            and layer.attn.compressor is not None
                            and layer.attn.compressor.state_cache is None
                            and not layer.attn.is_kv_sender
                        ):
                            layer.attn._skip_dup_cache_writes_once = True
                        if _l20_pre_attn is not None:
                            positions = batch.select(positions)
                            input_ids = batch.select(input_ids)
                            layer._pending_compact_pre_attn = _l20_pre_attn
                        else:
                            hidden_states = (
                                hidden_states.select_rows(batch.rows, batch.row_slice)
                                if isinstance(
                                    hidden_states, dp8_fast_ops.FfnStripOutput
                                )
                                else batch.select(hidden_states)
                            )
                            (
                                positions,
                                input_ids,
                                pre_mix,
                                post_mix,
                                res_mix,
                                residual,
                            ) = (
                                batch.select(t)
                                for t in (
                                    positions,
                                    input_ids,
                                    pre_mix,
                                    post_mix,
                                    res_mix,
                                    residual,
                                )
                            )
                        workspace = self._compressed_kv_workspace()
                        if workspace is not None:
                            workspace.restore.invalidate()
                        early_aux = len(aux_hidden_states)
                    elif isinstance(hidden_states, dp8_fast_ops.FfnStripOutput):
                        hidden_states = hidden_states.materialize()
                    if replay.cut == 20:
                        tail_context._dp8_replay_tail = True
                        outer_ctx = get_forward_context()
                        if getattr(outer_ctx, "ilu_v41_image_token_pred", None) is None:
                            tail_context.ilu_v41_image_token_pred = None
                            tail_context.ilu_v41_has_image_tokens = getattr(
                                outer_ctx, "ilu_v41_has_image_tokens", False
                            )
                    if replay.cut == 20 and hasattr(self, "_replay_gate_pad"):
                        tail_context._dp8_replay_gate_pad = self._replay_gate_pad
                        if _DP8_REPLAY_PACKED:
                            tail_context._dp8_packed_replay = True
                            if _DP8_REPLAY_PACKED_STAGED:
                                tail_context._dp8_replay_packet_workspace = getattr(
                                    self, "_replay_packet_workspace", None
                                )
                    stack.enter_context(override_forward_context(tail_context))
                if _xlayer_rs and hasattr(layer, "ffn"):
                    _next = self.layers[idx + 1] if (idx + 1) < self.end_layer else None
                    layer.ffn._defer_h1_wait = (
                        _next is not None
                        and (idx + 1) not in self.aux_hidden_state_layers
                        and not (
                            tail_context is not None
                            and getattr(tail_context, "_replay_skip_tail", False)
                            and (idx + 1) == replay.cut
                        )
                    )
                hidden_states, residual, post_mix, res_mix, pre_mix = layer(
                    hidden_states,
                    positions,
                    input_ids,
                    pre_mix,
                    post_mix,
                    res_mix,
                    residual,
                    ffn_rows=ffn_rows if idx == source_layer else None,
                )
                if (idx + 1) in self.aux_hidden_state_layers:
                    # ``hidden_states`` is this layer's delayed FFN output, not the
                    # hc stream, so folding it is what the next layer would do first.
                    # Mean-pool the hc_mult copies to the [T, H] the DSpark combiner
                    # wants -- a plain mean, not the learned ``pre_mix`` collapse.
                    if isinstance(hidden_states, dp8_fast_ops.FfnStripOutput):
                        hidden_states = hidden_states.materialize()
                    aux_hidden_states.append(
                        mhc.hc_post(hidden_states, residual, post_mix, res_mix).mean(
                            dim=1
                        )
                    )

        if isinstance(hidden_states, dp8_fast_ops.FfnStripOutput):
            hidden_states = hidden_states.materialize()
        hidden_states = mhc.hc_post(hidden_states, residual, post_mix, res_mix)
        if self.producer_prefix_state is not None:
            self.producer_prefix_state.capture(self, hidden_states, pre_mix, positions)
        if batch is not None:
            aux_hidden_states[early_aux:] = [
                batch.restore(aux, full_size) for aux in aux_hidden_states[early_aux:]
            ]
        pp_group = get_pp_group()
        if not pp_group.is_last_rank:
            tensors = {"hidden_states": hidden_states, "pre_mix": pre_mix}
            num_tokens = full_size
            if senders := envs.VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS:
                from ._prefill_pp_codec import maybe_encode_hidden_states

                maybe_encode_hidden_states(tensors, senders, pp_group)
            if self.pp_plan.sends_kv:
                assert self.main_kv_rows is not None
                assert self.indexer_kv_rows is not None
                tensors["main_kv"] = self.main_kv_rows[:num_tokens]
                if self.main_kv_scale_width:
                    assert self.main_kv_scale_rows is not None
                    tensors["main_kv_scales"] = self.main_kv_scale_rows[:num_tokens]
                tensors["indexer_kv"] = self.indexer_kv_rows[:num_tokens]
            if self.pp_plan.sends_topk:
                # No designated sender: every index source rewrites this
                # buffer, so at the end of the rank it already holds the
                # latest selection -- this rank's, or the one it took over.
                tensors["topk"] = self.topk_indices_buffer[:num_tokens]
            if self.pp_plan.sends_candidates:
                # Same story as the top-k: whichever rank last wrote the
                # shortlist left it in this buffer, so the send needs no
                # designated sender.
                assert self.candidate_idxs_buffer is not None
                tensors["candidates"] = self.candidate_idxs_buffer[:num_tokens]
            if input_ids is None:
                raise ValueError(
                    "DeepSeek V4.1 pipeline stage has no input_ids to forward."
                )
            if input_ids.dtype != torch.int32:
                input_ids = input_ids.to(torch.int32)
            tensors["input_ids"] = input_ids
            tensors.update(self.pack_local_aux_hidden_states(aux_hidden_states))
            return IntermediateTensors(tensors)
        hidden_states = mhc.hc_pre(hidden_states, pre_mix)
        hidden_states = self.norm(hidden_states)
        if batch is not None:
            hidden_states = batch.restore(
                hidden_states, full_size, reuse_arena=not aux_hidden_states
            )
        aux_hidden_states = (
            self.collect_remote_aux_hidden_states(intermediate_tensors)
            + aux_hidden_states
        )
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    _forward = _forward_full

    def get_expert_mapping(self):
        placement = _get_dp8_placement()
        if placement is None:
            return super().get_expert_mapping()
        # Checkpoint aliases emitted by the outer loader already name physical
        # slots, so use identity mappings up to the largest layer namespace.
        # Only valid per-layer physical aliases are emitted by the loader.
        from vllm_iluvatar.models.deepseek_v4.model import (
            fused_moe_make_expert_params_mapping,
        )

        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=max(placement.physical_experts),
        )

    def load_engram_weights(self) -> None:
        """Load the engram tensors that bypass the vLLM weight path."""
        for layer_id in self.engram_layer_ids:
            layer = self.layers[layer_id]
            if (
                isinstance(layer, PPMissingLayer)
                or getattr(layer, "engram", None) is None
            ):
                continue
            layer.engram.load_from_checkpoint(self.model_path)


class IluDeepseekV41ForCausalLM(IluDeepseekV4Fp8ForCausalLM, SupportsEagle3):
    """DeepSeek-V4.1-Flash on Iluvatar, raw FP8 checkpoint."""

    is_attention_free = False

    model_cls = IluDeepseekV41Model
    hf_to_vllm_mapper = _make_weights_mapper()

    _LOAD_SKIP_SUBSTRS = ("mtp.",)

    # The runner hands ``input_ids`` to the model even when it also builds
    # ``inputs_embeds``: both the MoE image routing and the engram hashing read
    # raw ids. ``IluDeepseekV41ModelState`` forwards them past the first PP rank.
    requires_raw_input_tokens = True

    @staticmethod
    def get_packed_pp_exchange(vllm_config: VllmConfig):
        """Offer packed transport only for non-speculative asynchronous PP."""
        if (
            not is_ivcore30()
            or ilu_envs.VLLM_ILU_PP_SYNC_SENDRECV
            or not ilu_envs.VLLM_ILU_PP_PACKED_EXCHANGE
            or vllm_config.speculative_config is not None
        ):
            return None
        from ._packed_pp import PackedPPExchange

        return PackedPPExchange

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        raw_input_ids: torch.Tensor | None = None,
    ):
        output = self.model(
            input_ids if input_ids is not None else raw_input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
        )
        if dp8_getenv("DP8_16K_FIXED_ROW_CAP_PCT"):
            from .perf.ivcore30.fixed_rows import finish_forward

            finish_forward(positions.device)
        return output

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Keep only the text target weights for migration step one."""
        from vllm.distributed import get_ep_group

        placement = _get_dp8_placement()
        rank = get_ep_group().rank_in_group if placement is not None else None

        def text_weights():
            for name, tensor in weights:
                if _ENGRAM_SKIP.search(name):
                    continue
                if any(part in name for part in self._LOAD_SKIP_SUBSTRS):
                    continue
                if placement is not None:
                    placement.record_weight(name, tensor, rank)
                    for physical_name in placement.physical_names(name, rank):
                        yield physical_name, tensor
                else:
                    yield name, tensor

        loaded = super().load_weights(text_weights())
        if placement is not None:
            placement.save_audit(rank)
        if getattr(self.model, "engram_layer_ids", None):
            self.model.load_engram_weights()
        self.model._weights_ready = True
        return loaded

    @property
    def get_mtp_target_hidden_states(self):
        """Absent on purpose: V4.1 has no MTP draft.

        The parent hands the drafter its pre-hc_head residual buffer, which V4.1
        never fills (``_mtp_hidden_buffer`` is None). The runner probes for this
        hook with ``hasattr`` and then indexes whatever it gets back, so
        inheriting it means a ``NoneType`` subscript; raising ``AttributeError``
        is what makes ``hasattr`` answer False for an inherited name. DSpark does
        not want the residual anyway -- it builds its own input from the aux
        hidden states, and ignores ``last_hidden_states`` whenever aux is present.
        """
        raise AttributeError(
            "IluDeepseekV41ForCausalLM has no MTP draft; DSpark reads the aux "
            "hidden states instead of the pre-hc_head residual"
        )

    @staticmethod
    def get_model_state_cls():
        """Iluvatar V4.1 state: SWA bounded replay, PP raw token ids, prefix reuse."""
        from vllm_iluvatar.models.deepseek_v41.model_state import (
            IluDeepseekV41ModelState,
        )

        return IluDeepseekV41ModelState

    @property
    def token_lookback_depth(self) -> int:
        """Gather chunk predecessors even when SWA pages were not cached."""
        state = self.model.engram_hash
        return state.lookback_depth if state is not None else 0

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # Sorts the ids and fills the PP slot cache the runner's
        # ``reserve_aux_intermediate_tensor_slots`` reads.
        self.model._set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return default_aux_hidden_state_layers(self.config)
