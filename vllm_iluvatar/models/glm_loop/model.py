# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 loop execution and physical checkpoint loading."""

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm import envs as vllm_envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe.layer import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    SupportsMRoPE,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    is_pp_missing_parameter,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
    register_activation_prequant,
    register_moe_post_ln_pack,
    row_parallel_fp8_block_scaled_fp32,
    unregister_activation_prequant,
    unregister_moe_post_ln_pack,
    uses_fp8_activation_prequant,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    _DECODE_EP_BACKEND,
    IluFusedMoEEP,
    decode_graph_token_capacities,
    set_max_num_seqs_from_config,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
    enable_ixmm_ll_decode,
    is_target_backbone_moe_layer,
)

from .attention import (
    GlmLoopAttention,
    GlmLoopAttentionStep,
    GlmLoopRMSNorm,
    GlmLoopRotaryEmbedding,
    ensure_driver_free_vram,
    unquantized_linear,
)
from .kernels import enter_region_fused
from .layout import GlmLoopLayout, remap_glm_loop_weight_name
from .loop_pipeline import (
    current_loop_subring_chunks,
    is_pp2_dp_1f1b_statically_eligible,
    make_subring_dp_metadata,
    normalize_pp2_1f1b_cfg_chunks,
    pp2_pack_state,
    pp2_recv_tensor,
    pp2_send_tensor,
    pp2_swap_tensors,
    pp2_unpack_state,
    resolve_dp_1f1b_chunks,
    slice_attn_metadata_for_subring,
    split_dp_microbatch_ranges,
    split_subring_token_ranges,
)
from .pp_plan import GlmLoopPPPlan, build_glm_loop_pp_plan

logger = init_logger(__name__)


def _has_per_channel_fp8_weight(proj) -> bool:
    return uses_fp8_activation_prequant(proj)


class GlmLoopMLP(nn.Module):
    def __init__(
        self,
        hidden_size,
        intermediate_size,
        *,
        reduce_results: bool = True,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj" if prefix else "",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj" if prefix else "",
        )
        self.act_fn = SiluAndMul()

    def forward(self, hidden):
        if isinstance(hidden, tuple):
            if hidden[0].shape[0] == 0:
                return hidden[0].new_empty((0, hidden[0].shape[1]), dtype=hidden[2])
        elif hidden.shape[0] == 0:
            return hidden.new_empty((0, hidden.shape[1]))
        gate_up = unquantized_linear(self.gate_up_proj, hidden)
        if isinstance(hidden, tuple):
            is_cuda = hidden[0].is_cuda
            is_cpu = hidden[0].device.type == "cpu"
            out_dtype = hidden[2]
        else:
            is_cuda = hidden.is_cuda
            is_cpu = hidden.device.type == "cpu"
            out_dtype = hidden.dtype
        fp32_red = is_cuda and ilu_envs.VLLM_ILU_TP16_FP32_REDUCE
        if (
            is_cuda
            and not fp32_red
            and ilu_envs.VLLM_ILU_GLM_FUSED_MLP_SWIGLU_FP8
            and is_ivcore30()
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and gate_up.ndim == 2
            and gate_up.shape[0] > 0
            and (gate_up.shape[1] % 16) == 0
            and (gate_up.shape[1] // 2) <= 16384
            and _has_per_channel_fp8_weight(self.down_proj)
        ):
            import ixformer.inference.functions as ixf_ops

            logger.info_once(
                "GlmLoopMLP: using fused activation_dynamic_scaled_fp8(swiglu) + down_proj prequant"
            )
            tokens = gate_up.shape[0]
            inter = gate_up.shape[1] // 2
            q_act, s_act = ixf_ops.activation_dynamic_scaled_fp8(
                gate_up, act_type="swiglu"
            )
            act_key = gate_up.view(-1)[: tokens * inter].view(tokens, inter)
            register_activation_prequant(act_key, q_act, s_act)
            try:
                return unquantized_linear(self.down_proj, act_key)
            finally:
                unregister_activation_prequant(act_key)

        if (
            is_cuda
            and not fp32_red
            and not is_ivcore30()
            and gate_up.dtype == torch.bfloat16
            and gate_up.is_contiguous()
            and gate_up.ndim == 2
            and gate_up.shape[0] > 0
            and (gate_up.shape[1] % 16) == 0
            and getattr(getattr(self.down_proj, "weight", None), "dtype", None)
            == torch.int8
        ):
            import ixformer.inference.functions as ixf_ops

            logger.info_once(
                "GlmLoopMLP: using ivcore11 fused silu_and_mul_quant (INT8) + down_proj prequant"
            )
            tokens = gate_up.shape[0]
            inter = gate_up.shape[1] // 2
            q_act, s_act = ixf_ops.silu_and_mul_quant(gate_up)
            act_key = gate_up.view(-1)[: tokens * inter].view(tokens, inter)
            register_activation_prequant(act_key, q_act, s_act)
            try:
                return unquantized_linear(self.down_proj, act_key)
            finally:
                unregister_activation_prequant(act_key)

        if is_cpu:
            gate, up = gate_up.chunk(2, dim=-1)
            activated = F.silu(gate) * up
        elif fp32_red:
            gate, up = gate_up.chunk(2, dim=-1)
            activated = (F.silu(gate.float()) * up.float()).to(gate_up.dtype)
        else:
            activated = self.act_fn(gate_up)
        out = row_parallel_fp8_block_scaled_fp32(
            self.down_proj, activated, out_dtype=out_dtype
        )
        if out is not None:
            return out
        return unquantized_linear(self.down_proj, activated)


class GlmLoopMoE(nn.Module, IluFusedMoEEP):
    def __init__(self, vllm_config, config, prefix, *, quant_prefix=None):
        super().__init__()
        qprefix = quant_prefix or prefix
        parallel_config = vllm_config.parallel_config
        tp_size = get_tensor_model_parallel_world_size()
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        # Opt in to packed INT8 EP dispatch when VLLM_ILU_V41_PACKED_INT8_DISPATCH is set.
        self.gate.packed_int8_dispatch_enabled = (
            lambda: ilu_envs.VLLM_ILU_V41_PACKED_INT8_DISPATCH
        )
        self.gate.supports_local_fused_router_gate_topk = True
        self.shared_experts = (
            GlmLoopMLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                reduce_results=False,
                quant_config=vllm_config.quant_config,
                prefix=f"{qprefix}.shared_experts",
            )
            if config.n_shared_experts
            else None
        )
        enable_eplb = bool(getattr(parallel_config, "enable_eplb", False))
        eplb_cfg = getattr(parallel_config, "eplb_config", None)
        num_redundant_experts = (
            int(getattr(eplb_cfg, "num_redundant_experts", 0))
            if enable_eplb and eplb_cfg is not None
            else 0
        )
        self.experts = FusedMoEFactory(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            use_grouped_topk=config.n_group > 1,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            quant_config=vllm_config.quant_config,
            prefix=f"{qprefix}.experts",
            scoring_func=config.scoring_func,
            routed_scaling_factor=config.routed_scaling_factor,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            enable_eplb=enable_eplb,
            num_redundant_experts=num_redundant_experts,
            router_logits_dtype=torch.float32,
            gate=self.gate,
            shared_experts=self.shared_experts,
        )
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self._ll_shared_dispatch_overlap_enabled = True
        self.init_ep()
        routed_experts = getattr(self.experts, "routed_experts", None)
        if routed_experts is not None:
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

    def _uses_forward_dp_ep(self) -> bool:
        quant = self.experts._quant_method
        quant = getattr(quant, "old_quant_method", quant)
        parallel = self.experts.moe_config.moe_parallel_config
        if (
            getattr(quant, "supports_prequantized_input", False)
            and not _DECODE_EP_BACKEND
            and parallel.all2all_backend
            in ("allgather_reducescatter", "ag-rs", "ag_rs")
        ):
            return False
        return self._should_use_forward_dp_ep()

    @eager_break_during_capture
    def _forward_moe_eager(self, hidden: torch.Tensor, out: torch.Tensor) -> None:
        """Run general/EP MoE eagerly under PIECEWISE CUDA graphs (D2H expert sizes)."""
        if self._uses_forward_dp_ep():
            res = self.forward_dp_ep(hidden)
        else:
            res = self.experts(hidden_states=hidden, router_logits=hidden)
        if res.dtype != out.dtype:
            res = res.to(out.dtype)
        out.copy_(res)

    def forward(self, hidden):
        if hidden.device.type == "cpu":
            return self._forward_cpu(hidden)
        cap = BreakableCUDAGraphCapture.current()
        if (
            cap is not None
            and cap._capturing
            and not getattr(cap, "_ilu_loop_break_only", False)
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
        ):
            out = torch.empty_like(hidden)
            self._forward_moe_eager(hidden, out)
            return out
        if self._uses_forward_dp_ep():
            out = self.forward_dp_ep(hidden)
        else:
            out = self.experts(hidden_states=hidden, router_logits=hidden)
        return out if out.dtype == hidden.dtype else out.to(hidden.dtype)

    def _forward_cpu(self, hidden):
        # The reference CPU path uses the same loaded, unquantized expert weights.
        scores = F.linear(hidden.float(), self.gate.weight.float()).sigmoid()
        selected = (
            (scores + self.gate.e_score_correction_bias)
            .topk(self.top_k, dim=-1)
            .indices
        )
        scales = scores.gather(1, selected)
        scales = scales / (scales.sum(dim=-1, keepdim=True) + 1e-20)
        experts = self.experts.routed_experts
        gate_up = torch.einsum("th,tkih->tki", hidden, experts.w13_weight[selected])
        gate, up = gate_up.chunk(2, dim=-1)
        routed = torch.einsum(
            "tki,tkhi->tkh", F.silu(gate) * up, experts.w2_weight[selected]
        )
        routed = (routed.float() * scales.unsqueeze(-1)).sum(
            dim=1
        ) * self.routed_scaling_factor
        if self.shared_experts is not None:
            routed = routed.to(hidden.dtype) + self.shared_experts(hidden)
        return routed.to(hidden.dtype)


class GlmLoopDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config,
        config,
        prefix,
        buffer,
        *,
        full_indexer,
        physical,
        quant_prefix=None,
    ):
        super().__init__()
        qprefix = quant_prefix or prefix
        self.self_attn = GlmLoopAttention(
            vllm_config,
            config,
            f"{prefix}.self_attn",
            buffer,
            full_indexer=full_indexer,
            quant_prefix=f"{qprefix}.self_attn",
        )
        self.input_layernorm = GlmLoopRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = GlmLoopRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.is_moe = physical >= config.first_k_dense_replace
        self.mlp = (
            GlmLoopMLP(
                config.hidden_size,
                config.intermediate_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{qprefix}.mlp",
            )
            if not self.is_moe
            else GlmLoopMoE(
                vllm_config,
                config,
                f"{prefix}.mlp",
                quant_prefix=f"{qprefix}.mlp",
            )
        )

    def forward(self, hidden, residual, step, extra_add=None):
        if hidden.shape[0] == 0:
            if self.is_moe:
                hidden = self.mlp(hidden)
            return hidden, residual
        h_fp8_registered = False
        h_prequant_refs = None
        if (
            hidden.is_cuda
            and ilu_envs.VLLM_ILU_GLM_FUSED_INPUT_LN_FP8
            and is_ivcore30()
            and hidden.dtype == torch.bfloat16
            and hidden.ndim == 2
            and hidden.shape[0] > 0
            and hidden.is_contiguous()
            and (hidden.shape[1] % 8) == 0
            and (
                residual is None
                or (
                    residual.is_contiguous()
                    and residual.dtype == torch.bfloat16
                    and residual.shape == hidden.shape
                )
            )
            and (
                extra_add is None
                or (
                    extra_add.is_contiguous()
                    and extra_add.dtype == torch.bfloat16
                    and extra_add.shape == hidden.shape
                )
            )
            and _has_per_channel_fp8_weight(self.self_attn.fused_qkv_a_proj)
        ):
            import ixformer.inference.functions as ixf_ops

            logger.info_once(
                "GlmLoopDecoderLayer: using fused_add_rms_norm_fp8_quant (extra_add=%s)",
                extra_add is not None,
            )

            if residual is None:
                if extra_add is not None:
                    hidden = hidden + extra_add
                    extra_add = None
                residual = hidden
                norm_out = torch.empty_like(hidden)
                hidden, _, h_fp8, h_scale = ixf_ops.fused_add_rms_norm_fp8_quant(
                    hidden,
                    self.input_layernorm.weight.data,
                    float(self.input_layernorm.variance_epsilon),
                    residual=None,
                    extra_add=None,
                    norm_out=norm_out,
                )
            else:
                hidden, residual, h_fp8, h_scale = ixf_ops.fused_add_rms_norm_fp8_quant(
                    hidden,
                    self.input_layernorm.weight.data,
                    float(self.input_layernorm.variance_epsilon),
                    residual=residual,
                    extra_add=extra_add,
                    norm_out=hidden,
                )
            register_activation_prequant(hidden, h_fp8, h_scale)
            h_fp8_registered = True
            h_prequant_refs = (hidden, h_fp8, h_scale)
        elif (
            hidden.is_cuda
            and not is_ivcore30()
            and hidden.dtype == torch.bfloat16
            and hidden.ndim == 2
            and hidden.shape[0] > 0
            and hidden.is_contiguous()
            and (hidden.shape[1] % 8) == 0
            and (
                residual is None
                or (
                    residual.is_contiguous()
                    and residual.dtype == torch.bfloat16
                    and residual.shape == hidden.shape
                )
            )
            and getattr(
                getattr(self.self_attn.fused_qkv_a_proj, "weight", None), "dtype", None
            )
            == torch.int8
        ):
            import ixformer.inference.functions as ixf_ops

            logger.info_once(
                "GlmLoopDecoderLayer: using ivcore11 fused residual_rmsnorm_with_quant (INT8, fused extra_add)"
            )
            fused_extra = None
            if extra_add is not None:
                if (
                    residual is not None
                    and extra_add.is_cuda
                    and extra_add.is_contiguous()
                    and extra_add.dtype == hidden.dtype
                    and extra_add.shape == hidden.shape
                ):
                    fused_extra = extra_add
                else:
                    hidden = hidden + extra_add
            if residual is None:
                residual = hidden
                h_int8, hidden_norm, _, h_scale = ixf_ops.residual_rmsnorm_with_quant(
                    hidden,
                    self.input_layernorm.weight.data,
                    residual=None,
                    eps=float(self.input_layernorm.variance_epsilon),
                    return_normed=True,
                )
                hidden = hidden_norm
            else:
                h_int8, hidden_norm, residual, h_scale = (
                    ixf_ops.residual_rmsnorm_with_quant(
                        hidden,
                        self.input_layernorm.weight.data,
                        residual=residual,
                        residual_bias=fused_extra,
                        eps=float(self.input_layernorm.variance_epsilon),
                        return_normed=True,
                    )
                )
                hidden = hidden_norm
            register_activation_prequant(hidden, h_int8, h_scale)
            h_fp8_registered = True
            h_prequant_refs = (hidden, h_int8, h_scale)
        else:
            if extra_add is not None:
                hidden = hidden + extra_add
            if residual is None:
                residual = hidden
                hidden = self.input_layernorm(hidden)
            else:
                hidden, residual = self.input_layernorm(hidden, residual)

        try:
            hidden = self.self_attn(hidden, step)
        finally:
            if h_fp8_registered:
                unregister_activation_prequant(h_prequant_refs[0])
                del h_prequant_refs

        moe_pack_registered = False
        moe_pack_refs = None
        if (
            self.is_moe
            and hidden.is_cuda
            and residual is not None
            and hidden.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and hidden.ndim == 2
            and 1 <= hidden.shape[0] <= 64
            and hidden.is_contiguous()
            and residual.is_contiguous()
            and residual.shape == hidden.shape
            and (hidden.shape[1] % 16) == 0
            and is_ivcore30()
            and ilu_envs.VLLM_ILU_GLM_FUSED_POST_LN_PACK
        ):
            import ixformer.inference.functions as ixf_ops

            if hasattr(ixf_ops, "moe_ep_pack_fp8_meta_only") and hasattr(
                ixf_ops, "fused_add_rms_norm_fp8_quant"
            ):
                top_k = int(getattr(self.mlp, "top_k", 8))
                h_dim = int(hidden.shape[1])
                pack_row_bytes = ((h_dim + 16 + 8 * top_k + 63) // 64) * 64
                pack_local = torch.empty(
                    (int(hidden.shape[0]), pack_row_bytes),
                    dtype=torch.int8,
                    device=hidden.device,
                )
                hidden, residual, q_sh, s_sh = ixf_ops.fused_add_rms_norm_fp8_quant(
                    hidden,
                    self.post_attention_layernorm.weight.data,
                    float(self.post_attention_layernorm.variance_epsilon),
                    residual=residual,
                    extra_add=None,
                    norm_out=hidden,
                    pack_out=pack_local,
                )
                register_moe_post_ln_pack(hidden, pack_local, q_sh, s_sh)
                moe_pack_registered = True
                moe_pack_refs = (hidden, pack_local, q_sh, s_sh)
                logger.info_once(
                    "GlmLoopDecoderLayer: fused post_attention_layernorm + FP8 pack_local + shared_prequant active"
                )
        post_int8_registered = False
        post_int8_refs = None
        if not moe_pack_registered:
            _mlp_gate_up = (
                getattr(getattr(self.mlp, "shared_experts", None), "gate_up_proj", None)
                if self.is_moe
                else getattr(self.mlp, "gate_up_proj", None)
            )
            if (
                hidden.is_cuda
                and residual is not None
                and not is_ivcore30()
                and hidden.dtype == torch.bfloat16
                and residual.dtype == torch.bfloat16
                and hidden.ndim == 2
                and hidden.shape[0] > 0
                and hidden.is_contiguous()
                and residual.is_contiguous()
                and residual.shape == hidden.shape
                and (hidden.shape[1] % 8) == 0
                and getattr(getattr(_mlp_gate_up, "weight", None), "dtype", None)
                == torch.int8
            ):
                import ixformer.inference.functions as ixf_ops

                h_int8, hidden_norm, residual, h_scale = (
                    ixf_ops.residual_rmsnorm_with_quant(
                        hidden,
                        self.post_attention_layernorm.weight.data,
                        residual=residual,
                        eps=float(self.post_attention_layernorm.variance_epsilon),
                        return_normed=True,
                    )
                )
                hidden = hidden_norm
                register_activation_prequant(hidden, h_int8, h_scale)
                post_int8_registered = True
                post_int8_refs = (hidden, h_int8, h_scale)
                logger.info_once(
                    "GlmLoopDecoderLayer: using ivcore11 fused post_attention residual_rmsnorm_with_quant (INT8)"
                )
            else:
                hidden, residual = self.post_attention_layernorm(hidden, residual)

        try:
            hidden = self.mlp(hidden)
        finally:
            if moe_pack_registered:
                unregister_moe_post_ln_pack(moe_pack_refs[0])
                del moe_pack_refs
            if post_int8_registered:
                unregister_activation_prequant(post_int8_refs[0])
                del post_int8_refs
        return hidden, residual


class GlmLoopLaterCycleDecoderLayer(GlmLoopDecoderLayer):
    def __init__(self, vllm_config, config, prefix, source):
        nn.Module.__init__(self)
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm
        self.mlp = source.mlp
        self.is_moe = source.is_moe
        self.self_attn = GlmLoopAttention(
            vllm_config,
            config,
            f"{prefix}.self_attn",
            None,
            full_indexer=False,
            source=source.self_attn,
        )


@dataclass
class GlmLoopRegionState:
    cycle_input: torch.Tensor | None = None
    beta: torch.Tensor | None = None


def _enter_region(hidden, residual, state, gate):
    if hidden.is_cuda:
        need_gate = gate is not None
        out, cyc_out, norm_out = enter_region_fused(
            hidden,
            residual,
            state.cycle_input,
            state.beta,
            need_gate=need_gate,
        )
        if need_gate:
            state.beta = torch.sigmoid(gate(norm_out))
            state.cycle_input = cyc_out
        return out

    if residual is not None:
        hidden = hidden + residual
    if state.cycle_input is not None:
        hidden = state.cycle_input + state.beta * (hidden - state.cycle_input)
    if gate is not None:
        state.beta = torch.sigmoid(gate(F.rms_norm(hidden, (hidden.size(-1),))))
        state.cycle_input = hidden.clone()
    return hidden


def _allocate_topk(vllm_config, config, device):
    return torch.full(
        (vllm_config.scheduler_config.max_num_batched_tokens, config.index_topk),
        -1,
        dtype=torch.int32,
        device=device,
    )


def _resolve_pp_rank_and_size(vllm_config) -> tuple[int, int]:
    pp_size = getattr(
        getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1
    )
    if pp_size <= 1:
        return 0, 1
    try:
        pp_group = get_pp_group()
        return pp_group.rank_in_group, pp_group.world_size
    except Exception:
        return 0, 1


class GlmLoopModel(nn.Module):
    def __init__(self, vllm_config, prefix):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        parallel_config = vllm_config.parallel_config
        eplb_cfg = getattr(parallel_config, "eplb_config", None)
        self.num_redundant_experts = (
            int(getattr(eplb_cfg, "num_redundant_experts", 0))
            if getattr(parallel_config, "enable_eplb", False) and eplb_cfg is not None
            else 0
        )
        self.layout = layout = GlmLoopLayout.from_config(config)
        pp_rank, pp_size = _resolve_pp_rank_and_size(vllm_config)
        self.pp_plan: GlmLoopPPPlan = build_glm_loop_pp_plan(
            layout,
            config.indexer_types,
            pp_rank=pp_rank,
            pp_size=pp_size,
            partition_str=vllm_envs.VLLM_PP_LAYER_PARTITION,
        )
        self._pp2_dp_1f1b_static_ok = is_pp2_dp_1f1b_statically_eligible(
            vllm_config, self.pp_plan
        )
        # Create an isolated sibling device group for multi-stage loopback
        # (last_loop_rank -> first_loop_rank). Every PP rank invokes
        # make_sibling_device_group collectively whenever a multi-stage loop
        # exists so FileStore single-op P2P keys (/cuda/<max_rank>) for
        # (last-1 -> last) and (last -> first) never collide on CoreX/ivcore30.
        self._loopback_pg: Any | None = None
        if (
            self.pp_plan.pp_size > 1
            and self.pp_plan.first_loop_rank < self.pp_plan.last_loop_rank
            and torch.distributed.is_initialized()
        ):
            try:
                pp_group = get_pp_group()
                if pp_group.world_size > 1 and hasattr(
                    pp_group, "make_sibling_device_group"
                ):
                    self._loopback_pg = pp_group.make_sibling_device_group(
                        group_desc="glm_loop_back"
                    )
            except Exception as exc:
                logger.warning(
                    "Failed to create sibling loopback ProcessGroup "
                    "'glm_loop_back' (%s); falling back to pp_group.",
                    exc,
                )
                self._loopback_pg = None

        if self.pp_plan.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size
            )
            device = self.embed_tokens.weight.device
        else:
            self.embed_tokens = PPMissingLayer()
            device = torch.empty(0).device

        if self.pp_plan.is_last_rank:
            self.norm = GlmLoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.rotary_emb = GlmLoopRotaryEmbedding(
            config, vllm_config.model_config.max_model_len
        )
        if self.pp_plan.owns_loop_gates:
            self.loop_damp_gates = nn.ModuleList(
                nn.Linear(config.hidden_size, 1) for _ in range(layout.cycles)
            )
        else:
            self.loop_damp_gates = PPMissingLayer()

        anchors = layout.index_anchors(config.indexer_types)
        retained = set(anchors[layout.first_loop_end : layout.first_coda_slot])
        owned_slots = set(self.pp_plan.owned_slots)
        common_buffer = _allocate_topk(vllm_config, config, device)
        needed_retained = {anchors[s] for s in owned_slots if anchors[s] in retained}
        if (
            self.pp_plan.entry_anchor is not None
            and self.pp_plan.entry_anchor in retained
        ):
            needed_retained.add(self.pp_plan.entry_anchor)
        if (
            self.pp_plan.exit_anchor is not None
            and self.pp_plan.exit_anchor in retained
        ):
            needed_retained.add(self.pp_plan.exit_anchor)
        retained_buffers = {
            anchor: _allocate_topk(vllm_config, config, device)
            for anchor in sorted(needed_retained)
        }
        self._entry_topk_buffer = (
            retained_buffers.get(self.pp_plan.entry_anchor, common_buffer)
            if self.pp_plan.recvs_topk
            else None
        )
        self._exit_topk_buffer = (
            retained_buffers.get(self.pp_plan.exit_anchor, common_buffer)
            if self.pp_plan.sends_topk
            else None
        )

        self.layers = nn.ModuleList()
        for slot, anchor in enumerate(anchors):
            if slot not in owned_slots:
                self.layers.append(PPMissingLayer())
                continue
            physical = layout.slot_to_physical(slot)
            layer_prefix = f"{prefix}.layers.{slot}"
            if layout.first_loop_end <= slot < layout.first_coda_slot:
                layer = GlmLoopLaterCycleDecoderLayer(
                    vllm_config, config, layer_prefix, self.layers[physical]
                )
            else:
                layer = GlmLoopDecoderLayer(
                    vllm_config,
                    config,
                    layer_prefix,
                    retained_buffers.get(anchor, common_buffer),
                    full_indexer=(slot == anchor),
                    physical=physical,
                    quant_prefix=f"{prefix}.layers.{physical}",
                )
            self.layers.append(layer)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        tensors: dict[str, torch.Tensor] = {
            "hidden_states": torch.empty(
                (batch_size, self.config.hidden_size), dtype=dtype, device=device
            ),
            "residual": torch.empty(
                (batch_size, self.config.hidden_size), dtype=dtype, device=device
            ),
        }
        if self.pp_plan.recvs_topk:
            tensors["topk_indices"] = torch.empty(
                (batch_size, self.config.index_topk), dtype=torch.int32, device=device
            )
        return IntermediateTensors(tensors)

    def _make_step(
        self, positions: torch.Tensor, hidden: torch.Tensor
    ) -> GlmLoopAttentionStep:
        if hidden.is_cuda:
            cos_sin = self.rotary_emb(positions, dtype=hidden.dtype)
            cos_sin_fp32 = (
                self.rotary_emb(positions, dtype=torch.float32)
                if ilu_envs.VLLM_ILU_TP16_FP32_REDUCE
                else None
            )
            token_pos = self.rotary_emb.get_token_pos(hidden.shape[0], hidden.device)
            return GlmLoopAttentionStep(
                cos_sin,
                cos_sin=cos_sin,
                cos_sin_fp32=cos_sin_fp32,
                token_pos=token_pos,
            )
        return GlmLoopAttentionStep(self.rotary_emb(positions))

    def _run_slot_sequence(
        self,
        slots: Iterable[int],
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        step: GlmLoopAttentionStep,
        state: GlmLoopRegionState | None,
        *,
        handle_region_boundaries: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        slot_list = tuple(slots)
        pending_extra = None
        for idx, slot in enumerate(slot_list):
            layer = self.layers[slot]
            if (
                handle_region_boundaries
                and (region := self.layout.region_boundary_index(slot)) is not None
            ):
                if pending_extra is not None:
                    hidden = hidden + pending_extra
                    pending_extra = None
                gate = (
                    self.loop_damp_gates[region]
                    if region < self.layout.cycles
                    else None
                )
                assert state is not None
                if hidden.shape[0] > 0:
                    hidden = _enter_region(hidden, residual, state, gate)
                residual = None
            next_slot = slot_list[idx + 1] if (idx + 1) < len(slot_list) else None
            defer_shared = (
                layer.is_moe
                and not (
                    isinstance(layer.mlp, GlmLoopMoE)
                    and layer.mlp._uses_forward_dp_ep()
                )
                and hidden.is_cuda
                and hidden.shape[0] > 0
                and hidden.dtype == torch.bfloat16
                and next_slot is not None
                and (
                    not handle_region_boundaries
                    or self.layout.region_boundary_index(next_slot) is None
                )
            )
            moe_runner = getattr(layer.mlp, "experts", None) if defer_shared else None
            can_defer = moe_runner is not None and hasattr(
                moe_runner, "begin_deferred_shared_add"
            )
            if can_defer:
                moe_runner.begin_deferred_shared_add()
            try:
                hidden, residual = layer(
                    hidden, residual, step, extra_add=pending_extra
                )
            finally:
                pending_extra = (
                    moe_runner.end_deferred_shared_add() if can_defer else None
                )
        if pending_extra is not None:
            hidden = hidden + pending_extra
        return hidden, residual

    @contextmanager
    def _loopback_device_group_scope(self, pp_group: Any, *, use_loopback: bool):
        loopback_pg = getattr(self, "_loopback_pg", None)
        if not use_loopback or loopback_pg is None:
            yield
            return
        prev_device_group = pp_group.device_group
        pp_group.device_group = loopback_pg
        try:
            yield
        finally:
            pp_group.device_group = prev_device_group

    def _pp_send_tensor_dict(
        self,
        pp_group: Any,
        tensor_dict: dict[str, Any],
        *,
        dst: int,
        all_gather_group: Any,
    ) -> Any:
        is_loopback = (
            self.pp_plan.is_last_loop_rank and dst == self.pp_plan.first_loop_rank
        )
        with self._loopback_device_group_scope(pp_group, use_loopback=is_loopback):
            return pp_group.send_tensor_dict(
                tensor_dict, dst=dst, all_gather_group=all_gather_group
            )

    def _pp_recv_tensor_dict(
        self,
        pp_group: Any,
        *,
        src: int,
        all_gather_group: Any,
    ) -> dict[str, Any] | None:
        is_loopback = (
            self.pp_plan.is_first_loop_rank and src == self.pp_plan.last_loop_rank
        )
        with self._loopback_device_group_scope(pp_group, use_loopback=is_loopback):
            return pp_group.recv_tensor_dict(src=src, all_gather_group=all_gather_group)

    @eager_break_during_capture
    def _loop_send_c0_eager(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor,
        dst: int,
        include_topk: bool,
        num_tokens: int,
    ) -> None:
        from vllm_iluvatar.v1.worker.gpu.cudagraph_utils import is_in_cudagraph_capture

        if is_in_cudagraph_capture():
            return
        pp_group = get_pp_group()
        tp_group = get_tp_group()
        c_dict = self._pack_intermediate(
            hidden,
            residual,
            include_topk=include_topk,
            num_tokens=num_tokens,
        )
        self._pp_send_tensor_dict(pp_group, c_dict, dst=dst, all_gather_group=tp_group)

    @eager_break_during_capture
    def _loop_recv_cycle_eager(
        self,
        src: int,
        hidden_out: torch.Tensor,
        residual_out: torch.Tensor,
        lci_out: torch.Tensor | None,
        beta_out: torch.Tensor | None,
    ) -> None:
        from vllm_iluvatar.v1.worker.gpu.cudagraph_utils import is_in_cudagraph_capture

        if is_in_cudagraph_capture():
            return
        pp_group = get_pp_group()
        tp_group = get_tp_group()
        c_in = self._pp_recv_tensor_dict(pp_group, src=src, all_gather_group=tp_group)
        assert c_in is not None
        h_src = c_in["hidden_states"]
        r_src = c_in["residual"]
        n = min(h_src.shape[0], hidden_out.shape[0])
        hidden_out[:n].copy_(h_src[:n])
        residual_out[:n].copy_(r_src[:n])
        if lci_out is not None and c_in.get("loop_cycle_input") is not None:
            l_src = c_in["loop_cycle_input"]
            lci_out[:n].copy_(l_src[:n])
        if beta_out is not None and c_in.get("loop_beta") is not None:
            b_src = c_in["loop_beta"]
            beta_out[:n].copy_(b_src[:n])

    @eager_break_during_capture
    def _loop_send_recv_eager(
        self,
        hidden_send: torch.Tensor,
        residual_send: torch.Tensor,
        dst: int,
        include_topk: bool,
        num_tokens: int,
        src: int,
        hidden_out: torch.Tensor,
        residual_out: torch.Tensor,
        lci_out: torch.Tensor | None,
        beta_out: torch.Tensor | None,
    ) -> None:
        """Combined cycle-boundary PP send+recv in one eager break (2 CGs/rank)."""
        from vllm_iluvatar.v1.worker.gpu.cudagraph_utils import is_in_cudagraph_capture

        if is_in_cudagraph_capture():
            # Zero output slots outside capture so downstream graph capture sees
            # finite values without emitting runtime memset kernels.
            hidden_out.zero_()
            residual_out.zero_()
            if lci_out is not None:
                lci_out.zero_()
            if beta_out is not None:
                beta_out.zero_()
            return
        pp_group = get_pp_group()
        tp_group = get_tp_group()
        c_dict = self._pack_intermediate(
            hidden_send,
            residual_send,
            include_topk=include_topk,
            num_tokens=num_tokens,
        )
        self._pp_send_tensor_dict(pp_group, c_dict, dst=dst, all_gather_group=tp_group)
        c_in = self._pp_recv_tensor_dict(pp_group, src=src, all_gather_group=tp_group)
        assert c_in is not None
        h_src = c_in["hidden_states"]
        r_src = c_in["residual"]
        n = min(h_src.shape[0], hidden_out.shape[0])
        hidden_out[:n].copy_(h_src[:n])
        residual_out[:n].copy_(r_src[:n])
        if lci_out is not None and c_in.get("loop_cycle_input") is not None:
            l_src = c_in["loop_cycle_input"]
            lci_out[:n].copy_(l_src[:n])
        if beta_out is not None and c_in.get("loop_beta") is not None:
            b_src = c_in["loop_beta"]
            beta_out[:n].copy_(b_src[:n])

    def _pack_intermediate(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        include_topk: bool,
        num_tokens: int,
        extra: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "hidden_states": hidden,
            "residual": residual if residual is not None else torch.zeros_like(hidden),
        }
        if include_topk and self._exit_topk_buffer is not None:
            out["topk_indices"] = self._exit_topk_buffer[:num_tokens].contiguous()
        if extra:
            out.update(extra)
        return out

    def _make_subring_step(
        self,
        full_step: GlmLoopAttentionStep,
        start: int,
        end: int,
    ) -> GlmLoopAttentionStep:
        length = end - start
        cos_sin = (
            full_step.cos_sin[start:end] if full_step.cos_sin is not None else None
        )
        cos_sin_fp32 = (
            full_step.cos_sin_fp32[start:end]
            if full_step.cos_sin_fp32 is not None
            else None
        )
        token_pos = (
            full_step.token_pos[:length] if full_step.token_pos is not None else None
        )
        rope = cos_sin if isinstance(full_step.rope, torch.Tensor) else full_step.rope
        return GlmLoopAttentionStep(
            rope,
            cos_sin=cos_sin,
            cos_sin_fp32=cos_sin_fp32,
            token_pos=token_pos,
            topk_offset=start,
        )

    def _pack_subring_intermediate(
        self,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        include_topk: bool,
        start: int,
        end: int,
        extra: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "hidden_states": hidden.contiguous(),
            "residual": (
                residual.contiguous()
                if residual is not None
                else torch.zeros_like(hidden)
            ),
        }
        if include_topk and self._exit_topk_buffer is not None:
            out["topk_indices"] = self._exit_topk_buffer[start:end].contiguous()
        if extra:
            for k, v in extra.items():
                out[k] = v.contiguous()
        return out

    def _forward_multi_stage_subring_pipelined(
        self,
        num_chunks: int,
        num_tokens: int,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        step: GlmLoopAttentionStep,
    ) -> torch.Tensor | IntermediateTensors:
        """Execute a 2-cycle multi-stage loop with M == R pipelined micro-chunks."""
        plan = self.pp_plan
        pp_group = get_pp_group()
        tp_group = get_tp_group()
        fwd_ctx = get_forward_context()
        orig_attn_metadata = fwd_ctx.attn_metadata
        assert isinstance(orig_attn_metadata, dict)

        ranges = split_subring_token_ranges(num_tokens, num_chunks, align=64)
        chunk_mds = [
            slice_attn_metadata_for_subring(orig_attn_metadata, s, e) for s, e in ranges
        ]
        chunk_steps = [self._make_subring_step(step, s, e) for s, e in ranges]

        logger.info_once(
            "GLM-Loop sub-ring micro-chunk pipelining active (R=%d, M=%d, T=%d)",
            plan.last_loop_rank - plan.first_loop_rank + 1,
            num_chunks,
            num_tokens,
        )

        try:
            if plan.is_first_loop_rank:
                states = [GlmLoopRegionState() for _ in range(num_chunks)]
                # Cycle 0: inject chunks 0 .. M-1 into the loop sub-ring
                for c, (s, e) in enumerate(ranges):
                    fwd_ctx.attn_metadata = chunk_mds[c]
                    h_c = hidden[s:e].contiguous()
                    r_c = None if residual is None else residual[s:e].contiguous()
                    if plan.prelude_slots:
                        h_c, r_c = self._run_slot_sequence(
                            plan.prelude_slots,
                            h_c,
                            r_c,
                            chunk_steps[c],
                            states[c],
                            handle_region_boundaries=False,
                        )
                    h_c = _enter_region(h_c, r_c, states[c], self.loop_damp_gates[0])
                    r_c = None
                    h_c, r_c = self._run_slot_sequence(
                        plan.cycle0_slots,
                        h_c,
                        r_c,
                        chunk_steps[c],
                        states[c],
                        handle_region_boundaries=False,
                    )
                    c0_dict = self._pack_subring_intermediate(
                        h_c,
                        r_c,
                        include_topk=plan.sends_topk,
                        start=s,
                        end=e,
                    )
                    pp_group.send_tensor_dict(
                        c0_dict, dst=plan.pp_rank + 1, all_gather_group=tp_group
                    )

                # Cycle 1: receive looped chunks from last_loop_rank and push forward
                c1_slots = plan.later_cycle_slots(1)
                for c, (s, e) in enumerate(ranges):
                    c_in = self._pp_recv_tensor_dict(
                        pp_group,
                        src=plan.last_loop_rank,
                        all_gather_group=tp_group,
                    )
                    assert c_in is not None
                    fwd_ctx.attn_metadata = chunk_mds[c]
                    h_c = c_in["hidden_states"]
                    r_c = c_in["residual"]
                    h_c = _enter_region(h_c, r_c, states[c], self.loop_damp_gates[1])
                    r_c = None
                    h_c, r_c = self._run_slot_sequence(
                        c1_slots,
                        h_c,
                        r_c,
                        chunk_steps[c],
                        None,
                        handle_region_boundaries=False,
                    )
                    assert (
                        states[c].cycle_input is not None and states[c].beta is not None
                    )
                    c1_dict = self._pack_subring_intermediate(
                        h_c,
                        r_c,
                        include_topk=False,
                        start=s,
                        end=e,
                        extra={
                            "loop_cycle_input": states[c].cycle_input,
                            "loop_beta": states[c].beta,
                        },
                    )
                    pp_group.send_tensor_dict(
                        c1_dict, dst=plan.pp_rank + 1, all_gather_group=tp_group
                    )

                # Outer Worker isend is bypassed by subring_pp_exchange.
                return IntermediateTensors(
                    {"hidden_states": hidden[:0], "residual": hidden[:0]}
                )

            if not plan.is_last_loop_rank:
                # Interior loop rank: stream Cycle 0 then Cycle 1 chunk-by-chunk
                for c, (s, e) in enumerate(ranges):
                    c_in = pp_group.recv_tensor_dict(
                        src=plan.pp_rank - 1, all_gather_group=tp_group
                    )
                    assert c_in is not None
                    if plan.recvs_topk and self._entry_topk_buffer is not None:
                        self._entry_topk_buffer[s:e].copy_(c_in["topk_indices"])
                    fwd_ctx.attn_metadata = chunk_mds[c]
                    h_c, r_c = self._run_slot_sequence(
                        plan.cycle0_slots,
                        c_in["hidden_states"],
                        c_in["residual"],
                        chunk_steps[c],
                        None,
                        handle_region_boundaries=False,
                    )
                    c0_dict = self._pack_subring_intermediate(
                        h_c,
                        r_c,
                        include_topk=plan.sends_topk,
                        start=s,
                        end=e,
                    )
                    pp_group.send_tensor_dict(
                        c0_dict, dst=plan.pp_rank + 1, all_gather_group=tp_group
                    )

                c1_slots = plan.later_cycle_slots(1)
                for c, (s, e) in enumerate(ranges):
                    c_in = pp_group.recv_tensor_dict(
                        src=plan.pp_rank - 1, all_gather_group=tp_group
                    )
                    assert c_in is not None
                    fwd_ctx.attn_metadata = chunk_mds[c]
                    h_c, r_c = self._run_slot_sequence(
                        c1_slots,
                        c_in["hidden_states"],
                        c_in["residual"],
                        chunk_steps[c],
                        None,
                        handle_region_boundaries=False,
                    )
                    c1_dict = self._pack_subring_intermediate(
                        h_c,
                        r_c,
                        include_topk=False,
                        start=s,
                        end=e,
                        extra={
                            "loop_cycle_input": c_in["loop_cycle_input"],
                            "loop_beta": c_in["loop_beta"],
                        },
                    )
                    pp_group.send_tensor_dict(
                        c1_dict, dst=plan.pp_rank + 1, all_gather_group=tp_group
                    )

                return IntermediateTensors(
                    {"hidden_states": hidden[:0], "residual": hidden[:0]}
                )

            # last_loop_rank: buffer previous Cycle-0 output and send immediately
            # after receiving the next chunk to break the synchronous ring cycle.
            pending_loopback: dict[str, torch.Tensor] | None = None
            for c, (s, e) in enumerate(ranges):
                c_in = pp_group.recv_tensor_dict(
                    src=plan.pp_rank - 1, all_gather_group=tp_group
                )
                assert c_in is not None
                if pending_loopback is not None:
                    self._pp_send_tensor_dict(
                        pp_group,
                        pending_loopback,
                        dst=plan.first_loop_rank,
                        all_gather_group=tp_group,
                    )
                    pending_loopback = None
                if plan.recvs_topk and self._entry_topk_buffer is not None:
                    self._entry_topk_buffer[s:e].copy_(c_in["topk_indices"])
                fwd_ctx.attn_metadata = chunk_mds[c]
                h_c, r_c = self._run_slot_sequence(
                    plan.cycle0_slots,
                    c_in["hidden_states"],
                    c_in["residual"],
                    chunk_steps[c],
                    None,
                    handle_region_boundaries=False,
                )
                pending_loopback = self._pack_subring_intermediate(
                    h_c,
                    r_c,
                    include_topk=False,
                    start=s,
                    end=e,
                )

            c1_slots = plan.later_cycle_slots(1)
            out_h = torch.empty(
                (num_tokens, hidden.shape[1]), dtype=hidden.dtype, device=hidden.device
            )
            out_r = torch.zeros_like(out_h)
            for c, (s, e) in enumerate(ranges):
                c_in = pp_group.recv_tensor_dict(
                    src=plan.pp_rank - 1, all_gather_group=tp_group
                )
                assert c_in is not None
                if pending_loopback is not None:
                    self._pp_send_tensor_dict(
                        pp_group,
                        pending_loopback,
                        dst=plan.first_loop_rank,
                        all_gather_group=tp_group,
                    )
                    pending_loopback = None
                fwd_ctx.attn_metadata = chunk_mds[c]
                h_c, r_c = self._run_slot_sequence(
                    c1_slots,
                    c_in["hidden_states"],
                    c_in["residual"],
                    chunk_steps[c],
                    None,
                    handle_region_boundaries=False,
                )
                exit_state = GlmLoopRegionState(
                    cycle_input=c_in["loop_cycle_input"],
                    beta=c_in["loop_beta"],
                )
                h_c = _enter_region(h_c, r_c, exit_state, None)
                r_c = None
                if plan.coda_slots:
                    h_c, r_c = self._run_slot_sequence(
                        plan.coda_slots,
                        h_c,
                        r_c,
                        chunk_steps[c],
                        None,
                        handle_region_boundaries=False,
                    )
                out_h[s:e].copy_(h_c)
                if r_c is not None:
                    out_r[s:e].copy_(r_c)

            if plan.is_last_rank:
                out = (
                    self.norm(out_h, out_r)[0] if plan.coda_slots else self.norm(out_h)
                )
                return out
            return IntermediateTensors(
                self._pack_intermediate(
                    out_h,
                    out_r,
                    include_topk=plan.sends_topk,
                    num_tokens=num_tokens,
                )
            )
        finally:
            fwd_ctx.attn_metadata = orig_attn_metadata

    def _forward_pp2_1f1b(
        self,
        subring_chunks: int,
        num_tokens: int,
        hidden: torch.Tensor,
        step: GlmLoopAttentionStep,
    ) -> torch.Tensor | IntermediateTensors:
        """2-stage Looped-PP K-microbatch 1F1B schedule (DP >= 1).

        Overlaps S0 (prelude + cycle-0 first half, e.g. 38L) against S1
        (cycle-0 second half + cycle-1 second half + coda, e.g. 40L) with
        full-duplex ``batch_isend_irecv`` packed state transfers, while keeping
        all DP ranks in exact lockstep by resolving ``K`` from shared
        ``dp_metadata`` and swapping both ``attn_metadata`` and ``dp_metadata``
        per microbatch.
        """
        plan = self.pp_plan
        pp_group = get_pp_group()
        pg = pp_group.device_group
        peer = pp_group.ranks[1 - plan.pp_rank]
        fwd_ctx = get_forward_context()
        orig_attn_metadata = fwd_ctx.attn_metadata
        orig_dp_metadata = fwd_ctx.dp_metadata
        assert orig_attn_metadata is None or isinstance(orig_attn_metadata, dict)

        c1a_slots = plan.prelude_slots + plan.cycle0_slots
        c1b_slots = plan.cycle0_slots
        c2a_slots = plan.later_cycle_slots(1)
        c2b_slots = plan.later_cycle_slots(1) + plan.coda_slots

        if orig_dp_metadata is not None:
            raw_dp = orig_dp_metadata.num_tokens_across_dp_cpu
            dp_sizes = (
                raw_dp.tolist() if isinstance(raw_dp, torch.Tensor) else list(raw_dp)
            )
            cfg_k = normalize_pp2_1f1b_cfg_chunks()
            k = resolve_dp_1f1b_chunks(
                dp_sizes,
                cfg_k,
                int(ilu_envs.VLLM_ILU_GLM_LOOP_SUBRING_MIN_TOKENS),
                is_capturing=hidden.is_cuda
                and torch.cuda.is_current_stream_capturing(),
            )
        else:
            dp_sizes = [num_tokens]
            k = max(1, subring_chunks)

        bounds = split_dp_microbatch_ranges(num_tokens, k, align=64)
        all_dp_bounds = [
            split_dp_microbatch_ranges(int(n), k, align=64) for n in dp_sizes
        ]
        chunk_dp_mds = [
            orig_dp_metadata
            if (orig_dp_metadata is None or k == 1)
            else make_subring_dp_metadata(
                orig_dp_metadata,
                [b_dp[m][1] - b_dp[m][0] for b_dp in all_dp_bounds],
            )
            for m in range(k)
        ]
        chunk_mds = [
            None
            if orig_attn_metadata is None
            else (
                orig_attn_metadata
                if k == 1
                else slice_attn_metadata_for_subring(orig_attn_metadata, a, b)
            )
            for a, b in bounds
        ]
        chunk_steps = [
            step if k == 1 else self._make_subring_step(step, a, b) for a, b in bounds
        ]

        h_dim = self.config.hidden_size
        state_cols = 3 * h_dim + 1
        dtype = hidden.dtype
        device = hidden.device

        def _len(idx: int) -> int:
            return bounds[idx][1] - bounds[idx][0]

        def _send_cross_topk(m_idx: int) -> None:
            if not plan.sends_topk or self._exit_topk_buffer is None:
                return
            a, b = bounds[m_idx]
            if b > a:
                pp2_send_tensor(self._exit_topk_buffer[a:b], peer, pg)

        def _recv_cross_topk(m_idx: int) -> None:
            if not plan.recvs_topk or self._entry_topk_buffer is None:
                return
            a, b = bounds[m_idx]
            if b > a:
                rx = pp2_recv_tensor(
                    (b - a, self.config.index_topk), torch.int32, device, peer, pg
                )
                self._entry_topk_buffer[a:b].copy_(rx)

        def _bind_mb(m_idx: int) -> None:
            fwd_ctx.attn_metadata = chunk_mds[m_idx]
            if orig_dp_metadata is not None:
                fwd_ctx.dp_metadata = chunk_dp_mds[m_idx]

        def _run_s0_c1a(m_idx: int) -> torch.Tensor:
            a, b = bounds[m_idx]
            _bind_mb(m_idx)
            st = GlmLoopRegionState()
            h_out, r_out = self._run_slot_sequence(
                c1a_slots,
                hidden[a:b].contiguous(),
                None,
                chunk_steps[m_idx],
                st,
                handle_region_boundaries=True,
            )
            return pp2_pack_state(h_out, r_out, st.cycle_input, st.beta)

        def _run_s0_c2a(m_idx: int, rx_packed: torch.Tensor) -> torch.Tensor:
            _bind_mb(m_idx)
            h_in, r_in, ci, bt = pp2_unpack_state(rx_packed, h_dim)
            st = GlmLoopRegionState(cycle_input=ci, beta=bt)
            h_out, r_out = self._run_slot_sequence(
                c2a_slots,
                h_in,
                r_in,
                chunk_steps[m_idx],
                st,
                handle_region_boundaries=True,
            )
            return pp2_pack_state(h_out, r_out, st.cycle_input, st.beta)

        def _run_s1_c1b(m_idx: int, rx_packed: torch.Tensor) -> torch.Tensor:
            _bind_mb(m_idx)
            h_in, r_in, ci, bt = pp2_unpack_state(rx_packed, h_dim)
            st = GlmLoopRegionState(cycle_input=ci, beta=bt)
            h_out, r_out = self._run_slot_sequence(
                c1b_slots,
                h_in,
                r_in,
                chunk_steps[m_idx],
                st,
                handle_region_boundaries=False,
            )
            return pp2_pack_state(h_out, r_out, st.cycle_input, st.beta)

        out_full = (
            torch.empty((num_tokens, h_dim), dtype=dtype, device=device)
            if plan.pp_rank == 1
            else None
        )

        def _run_s1_c2b(m_idx: int, rx_packed: torch.Tensor) -> None:
            assert out_full is not None
            a, b = bounds[m_idx]
            _bind_mb(m_idx)
            h_in, r_in, ci, bt = pp2_unpack_state(rx_packed, h_dim)
            st = GlmLoopRegionState(cycle_input=ci, beta=bt)
            h_out, r_out = self._run_slot_sequence(
                c2b_slots,
                h_in,
                r_in,
                chunk_steps[m_idx],
                st,
                handle_region_boundaries=True,
            )
            if b > a:
                if self.layout.first_coda_slot == self.layout.effective_layers:
                    h_out = _enter_region(h_out, r_out, st, None)
                    out_full[a:b].copy_(self.norm(h_out))
                elif r_out is None:
                    out_full[a:b].copy_(self.norm(h_out))
                else:
                    out_full[a:b].copy_(self.norm(h_out, r_out)[0])

        logger.info_once(
            "GLM-Loop 2-stage Looped-PP 1F1B active (pp_rank=%d, K=%d, dp_size=%d)",
            plan.pp_rank,
            k,
            len(dp_sizes),
        )
        try:
            if k == 1:
                n0 = _len(0)
                if plan.pp_rank == 0:
                    tx0 = _run_s0_c1a(0)
                    pp2_send_tensor(tx0, peer, pg)
                    _send_cross_topk(0)
                    rx0 = pp2_recv_tensor((n0, state_cols), dtype, device, peer, pg)
                    tx1 = _run_s0_c2a(0, rx0)
                    pp2_send_tensor(tx1, peer, pg)
                    _send_cross_topk(0)
                else:
                    rx0 = pp2_recv_tensor((n0, state_cols), dtype, device, peer, pg)
                    _recv_cross_topk(0)
                    tx0 = _run_s1_c1b(0, rx0)
                    pp2_send_tensor(tx0, peer, pg)
                    rx1 = pp2_recv_tensor((n0, state_cols), dtype, device, peer, pg)
                    _recv_cross_topk(0)
                    _run_s1_c2b(0, rx1)
            elif plan.pp_rank == 0:
                tx = _run_s0_c1a(0)
                pp2_send_tensor(tx, peer, pg)
                _send_cross_topk(0)

                tx_c1 = _run_s0_c1a(1)
                rx_c1b = pp2_swap_tensors(tx_c1, (_len(0), state_cols), dtype, peer, pg)
                _send_cross_topk(1)

                for m in range(1, k - 1):
                    tx_c2 = _run_s0_c2a(m - 1, rx_c1b)
                    rx_c1b = pp2_swap_tensors(
                        tx_c2, (_len(m), state_cols), dtype, peer, pg
                    )
                    _send_cross_topk(m - 1)
                    tx_next = _run_s0_c1a(m + 1)
                    pp2_send_tensor(tx_next, peer, pg)
                    _send_cross_topk(m + 1)

                tx_c2_prev = _run_s0_c2a(k - 2, rx_c1b)
                rx_last = pp2_swap_tensors(
                    tx_c2_prev, (_len(k - 1), state_cols), dtype, peer, pg
                )
                _send_cross_topk(k - 2)
                tx_c2_last = _run_s0_c2a(k - 1, rx_last)
                pp2_send_tensor(tx_c2_last, peer, pg)
                _send_cross_topk(k - 1)
            else:
                rx_c1a = pp2_recv_tensor((_len(0), state_cols), dtype, device, peer, pg)
                _recv_cross_topk(0)

                tx_c1b = _run_s1_c1b(0, rx_c1a)
                rx_c1a = pp2_swap_tensors(
                    tx_c1b, (_len(1), state_cols), dtype, peer, pg
                )
                _recv_cross_topk(1)

                for m in range(1, k - 1):
                    tx_c1b = _run_s1_c1b(m, rx_c1a)
                    rx_c2a = pp2_swap_tensors(
                        tx_c1b, (_len(m - 1), state_cols), dtype, peer, pg
                    )
                    _recv_cross_topk(m - 1)
                    _run_s1_c2b(m - 1, rx_c2a)
                    rx_c1a = pp2_recv_tensor(
                        (_len(m + 1), state_cols), dtype, device, peer, pg
                    )
                    _recv_cross_topk(m + 1)

                tx_last = _run_s1_c1b(k - 1, rx_c1a)
                rx_c2_prev = pp2_swap_tensors(
                    tx_last, (_len(k - 2), state_cols), dtype, peer, pg
                )
                _recv_cross_topk(k - 2)
                _run_s1_c2b(k - 2, rx_c2_prev)
                rx_c2_last = pp2_recv_tensor(
                    (_len(k - 1), state_cols), dtype, device, peer, pg
                )
                _recv_cross_topk(k - 1)
                _run_s1_c2b(k - 1, rx_c2_last)
        finally:
            fwd_ctx.attn_metadata = orig_attn_metadata
            fwd_ctx.dp_metadata = orig_dp_metadata

        if plan.pp_rank == 0:
            return IntermediateTensors(
                {"hidden_states": hidden[:0], "residual": hidden[:0]}
            )
        assert out_full is not None
        return out_full

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        plan = self.pp_plan
        if plan.is_first_rank:
            num_tokens = (
                input_ids.shape[0] if inputs_embeds is None else inputs_embeds.shape[0]
            )
            _dev_t = input_ids if inputs_embeds is None else inputs_embeds
        else:
            assert intermediate_tensors is not None
            num_tokens = intermediate_tensors["hidden_states"].shape[0]
            _dev_t = intermediate_tensors["hidden_states"]

        if num_tokens >= 2048 and _dev_t.is_cuda:
            ensure_driver_free_vram(
                _dev_t.device,
                1024 * 1024 * 1024,
                min_cached_unused_bytes=512 * 1024 * 1024,
            )
        if plan.is_first_rank:
            hidden = (
                self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            if plan.recvs_topk and self._entry_topk_buffer is not None:
                self._entry_topk_buffer[:num_tokens].copy_(
                    intermediate_tensors["topk_indices"][:num_tokens]
                )
        step = self._make_step(positions, hidden)

        # Fast path for PP=1 and non-multi-stage-loop PP ranks.
        if not plan.in_multi_stage_loop:
            state = GlmLoopRegionState()
            hidden, residual = self._run_slot_sequence(
                plan.owned_slots,
                hidden,
                residual,
                step,
                state,
                handle_region_boundaries=True,
            )
            if not plan.is_last_rank:
                return IntermediateTensors(
                    self._pack_intermediate(
                        hidden,
                        residual,
                        include_topk=plan.sends_topk,
                        num_tokens=num_tokens,
                    )
                )
            if self.layout.first_coda_slot == self.layout.effective_layers:
                hidden = _enter_region(hidden, residual, state, None)
                out = self.norm(hidden)
            else:
                out = self.norm(hidden, residual)[0]
            return out

        # Multi-stage Looped-PP execution:
        # Cycle 0 forwards inside the loop sub-ring and loops back
        # last_loop_rank -> first_loop_rank; Cycle (cycles - 1) returns via
        # vLLM's standard Worker isend/irecv to the next rank.
        from vllm_iluvatar.v1.worker.gpu.cudagraph_utils import is_in_cudagraph_capture

        cap = BreakableCUDAGraphCapture.current()
        use_breakable_loop = (
            cap is not None
            and cap._capturing
            and (
                getattr(cap, "_ilu_loop_break_only", False)
                or (
                    is_forward_context_available()
                    and get_forward_context().cudagraph_runtime_mode
                    != CUDAGraphMode.FULL
                )
            )
        )
        is_capturing_no_break = not use_breakable_loop and is_in_cudagraph_capture()
        fwd_ctx = get_forward_context() if is_forward_context_available() else None
        is_dummy = (
            fwd_ctx is None or fwd_ctx.attn_metadata is None or is_capturing_no_break
        )
        subring_chunks = current_loop_subring_chunks()
        dp_1f1b_active = (
            self._pp2_dp_1f1b_static_ok
            and not use_breakable_loop
            and not is_capturing_no_break
            and fwd_ctx is not None
            and fwd_ctx.dp_metadata is not None
        )
        use_pp2_1f1b = dp_1f1b_active or (
            plan.pp_size == 2
            and self.layout.cycles == 2
            and not is_dummy
            and not use_breakable_loop
            and subring_chunks >= 2
            and int(ilu_envs.VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS) >= 2
        )
        if use_pp2_1f1b:
            return self._forward_pp2_1f1b(subring_chunks, num_tokens, hidden, step)
        if subring_chunks >= 2 and not is_dummy and not use_breakable_loop:
            return self._forward_multi_stage_subring_pipelined(
                subring_chunks, num_tokens, hidden, residual, step
            )

        pp_group = None if (is_dummy or use_breakable_loop) else get_pp_group()
        tp_group = None if (is_dummy or use_breakable_loop) else get_tp_group()
        state = GlmLoopRegionState() if plan.is_first_loop_rank else None

        # Leading prelude layers on first_loop_rank (e.g., mixed PP=2 "42,36").
        if plan.prelude_slots:
            hidden, residual = self._run_slot_sequence(
                plan.prelude_slots,
                hidden,
                residual,
                step,
                state,
                handle_region_boundaries=False,
            )

        # Cycle 0
        if plan.is_first_loop_rank:
            hidden = _enter_region(hidden, residual, state, self.loop_damp_gates[0])
            residual = None
        hidden, residual = self._run_slot_sequence(
            plan.cycle0_slots,
            hidden,
            residual,
            step,
            state,
            handle_region_boundaries=False,
        )
        dst0 = plan.first_loop_rank if plan.is_last_loop_rank else (plan.pp_rank + 1)
        src_loop = (
            plan.last_loop_rank if plan.is_first_loop_rank else (plan.pp_rank - 1)
        )
        loop_cycle_input: torch.Tensor | None = None
        loop_beta: torch.Tensor | None = None

        if use_breakable_loop:
            res_c0 = residual if residual is not None else torch.zeros_like(hidden)
            hidden_in = torch.empty_like(hidden)
            residual_in = torch.empty_like(hidden)
            if not plan.is_first_loop_rank:
                lci_in = torch.empty_like(hidden)
                beta_in = torch.empty(
                    (num_tokens, 1), dtype=hidden.dtype, device=hidden.device
                )
            else:
                lci_in = None
                beta_in = None
            self._loop_send_recv_eager(
                hidden,
                res_c0,
                dst0,
                plan.sends_topk and not plan.is_last_loop_rank,
                num_tokens,
                src_loop,
                hidden_in,
                residual_in,
                lci_in,
                beta_in,
            )
            hidden = hidden_in
            residual = residual_in
            if not plan.is_first_loop_rank:
                loop_cycle_input = lci_in
                loop_beta = beta_in
        elif not is_dummy:
            assert pp_group is not None
            c0_dict = self._pack_intermediate(
                hidden,
                residual,
                include_topk=(plan.sends_topk and not plan.is_last_loop_rank),
                num_tokens=num_tokens,
            )
            self._pp_send_tensor_dict(
                pp_group, c0_dict, dst=dst0, all_gather_group=tp_group
            )

        # Later cycles 1 .. cycles - 1
        for cycle in range(1, self.layout.cycles):
            if not use_breakable_loop:
                if not is_dummy:
                    assert pp_group is not None
                    c_in = self._pp_recv_tensor_dict(
                        pp_group, src=src_loop, all_gather_group=tp_group
                    )
                    assert c_in is not None
                    hidden = c_in["hidden_states"]
                    residual = c_in["residual"]
                    if not plan.is_first_loop_rank:
                        loop_cycle_input = c_in.get("loop_cycle_input")
                        loop_beta = c_in.get("loop_beta")
                else:
                    if not plan.is_first_loop_rank:
                        loop_cycle_input = hidden
                        loop_beta = torch.zeros(
                            (num_tokens, 1), dtype=hidden.dtype, device=hidden.device
                        )

            if plan.is_first_loop_rank:
                assert state is not None
                hidden = _enter_region(
                    hidden, residual, state, self.loop_damp_gates[cycle]
                )
                residual = None
                loop_cycle_input = state.cycle_input
                loop_beta = state.beta

            hidden, residual = self._run_slot_sequence(
                plan.later_cycle_slots(cycle),
                hidden,
                residual,
                step,
                None,
                handle_region_boundaries=False,
            )

            is_final_cycle = cycle == self.layout.cycles - 1
            if not is_final_cycle:
                dst_c = (
                    plan.first_loop_rank
                    if plan.is_last_loop_rank
                    else (plan.pp_rank + 1)
                )
                if use_breakable_loop:
                    res_cc = (
                        residual if residual is not None else torch.zeros_like(hidden)
                    )
                    hidden_in = torch.empty_like(hidden)
                    residual_in = torch.empty_like(hidden)
                    if not plan.is_first_loop_rank:
                        lci_in = torch.empty_like(hidden)
                        beta_in = torch.empty(
                            (num_tokens, 1), dtype=hidden.dtype, device=hidden.device
                        )
                    else:
                        lci_in = None
                        beta_in = None
                    self._loop_send_recv_eager(
                        hidden,
                        res_cc,
                        dst_c,
                        False,
                        num_tokens,
                        src_loop,
                        hidden_in,
                        residual_in,
                        lci_in,
                        beta_in,
                    )
                    hidden = hidden_in
                    residual = residual_in
                    if not plan.is_first_loop_rank:
                        loop_cycle_input = lci_in
                        loop_beta = beta_in
                elif not is_dummy:
                    assert pp_group is not None
                    self._pp_send_tensor_dict(
                        pp_group,
                        self._pack_intermediate(
                            hidden,
                            residual,
                            include_topk=False,
                            num_tokens=num_tokens,
                        ),
                        dst=dst_c,
                        all_gather_group=tp_group,
                    )
                continue

            # Final cycle handoff to trailing coda or next rank (via Worker.execute_model).
            if plan.is_last_loop_rank:
                exit_state = GlmLoopRegionState(
                    cycle_input=loop_cycle_input, beta=loop_beta
                )
                hidden = _enter_region(hidden, residual, exit_state, None)
                residual = None
                if plan.coda_slots:
                    hidden, residual = self._run_slot_sequence(
                        plan.coda_slots,
                        hidden,
                        residual,
                        step,
                        None,
                        handle_region_boundaries=False,
                    )
                if plan.is_last_rank:
                    out = (
                        self.norm(hidden, residual)[0]
                        if plan.coda_slots
                        else self.norm(hidden)
                    )
                    return out
                return IntermediateTensors(
                    self._pack_intermediate(
                        hidden,
                        residual,
                        include_topk=plan.sends_topk,
                        num_tokens=num_tokens,
                    )
                )

            assert loop_cycle_input is not None and loop_beta is not None
            return IntermediateTensors(
                self._pack_intermediate(
                    hidden,
                    residual,
                    include_topk=False,
                    num_tokens=num_tokens,
                    extra={
                        "loop_cycle_input": loop_cycle_input,
                        "loop_beta": loop_beta,
                    },
                )
            )
        raise RuntimeError("Unreachable loop exit in GlmLoopModel.forward")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_decoder_weights(
            self,
            weights,
            self.config.n_routed_experts,
            num_redundant_experts=self.num_redundant_experts,
        )


_PACKED = {
    "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}


def load_decoder_weights(module, weights, num_experts, *, num_redundant_experts=0):
    params = dict(module.named_parameters())
    expert_mapping: dict[str, list[tuple[str, int, str]]] = {}
    for (
        param_part,
        weight_part,
        expert_id,
        shard_id,
    ) in fused_moe_make_expert_params_mapping(
        module,
        "gate_proj",
        "down_proj",
        "up_proj",
        num_experts,
        num_redundant_experts=num_redundant_experts,
    ):
        key = weight_part.removeprefix("experts.").removesuffix(".")
        expert_mapping.setdefault(key, []).append((param_part, expert_id, shard_id))
    loaded = set()

    def resolve_param(mapped: str) -> str | None:
        if mapped in params:
            return mapped
        # MXFP8 checkpoints such as ZhipuAI/GLM-5.4 store UE8M0 block scales
        # under ``weight_scale_inv`` while vLLM's MXFP8 linear/MoE contracts
        # register ``weight_scale``. Only alias when ``weight_scale_inv`` is
        # absent so block-FP8 checkpoints continue matching directly.
        if mapped.endswith("weight_scale_inv"):
            alt = mapped.removesuffix("_inv")
            if alt in params:
                return alt
        return None

    def load_expert(prefix, key, suffix, tensor):
        for param_part, expert_id, shard_id in expert_mapping[key]:
            raw_mapped = f"{prefix}.mlp.{param_part}{suffix}"
            mapped = resolve_param(raw_mapped) or raw_mapped
            param = params[mapped]
            if param.weight_loader(
                param,
                tensor,
                mapped,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=True,
            ):
                loaded.add(mapped)

    for name, value in weights:
        if name.endswith("rotary_emb.inv_freq"):
            continue
        if is_pp_missing_parameter(name, module):
            continue
        resolved = resolve_param(name)
        if resolved is not None:
            parameter = params[resolved]
            getattr(parameter, "weight_loader", default_weight_loader)(parameter, value)
            loaded.add(resolved)
            continue

        expert_prefix, sep, expert_name = name.partition(".mlp.experts.")
        if sep:
            projection, _, suffix = expert_name.partition(".")
            if projection == "gate_up_proj":
                suffix = suffix or "weight"
                param_part = expert_mapping["0.gate_proj"][0][0]
                raw_scale = f"{expert_prefix}.mlp.{param_part}{suffix}"
                scale_key = resolve_param(raw_scale) or raw_scale
                dim = getattr(params[scale_key], "shard_dim", 0)
                for expert_id, expert in enumerate(value):
                    gate, up = expert.chunk(2, dim=dim)
                    load_expert(expert_prefix, f"{expert_id}.gate_proj", suffix, gate)
                    load_expert(expert_prefix, f"{expert_id}.up_proj", suffix, up)
            elif projection == "down_proj":
                for expert_id, expert in enumerate(value):
                    load_expert(
                        expert_prefix,
                        f"{expert_id}.down_proj",
                        suffix or "weight",
                        expert,
                    )
            else:
                key, _, suffix = expert_name.rpartition(".")
                load_expert(expert_prefix, key, suffix, value)
            continue

        prefix, shard, suffix = name.rsplit(".", 2)
        for packed, source_names in _PACKED.items():
            if shard in source_names:
                raw_mapped = f"{prefix}.{packed}.{suffix}"
                mapped = resolve_param(raw_mapped) or raw_mapped
                param = params[mapped]
                param.weight_loader(param, value, source_names.index(shard))
                loaded.add(mapped)
                break
        else:
            raise KeyError(name)
    for mod_name, submodule in module.named_modules():
        invalidate = getattr(submodule, "invalidate_weight_caches", None)
        if invalidate is None:
            continue
        prefix = f"{mod_name}." if mod_name else ""
        rel_loaded = {
            n[len(prefix) :] for n in loaded if not prefix or n.startswith(prefix)
        }
        if rel_loaded:
            invalidate(rel_loaded)
    return loaded


def _compute_logits(processor, lm_head, hidden_states):
    if hidden_states.device.type == "cpu":
        return F.linear(hidden_states, lm_head.weight)[..., : processor.vocab_size]
    return processor(lm_head, hidden_states)


class GlmLoopTextMRoPE(SupportsMRoPE):
    def get_model_state_cls(self):
        from .model_state import GlmLoopModelState

        return GlmLoopModelState

    def get_mrope_input_positions(self, input_tokens, mm_features):
        return torch.arange(len(input_tokens), dtype=torch.long).expand(3, -1), 0


class GlmLoopMoEModel(MixtureOfExperts):
    def _set_moe_parameters(self, config, layers):
        self.expert_weights = []
        self.moe_layers = layers
        self.num_moe_layers = len(layers)
        self.num_expert_groups = config.n_group
        self.num_logical_experts = self.num_routed_experts = config.n_routed_experts
        self.num_shared_experts = config.n_shared_experts or 0
        experts = layers[0].routed_experts if layers else None
        self.num_physical_experts = experts.global_num_experts if experts else 0
        self.num_local_physical_experts = experts.local_num_experts if experts else 0
        self.num_redundant_experts = (
            self.num_physical_experts - self.num_logical_experts if layers else 0
        )

    def update_physical_experts_metadata(
        self, num_physical_experts, num_local_physical_experts
    ):
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.moe_layers:
            layer.routed_experts.global_num_experts = num_physical_experts
            layer.update_expert_map()


def set_glm_loop_moe_layers(model, layers):
    unique = dict.fromkeys(
        layer.mlp
        for layer in layers
        if hasattr(layer, "mlp") and isinstance(layer.mlp, GlmLoopMoE)
    )
    for mlp in unique:
        routed = getattr(mlp.experts, "routed_experts", None)
        if routed is not None:
            routed._ilu_v41_skip_sort_supported = True
    model._set_moe_parameters(model.config, [mlp.experts for mlp in unique])


class GlmLoopForCausalLM(nn.Module, SupportsPP, GlmLoopTextMRoPE, GlmLoopMoEModel):
    packed_modules_mapping = _PACKED

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        set_max_num_seqs_from_config(vllm_config)
        self.config = vllm_config.model_config.hf_text_config
        self.model = GlmLoopModel(vllm_config, maybe_prefix(prefix, "model"))
        set_glm_loop_moe_layers(self, self.model.layers)
        if self.model.pp_plan.is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size, self.config.hidden_size
            )
            self.logits_processor = LogitsProcessor(self.config.vocab_size)
        else:
            self.lm_head = PPMissingLayer()
            self.logits_processor = None
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    @property
    def uses_breakable_full_cudagraph(self) -> bool:
        return bool(self.model.pp_plan.in_multi_stage_loop)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        if self.logits_processor is None:
            return None
        return _compute_logits(self.logits_processor, self.lm_head, hidden_states)

    def process_weights_after_loading(self):
        for layer in self.model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.prepare_absorbed_weights()

    def get_expert_mapping(self):
        return fused_moe_make_expert_params_mapping(
            self,
            "gate_proj",
            "down_proj",
            "up_proj",
            self.config.n_routed_experts,
            num_redundant_experts=self.num_redundant_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remapped():
            for name, value in weights:
                name = name.replace("model.language_model.", "model.", 1)
                name = name.replace(
                    ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
                )
                name = remap_glm_loop_weight_name(name, self.model.layout)
                if name is not None:
                    yield name, value

        return AutoWeightsLoader(self).load_weights(remapped())


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model("GlmLoopForCausalLM", GlmLoopForCausalLM)
