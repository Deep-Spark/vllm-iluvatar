# SPDX-License-Identifier: Apache-2.0
"""Iluvatar OOT GLM-5.2 W4A8 model (self-contained attention).

Implements GLM-5.2 (``GlmMoeDsa`` arch = DeepSeek-V3.2: MLA + DSA lightning
indexer + fine-grained MoE) bound to the W4A8 mixed-quant scheme
(``compressed-tensors`` / ``IluQuantConfig``). The attention *algorithm* chain is fully
self-contained in :mod:`.attention` (no community
``MultiHeadLatentAttentionWrapper`` / ``MLAAttention`` / ``SparseMLAAttentionImpl``
in the runtime path), aligned with ``deepseek_v4``.

Target   : arch "IluGlmMoeDsaForCausalLM" (additive; does NOT override the
           community deepseek_v2.py).
Baseline : community deepseek_v2.py V3.2 path (structure only; kernels are ilu).
How      : ``register_model()`` points the arch at ``IluGlmMoeDsaForCausalLM``.
Scope    : GLM-5.2 W4A8 on the Iluvatar platform (MTP layer 78 skipped).

GLM-5.2 architecture (see ``config.json``):
- 78 backbone layers, ``first_k_dense_replace=3`` (layers 0-2 dense MLP,
  3-77 fine-grained MoE: 256 routed / 8 activated + 1 shared).
- MLA: ``q_lora_rank=2048``, ``kv_lora_rank=512``, ``qk_nope=192`` /
  ``qk_rope=64`` / ``v_head_dim=256``, 64 heads.
- DSA lightning indexer on ``full`` layers (``index_topk=2048``,
  ``index_topk_freq=4``, ``index_skip_topk_offset=3``).
- MoE: sigmoid scoring, ``noaux_tc`` (``e_score_correction_bias``),
  ``routed_scaling_factor=2.5``, ``norm_topk_prob=True``.
- MTP (``num_nextn_predict_layers=1``, layer 78) is skipped in this build.

W4A8 mixed quant (produced by
``my_tests/glm5.2/weight_convert/convert_glm52_to_w4a8.py``):
- routed experts -> INT4 W4A8 (``IluCompressedTensorsW4A8Int8MoEMethod``),
- shared experts / dense MLP / MLA fused_qkv_a/q_b/o_proj / indexer.wq_b ->
  INT8 W8A8 (``IluCompressedTensorsW8A8Int8``),
- kv_b_proj -> INT8 W8A16 grouped marlin (``IluGlmKVBProjW8A16Method ``: split
  into W_UK/W_UV, consumed via ``ixf_ops.marlin_w8a16``),
- indexer wk/weights_proj + norms/embed/head/gate -> BF16.

The MLA ``q_a_proj`` + ``kv_a_proj_with_mqa`` fusion is done at *load time* via
``fused_qkv_a_proj`` (``MergedColumnParallelLinear``) using the
``stacked_params_mapping`` below -- the checkpoint keeps the two source tensors
separate, so no re-conversion is needed and there is no runtime merge.
"""

from collections.abc import Callable, Iterable
from itertools import islice
from typing import cast

import torch
import torch.nn as nn
import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    ParallelConfig,
    VllmConfig,
    get_current_vllm_config_or_none,
)
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (  # noqa: E501
    Fp8LinearInput,
    supports_fp8_linear_input,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    _DECODE_EP_BACKEND,
    IluFusedMoEEP,
    decode_graph_token_capacities,
    set_max_num_seqs_from_config,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
    can_use_ixmm_fused_tp_ar_resadd_norm,
    enable_ixmm_ll_decode,
    is_target_backbone_moe_layer,
    run_ixmm_fused_tp_ar_resadd_norm_quant,
    select_ixmm_ll_decode,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
    forward as ixmm_ll_decode_forward,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
    IluW8A8Int8LinearBackend,
)
from vllm_iluvatar.models.glm_moe_dsa.attention import (
    GlmDsaTopkConvertCache,
    IluGlmMoeDsaMLAAttention,
    glm_dsa_layer_skip_topk,
    maybe_swap_fp8_indexer_weight,
)
from vllm_iluvatar.v1.attention.backends.mla.hisparse_helper import (
    make_hisparse_index_group_builder,
)

logger = init_logger(__name__)

# IntermediateTensors key carrying the DSA top-k buffer across a PP stage
# boundary whose first layer is ``shared`` (see ``IluGlmMoeDsaModel``).
_TOPK_INDICES_KEY = "topk_indices"

_FUSE_NORM_QUANT_WARNED = False


def _use_ixmm_ll_decode() -> bool:
    # This entry decision must agree on all ranks, even with no local MoE layers.
    return (
        ilu_envs.VLLM_ILU_GLM_IXMM_LL_DECODE or ilu_envs.VLLM_ILU_V41_IXMM_LL_DECODE
    ) and is_ivcore30()


def _fuse_norm_quant_enabled() -> bool:
    return envs.VLLM_ILU_FUSE_NORM_QUANT


def _residual_rms_norm_with_quant(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    *,
    return_normed: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor] | None:
    """Call ixformer fused residual/RMSNorm+INT8; None → split path.

    Honors ``VLLM_ILU_FUSE_NORM_QUANT`` (default on). Runtime failures also
    return None (fail-closed).
    """
    if not _fuse_norm_quant_enabled():
        return None
    global _FUSE_NORM_QUANT_WARNED
    try:
        import ixformer.inference.functions as ixf_ops

        return ixf_ops.residual_rmsnorm_with_quant(
            hidden_states,
            weight,
            residual=residual,
            eps=eps,
            return_normed=return_normed,
        )
    except Exception as exc:  # noqa: BLE001 — fail-closed to split path
        if not _FUSE_NORM_QUANT_WARNED:
            logger.warning(
                "IluGlm fused residual_rmsnorm_with_quant unavailable (%s); "
                "falling back to split RMSNorm",
                exc,
            )
            _FUSE_NORM_QUANT_WARNED = True
        return None


def _get_moe_router_dtype(config) -> torch.dtype | None:
    """GLM-5.2 routes in fp32 but older configs do not expose
    ``moe_router_dtype``; mirror the community special-case."""
    router_dtype = getattr(config, "moe_router_dtype", None)
    if getattr(config, "model_type", None) == "glm_moe_dsa":
        return None
    if router_dtype == "float32":
        return torch.float32
    return None


class IluGlmMoeDsaMLP(nn.Module):
    """Dense MLP (first_k_dense_replace layers) + shared-expert MLP.

    ``gate_proj`` + ``up_proj`` are fused into ``gate_up_proj``
    (MergedColumnParallelLinear); at runtime the W4A8 config dispatches
    ``mlp.gate_up_proj`` / ``mlp.down_proj`` to the W8A8 INT8 linear method.
    GLM uses plain SwiGLU (silu) with no ``swiglu_limit``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        fuse_act_quant: bool = False,
        fuse_act_quant_fp8: bool = False,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported."
            )
        self.act_fn = SiluAndMul()
        scheme = getattr(self.down_proj, "scheme", None)
        fuse_activation = envs.VLLM_ILU_FUSE_ACT_QUANT
        self.fuse_act_quant = (
            fuse_activation
            and fuse_act_quant
            and isinstance(scheme, IluW8A8Int8LinearBackend)
            and not scheme.is_static_input_scheme
            and scheme.input_symmetric
        )
        self.fuse_act_quant_fp8 = (
            fuse_activation
            and fuse_act_quant_fp8
            and supports_fp8_linear_input(self.down_proj)
            and self.down_proj.input_is_parallel
        )

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        if self.fuse_act_quant:
            import ixformer.inference.functions as ixf_ops

            x_q, x_s = ixf_ops.silu_and_mul_quant(gate_up)
            # The W8A8 tuple bypasses down_proj's standalone input quantizer.
            x = (x_q, x_s, gate_up.dtype)
        elif (
            self.fuse_act_quant_fp8
            and gate_up.ndim == 2
            and gate_up.is_contiguous()
            and gate_up.dtype == torch.bfloat16
            and gate_up.shape[0] > 0
            and gate_up.shape[1] % 16 == 0
        ):
            import ixformer.inference.functions as ixf_ops

            x = Fp8LinearInput(
                *ixf_ops.activation_dynamic_scaled_fp8(gate_up, act_type="swiglu")
            )
        else:
            x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class IluGlmMoeDsaMoE(nn.Module, IluFusedMoEEP):
    """Fine-grained MoE (256 routed / 8 activated + 1 shared) for GLM-5.2.

    sigmoid scoring + ``noaux_tc`` correction bias + grouped top-k (n_group=1).
    ``routed_scaling_factor=2.5`` flows to ``FusedMoE`` and is applied on the
    output side (``_ilu_output_scale`` via ``moe_output_reduce_sum`` for the
    W4A8 kernel; ``apply_routed_scale_to_output=True`` so the router does not
    also scale). GLM has no ``swiglu_limit`` so it is deliberately not set.
    """

    # Only the target decoder enables this after validating its graph sizes.
    _ixmm_ll_decode_enabled = False

    def __init__(
        self,
        config,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self._ll_shared_dispatch_overlap_enabled = (
            envs.VLLM_ILU_GLM_LL_SHARED_DISPATCH_OVERLAP
        )
        self.prefix = prefix
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts

        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. Only silu supported."
            )

        self.router_dtype = _get_moe_router_dtype(config)
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=self.router_dtype,
            prefix=f"{prefix}.gate",
        )
        # Opt in to the measured BF16 small-batch gate path. Gate shape is
        # insufficient to identify GLM-5.2 because another model may share
        # the same [num_experts, hidden_size] dimensions.
        self.gate.use_bf16_small_batch_gate = True
        if getattr(config, "topk_method", None) == "noaux_tc":
            bias_dtype = torch.float32 if is_ivcore30() else None
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=bias_dtype)
            )
        else:
            self.gate.e_score_correction_bias = None

        if config.n_shared_experts is None:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts
            self.shared_experts = IluGlmMoeDsaMLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                fuse_act_quant=True,
                fuse_act_quant_fp8=True,
            )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            use_grouped_topk=True,
            num_expert_group=getattr(config, "n_group", 1),
            topk_group=getattr(config, "topk_group", 1),
            prefix=f"{prefix}.experts",
            scoring_func=getattr(config, "scoring_func", "sigmoid"),
            routed_scaling_factor=self.routed_scaling_factor,
            # aiter applies routed_scaling_factor internally; on Iluvatar aiter
            # is off, so we apply it on the output side.
            apply_routed_scale_to_output=not rocm_aiter_ops.is_fused_moe_enabled(),
            e_score_correction_bias=self.gate.e_score_correction_bias,
            router_logits_dtype=self.gate.out_dtype,
        )
        self.init_ep()
        routed_experts = getattr(self.experts, "routed_experts", None)
        vllm_config = get_current_vllm_config_or_none()
        if routed_experts is not None and vllm_config is not None:
            moe_cfg = self.experts.moe_config
            if (
                _use_ixmm_ll_decode()
                and self._should_use_forward_dp_ep()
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
                and self.shared_experts is not None
            ):
                caps = set(decode_graph_token_capacities(vllm_config, self.tp_size))
                spec_cfg = getattr(vllm_config, "speculative_config", None)
                if (
                    caps
                    and spec_cfg is not None
                    and not getattr(spec_cfg, "enforce_eager", False)
                ):
                    from vllm_iluvatar.model_executor.layers.fused_moe.prepare_finalize.ilu_deepep_ll import (  # noqa: E501
                        VLLM_ILU_DEEPEP_USE_SCATTER,
                        VLLM_ILU_LL_FUSED_AG_AR,
                    )

                    shards = (
                        self.tp_size
                        if VLLM_ILU_DEEPEP_USE_SCATTER or VLLM_ILU_LL_FUSED_AG_AR
                        else 1
                    )
                    max_seqs = int(vllm_config.scheduler_config.max_num_seqs)
                    draft_sizes = {
                        int(n)
                        for n in (
                            vllm_config.compilation_config.cudagraph_capture_sizes or ()
                        )
                        if 0 < int(n) <= max_seqs
                    }
                    draft_sizes.add(max_seqs)
                    draft_sizes.add(1)
                    caps.update((n + shards - 1) // shards for n in draft_sizes)
                if caps:
                    enable_ixmm_ll_decode(routed_experts, sorted(caps))

    def forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        # Tuple is fused-norm-quant (int8, scales, bf16). Router/dispatch stay
        # on BF16; shared gate_up can take the already-quantized view.
        shared_gate_up_input = None
        if isinstance(hidden_states, tuple):
            if len(hidden_states) != 3:
                raise ValueError(
                    "MoE fused-norm-quant input must be "
                    "(int8, scales, bf16_normed), "
                    f"got len={len(hidden_states)}"
                )
            q, scales, normed = hidden_states
            org_shape = normed.shape
            router_in = normed.view(-1, org_shape[-1])
            q = q.view(-1, q.shape[-1]) if q.ndim >= 2 else q
            scales = scales.view(-1, scales.shape[-1]) if scales.ndim >= 2 else scales
            shared_gate_up_input = (q, scales, normed.dtype)
        else:
            org_shape = hidden_states.shape
            router_in = hidden_states.view(-1, org_shape[-1])

        if self._ixmm_ll_decode_enabled:
            ixmm = select_ixmm_ll_decode(self, router_in, router_in.shape[0])
            if ixmm is not None:
                state, capacity = ixmm
                runner = self.experts
                runner.routed_experts._ensure_moe_quant_config_init()
                fused_route = (
                    runner._try_fused_router_gate_topk(
                        router_in, topk_indices_dtype=torch.int32
                    )
                    if hasattr(runner, "_try_fused_router_gate_topk")
                    else None
                )
                if fused_route is not None:
                    topk_weights, topk_ids = fused_route
                else:
                    router_logits, _ = (
                        runner.gate(router_in)
                        if runner.gate is not None
                        else self.gate(router_in)
                    )
                    topk_weights, topk_ids = runner.router.select_experts(
                        hidden_states=router_in,
                        router_logits=router_logits,
                        topk_indices_dtype=torch.int32,
                    )
                shared_layer_input = (
                    shared_gate_up_input
                    if shared_gate_up_input is not None
                    else router_in
                )
                dispatch_quant_input = None
                if shared_gate_up_input is not None:
                    q_full, s_full, _ = shared_gate_up_input
                    s_1d = s_full.reshape(-1)
                    dispatch_quant_input = (
                        q_full if q_full.is_contiguous() else q_full.contiguous(),
                        s_1d if s_1d.is_contiguous() else s_1d.contiguous(),
                    )
                return ixmm_ll_decode_forward(
                    state,
                    capacity,
                    router_in,
                    topk_ids,
                    topk_weights,
                    runner.shared_experts._layer,
                    shared_layer_input,
                    state.compute.output_scale,
                    None,
                    get_tp_group(),
                    use_fused_ag_ar=False,
                    dispatch_quant_input=dispatch_quant_input,
                ).view(org_shape)

        if self._use_decode_ep_override():
            return self.forward_dp_ep(
                router_in,
                shared_gate_up_input=shared_gate_up_input,
            ).view(org_shape)

        if shared_gate_up_input is not None:
            experts_in = (q, scales, router_in)
        else:
            experts_in = router_in

        # Adapted to vLLM v0.31.0 (db9527a468): the runner always holds the gate (it was
        # constructed via ``FusedMoEFactory(gate=self.gate, ...)``), so it
        # computes ``router_logits`` internally. ``router_logits=router_in``
        # is the community ``_forward_fused_moe`` placeholder convention (the
        # runner overwrites it with ``self.gate(hidden_states)``); the
        # ``is_internal_router`` branch was dropped in the community.
        final_hidden_states = self.experts(
            hidden_states=experts_in, router_logits=router_in
        )
        return final_hidden_states.view(org_shape)


class IluGlmMoeDsaDecoderLayer(nn.Module):
    # Swapped by the FP8 variant (``fp8_model.py``) to avoid duplicating
    # ``__init__``; W4A8 behaviour is unchanged.
    mla_attention_cls: type[IluGlmMoeDsaMLAAttention] = IluGlmMoeDsaMLAAttention

    # Only consumers accepting the INT8 triple can use the base norm path.
    fuse_norm_quant_int8: bool = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None = None,
        topk_convert_cache: GlmDsaTopkConvertCache | None = None,
        index_group_builder: SparseMLAIndexGroupBuilder | None = None,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        layer_idx = int(prefix.split(sep=".")[-1])
        self.layer_idx = layer_idx

        self.self_attn = self.mla_attention_cls(
            vllm_config=vllm_config,
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            topk_convert_cache=topk_convert_cache,
            index_group_builder=index_group_builder,
        )

        is_moe_layer = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
        )
        self.is_moe_layer = is_moe_layer
        if is_moe_layer:
            self.mlp = IluGlmMoeDsaMoE(
                config=config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
            if (
                ilu_envs.VLLM_ILU_GLM_IXMM_LL_DECODE
                and is_ivcore30()
                and parallel_config.enable_expert_parallel
                and parallel_config.data_parallel_size > 1
                and self.mlp.tp_size == 1
                and self.mlp.experts.moe_config.ep_size in (2, 4, 8, 16)
                and self.mlp.experts.moe_config.pcp_size == 1
                and parallel_config.expert_placement_strategy == "linear"
                and not parallel_config.use_ubatching
                and not parallel_config.enable_eplb
                and is_target_backbone_moe_layer(prefix, config)
                and self.mlp.shared_experts is not None
            ):
                # Legacy GLM-only direct IXMM LL entry (without DECODE_EP_BACKEND
                # override). VLLM_ILU_V41_IXMM_LL_DECODE routes through
                # forward_dp_ep_deep_ep, which shares runtime.router_workspace.
                ll_caps = decode_graph_token_capacities(vllm_config, self.mlp.tp_size)
                max_ll_tokens = ilu_envs.VLLM_ILU_GLM_IXMM_LL_MAX_TOKENS
                if max_ll_tokens > 0:
                    ll_caps = tuple(c for c in ll_caps if c <= max_ll_tokens)
                if ll_caps:
                    if not getattr(
                        self.mlp.experts.routed_experts,
                        "_ilu_ixmm_ll_capacities",
                        (),
                    ):
                        enable_ixmm_ll_decode(self.mlp.experts.routed_experts, ll_caps)
                    self.mlp._ixmm_ll_decode_enabled = True
        else:
            self.mlp = IluGlmMoeDsaMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                fuse_act_quant_fp8=True,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        o_proj = getattr(self.self_attn, "o_proj", None)
        self._o_proj_fusable = bool(
            o_proj is not None
            and getattr(o_proj, "input_is_parallel", False)
            and getattr(o_proj, "reduce_results", False)
            and getattr(o_proj, "tp_size", 1) in (2, 4, 8)
        )

    def _pack_norm_quant_for_w8a8(
        self,
        q: torch.Tensor,
        scales: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
        return (q, scales, out_dtype)

    def _pack_norm_quant_for_moe(
        self,
        q: torch.Tensor,
        scales: torch.Tensor,
        normed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (q, scales, normed)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Norm+INT8 fusion gated by VLLM_ILU_FUSE_NORM_QUANT (default on);
        # fail-closed to split when disabled or when the ixformer op fails.

        # --- input layernorm (+ fused INT8 for attn W8A8) ---
        # Always return_normed so indexer can consume BF16 while W8A8 gemm
        # uses the int8 tuple (unpacked in attention.forward).
        fused = (
            _residual_rms_norm_with_quant(
                hidden_states,
                residual,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
                return_normed=True,
            )
            if self.fuse_norm_quant_int8
            else None
        )

        if fused is not None:
            q, normed, residual, scales = fused
            assert normed is not None
            # (int8, scales, bf16_normed) — attn unpacks for W8A8 vs indexer
            hidden_states = self._pack_norm_quant_for_moe(q, scales, normed)
        elif residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        use_fused_ar_norm = (
            getattr(self, "_o_proj_fusable", False)
            and self.fuse_norm_quant_int8
            and residual is not None
            and residual.dtype == torch.bfloat16
            and residual.ndim == 2
            and can_use_ixmm_fused_tp_ar_resadd_norm(
                residual.shape[0], residual.shape[1], device=residual.device
            )
        )

        if use_fused_ar_norm:
            hidden_states = self.self_attn(
                positions,
                hidden_states,
                skip_o_proj_allreduce=True,
            )
        else:
            hidden_states = self.self_attn(positions, hidden_states)

        # --- post-attn layernorm (+ fused INT8 for dense/MoE) ---
        out_dtype = residual.dtype
        if use_fused_ar_norm:
            logger.info_once(
                "GLM-5.3: using IXMM fused TP AR+ResAdd+RMSNorm+INT8 "
                "on post_attention_layernorm (T=%d, H=%d)",
                residual.shape[0],
                residual.shape[1],
            )
            fused = run_ixmm_fused_tp_ar_resadd_norm_quant(
                hidden_states,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
                return_normed=self.is_moe_layer,
            )
        else:
            fused = (
                _residual_rms_norm_with_quant(
                    hidden_states,
                    residual,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                    return_normed=self.is_moe_layer,
                )
                if self.fuse_norm_quant_int8
                else None
            )

        if fused is not None:
            q, normed, residual, scales = fused
            if self.is_moe_layer:
                assert normed is not None
                hidden_states = self._pack_norm_quant_for_moe(q, scales, normed)
            else:
                hidden_states = self._pack_norm_quant_for_w8a8(q, scales, out_dtype)
        else:
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )

        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class IluGlmMoeDsaModel(nn.Module):
    fall_back_to_pt_during_load = False

    # Swapped by the FP8 variant (``fp8_model.py``).
    decoder_layer_cls: type[IluGlmMoeDsaDecoderLayer] = IluGlmMoeDsaDecoderLayer

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.device = current_platform.device_type
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size

        # GLM-5.2 is always sparse (V3.2 DSA indexer): the shared top-k buffer
        # is written by ``full`` layers and reused by ``skip_topk`` layers.
        self.topk_indices_buffer = torch.full(
            (vllm_config.scheduler_config.max_num_batched_tokens, config.index_topk),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.topk_convert_cache = (
            GlmDsaTopkConvertCache()
            if envs.VLLM_ILU_GLM_DSA_TOPK_CONVERT_CACHE
            else None
        )
        # Index groups allocate per-group GPU workspace + side stream; only
        # needed when HiSparse is enabled.
        index_group_builder = make_hisparse_index_group_builder(
            vllm_config, self.topk_indices_buffer
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                self.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: self.decoder_layer_cls(
                vllm_config=vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                topk_convert_cache=self.topk_convert_cache,
                index_group_builder=index_group_builder,
            ),
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        # ``topk_indices_buffer`` is PP-rank local while the ``full``/``shared``
        # split is global: a stage starting on a ``shared`` layer would read
        # stale contents of its own buffer. Carry it across exactly those
        # boundaries; a partition starting every stage on ``full`` sends nothing.
        self.recv_topk = not get_pp_group().is_first_rank and glm_dsa_layer_skip_topk(
            config, self.start_layer
        )
        self.send_topk = not get_pp_group().is_last_rank and glm_dsa_layer_skip_topk(
            config, self.end_layer
        )

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        tensors = {
            key: torch.zeros((batch_size, self.hidden_size), dtype=dtype, device=device)
            for key in ("hidden_states", "residual")
        }
        if self.recv_topk:
            tensors[_TOPK_INDICES_KEY] = torch.zeros(
                (batch_size, self.config.index_topk),
                dtype=torch.int32,
                device=device,
            )
        return IntermediateTensors(tensors)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
            if self.recv_topk:
                topk_indices = intermediate_tensors[_TOPK_INDICES_KEY]
                self.topk_indices_buffer[: topk_indices.shape[0]].copy_(topk_indices)
                if self.topk_convert_cache is not None:
                    self.topk_convert_cache.invalidate()

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(positions, hidden_states, residual)

        if not get_pp_group().is_last_rank:
            tensors = {"hidden_states": hidden_states, "residual": residual}
            if self.send_topk:
                num_tokens = hidden_states.shape[0]
                tensors[_TOPK_INDICES_KEY] = self.topk_indices_buffer[:num_tokens]
            return IntermediateTensors(tensors)

        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # Fused MLA q_a + kv_a: merged at load (replaces _inject_merge_qkv_a).
            ("fused_qkv_a_proj", "q_a_proj", 0),
            ("fused_qkv_a_proj", "kv_a_proj_with_mqa", 1),
            # Fused indexer wk + weights_proj (shard 0 = wk, shard 1 = weights_proj).
            ("wk_weights_proj", "wk", 0),
            ("wk_weights_proj", "weights_proj", 1),
        ]

        expert_params_mapping = self.get_expert_mapping()

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        # Only ``full`` layers build an indexer; the checkpoint ships indexer
        # weights only for those (plus the skipped MTP layer), but guard
        # defensively by dropping indexer weights whose layer has none built.
        indexer_present_prefixes = {
            n.rsplit(".indexer.", 1)[0] for n in params_dict if ".indexer." in n
        }
        use_fp8_indexer = any(
            getattr(getattr(m, "indexer", None), "use_fp8_indexer", False)
            for m in self.modules()
        )
        index_head_dim = getattr(self.config, "index_head_dim", 128)

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            if ".indexer." in name and (
                name.rsplit(".indexer.", 1)[0] not in indexer_present_prefixes
            ):
                # This layer has no indexer built; drop its checkpoint weights.
                continue

            if use_fp8_indexer and ".indexer." in name:
                loaded_weight = maybe_swap_fp8_indexer_weight(
                    name, loaded_weight, head_dim=index_head_dim
                )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # Skip experts (handled below via expert_params_mapping) so we
                # don't mangle ``mlp.experts.N.gate_proj`` into gate_up_proj.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                if name_mapped.endswith(".bias") and name_mapped not in params_dict:
                    continue
                if is_pp_missing_parameter(name_mapped, self):
                    continue
                param = params_dict[name_mapped]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name_mapped)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    is_expert_weight = True
                    name_mapped = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    param = params_dict[name_mapped]
                    weight_loader = cast(Callable[..., bool], param.weight_loader)
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                        break
                else:
                    if is_expert_weight:
                        continue
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)

        return loaded_params


class IluGlmMoeDsaForCausalLM(nn.Module, SupportsPP):
    """Top-level causal-LM for ilu GLM-5.2 W4A8 (GlmMoeDsa arch)."""

    model_cls = IluGlmMoeDsaModel
    use_ixmm_ll_decode = staticmethod(_use_ixmm_ll_decode)
    prepare_draft_model_ixmm_ll_decode = True

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }

    # MTP (layer 78) is dropped via ``hf_to_vllm_mapper`` (maps to None) and
    # excluded from the strict missing-param check below. vLLM v0.31.0 (db9527a468) removed
    # AutoWeightsLoader.skip_substrs, so the drop is done through the mapper
    # (matching the community deepseek_v4 pattern).
    _LOAD_SKIP_SUBSTRS: tuple[str, ...] = ("model.layers.78.",)
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={"model.layers.78.": None},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        set_max_num_seqs_from_config(vllm_config)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model_dtype = vllm_config.model_config.dtype

        self.model = self.model_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # vLLM v0.31.0 (db9527a468) removed AutoWeightsLoader.skip_substrs; ``model.layers.78.*``
        # (MTP) is dropped by ``hf_to_vllm_mapper`` (``"model.layers.78.": None``).
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

        # Strict reverse check: every nn.Parameter (except skipped MTP / PP
        # missing) must be filled from the checkpoint. vLLM's DefaultModelLoader
        # only runs this when ``model_config.quantization is None``; we must do it ourselves so a
        # missing scale / name-mapping does not silently fall back to init.
        expected: set[str] = set()
        for name, param in self.named_parameters():
            if any(s in name for s in self._LOAD_SKIP_SUBSTRS):
                continue
            if is_pp_missing_parameter(name, self):
                continue
            # Load-time quantisation derives some parameters from others rather
            # than from a checkpoint tensor (e.g. the FP4 group scales, computed
            # while a shard is converted). The quant method verifies those
            # itself; the checkpoint has nothing to map onto them.
            if getattr(param, "ilu_derived_at_load", False):
                continue
            expected.add(name)

        missing = expected - loaded
        if missing:
            preview = sorted(missing)[:20]
            raise ValueError(
                f"[IluGlmMoeDsaForCausalLM.load_weights] "
                f"{len(missing)} parameter(s) were not initialized from the "
                f"checkpoint. Showing up to 20:\n  " + "\n  ".join(preview)
            )

        # NOTE: the absorbed MLA up-proj (kv_b_proj -> W_UK/W_UV marlin) is now
        # built deterministically by ``IluGlmKVBProjW8A16Method .process_weights_after_loading``,
        # invoked by the loader's ``utils.process_weights_after_loading`` pass
        # (kv_b_proj is a Linear with a quant_method). No explicit early call
        # here -- and no BF16 absorb fallback.

        n_routed = sum(1 for n in loaded if ".experts." in n and "shared" not in n)
        n_shared = sum(1 for n in loaded if ".shared_experts." in n)
        n_other = len(loaded) - n_routed - n_shared
        logger.info(
            "[IluGlmMoeDsaForCausalLM.load_weights] loaded total=%d "
            "(routed_experts=%d, shared_experts=%d, other=%d)",
            len(loaded),
            n_routed,
            n_shared,
            n_other,
        )
        return loaded


def register_model() -> None:
    """Register the Iluvatar GLM-5.2 W4A8 causal-LM and MTP draft archs.

    Invoked by ``vllm_iluvatar.ilu_register.apply_oot_registrations`` during
    register_general. The class paths are resolved lazily by ModelRegistry, so
    importing this module's heavy attention deps (the plugin-local
    ``vllm::ilu_glm_sparse_attn_indexer`` op) -- and ``mtp.py`` -- is deferred
    until the model is loaded.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "IluGlmMoeDsaForCausalLM",
        "vllm_iluvatar.models.glm_moe_dsa.model:IluGlmMoeDsaForCausalLM",
    )
    ModelRegistry.register_model(
        "IluGlmMoeDsaMTPModel",
        "vllm_iluvatar.models.glm_moe_dsa.mtp:IluGlmMoeDsaMTP",
    )
