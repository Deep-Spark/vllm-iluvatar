# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash (GLM5Next) on Iluvatar."""

from __future__ import annotations

import ixformer.inference.functions as ixfops
import torch
from torch import nn
from vllm import envs
from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMulWithClamp
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
from vllm.model_executor.layers.mhc import hc_contract, hc_expand
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.deepseek_v2 import _get_moe_router_dtype
from vllm.model_executor.models.glm4_1v import Glm4vDummyInputsBuilder
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.glm5next.common.model import (
    Glm5NextDecoderLayer,
    Glm5NextForCausalLM,
    Glm5NextForConditionalGeneration,
    Glm5NextMLP,
    Glm5NextModel,
    Glm5NextMoE,
)
from vllm.models.glm5next.common.multimodal import (
    Glm5NextMultiModalProcessor,
    Glm5NextProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.glm5_next import Glm5NextConfig

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
    clear_activation_prequant,
    register_activation_prequant,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    IluFusedMoEEP,
)
from vllm_iluvatar.model_executor.layers.fused_moe.router.ilu_gate_linear import (
    IluGateLinear as IluRouterGateLinear,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.linear import (
    IluFp8LinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import IluFp8Config

from . import mhc
from .attention import (
    IluGlm5NextMLAAttention,
    glm5next_index_group_builder,
    glm5next_topk_buffer_width,
    prepare_indexer_projection_weights,
)
from .kda import IluGlm5NextLinearAttention

logger = init_logger(__name__)

_GLM5_PACKED_MODULES_MAPPING = {
    "gate_up_proj": ["gate_proj", "up_proj"],
    "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
}


def _target_sequence_parallel(vllm_config: VllmConfig, *, is_mtp_layer=False):
    # The draft model keeps its existing TP layout and execution schedule.
    if is_mtp_layer:
        return False
    parallel = vllm_config.parallel_config
    return (
        vllm_config.model_config.hf_config.mhc
        and envs.VLLM_ILU_GLM5NEXT_SEQUENCE_PARALLEL
        and parallel.use_sequence_parallel_moe
        and parallel.all2all_backend == "allgather_reducescatter"
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not parallel.enable_dbo
        and not parallel.enable_eplb
        and not parallel.enable_elastic_ep
        and envs.VLLM_ILU_DECODE_EP_BACKEND != "deepep_low_latency"
    )


def _linear_consumes_fp8_prequant(linear: nn.Module | None) -> bool:
    """Whether ``linear`` reads ``register_activation_prequant`` in forward."""
    qm = getattr(linear, "quant_method", None)
    return isinstance(qm, IluFp8LinearMethod) and qm.int8_scheme is None


class IluGlm5NextMLP(Glm5NextMLP):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
        swiglu_limit: float | None = None,
    ) -> None:
        super().__init__(
            hidden_size,
            intermediate_size,
            hidden_act,
            quant_config=quant_config,
            reduce_results=reduce_results,
            is_sequence_parallel=is_sequence_parallel,
            prefix=prefix,
            swiglu_limit=swiglu_limit,
        )

        if isinstance(self.act_fn, SiluAndMulWithClamp) and hasattr(
            self.down_proj, "scheme"
        ):
            from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
                IluW8A8Int8LinearBackend,
            )

            if isinstance(self.down_proj.scheme, IluW8A8Int8LinearBackend):
                self.act_fn.enable_fuse_quant()

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class IluGateLinear(IluRouterGateLinear):
    # GLM-5.3's MoE router is a replicated, row-wise linear. Gathering the
    # hidden states across the DP/EP group before gating is mathematically
    # identical to gating then gathering (row i's logits depend only on row i),
    # so at decode-sized batches the runner may run the gate once on the
    # gathered rows: one larger GEMM plus one fewer logits collective. A model
    # whose gate is not replicated row-wise simply leaves this False. A false
    # positive would only pick a slower collective path, never a wrong result.
    gather_before_gate = True
    # Upper bound, in tokens per sequence-parallel shard, for preferring the
    # gather-before-gate path (it only wins on decode-sized batches).
    gather_before_gate_max_tokens = 32

    def forward(self, x):
        if is_ivcore30():
            return super().forward(x)
        return self._return(ixfops.linear(x, self.weight))


class IluGlm5NextMoE(Glm5NextMoE, IluFusedMoEEP):
    def __init__(
        self,
        config: Glm5NextConfig,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        apply_routed_scale_to_output: bool = False,
        is_sequence_parallel: bool = False,
    ):
        super(Glm5NextMoE, self).__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

        self.routed_scaling_factor = config.routed_scaling_factor

        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts

        self.is_sequence_parallel = is_sequence_parallel

        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. "
                "Only silu is supported for now."
            )

        self.router_dtype = _get_moe_router_dtype(config)
        self.gate = IluGateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=self.router_dtype,
            prefix=f"{prefix}.gate",
        )
        self.gate.gather_before_gate_enabled = envs.VLLM_ILU_GLM5NEXT_GATHER_BEFORE_GATE
        if config.topk_method == "noaux_tc":
            bias_dtype = torch.float32 if is_ivcore30() else torch.bfloat16
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=bias_dtype)
            )
        else:
            self.gate.e_score_correction_bias = None

        eplb_config = parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb

        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )

        swiglu_limit = config.swiglu_limit
        if config.n_shared_experts is None:
            self.shared_experts = None
        else:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts

            self.shared_experts = IluGlm5NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                is_sequence_parallel=self.is_sequence_parallel,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                swiglu_limit=swiglu_limit,
            )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_token,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.moe_renormalize,
            quant_config=quant_config,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scale_to_output=apply_routed_scale_to_output,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.is_sequence_parallel,
            n_shared_experts=None,
            router_logits_dtype=self.gate.out_dtype,
            swiglu_limit=swiglu_limit,
        )
        # Hybrid EP: prefill keeps the configured all2all backend while an
        # all-ranks-decode-only step switches to DeepEP low latency. Opt-in via
        # VLLM_ILU_DECODE_EP_BACKEND; init_ep() is a no-op without it.
        self._ll_shared_dispatch_overlap_enabled = True
        self.use_decode_ep = (
            envs.VLLM_ILU_DECODE_EP_BACKEND == "deepep_low_latency"
            and self._should_use_forward_dp_ep()
        )
        self.init_ep()

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape

        if self.is_sequence_parallel and not already_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)

        if self.use_decode_ep and self._is_all_ranks_decode_only():
            final_hidden_states = self.forward_dp_ep_deep_ep(hidden_states)
        else:
            final_hidden_states = self.experts(
                hidden_states=hidden_states, router_logits=hidden_states
            )

        if self.is_sequence_parallel and not already_sequence_parallel:
            final_hidden_states = tensor_model_parallel_all_gather(
                final_hidden_states, 0
            )
            final_hidden_states = final_hidden_states[:num_tokens]

        return final_hidden_states.view(num_tokens, hidden_dim)


class IluGlm5NextDecoderLayer(Glm5NextDecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: Glm5NextConfig,
        layer_idx: int,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        is_mtp_layer: bool = False,
        index_group_builder=None,
        **kwargs,
    ) -> None:
        super(Glm5NextDecoderLayer, self).__init__()

        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.is_moe = config.is_moe
        self.num_hidden_layers = config.num_hidden_layers
        self.rms_norm_eps = config.rms_norm_eps
        self.num_experts = config.n_routed_experts
        self.is_mtp_layer = is_mtp_layer
        self.mhc = config.mhc
        is_kda_layer = not is_mtp_layer and config.is_kda_layer(layer_idx)
        self.layer_kind = "kda" if is_kda_layer else "mla"
        self.is_sequence_parallel = _target_sequence_parallel(
            vllm_config, is_mtp_layer=is_mtp_layer
        )

        if is_kda_layer:
            self.self_attn = IluGlm5NextLinearAttention(
                config=config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            assert config.v_head_dim is not None
            assert config.kv_lora_rank is not None
            mla_quant_config = (
                quant_config if isinstance(quant_config, IluFp8Config) else None
            )
            self.self_attn = IluGlm5NextMLAAttention(
                vllm_config=vllm_config,
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=config.qk_nope_head_dim,
                qk_rope_head_dim=config.qk_rope_head_dim,
                v_head_dim=config.v_head_dim,
                q_lora_rank=config.q_lora_rank,
                kv_lora_rank=config.kv_lora_rank,
                max_position_embeddings=config.max_position_embeddings,
                cache_config=cache_config,
                quant_config=mla_quant_config,
                prefix=f"{prefix}.self_attn",
                topk_indices_buffer=topk_indices_buffer,
                index_group_builder=index_group_builder,
                skip_rope=config.mla_nope,
            )

        mlp_layer_types = config.mlp_layer_types
        mlp_type = (
            mlp_layer_types[layer_idx]
            if layer_idx < len(mlp_layer_types)
            else (mlp_layer_types[-1] if mlp_layer_types else "sparse")
        )
        if self.is_moe and self.num_experts is not None and mlp_type == "sparse":
            self.mlp = IluGlm5NextMoE(
                config=config,
                parallel_config=parallel_config,
                is_sequence_parallel=(
                    self.is_sequence_parallel
                    or (
                        is_mtp_layer
                        and _target_sequence_parallel(vllm_config, is_mtp_layer=False)
                        and is_ivcore30()
                        and isinstance(quant_config, IluFp8Config)
                    )
                ),
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = IluGlm5NextMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                is_sequence_parallel=self.is_sequence_parallel,
                prefix=f"{prefix}.mlp",
                swiglu_limit=config.swiglu_limit,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._mlp_is_moe = isinstance(self.mlp, Glm5NextMoE)
        if self.layer_kind == "mla":
            attn_consumers = (
                (self.self_attn.fused_qkv_a_proj,)
                if self.self_attn.q_lora_rank is not None
                else (self.self_attn.kv_a_proj_with_mqa, self.self_attn.q_proj)
            )
        else:
            attn_consumers = (self.self_attn.in_proj_qkvbfg_a,)
        ffn_consumer = (
            self.mlp.shared_experts.gate_up_proj
            if self._mlp_is_moe and self.mlp.shared_experts is not None
            else (None if self._mlp_is_moe else self.mlp.gate_up_proj)
        )
        self._attn_wants_fp8_pre = any(
            _linear_consumes_fp8_prequant(m) for m in attn_consumers
        )
        self._ffn_wants_fp8_pre = _linear_consumes_fp8_prequant(ffn_consumer)
        tp_size = get_tensor_model_parallel_world_size()
        self._fuse_attn_allreduce_post = (
            self.mhc
            and not is_mtp_layer
            and not envs.VLLM_ILU_GLM5NEXT_MHC_DECODE_SPLITK
            and not self.is_sequence_parallel
            and mhc.allreduce_mhc_post_supported(config, tp_size)
        )
        if (
            self.is_sequence_parallel or self._fuse_attn_allreduce_post
        ) and not is_mtp_layer:
            self.self_attn.o_proj.reduce_results = False
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        if self.mhc and not is_mtp_layer:
            self.mhc_num_residual_streams = config.mhc_num_residual_streams
            self.mhc_tau = config.mhc_tau
            self.hc_eps = config.hc_eps
            self.mhc_sinkhorn_iterations = config.mhc_sinkhorn_iterations
            self.mhc_post_mult_value = config.mhc_post_mult_value

            n = config.mhc_num_residual_streams
            d_model = n * self.hidden_size
            mix_hc = (2 + n) * n

            self.n = n

            self.hc_attn_fn = nn.Parameter(
                torch.empty(
                    mix_hc,
                    d_model,
                    dtype=(
                        torch.bfloat16
                        if envs.VLLM_ILU_GLM5NEXT_MHC_DECODE_SPLITK
                        else torch.float32
                    ),
                )
            )
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

            self.hc_ffn_fn = nn.Parameter(
                torch.empty(
                    mix_hc,
                    d_model,
                    dtype=(
                        torch.bfloat16
                        if envs.VLLM_ILU_GLM5NEXT_MHC_DECODE_SPLITK
                        else torch.float32
                    ),
                )
            )
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
            self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
            self._hc_fn_io_cache: dict[str, torch.Tensor] = {}

    def _get_hc_fn_io(
        self, name: str, hc_fn: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        if hc_fn.dtype == dtype:
            return hc_fn
        cached = self._hc_fn_io_cache.get(name)
        if cached is None or cached.dtype != dtype:
            cached = hc_fn.to(dtype).contiguous()
            self._hc_fn_io_cache[name] = cached
        return cached

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        comb: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if not self.mhc or self.is_mtp_layer:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)

            attn_output = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
            )
            hidden_states, residual = self.post_attention_layernorm(
                attn_output, residual=residual
            )
            hidden_states = self.mlp(hidden_states)
            if self.is_mtp_layer:
                return hidden_states, residual, None, None
            hidden_states = residual + hidden_states
            return hidden_states, residual, None, None

        x = hidden_states
        attn_fp8: torch.Tensor | None = None
        attn_scale: torch.Tensor | None = None
        if post is None:
            if self.layer_idx == 0:
                x = hc_expand(x, self.n)
            residual = x
            post, comb, x, attn_fp8, attn_scale = self.hc_pre(
                x,
                self._get_hc_fn_io("attn", self.hc_attn_fn, residual.dtype),
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_weight=self.input_layernorm.weight.data,
                norm_eps=self.input_layernorm.variance_epsilon,
            )
        else:
            residual, post, comb, x, attn_fp8, attn_scale = self.hc_fused_post_pre(
                x,
                residual,
                post,
                comb,
                self._get_hc_fn_io("attn", self.hc_attn_fn, residual.dtype),
                self.hc_attn_scale,
                self.hc_attn_base,
                norm_weight=self.input_layernorm.weight.data,
                norm_eps=self.input_layernorm.variance_epsilon,
                want_fp8=(not self.is_sequence_parallel) and self._attn_wants_fp8_pre,
            )

        if self.is_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]

        if attn_fp8 is not None and attn_scale is not None:
            register_activation_prequant(x, attn_fp8, attn_scale)
        try:
            x = self.self_attn(hidden_states=x, positions=positions)
        finally:
            if attn_fp8 is not None:
                clear_activation_prequant()

        if self.is_sequence_parallel:
            x = sp_reduce_scatter(x)

        residual, post, comb, x, ffn_fp8, ffn_scale = self.hc_fused_post_pre(
            x,
            residual,
            post,
            comb,
            self._get_hc_fn_io("ffn", self.hc_ffn_fn, residual.dtype),
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm_weight=self.post_attention_layernorm.weight.data,
            norm_eps=self.post_attention_layernorm.variance_epsilon,
            reduce_x=self._fuse_attn_allreduce_post,
            want_fp8=(not self.is_sequence_parallel) and self._ffn_wants_fp8_pre,
        )

        if ffn_fp8 is not None and ffn_scale is not None:
            register_activation_prequant(x, ffn_fp8, ffn_scale)
        try:
            x = (
                self.mlp(x, already_sequence_parallel=self.is_sequence_parallel)
                if self._mlp_is_moe
                else self.mlp(x)
            )
        finally:
            if ffn_fp8 is not None:
                clear_activation_prequant()

        if self.layer_idx == self.num_hidden_layers - 1:
            x = self.hc_post(x, residual, post, comb)
            x = hc_contract(x, self.n)
            return x, None, None, None

        return x, residual, post, comb

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ):
        return mhc.mhc_pre(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.mhc_post_mult_value,
            self.mhc_sinkhorn_iterations,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):
        return mhc.mhc_post(x, residual, post, comb)

    def hc_fused_post_pre(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
        *,
        reduce_x: bool = False,
        want_fp8: bool = False,
    ):
        return mhc.mhc_fused_post_pre(
            x,
            residual,
            post,
            comb,
            hc_fn,
            hc_scale,
            hc_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.mhc_post_mult_value,
            self.mhc_sinkhorn_iterations,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            reduce_x=reduce_x,
            tp_group=get_tp_group().device_group if reduce_x else None,
            want_fp8=want_fp8,
        )


class IluGlm5NextModel(Glm5NextModel, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super(Glm5NextModel, self).__init__()

        config = vllm_config.model_config.hf_config
        self.config = config

        self.vocab_size = config.vocab_size
        self.device = current_platform.device_type

        self.is_v32 = config.index_topk is not None
        if self.is_v32:
            topk_tokens = config.index_topk
            assert topk_tokens is not None
            kpool = config.index_kpool
            assert kpool is not None
            buffer_width = glm5next_topk_buffer_width(vllm_config, topk_tokens, kpool)
            topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                buffer_width,
                dtype=torch.int32,
                device=self.device,
            )
        else:
            topk_indices_buffer = None

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        index_group_builder = glm5next_index_group_builder(
            vllm_config, topk_indices_buffer
        )

        def get_layer(prefix: str):
            layer_idx = int(prefix.rsplit(".", 1)[1])
            return IluGlm5NextDecoderLayer(
                vllm_config=vllm_config,
                config=config,
                layer_idx=layer_idx,
                prefix=prefix,
                topk_indices_buffer=topk_indices_buffer,
                index_group_builder=index_group_builder,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )
        self._active_layers = self.layers[self.start_layer : self.end_layer]

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.is_sequence_parallel = _target_sequence_parallel(vllm_config)

        world_size = get_tensor_model_parallel_world_size()
        self._send_completed_mhc_residual = (
            config.mhc
            and vllm_config.parallel_config.pipeline_parallel_size > 1
            and world_size == 1
            and is_ivcore30()
        )
        assert config.num_attention_heads % world_size == 0, (
            "num_attention_heads must be divisible by world_size"
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _aux_hidden_state(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        post: torch.Tensor | None,
        comb: torch.Tensor | None,
    ) -> torch.Tensor:
        """Contract completed residual streams when the drafter requests a layer output."""
        if post is not None:
            assert residual is not None and comb is not None
            hidden_states = mhc.mhc_post(hidden_states, residual, post, comb)
        if hidden_states.ndim == 3:
            return hc_contract(hidden_states, self.config.mhc_num_residual_streams)
        return hidden_states

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        n = self.config.mhc_num_residual_streams
        d = self.config.hidden_size
        if self._send_completed_mhc_residual:
            return IntermediateTensors(
                {
                    "hidden_states": torch.zeros(
                        (batch_size, n, d), dtype=dtype, device=device
                    )
                }
            )
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, d), dtype=dtype, device=device
                ),
                "residual": torch.zeros((batch_size, n, d), dtype=dtype, device=device),
                "post": torch.zeros(
                    (batch_size, n, 1), dtype=torch.float32, device=device
                ),
                "comb": torch.zeros(
                    (batch_size, n, n), dtype=torch.float32, device=device
                ),
            }
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        profile = envs.VLLM_ILU_GLM5_PROFILE
        if not profile:
            return self._forward_impl(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        nt = positions.numel()
        arm = (profile == "decode" and nt <= 6) or (profile == "prefill" and nt > 64)
        if arm:
            torch.cuda.profiler.start()
        try:
            return self._forward_impl(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        finally:
            if arm:
                torch.cuda.profiler.stop()

    def _forward_impl(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        pp_group = get_pp_group()
        residual = post = comb = None
        if pp_group.is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            if not self._send_completed_mhc_residual:
                residual = intermediate_tensors["residual"]
                post = intermediate_tensors["post"]
                comb = intermediate_tensors["comb"]

        full_num_tokens = positions.shape[0]
        if self.is_sequence_parallel:
            hidden_states = sp_shard(hidden_states)

        aux_hidden_states: list[torch.Tensor] = []
        if self.aux_hidden_state_layers:
            for idx, layer in enumerate(self._active_layers, start=self.start_layer):
                if idx in self.aux_hidden_state_layers:
                    aux = self._aux_hidden_state(hidden_states, residual, post, comb)
                    if self.is_sequence_parallel:
                        aux = sp_all_gather(aux)[:full_num_tokens]
                    aux_hidden_states.append(aux)
                hidden_states, residual, post, comb = layer(
                    positions, hidden_states, residual, post, comb
                )
        else:
            for layer in self._active_layers:
                hidden_states, residual, post, comb = layer(
                    positions, hidden_states, residual, post, comb
                )

        if self._send_completed_mhc_residual and not pp_group.is_last_rank:
            # CQ computes post and pre separately. Finish post on the sender so
            # the next rank only receives the completed residual [tokens, n, d].
            hidden_states = mhc.mhc_post(hidden_states, residual, post, comb)
            residual = post = comb = None

        if (
            self.aux_hidden_state_layers
            and self.end_layer in self.aux_hidden_state_layers
        ):
            aux = self._aux_hidden_state(hidden_states, residual, post, comb)
            if self.is_sequence_parallel:
                aux = sp_all_gather(aux)[:full_num_tokens]
            aux_hidden_states.append(aux)

        if not pp_group.is_last_rank:
            if self._send_completed_mhc_residual:
                return IntermediateTensors({"hidden_states": hidden_states})
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                    "post": post,
                    "comb": comb,
                }
            )

        if self.is_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]

        hidden_states = self.norm(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights):
        return super().load_weights(
            w for w in weights if not is_pp_missing_parameter(w[0], self)
        )


class IluGlm5NextForCausalLM(Glm5NextForCausalLM, SupportsEagle3):
    packed_modules_mapping = _GLM5_PACKED_MODULES_MAPPING
    supports_replayssm = True

    def get_model_state_cls(self):
        if getattr(self, "_recoverssm_resources", None) is not None:
            from vllm_iluvatar.v1.worker.gpu.model_states.glm5next import (
                IluGlm5NextModelState,
            )

            return IluGlm5NextModelState
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        return MambaHybridModelState

    def process_weights_after_loading(self):
        original = getattr(super(), "process_weights_after_loading", None)
        if original is not None:
            original()
        prepare_indexer_projection_weights(self)
        resources = getattr(self, "_recoverssm_resources", None)
        if resources is not None:
            resources.refresh_parameters()

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super(Glm5NextForCausalLM, self).__init__()
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.model = IluGlm5NextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size, scale=self.config.logit_scale
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        from .recoverssm import initialize_recoverssm_resources

        initialize_recoverssm_resources(self, vllm_config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        return hidden_states


@MULTIMODAL_REGISTRY.register_processor(
    Glm5NextMultiModalProcessor,
    info=Glm5NextProcessingInfo,
    dummy_inputs=Glm4vDummyInputsBuilder,
)
class IluGlm5NextForConditionalGeneration(
    Glm5NextForConditionalGeneration, SupportsEagle3
):
    packed_modules_mapping = _GLM5_PACKED_MODULES_MAPPING
    supports_replayssm = True

    def get_model_state_cls(self):
        if getattr(self, "_recoverssm_resources", None) is not None:
            from vllm_iluvatar.v1.worker.gpu.model_states.glm5next import (
                IluGlm5NextModelState,
            )

            return IluGlm5NextModelState
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

        return MambaHybridModelState

    def process_weights_after_loading(self):
        original = getattr(super(), "process_weights_after_loading", None)
        if original is not None:
            original()
        prepare_indexer_projection_weights(self)
        resources = getattr(self, "_recoverssm_resources", None)
        if resources is not None:
            resources.refresh_parameters()

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

        from .recoverssm import initialize_recoverssm_resources

        initialize_recoverssm_resources(self, vllm_config)


def register_model() -> None:
    from vllm import ModelRegistry

    from .kv_descriptor import register_int8_kv_descriptor_builtin

    register_int8_kv_descriptor_builtin()
    ModelRegistry.register_model(
        "Glm5NextForCausalLM",
        "vllm_iluvatar.models.glm5next.model:IluGlm5NextForCausalLM",
    )
    ModelRegistry.register_model(
        "Glm5NextForConditionalGeneration",
        "vllm_iluvatar.models.glm5next.model:IluGlm5NextForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Glm5NextMTPModel",
        "vllm_iluvatar.models.glm5next.mtp:IluGlm5NextMTP",
    )
