# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model."""

from collections.abc import Iterable
from contextlib import nullcontext
from itertools import islice
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.utils import (
    resolve_layer_fused_shared_expert,
)
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    get_temporal_copy_spec,
)
from vllm.model_executor.layers.quantization.utils.config_utils import (
    get_quark_ocp_mx_group_size,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
    _should_replicate_misaligned_shared_expert,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
    IluFusedMoEEP,
)

from .attention import Qwen4ExpQSAAttention
from .config import Qwen4ExpConfig, Qwen4ExpTextConfig
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .indexer import QSAPoolCarry
from .loading import verify_quantized_weights_loaded
from .ple import Qwen4ExpPLELayer
from .ple_utils import (
    assign_gdn_host_layer_ids,
    is_kv_producer_only,
    ixformer_supports_req_indexed_block_table,
    ple_conv_window_state_shape,
    qsa_carry_window_state_shape,
    resolve_num_speculative_tokens,
    uses_qsa_carry_pd_connector,
)


class _Qwen4ExpGDNStateMixin:
    """Add PLE conv-window and PD QSA tail-carry views in each GDN page."""

    _base_state_count: int = 2
    ple_window_shape: tuple[int, int] | None = None
    ple_window_dtype: torch.dtype | None = None
    hosts_ple_window = False
    qsa_carry_shape: tuple[int, int] | None = None
    qsa_carry_dtype: torch.dtype | None = None
    hosts_qsa_carry = False
    _gdn_internal_state_view = False

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        shapes = list(super().get_state_shape())
        if self._gdn_internal_state_view:
            return tuple(shapes)
        if self.ple_window_shape is not None:
            shapes.append(self.ple_window_shape)
        if self.qsa_carry_shape is not None:
            shapes.append(self.qsa_carry_shape)
        return tuple(shapes)

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        dtypes = list(super().get_state_dtype())
        if self._gdn_internal_state_view:
            return tuple(dtypes)
        if self.ple_window_shape is not None:
            assert self.ple_window_dtype is not None
            dtypes.append(self.ple_window_dtype)
        if self.qsa_carry_shape is not None:
            assert self.qsa_carry_dtype is not None
            dtypes.append(self.qsa_carry_dtype)
        return tuple(dtypes)

    def _warmup_prefill_kernels(self, *args, **kwargs) -> None:
        self._gdn_internal_state_view = True
        try:
            super()._warmup_prefill_kernels(*args, **kwargs)
        finally:
            self._gdn_internal_state_view = False

    @property
    def ple_conv_window(self) -> torch.Tensor:
        """The ``[num_blocks, channels, state_len]`` PLE window view."""

        if self.ple_window_shape is None:
            raise RuntimeError("PLE window state is not installed")
        return self.kv_cache[self._base_state_count]

    @property
    def qsa_carry_window(self) -> torch.Tensor:
        """The ``[num_blocks, carry_rows, indexer_head_dim]`` QSA carry view."""

        if self.qsa_carry_shape is None:
            raise RuntimeError("QSA carry state is not installed")
        return self.kv_cache[
            self._base_state_count + int(self.ple_window_shape is not None)
        ]


_QWEN4_EXP_GDN_STATE_CLASSES: dict[type, type] = {}


def _install_ple_window_states(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Install GDN-page-backed PLE conv-window and PD QSA tail-carry states."""

    ple_shape = ple_conv_window_state_shape(vllm_config)
    qsa_shape = qsa_carry_window_state_shape(vllm_config)
    if ple_shape is None and qsa_shape is None:
        return

    gdn_layers = sorted(
        (
            module
            for module in model.modules()
            if isinstance(module, QwenGatedDeltaNetAttention)
        ),
        key=lambda module: int(module.layer_idx),
    )
    ple_layers = (
        sorted(
            (
                module
                for module in model.modules()
                if isinstance(module, Qwen4ExpPLELayer)
            ),
            key=lambda module: int(module.layer_idx),
        )
        if ple_shape is not None
        else []
    )
    if len(ple_layers) > len(gdn_layers):
        raise ValueError(
            "Qwen4Exp cannot host more PLE windows than GDN layers: "
            f"got {len(ple_layers)} PLE layers and {len(gdn_layers)} GDN layers"
        )

    dtype = vllm_config.model_config.dtype
    for layer in gdn_layers:
        base_cls = type(layer)
        state_cls = _QWEN4_EXP_GDN_STATE_CLASSES.get(base_cls)
        if state_cls is None:
            state_cls = type(
                f"Qwen4Exp{base_cls.__name__}",
                (_Qwen4ExpGDNStateMixin, base_cls),
                {"__module__": __name__},
            )
            _QWEN4_EXP_GDN_STATE_CLASSES[base_cls] = state_cls
        base_state_count = len(layer.get_state_shape())
        layer.__class__ = state_cls
        layer._base_state_count = base_state_count
        layer.ple_window_shape = ple_shape
        layer.ple_window_dtype = dtype if ple_shape is not None else None
        layer.qsa_carry_shape = qsa_shape
        layer.qsa_carry_dtype = torch.bfloat16 if qsa_shape is not None else None

    gdn_by_idx = {int(layer.layer_idx): layer for layer in gdn_layers}
    if ple_layers:
        text_config = vllm_config.model_config.hf_text_config
        layer_types = getattr(text_config, "layer_types", None)
        if layer_types:
            gdn_global = [
                i for i, t in enumerate(layer_types) if t == "linear_attention"
            ]
            ple_global = sorted(
                int(i) - 1 for i in (getattr(text_config, "ple_layer_ids", None) or ())
            )
            host_map = assign_gdn_host_layer_ids(
                ple_global, gdn_global, prefer_same=True
            )
        else:
            host_map = assign_gdn_host_layer_ids(
                [int(p.layer_idx) for p in ple_layers],
                gdn_by_idx.keys(),
                prefer_same=True,
            )
        for ple_layer in ple_layers:
            ple_idx = int(ple_layer.layer_idx)
            host_idx = host_map[ple_idx]
            host = gdn_by_idx.get(host_idx)
            if host is None:
                raise ValueError(
                    f"Qwen4Exp PLE layer {ple_idx} requires canonical GDN host "
                    f"layer {host_idx} on the same PP rank "
                    f"(local GDN layers: {sorted(gdn_by_idx)}). "
                    "Adjust VLLM_PP_LAYER_PARTITION."
                )
            ple_layer.state_host = host
            host.hosts_ple_window = True


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its ``attn`` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent ``_k_scale``/``_v_scale`` buffers.
    """

    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


def _ple_skip_substrs(config: object) -> tuple[str, ...]:
    if getattr(config, "ple_layer_ids", ()):
        return ()
    return (".ple.",)


def _requires_raw_input_tokens(config: object) -> bool:
    return bool(getattr(config, "ple_layer_ids", ()))


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint keeps down and injection projections separate; runtime packs
# them into adjacent logical shards of one MergedColumnParallelLinear.
_HC_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
    }
)


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock, IluFusedMoEEP):
    """Qwen3Next MoE with TP-replicated HC activations and Iluvatar DP/EP."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
        quant_config = vllm_config.quant_config

        self.tp_size = get_tensor_model_parallel_world_size()
        self.ep_group = get_ep_group().device_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = config.num_experts

        # HyperConnection keeps sublayer inputs and outputs TP-replicated even
        # when TP > 1 is combined with DP + EP; construct shared/routed experts
        # with is_sequence_parallel=False so AG-RS and DeepEP low-latency
        # handle TP + DP/EP reduction internally without SP chunking.
        self.is_sequence_parallel = False

        self.is_fused_shared_expert_enabled = False
        if (
            config.shared_expert_intermediate_size > 0
            and not parallel_config.enable_expert_parallel
            and parallel_config.data_parallel_size == 1
        ):
            self.is_fused_shared_expert_enabled = resolve_layer_fused_shared_expert(
                quant_config,
                prefix,
                shared_expert_name="shared_expert",
            )

        if self.is_fused_shared_expert_enabled:
            self.replicate_shared_expert = False
        else:
            shared_expert_group_size = get_quark_ocp_mx_group_size(
                quant_config,
                f"{prefix}.shared_expert.down_proj",
            )
            self.replicate_shared_expert = _should_replicate_misaligned_shared_expert(
                config.shared_expert_intermediate_size,
                self.tp_size,
                shared_expert_group_size,
                parallel_config.enable_expert_parallel,
                self.is_sequence_parallel,
            )

        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        eplb_config = parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb
        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)

        self.gate = GateLinear(
            config.hidden_size,
            config.num_experts,
            prefix=f"{prefix}.gate",
        )
        self.gate.use_fp32_router_gate = bool(ilu_envs.VLLM_ILU_FP32_ROUTER_GATE)
        self.shared_expert_gate = (
            ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.shared_expert_gate",
            )
            if config.shared_expert_intermediate_size > 0
            else None
        )

        if (
            self.is_fused_shared_expert_enabled
            or config.shared_expert_intermediate_size <= 0
        ):
            self.shared_expert = None
        else:
            self.shared_expert = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                is_sequence_parallel=False,
                disable_tp=self.replicate_shared_expert,
                prefix=f"{prefix}.shared_expert",
            )

        self.experts = FusedMoEFactory(
            shared_experts=(
                None if self.replicate_shared_expert else self.shared_expert
            ),
            gate=self.gate,
            num_experts=self.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=False,
            n_shared_experts=1 if self.is_fused_shared_expert_enabled else None,
            fuse_shared_experts=self.is_fused_shared_expert_enabled,
            shared_expert_gate=(
                self.shared_expert_gate if self.is_fused_shared_expert_enabled else None
            ),
        )
        self.init_ep()

    def forward(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        if self._should_use_forward_dp_ep():
            orig_shape = hidden_states.shape
            hidden_2d = hidden_states.view(-1, orig_shape[-1])
            replicated_shared_output = (
                self.shared_expert(hidden_2d)
                if self.replicate_shared_expert and self.shared_expert is not None
                else None
            )
            final_hidden_states = self.forward_dp_ep(hidden_2d)
            if replicated_shared_output is not None:
                final_hidden_states = final_hidden_states + replicated_shared_output
            return final_hidden_states.view(orig_shape)
        return super().forward(
            hidden_states,
            already_sequence_parallel=already_sequence_parallel,
        )


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        self.layer_idx = extract_layer_index(prefix)
        self.ple: Qwen4ExpPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
            )
        elif layer_type == "full_attention":
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=model_config,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
            else:
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        mlp_only_layers = getattr(config, "mlp_only_layers", [])
        num_experts = getattr(config, "num_experts", 0) or 0
        absolute_layer_id = self.layer_idx + 1
        is_moe_layer = self.layer_idx not in mlp_only_layers and (
            num_experts > 0 and absolute_layer_id % config.decoder_sparse_step == 0
        )
        if is_moe_layer:
            self.mlp = Qwen4ExpSparseMoeBlock(
                vllm_config=vllm_config, prefix=f"{prefix}.mlp"
            )
        else:
            self.mlp = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
        ple_conv_state: torch.Tensor | None,
        ple_state_indices: torch.Tensor | None,
        state_indices: torch.Tensor | None,
        ple_starts: torch.Tensor | None = None,
        ple_has_initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = hidden_states + self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
                ple_conv_state,
                ple_state_indices,
                ple_starts,
                has_initial_state=ple_has_initial_state,
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type == "full_attention":
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")
        mlp_hc = self.mlp_hyper_connection
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        mlp_out = self.mlp(block_input)
        return hidden_states, mlp_out, injection


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, Qwen4ExpSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


def _verify_tp_determinism_consensus(*, det_ar: bool, fp32_gate: bool) -> None:
    """Ensure all TP ranks agree on Qwen4Exp determinism flags and AR support.

    Every TP rank enters this check during ``Qwen4ExpModel.__init__`` (including
    ranks with both switches disabled) so no rank can silently skip the
    initialization collective and stall peers.
    """
    tp_group = get_tp_group()
    world_size = int(getattr(tp_group, "world_size", 1))
    if world_size <= 1:
        return

    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is None or not torch.distributed.is_initialized():
        raise RuntimeError(
            "Qwen4Exp TP consistency check requires initialized "
            "torch.distributed and tp_group.cpu_group when world_size > 1 "
            f"(got world_size={world_size}, "
            f"dist_initialized={torch.distributed.is_initialized()}, "
            f"cpu_group={cpu_group!r})"
        )

    tp_comm = getattr(tp_group, "device_communicator", None)
    has_det_ar = callable(getattr(tp_comm, "deterministic_all_reduce", None))
    local_state = {
        "rank": int(getattr(tp_group, "rank_in_group", -1)),
        "det_ar": bool(det_ar),
        "fp32_gate": bool(fp32_gate),
        "has_det_ar": bool(has_det_ar),
    }
    gathered: list[dict[str, Any] | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, local_state, group=cpu_group)
    states = [s for s in gathered if s is not None]
    if len(states) != world_size:
        raise RuntimeError(
            f"Incomplete TP consensus payload: expected {world_size}, got {len(states)}"
        )

    det_flags = {s["det_ar"] for s in states}
    if len(det_flags) > 1:
        raise RuntimeError(
            "Inconsistent VLLM_ILU_DETERMINISTIC_AR across TP ranks: "
            f"{[(s['rank'], s['det_ar']) for s in states]}"
        )

    gate_flags = {s["fp32_gate"] for s in states}
    if len(gate_flags) > 1:
        raise RuntimeError(
            "Inconsistent VLLM_ILU_FP32_ROUTER_GATE across TP ranks: "
            f"{[(s['rank'], s['fp32_gate']) for s in states]}"
        )

    if det_ar and not all(s["has_det_ar"] for s in states):
        missing = [s["rank"] for s in states if not s["has_det_ar"]]
        raise RuntimeError(
            "VLLM_ILU_DETERMINISTIC_AR=1 requires "
            "device_communicator.deterministic_all_reduce on all TP ranks; "
            f"missing on rank(s) {missing}"
        )


def _deterministic_ar_ctx(enabled: bool):
    """Scope deterministic BF16 all-reduce strictly to the active forward."""
    if not enabled:
        return nullcontext()
    tp_group = get_tp_group()
    tp_comm = getattr(tp_group, "device_communicator", None)
    toggle = getattr(tp_comm, "deterministic_all_reduce", None)
    if callable(toggle):
        return toggle(True)
    if int(getattr(tp_group, "world_size", 1)) <= 1:
        return nullcontext()
    raise RuntimeError(
        "VLLM_ILU_DETERMINISTIC_AR=1 requires "
        "tp_group.device_communicator.deterministic_all_reduce when world_size > 1"
    )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "raw_input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "ple_state_indices": 1,
        "ple_has_initial_state": 0,
        "state_indices": 0,
        "deepstack_input_embeds": 0,
    }
)
class Qwen4ExpModel(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _HC_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self._deterministic_ar = bool(ilu_envs.VLLM_ILU_DETERMINISTIC_AR)
        self._fp32_router_gate = bool(ilu_envs.VLLM_ILU_FP32_ROUTER_GATE)
        _verify_tp_determinism_consensus(
            det_ar=self._deterministic_ar,
            fp32_gate=self._fp32_router_gate,
        )
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type == "full_attention"
            and getattr(config, "indexer_n_heads", None) is not None
        )
        # Bound by Qwen4ExpModelState once the model is built; stays None when
        # the checkpoint has no QSA layers.
        self.qsa_pool_carry: QSAPoolCarry | None = None
        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.is_fused_shared_expert_enabled = False
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | PPMissingLayer
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = PPMissingLayer()

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        ple_conv_state: torch.Tensor | None = None,
        ple_state_indices: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        ple_starts: torch.Tensor | None = None,
        ple_has_initial_state: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
        raw_input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if self.qsa_pool_carry is not None:
            # The QSA indexers sit behind an opaque attention op, so they read
            # this step's slot map off the shared carry instead of taking it as
            # an argument. Refreshing it here -- from this call's own inputs --
            # is what keeps it in step with the batch. The persistent buffer
            # stays the object the draft graph captured, so a shorter view
            # cannot shrink B out from under that graph.
            buf = self.qsa_pool_carry.state_indices_buf
            self.qsa_pool_carry.persist_enabled = True
            if state_indices is not None and buf is not None:
                n = state_indices.shape[0]
                buf[:n].copy_(state_indices)
                if n < buf.shape[0]:
                    buf[n:].fill_(-1)
                self.qsa_pool_carry.state_indices = buf
            else:
                self.qsa_pool_carry.state_indices = state_indices

        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        block_output = None
        injection = None
        last_layer = None
        ple_input_ids = input_ids if input_ids is not None else raw_input_ids
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=ple_input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                ple_conv_state=ple_conv_state,
                ple_state_indices=ple_state_indices,
                ple_starts=ple_starts,
                ple_has_initial_state=ple_has_initial_state,
                state_indices=state_indices,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert isinstance(final_mixer, GatedResidual)
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            enabled=self.is_fused_shared_expert_enabled,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        ) + _ple_skip_substrs(self.config)
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=mapper,
        )
        return loaded


def _verify_supported_config(vllm_config: VllmConfig) -> None:
    """Reject configurations this port does not implement.

    In tree these checks lived in ``MODELS_CONFIG_MAP``; out of tree there is no
    per-architecture config hook, so they run at model construction instead.
    Every one of them would otherwise fail late and obscurely -- or, worse,
    quietly produce wrong output -- rather than at startup.
    """
    # NOTE: use the resolved property, not the raw env var. When
    # VLLM_USE_V2_MODEL_RUNNER is unset, envs.VLLM_USE_V2_MODEL_RUNNER is None
    # (falsy) but v0.31's default resolution still selects the V2 runner, so
    # checking the env directly would reject the default configuration.
    if not vllm_config.use_v2_model_runner:
        raise NotImplementedError(
            "Qwen4Exp requires the V2 model runner (VLLM_USE_V2_MODEL_RUNNER=1): "
            "its PLE GDN-page window routing, PLE n-gram context and QSA group "
            "accumulator are owned by Qwen4ExpModelState, which only V2 "
            "instantiates"
        )

    compilation_config = vllm_config.compilation_config
    cudagraph_mode = compilation_config.cudagraph_mode
    if cudagraph_mode not in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
    ):
        raise NotImplementedError(
            "Qwen4Exp only supports cudagraph_mode=NONE or FULL_DECODE_ONLY; "
            f"got {cudagraph_mode.name}. Prefill and mixed batches must remain eager."
        )
    if (
        cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and compilation_config.mode != CompilationMode.NONE
    ):
        raise NotImplementedError(
            "Qwen4Exp FULL_DECODE_ONLY requires compilation mode=0 "
            f"(NONE), got {compilation_config.mode}."
        )

    parallel_config = vllm_config.parallel_config
    if getattr(parallel_config, "enable_eplb", False):
        raise NotImplementedError("Qwen4Exp does not support EPLB")
    if not _mtp_spec_allowed(vllm_config):
        raise NotImplementedError(
            "Qwen4Exp does not support MTP or speculative decoding"
        )
    if (
        parallel_config.pipeline_parallel_size > 1
        and getattr(vllm_config.cache_config, "mamba_cache_mode", None) == "align"
        and resolve_num_speculative_tokens(vllm_config) > 0
        and not is_kv_producer_only(vllm_config)
        and not ixformer_supports_req_indexed_block_table()
    ):
        raise NotImplementedError(
            "Qwen4Exp PP > 1 with mamba_cache_mode='align' and speculative "
            "decoding requires ixformer build_mamba_align_layout("
            "req_indexed_block_table=True)"
        )
    if getattr(parallel_config, "enable_dbo", False) or (
        getattr(parallel_config, "ubatch_size", 1) > 1
    ):
        # PLE and QSA both roll per-request state forward once per forward
        # pass, which microbatching would run twice on the same slots.
        raise NotImplementedError(
            "Qwen4Exp does not support dual-batch overlap or microbatching"
        )
    if getattr(vllm_config.cache_config, "cpu_offload_gb", 0):
        raise NotImplementedError("Qwen4Exp does not support CPU offload")
    _verify_prefix_caching_support(vllm_config)
    _verify_kv_transfer_support(vllm_config)


_PULL_KV_CONNECTORS = frozenset({"IluNixlConnector", "IluNixlPullConnector"})
_PUSH_KV_CONNECTORS = frozenset({"IluNixlPushConnector", "IluMooncakeStoreConnector"})
_SUPPORTED_KV_CONNECTORS = _PULL_KV_CONNECTORS | _PUSH_KV_CONNECTORS


def _verify_kv_transfer_support(vllm_config: VllmConfig) -> None:
    """Reject KV connectors that cannot carry Qwen4Exp PLE / QSA PD states."""
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if kv_cfg is None:
        return
    name = getattr(kv_cfg, "kv_connector", None)
    if name is None:
        return
    if name == "MultiConnector":
        extra = getattr(kv_cfg, "kv_connector_extra_config", None) or {}
        sub_names = [
            entry.get("kv_connector")
            for entry in (extra.get("connectors") or ())
            if isinstance(entry, dict)
        ]
        if sub_names and all(sub in _SUPPORTED_KV_CONNECTORS for sub in sub_names):
            has_pull = any(sub in _PULL_KV_CONNECTORS for sub in sub_names)
            has_push = any(sub in _PUSH_KV_CONNECTORS for sub in sub_names)
            if not (has_pull and has_push):
                return
        raise NotImplementedError(
            "Qwen4Exp MultiConnector only supports homogeneous subsets of "
            f"{sorted(_SUPPORTED_KV_CONNECTORS)}, got {sub_names}."
        )
    if name not in _SUPPORTED_KV_CONNECTORS:
        raise NotImplementedError(
            f"Qwen4Exp KV transfer only supports "
            f"{sorted(_SUPPORTED_KV_CONNECTORS)}, got {name!r}."
        )


def _mtp_spec_allowed(vllm_config: VllmConfig) -> bool:
    """The MTP predictor cycles through the checkpoint layers in order."""
    spec = vllm_config.speculative_config
    if spec is None:
        return True
    if getattr(spec, "method", None) != "mtp":
        return False
    text_config = vllm_config.model_config.hf_text_config
    n_predict = int(getattr(text_config, "mtp_num_hidden_layers", 0) or 0)
    num_spec = getattr(spec, "num_speculative_tokens", None)
    if n_predict <= 0 or num_spec is None:
        return False
    return int(num_spec) > 0 and int(num_spec) % n_predict == 0


def _verify_prefix_caching_support(vllm_config: VllmConfig) -> None:
    """Reject the prefix-caching combinations whose state cannot be restored.

    A cache hit hands the model a request that starts mid-sequence, so every
    piece of per-request state must be reconstructible from the cached blocks.
    The GDN state is (vLLM's ``mamba_cache_mode="align"`` keeps a block-aligned
    checkpoint), the PLE window shares that checkpoint, and the QSA group
    accumulator is empty at every cache-hit boundary. The cases below remain
    unsupported.
    """
    cache_config = vllm_config.cache_config
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if not getattr(cache_config, "enable_prefix_caching", False):
        # PD decode resumes with prefix caching off. Only connectors declared
        # able to carry the packed GDN PLE window may open that path.
        if kv_cfg is not None:
            from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.pd_handoff import (
                pd_endpoint_satisfies_requirements,
            )

            if not pd_endpoint_satisfies_requirements(vllm_config):
                raise NotImplementedError(
                    "Qwen4Exp PD requires IluNixlConnector, IluNixlPullConnector, "
                    "IluNixlPushConnector, or IluMooncakeStoreConnector so the "
                    "packed PLE window is transferred"
                )
        return

    if kv_cfg is not None and not uses_qsa_carry_pd_connector(vllm_config):
        raise NotImplementedError(
            "Qwen4Exp Pull PD does not support prefix caching together with "
            "a Pull or non-Push/Mooncake KV connector"
        )

    if getattr(cache_config, "prefix_match_unit", None) is not None:
        # Sub-block matches can resume without a matching PLE window snapshot
        # and can also drop a partial group sum from the QSA accumulator.
        raise NotImplementedError("Qwen4Exp does not support --prefix-match-unit")


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self._verify_quantized_weights = True
        self.config = config
        self.requires_raw_input_tokens = _requires_raw_input_tokens(config)
        self.scheduler_config = vllm_config.scheduler_config
        if vllm_config.cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen4Exp currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )
        _verify_supported_config(vllm_config)
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        _install_ple_window_states(self.model, vllm_config)
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        # Forward kwargs unchanged so the PLE inputs built by
        # Qwen4ExpModelState.prepare_inputs reach Qwen4ExpModel.
        with _deterministic_ar_ctx(self.model._deterministic_ar):
            return self.model(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                **kwargs,
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        # In tree, Qwen3.5 copies the checkpoint's mamba_ssm_dtype onto
        # cache_config from MODELS_CONFIG_MAP. Out of tree there is no such
        # hook, and letting "auto" stand would silently drop the GDN recurrent
        # state from the float32 this checkpoint asks for to the model dtype.
        # An explicit --mamba-ssm-cache-dtype still wins, as it does upstream.
        ssm_cache_dtype = vllm_config.cache_config.mamba_ssm_cache_dtype
        if ssm_cache_dtype == "auto":
            ssm_cache_dtype = getattr(
                vllm_config.model_config.hf_text_config, "mamba_ssm_dtype", "auto"
            )
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            ssm_cache_dtype,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = resolve_num_speculative_tokens(vllm_config)
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        dtypes = list(cls.get_gdn_mamba_state_dtype_from_config(vllm_config))
        if ple_conv_window_state_shape(vllm_config) is not None:
            dtypes.append(vllm_config.model_config.dtype)
        if qsa_carry_window_state_shape(vllm_config) is not None:
            dtypes.append(torch.bfloat16)
        return tuple(dtypes)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...], ...]:
        shapes: list[tuple[int, ...]] = list(
            cls.get_gdn_mamba_state_shape_from_config(vllm_config)
        )
        if (ple_window := ple_conv_window_state_shape(vllm_config)) is not None:
            shapes.append(ple_window)
        if (qsa_carry := qsa_carry_window_state_shape(vllm_config)) is not None:
            shapes.append(qsa_carry)
        return tuple(shapes)

    def get_mamba_state_copy_func(
        self,
    ) -> tuple[MambaStateCopyFunc, ...]:
        funcs = list(MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func())
        if ple_conv_window_state_shape(self.vllm_config) is not None:
            funcs.append(get_temporal_copy_spec)
        if qsa_carry_window_state_shape(self.vllm_config) is not None:
            funcs.append(get_temporal_copy_spec)
        return tuple(funcs)

    def get_mamba_state_copy_funcs(self, mamba_types):
        """Serve prefix-cache copies from this instance.

        The interface method is a classmethod and calls
        ``get_mamba_state_copy_func`` with no instance. This helper reads
        ``self.vllm_config``, so that path crashes engine init once prefix
        caching is on. vLLM calls the method on the model instance.
        """
        copy_funcs = self.get_mamba_state_copy_func()
        return {mamba_type: copy_funcs for mamba_type in mamba_types}

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if not get_pp_group().is_last_rank:
            return None
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        skip = {"mtp.": None}
        skip.update({substr: None for substr in _ple_skip_substrs(self.config)})
        mapper = self.hf_to_vllm_mapper | WeightsMapper(orig_to_new_substr=skip)
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        if getattr(self, "_verify_quantized_weights", True):
            verify_quantized_weights_loaded(self, loaded, self.quant_config)
        return loaded


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)

    def get_hf_processor(self, **kwargs: object):
        # The checkpoint processor is Qwen4VLProcessor (trust_remote_code),
        # not Qwen3VLProcessor. Forcing that class makes get_processor raise
        # TypeError before an image can be read.
        return self.ctx.get_hf_processor(**kwargs)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    Qwen4ExpMixtureOfExperts,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ]
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        text_config = vllm_config.model_config.hf_text_config
        self.requires_raw_input_tokens = _requires_raw_input_tokens(text_config)
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
            self.language_model._verify_quantized_weights = False

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and self.use_deepstack:
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        with _deterministic_ar_ctx(self.language_model.model._deterministic_ar):
            hidden_states = self.language_model.model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                query_start_loc=kwargs.get("query_start_loc"),
                ngram_context=kwargs.get("ngram_context"),
                ple_conv_state=kwargs.get("ple_conv_state"),
                ple_state_indices=kwargs.get("ple_state_indices"),
                ple_starts=kwargs.get("ple_starts"),
                ple_has_initial_state=kwargs.get("ple_has_initial_state"),
                state_indices=kwargs.get("state_indices"),
                deepstack_input_embeds=deepstack_input_embeds,
                raw_input_ids=kwargs.get("raw_input_ids"),
            )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        skip = {"mtp.": None}
        skip.update(
            {substr: None for substr in _ple_skip_substrs(self.language_model.config)}
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr=skip,
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        verify_quantized_weights_loaded(self, loaded, self.language_model.quant_config)
        return loaded

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, ...], ...]:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    def get_mamba_state_copy_func(
        self,
    ) -> tuple[MambaStateCopyFunc, ...]:
        return self.language_model.get_mamba_state_copy_func()

    def get_mamba_state_copy_funcs(self, mamba_types):
        """Same instance override as ``Qwen4ExpForCausalLM``."""
        copy_funcs = self.get_mamba_state_copy_func()
        return {mamba_type: copy_funcs for mamba_type in mamba_types}


if TYPE_CHECKING:
    from .mtp import Qwen4ExpMTP


def __getattr__(name: str):
    # Keep the registry export lazy: mtp imports the decoder classes above.
    if name == "Qwen4ExpMTP":
        from .mtp import Qwen4ExpMTP

        return Qwen4ExpMTP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register_model() -> None:
    """Register Qwen4Exp architectures through the official model registry."""
    from vllm import ModelRegistry

    module = "vllm_iluvatar.models.qwen4_exp.model"
    for architecture in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpMTP",
    ):
        ModelRegistry.register_model(
            architecture,
            f"{module}:{architecture}",
        )
    # Official BF16 checkpoints keep this architecture name. It is the same
    # class as the renamed qwen4_exp conditional-generation model.
    ModelRegistry.register_model(
        "Qwen4MoeForConditionalGeneration",
        f"{module}:Qwen4ExpForConditionalGeneration",
    )


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMTP",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
