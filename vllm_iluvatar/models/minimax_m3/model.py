# SPDX-License-Identifier: Apache-2.0
"""Shared MiniMax M3 text graph and checkpoint sharding."""

from collections.abc import Iterable

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.activation import SiluAndMulWithClamp
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    fused_allreduce_gemma_rms_norm,
)
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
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
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.models.minimax_m3.common.mm_preprocess import (
    MiniMaxM3VLDummyInputsBuilder,
    MiniMaxM3VLMultiModalProcessor,
    MiniMaxM3VLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.layers.activation import swigluoai_fp8_linear
from vllm_iluvatar.models.minimax_m3.attention import MiniMAXGemmaRMSNorm
from vllm_iluvatar.models.minimax_m3.multimodal import MiniMaxM3VLBase


def _sparse_attention_layer_ids(config: PretrainedConfig) -> set[int]:
    """Layer ids whose attention runs the extra sparse "index" branch."""
    cfg = getattr(config, "sparse_attention_config", None)
    if not cfg:
        return set()
    freq = cfg.get("sparse_attention_freq")
    if freq is None:
        return set()
    return {i for i, f in enumerate(freq) if f != 0}


def _is_moe_layer(config: PretrainedConfig, layer_id: int) -> bool:
    """Whether this layer's MLP is a sparse MoE block (vs a dense MLP)."""
    moe_layer_freq = getattr(config, "moe_layer_freq", None)
    if moe_layer_freq is None:
        return True
    return moe_layer_freq[layer_id] != 0


class MiniMaxM3MLP(nn.Module):
    """Dense and shared-expert SwiGLU MLP."""

    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        if config.hidden_act != "swigluoai":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. "
                "Only swigluoai is supported."
            )
        self._swiglu_parameters = dict(
            limit=config.swiglu_limit,
            alpha=config.swiglu_alpha,
            beta=config.swiglu_beta,
        )
        self.act_fn = SiluAndMulWithClamp(
            swiglu_limit=config.swiglu_limit,
            alpha=config.swiglu_alpha,
            beta=config.swiglu_beta,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        down = self.down_proj
        # The marker is published only after the MXFP8 kernel has converted
        # weights to per-channel E4M3. Preserve RowParallelLinear's reduction.
        if is_ivcore30() and hasattr(down, "_ilu_mxfp8_can_use_gemv"):
            if not down.input_is_parallel or down.bias is not None:
                raise ValueError("MiniMax fused MLP requires sharded input and no bias")
            shape = gate_up.shape[:-1]
            packed = gate_up.reshape(-1, gate_up.shape[-1])
            result = swigluoai_fp8_linear(
                packed,
                down.weight,
                down.weight_scale,
                use_gemv=down._ilu_mxfp8_can_use_gemv and packed.shape[0] <= 16,
                **self._swiglu_parameters,
            )
            if down.reduce_results and down.tp_size > 1:
                result = tensor_model_parallel_all_reduce(result)
            return result.view(*shape, result.shape[-1])
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class MiniMaxM3MoE(nn.Module):
    """Sigmoid-routed MoE block with a routing-bias correction and a shared
    expert."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        if self.tp_size > config.num_local_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_local_experts}."
            )

        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.n_shared_experts = getattr(config, "n_shared_experts", None)

        # Sigmoid routing uses a per-expert score-correction bias for selection.
        self.use_routing_bias = getattr(config, "use_routing_bias", False)
        if self.use_routing_bias:
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(config.num_local_experts, dtype=torch.float32)
            )
            self.e_score_correction_bias.weight_loader = (
                MiniMaxM3MoE.ebias_weight_loader
            )
        else:
            self.e_score_correction_bias = None
        self.gate = GateLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            params_dtype=torch.bfloat16,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.shared_experts: MiniMaxM3MLP | None = None
        if self.n_shared_experts:
            self.shared_experts = MiniMaxM3MLP(
                config=config,
                intermediate_size=config.intermediate_size * self.n_shared_experts,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )

        self.experts = FusedMoEFactory(
            num_experts=config.num_local_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.e_score_correction_bias,
            renormalize=True,
            # w13 (gate_up_proj) is loaded packed via MergedColumnParallelLinear
            # ([all gates; all ups]), so use the uninterleaved SwiGLU-OAI variant
            # rather than the interleaved gpt-oss layout.
            activation="swigluoai_uninterleave",
            swiglu_limit=config.swiglu_limit,
            swiglu_alpha=config.swiglu_alpha,
            swiglu_beta=config.swiglu_beta,
            routed_scaling_factor=self.routed_scaling_factor,
            router_logits_dtype=self.gate.out_dtype,
            shared_experts=self.shared_experts,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            reduce_results=reduce_results,
        )

    @staticmethod
    def ebias_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight.to(torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        # router_logits: (num_tokens, n_experts). The bf16 gate weight
        # produces fp32 logits via gemm_bf16_bf16_fp32.
        router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=router_logits
        )

        return final_hidden_states.view(num_tokens, hidden_dim)


class MiniMaxM3DecoderLayer(nn.Module):
    def _attention(self, sparse, topk_indices_buffer, **kwargs):
        if self.use_fp8_attention:
            from .fp8_attention import MiniMaxM3FP8Attention

            return MiniMaxM3FP8Attention(sparse=sparse, **kwargs)
        from .attention import MiniMaxM3Attention, MiniMaxM3SparseAttention

        if sparse:
            return MiniMaxM3SparseAttention(
                topk_indices_buffer=topk_indices_buffer,
                **kwargs,
            )
        return MiniMaxM3Attention(**kwargs)

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str,
        use_fp8_attention: bool,
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.use_fp8_attention = use_fp8_attention
        config = vllm_config.model_config.hf_text_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.hidden_size = config.hidden_size
        # DecoderLayers are created with `make_layers` which passes the prefix
        # with the layer's index.
        layer_id = int(prefix.split(sep=".")[-1])
        self.layer_id = layer_id
        self.fuse_input_allreduce = False
        self.self_attn = self._attention(
            layer_id in _sparse_attention_layer_ids(config),
            topk_indices_buffer,
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            cache_config=cache_config,
        )
        # Dense layers store the FFN under `mlp`; MoE layers under
        # `block_sparse_moe` -- matching the checkpoint's naming.
        # Leave the FFN output un-reduced so its all-reduce fuses into the
        # next RMSNorm. PP sends hidden states across stages, so it must reduce.
        reduce_results = vllm_config.parallel_config.pipeline_parallel_size > 1
        self.is_moe_layer = _is_moe_layer(config, layer_id)
        if self.is_moe_layer:
            self.block_sparse_moe = MiniMaxM3MoE(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                reduce_results=reduce_results,
                prefix=f"{prefix}.block_sparse_moe",
            )
        else:
            self.mlp = MiniMaxM3MLP(
                config=config,
                intermediate_size=config.dense_intermediate_size,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=reduce_results,
            )

        # config.use_gemma_norm is True for M3 -> Gemma-style RMSNorm.
        self.input_layernorm = MiniMAXGemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = MiniMAXGemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    @property
    def ffn_all_reduce_deferred(self) -> bool:
        if not self.is_moe_layer:
            return not self.mlp.down_proj.reduce_results
        return self.block_sparse_moe.experts.moe_config.skip_final_all_reduce

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ):
        if self.fuse_input_allreduce and residual is not None:
            hidden_states, residual = fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.input_layernorm
            )
        else:
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
        # The new residual is the preceding layer's complete post-FFN state.
        # Keep it for DSpark before this layer updates its own residual.
        preceding_layer_state = residual
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        hidden_states, residual = fused_allreduce_gemma_rms_norm(
            hidden_states, residual, self.post_attention_layernorm
        )
        hidden_states = ffn(hidden_states)
        return hidden_states, residual, preceding_layer_state


class MiniMaxM3Model(nn.Module, EagleModelMixin):
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.use_fp8_attention = vllm_config.cache_config.cache_dtype in (
            "fp8",
            "fp8_e4m3",
        )
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.config = config

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()
        topk_indices_buffer = self._make_topk_buffer(vllm_config)
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MiniMaxM3DecoderLayer(
                use_fp8_attention=self.use_fp8_attention,
                vllm_config=vllm_config,
                prefix=prefix,
                topk_indices_buffer=topk_indices_buffer,
            ),
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = MiniMAXGemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self._configure_reductions()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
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

        # EAGLE3 is not yet compatible with pipeline parallel
        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer], start=self.start_layer
        ):
            hidden_states, residual, preceding_layer_state = layer(
                positions, hidden_states, residual
            )
            # Input norm has already reduced and added the preceding layer's state.
            if idx > 0 and idx in self.aux_hidden_state_layers:
                self._maybe_add_hidden_state(
                    aux_hidden_states, idx, preceding_layer_state, None
                )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        return self._finish(hidden_states, residual, aux_hidden_states)

    def _make_topk_buffer(self, vllm_config: VllmConfig) -> torch.Tensor | None:
        """Allocate one stable [tokens, local index heads, blocks] workspace per rank."""
        sparse = getattr(self.config, "sparse_attention_config", None)
        if sparse is None or self.use_fp8_attention:
            # FP8 attention owns its own top-k storage.
            self.topk_indices_buffer = None
            return None

        from .sparse_attention import resolve_sparse_attention_cfg

        cfg = resolve_sparse_attention_cfg(self.config)
        heads, blocks = cfg["num_index_heads"], cfg["topk_blocks"]
        sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
        tokens = max(
            int(vllm_config.scheduler_config.max_num_batched_tokens),
            max(map(int, sizes), default=0),
        )
        # Cover the largest capture and align the CSR builder's vector loads.
        tokens = (tokens + 3) // 4 * 4
        local_heads = max(1, heads // get_tensor_model_parallel_world_size())
        buffer = torch.empty(
            tokens,
            local_heads,
            blocks,
            dtype=torch.int32,
            device=vllm_config.device_config.device,
        )
        self.register_buffer("topk_indices_buffer", buffer, persistent=False)
        return buffer

    def _configure_reductions(self):
        # Only a preceding local layer can defer its reduction to this layer.
        deferred = False
        for layer in self.layers[self.start_layer : self.end_layer]:
            layer.fuse_input_allreduce = deferred
            deferred = layer.ffn_all_reduce_deferred
        self.fuse_final_norm_allreduce = deferred

    def _finish(self, hidden_states, residual, aux_hidden_states):
        if self.fuse_final_norm_allreduce:
            hidden_states, final_pre_norm = fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.norm
            )
        else:
            hidden_states, final_pre_norm = self.norm(hidden_states, residual)

        if self.end_layer in self.aux_hidden_state_layers:
            self._maybe_add_hidden_state(
                aux_hidden_states, self.end_layer, final_pre_norm, None
            )

        if len(aux_hidden_states) > 0:
            bridge = getattr(self, "_dspark_context_bridge", None)
            if bridge is not None:
                bridge(aux_hidden_states)
                return hidden_states, []
            return hidden_states, aux_hidden_states
        return hidden_states

    def bind_draft_context(self, projection, output: torch.Tensor) -> bool:
        """Bind a fixed context destination for this model's auxiliary-state order.

        Called before graph capture, only for sequential PP1/CP1 execution.
        The speculator owns the output storage until its proposal completes.
        """
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark.buffers import (
            IluTargetDraftBuffer,
        )

        num_layers = len(self.aux_hidden_state_layers)
        if (
            not isinstance(projection.quant_method, UnquantizedLinearMethod)
            or projection.bias is not None
            or projection.weight.dtype != torch.bfloat16
            or output.dtype != torch.bfloat16
            or projection.weight.device != output.device
            or num_layers == 0
            or projection.input_size != num_layers * self.config.hidden_size
            or projection.output_size != output.shape[1]
        ):
            return False
        self._dspark_context_bridge = IluTargetDraftBuffer(
            projection, output, num_layers
        )
        return True

    def _prepare_weight(self, name, loaded_weight):
        name = name.replace("weight_scale_inv", "weight_scale")
        if name.endswith((".k_scale", ".v_scale", ".kv_scale")):
            import re

            owner_name = re.sub(
                r"(?:\.(?:attn|[kv]_proj|qkv_proj))?\.(?:[kv]|kv)_scale$", "", name
            )
            owner = dict(self.named_modules()).get(owner_name)
            if (
                owner is not None
                and owner.__class__.__name__ == "MiniMaxM3FP8Attention"
            ):
                scale_value = loaded_weight.float()
                if (
                    scale_value.numel() != 1
                    or not torch.isfinite(scale_value).all()
                    or not (scale_value > 0).all()
                ):
                    raise ValueError(f"Invalid fixed FP8 KV scale: {name}")
                targets = (
                    ("_k_scale", "_v_scale")
                    if name.endswith(".kv_scale")
                    else ("_k_scale" if name.endswith(".k_scale") else "_v_scale",)
                )
                for target in targets:
                    getattr(owner, target).copy_(scale_value.reshape(1))
                return None
        if ".experts." in name:
            if name.endswith(".weight_packed"):
                name = name.removesuffix(".weight_packed") + ".weight"
            elif name.endswith(".weight_global_scale"):
                name = name.removesuffix(".weight_global_scale") + ".weight_scale_2"
                loaded_weight = loaded_weight.float().reciprocal()
            elif name.endswith(".input_global_scale"):
                name = name.removesuffix(".input_global_scale") + ".input_scale"
                loaded_weight = loaded_weight.float().reciprocal()
        return name, loaded_weight

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        # Checkpoint experts use w1=gate, w2=down, w3=up.
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_local_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # q/k/v_proj -> fused qkv_proj; gate_proj/up_proj -> fused gate_up_proj
        # (dense MLP and shared expert). On sparse layers the indexer
        # index_q/index_k_proj fold into the same fused qkv_proj
        # (MinimaxM3QKVParallelLinearWithIndexer); these entries simply never match on
        # dense layers, whose checkpoints have no index_*_proj weights. Leading
        # dots keep `q_proj`/`k_proj` from matching `index_q_proj`/`index_k_proj`
        # (preceded by `_`, not `.`).
        stacked_params_mapping: list[tuple[str, str, int | str]] = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".qkv_proj", ".index_q_proj", "index_q"),
            (".qkv_proj", ".index_k_proj", "index_k"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = self.get_expert_mapping()

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            # MTP is not enabled on this Iluvatar path; skip those tensors.
            if "mtp." in name:
                continue

            prepared = self._prepare_weight(name, loaded_weight)
            if prepared is None:
                loaded_params.add(name)
                continue
            name, loaded_weight = prepared
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # Routed experts (w1/w2/w3) are handled below; don't let the
                # stacked mapping rewrite them.
                if ("block_sparse_moe.experts." in name) and name not in params_dict:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name, self):
                        continue
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=expert_shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    remapped = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped is None:
                        continue
                    name = remapped
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Names with no matching parameter are unused on this path.
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class _MiniMaxM3CausalLM(nn.Module, SupportsPP, SupportsEagle3):
    """MiniMax M3 (sparse/dense backbone) for causal language modeling."""

    hf_to_vllm_mapper = None
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.kv_cache_dtype = vllm_config.cache_config.cache_dtype
        self.model = MiniMaxM3Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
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
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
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
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )


def _vision_mapper():
    return WeightsMapper(
        orig_to_new_prefix={
            "multi_modal_projector.": "vision_tower.multi_modal_projector.",
            "patch_merge_mlp.": "vision_tower.patch_merge_mlp.",
        },
        orig_to_new_substr={
            ".mlp.fc1.": ".fc1.",
            ".mlp.fc2.": ".fc2.",
        },
    )


@MULTIMODAL_REGISTRY.register_processor(
    MiniMaxM3VLMultiModalProcessor,
    info=MiniMaxM3VLProcessingInfo,
    dummy_inputs=MiniMaxM3VLDummyInputsBuilder,
)
class MiniMaxM3SparseForConditionalGeneration(MiniMaxM3VLBase):
    """One target for original weights and online expert conversion."""

    text_model_class = _MiniMaxM3CausalLM

    def _configure_quantization(self):
        self.hf_to_vllm_mapper = _vision_mapper()
        if self.quant_config is not None:
            self.quant_config.apply_vllm_mapper(
                self.hf_to_vllm_mapper.get_rename_mapper()
            )
            self.quant_config.packed_modules_mapping = (
                self.text_model_class.packed_modules_mapping
            )

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )


def register_model() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "MiniMaxM3SparseForConditionalGeneration",
        "vllm_iluvatar.models.minimax_m3.model:MiniMaxM3SparseForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "DSparkMiniMaxDraftModel",
        "vllm_iluvatar.models.minimax_m3.dspark:IluMiniMaxDSparkForCausalLM",
    )
