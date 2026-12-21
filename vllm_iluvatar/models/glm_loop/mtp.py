# SPDX-License-Identifier: Apache-2.0
"""Next-token predictor for GLM-5.4 speculative decoding."""

import copy

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import maybe_prefix
from vllm.sequence import IntermediateTensors

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore30

from .attention import (
    GlmLoopAttentionStep,
    GlmLoopRMSNorm,
    GlmLoopRotaryEmbedding,
    unquantized_linear,
)
from .layout import GlmLoopLayout
from .model import (
    GlmLoopDecoderLayer,
    GlmLoopForCausalLM,
    GlmLoopMoEModel,
    GlmLoopTextMRoPE,
    _allocate_topk,
    _compute_logits,
    load_decoder_weights,
    set_glm_loop_moe_layers,
)

logger = init_logger(__name__)


class _Fp8DraftLMHeadProxy:
    """Draft-only FP8 per-channel LM head proxy (aligned with GLM-5.2 FP8 MTP)."""

    def __init__(self, head: torch.nn.Module, quant_config) -> None:
        import ixformer.inference.functions as ixf_ops

        from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.linear.native_to_fp8 import (
            IluFp8PerChannelOnlineLinearMethod,
        )

        self.tp_size = head.tp_size
        self.shard_indices = head.shard_indices
        self.output_size_per_partition, self.input_size_per_partition = (
            head.weight.shape
        )
        self.weight, scale = ixf_ops.fp8_per_token_dynamic_scaled(head.weight.data)
        self.weight_scale = scale.reshape(-1)
        self._can_use_gemm = self.tp_size > 1
        method_config = copy.copy(quant_config)
        method_config.weight_block_size = None
        method_config.gemm_format = "TN"
        self.quant_method = IluFp8PerChannelOnlineLinearMethod(method_config)


class GlmLoopMTPHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = GlmLoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.head = ParallelLMHead(config.vocab_size, config.hidden_size)


class GlmLoopMTPLayer(GlmLoopDecoderLayer):
    def __init__(self, vllm_config, config, prefix, physical, device):
        super().__init__(
            vllm_config,
            config,
            f"{prefix}.mtp_block",
            _allocate_topk(vllm_config, config, device),
            full_indexer=True,
            physical=physical,
            quant_prefix=prefix,
        )
        hidden = config.hidden_size
        self.enorm = GlmLoopRMSNorm(hidden, eps=config.rms_norm_eps)
        self.hnorm = GlmLoopRMSNorm(hidden, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden,
            hidden,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.eh_proj",
        )
        self.shared_head = GlmLoopMTPHead(config)

    def predict(self, embeddings, previous, positions, step):
        text_positions = positions[0] if positions.ndim == 2 else positions
        eh_in = None
        if (
            embeddings.is_cuda
            and previous.is_cuda
            and embeddings.dtype in (torch.bfloat16, torch.float16)
            and previous.dtype == embeddings.dtype
            and embeddings.ndim == 2
            and previous.shape == embeddings.shape
            and embeddings.shape[0] > 0
            and (embeddings.shape[1] % 8) == 0
            and embeddings.is_contiguous()
            and previous.is_contiguous()
            and text_positions.dtype in (torch.int32, torch.int64)
            and self.enorm.variance_epsilon == self.hnorm.variance_epsilon
            and ilu_envs.VLLM_ILU_GLM_FUSED_MTP_PRE_ATTN
        ):
            import ixformer.inference.functions as ixf_ops

            if is_ivcore30() and hasattr(ixf_ops, "mtp_enorm_hnorm_cat"):
                logger.info_once(
                    "GlmLoopMTPLayer: using 1-kernel fused mtp_enorm_hnorm_cat"
                )
                eh_in = ixf_ops.mtp_enorm_hnorm_cat(
                    embeddings,
                    previous,
                    text_positions.contiguous(),
                    self.enorm.weight.data,
                    self.hnorm.weight.data,
                    float(self.enorm.variance_epsilon),
                )
        if eh_in is None:
            embeddings = embeddings.masked_fill(text_positions.unsqueeze(-1) == 0, 0)
            eh_in = torch.cat((self.enorm(embeddings), self.hnorm(previous)), dim=-1)
        hidden = unquantized_linear(self.eh_proj, eh_in)
        hidden, residual = self(hidden, None, step)
        return self.shared_head.norm(hidden, residual)[0]


class _GlmLoopMTPInnerModel(nn.Module):
    def set_skip_topk(self, skip: bool) -> None:
        for layer in self.layers.values():
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None and hasattr(self_attn, "skip_topk"):
                self_attn.skip_topk = skip

    def compact_topk_indices(self, slot_ids: torch.Tensor) -> None:
        num_slots = slot_ids.numel()
        for layer in self.layers.values():
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None:
                buf = getattr(self_attn, "topk_indices_buffer", None)
                if buf is not None:
                    buf[:num_slots] = buf[slot_ids]


class GlmLoopMTPModel(nn.Module, GlmLoopTextMRoPE, GlmLoopMoEModel, SupportsPP):
    packed_modules_mapping = GlmLoopForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        draft = vllm_config.speculative_config.draft_model_config
        self.quant_config = vllm_config.quant_config
        self.config = config = draft.hf_text_config
        self.physical_layers = GlmLoopLayout.from_config(config).physical_layers
        self.model = _GlmLoopMTPInnerModel()
        self.model.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        model_prefix = maybe_prefix(prefix, "model")
        self.model.layers = nn.ModuleDict(
            {
                str(physical): GlmLoopMTPLayer(
                    vllm_config,
                    config,
                    f"{model_prefix}.layers.{physical}",
                    physical,
                    self.model.embed_tokens.weight.device,
                )
                for physical in range(
                    self.physical_layers,
                    self.physical_layers + config.num_nextn_predict_layers,
                )
            }
        )
        set_glm_loop_moe_layers(self, self.model.layers.values())
        self.rotary_emb = GlmLoopRotaryEmbedding(config, draft.max_model_len)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def _layer(self, spec_step_idx):
        index = spec_step_idx % self.config.num_nextn_predict_layers
        return self.model.layers[str(self.physical_layers + index)]

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.config.hidden_size), dtype=dtype, device=device
                )
            }
        )

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if hidden_states.is_cuda:
            cos_sin = self.rotary_emb(positions, dtype=hidden_states.dtype)
            cos_sin_fp32 = (
                self.rotary_emb(positions, dtype=torch.float32)
                if ilu_envs.VLLM_ILU_TP16_FP32_REDUCE
                else None
            )
            token_pos = self.rotary_emb.get_token_pos(
                hidden_states.shape[0], hidden_states.device
            )
            step = GlmLoopAttentionStep(
                cos_sin,
                cos_sin=cos_sin,
                cos_sin_fp32=cos_sin_fp32,
                token_pos=token_pos,
            )
        else:
            step = GlmLoopAttentionStep(self.rotary_emb(positions))
        hidden = self._layer(spec_step_idx).predict(
            inputs_embeds, hidden_states, positions, step
        )
        return hidden, hidden

    def compute_logits(self, hidden_states, spec_step_idx=0):
        layer = self._layer(spec_step_idx)
        proxy = getattr(layer, "_fp8_head_proxy", None)
        if (
            proxy is not None
            and hidden_states.is_cuda
            and self.logits_processor.head_dtype in (None, hidden_states.dtype)
        ):
            return _compute_logits(self.logits_processor, proxy, hidden_states)
        return _compute_logits(
            self.logits_processor,
            layer.shared_head.head,
            hidden_states,
        )

    def process_weights_after_loading(self):
        for layer in self.model.layers.values():
            layer.self_attn.prepare_absorbed_weights()
        from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
            IluFp8Config,
        )

        if (
            ilu_envs.VLLM_ILU_GLM_MTP_FP8_LM_HEAD
            and is_ivcore30()
            and isinstance(self.quant_config, IluFp8Config)
        ):
            for layer in self.model.layers.values():
                head = layer.shared_head.head
                weight = getattr(head, "weight", None)
                if (
                    weight is not None
                    and weight.is_cuda
                    and weight.dtype in (torch.bfloat16, torch.float16)
                    and weight.ndim == 2
                    and weight.shape[0] % 32 == 0
                    and weight.shape[1] % 64 == 0
                ):
                    layer._fp8_head_proxy = _Fp8DraftLMHeadProxy(
                        head, self.quant_config
                    )
                    logger.info_once(
                        "GLM-Loop FP8 MTP: built draft-only FP8 lm_head %s using FP8 Linear",
                        tuple(weight.shape),
                    )

    def load_weights(self, weights):
        def draft_weights():
            lm_head = None
            base_embed = None
            has_separate_embed = False
            separate_heads = set()
            for name, weight in weights:
                name = name.replace("model.language_model.", "model.", 1)
                name = name.replace(
                    ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
                )
                if name == "lm_head.weight":
                    lm_head = weight
                elif name == "model.embed_tokens.weight":
                    base_embed = weight
                elif name.startswith("model.layers."):
                    layer = name.split(".", 3)[2]
                    if layer in self.model.layers:
                        name = name.replace(".mtp_block.", ".")
                        if name.endswith(".shared_head.head.weight"):
                            separate_heads.add(layer)
                        if name.endswith(".embed_tokens.weight"):
                            has_separate_embed = True
                            name = "model.embed_tokens.weight"
                        yield name, weight
            if base_embed is not None and not has_separate_embed:
                yield "model.embed_tokens.weight", base_embed
            if lm_head is not None:
                for layer in self.model.layers.keys() - separate_heads:
                    yield f"model.layers.{layer}.shared_head.head.weight", lm_head

        return load_decoder_weights(self, draft_weights(), self.config.n_routed_experts)


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GlmLoopMTPModel",
        "vllm_iluvatar.models.glm_loop.mtp:GlmLoopMTPModel",
    )
