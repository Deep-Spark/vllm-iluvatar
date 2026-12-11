# SPDX-License-Identifier: Apache-2.0
"""Next-token predictor for GLM-5.4 speculative decoding."""

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.sequence import IntermediateTensors

from vllm_iluvatar import envs as ilu_envs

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
            prefix,
            _allocate_topk(vllm_config, config, device),
            full_indexer=True,
            physical=physical,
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
        embeddings = embeddings.masked_fill(text_positions.unsqueeze(-1) == 0, 0)
        hidden = unquantized_linear(
            self.eh_proj,
            torch.cat((self.enorm(embeddings), self.hnorm(previous)), dim=-1),
        )
        hidden, residual = self(hidden, None, step)
        return self.shared_head.norm(hidden, residual)[0]


class GlmLoopMTPModel(nn.Module, GlmLoopTextMRoPE, GlmLoopMoEModel):
    packed_modules_mapping = GlmLoopForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        draft = vllm_config.speculative_config.draft_model_config
        self.config = config = draft.hf_text_config
        self.physical_layers = GlmLoopLayout.from_config(config).physical_layers
        self.model = nn.Module()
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
        return _compute_logits(
            self.logits_processor,
            self._layer(spec_step_idx).shared_head.head,
            hidden_states,
        )

    def process_weights_after_loading(self):
        for layer in self.model.layers.values():
            layer.self_attn.prepare_absorbed_weights()

    def load_weights(self, weights):
        def draft_weights():
            lm_head = None
            separate_heads = set()
            for name, weight in weights:
                name = name.replace("model.language_model.", "model.", 1)
                name = name.replace(
                    ".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj."
                )
                if name == "lm_head.weight":
                    lm_head = weight
                elif name == "model.embed_tokens.weight":
                    yield name, weight
                elif name.startswith("model.layers."):
                    layer = name.split(".", 3)[2]
                    if layer in self.model.layers:
                        name = name.replace(".mtp_block.", ".")
                        if name.endswith(".shared_head.head.weight"):
                            separate_heads.add(layer)
                        if name.endswith(".embed_tokens.weight"):
                            name = "model.embed_tokens.weight"
                        yield name, weight
            if lm_head is not None:
                for layer in self.model.layers.keys() - separate_heads:
                    yield f"model.layers.{layer}.shared_head.head.weight", lm_head

        return load_decoder_weights(self, draft_weights(), self.config.n_routed_experts)


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model("GlmLoopMTPModel", GlmLoopMTPModel)
