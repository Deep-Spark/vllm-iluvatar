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
from vllm.model_executor.models.utils import (
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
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


def _make_chunked_draft_w8a8_method(original_method):
    """Create a chunked per-channel INT8 W8A8 method accepting prequant tuples."""
    from vllm_iluvatar.model_executor.layers.quantization.common.w8a8_linear import (
        IluW8A8Int8LinearMethod,
    )

    class _ChunkedDraftW8A8LinearMethod(IluW8A8Int8LinearMethod):
        def __init__(self, orig) -> None:
            super().__init__(
                orig,
                gemm_format="NN",
                mixed_strategy="CHANNEL",
                gemm_mode="PERF",
            )

        def _quantize(
            self, layer: torch.nn.Module
        ) -> tuple[torch.Tensor, torch.Tensor]:
            weight = layer.weight.detach()
            if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError(
                    "Draft W8A8 conversion requires a 2-D BF16/FP16 weight"
                )
            rows, cols = weight.shape
            quantized = torch.empty(
                (rows, cols), dtype=torch.int8, device=weight.device
            )
            scale = torch.empty((rows, 1), dtype=torch.float32, device=weight.device)
            # Chunk quantization along output rows to avoid 3x FP32 transient VRAM spikes.
            chunk_rows = 2048
            for start in range(0, rows, chunk_rows):
                end = min(start + chunk_rows, rows)
                w_chunk = weight[start:end].float()
                s_chunk = (
                    w_chunk.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
                )
                scale[start:end].copy_(s_chunk)
                quantized[start:end].copy_(
                    (w_chunk / s_chunk).round().clamp(-127, 127).to(torch.int8)
                )
                del w_chunk, s_chunk
            return quantized, scale

    return _ChunkedDraftW8A8LinearMethod(original_method)


def _convert_draft_eh_proj_w8a8(eh_proj: nn.Module) -> bool:
    """Convert draft-only BF16 ``eh_proj`` to W8A8 INT8 NN in-place.

    Uses ``IluW8A8Int8LinearMethod`` so ``apply()`` delegates straight to
    ``IluW8A8Int8LinearBackend.apply_weights``, which natively consumes
    prequantized ``(q, scale, dtype)`` tuples from ``mtp_enorm_hnorm_cat_int8``.
    Target-model weights are untouched.
    """
    from vllm_iluvatar.model_executor.layers.quantization.common.w8a8_linear import (
        IluW8A8Int8LinearMethod,
    )

    if isinstance(getattr(eh_proj, "quant_method", None), IluW8A8Int8LinearMethod):
        return False
    weight = getattr(eh_proj, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or (weight.shape[0] % 16) != 0
        or (weight.shape[1] % 16) != 0
    ):
        return False
    orig_shape = tuple(weight.shape)
    eh_proj.logical_widths = [weight.shape[0]]
    method = _make_chunked_draft_w8a8_method(eh_proj.quant_method)
    eh_proj.scheme = method.scheme
    method.process_weights_after_loading(eh_proj)
    eh_proj.quant_method = method
    logger.info_once(
        "GLM-Loop ivcore11 MTP: converted draft-only eh_proj %s to W8A8 INT8 (%s)",
        orig_shape,
        method.scheme.format,
    )
    return True


class GlmLoopMTPHead(nn.Module):
    def __init__(self, config, *, defer_lm_head: bool = False):
        super().__init__()
        self.norm = GlmLoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._quant_config = None
        if defer_lm_head:
            # Populated by load_eagle_model / _maybe_share_lm_head to avoid
            # allocating a duplicate ParallelLMHead during checkpoint loading.
            super().__setattr__("head", None)
        else:
            # Bypass __setattr__ W8A8 conversion during __init__ so checkpoint
            # weights load via ParallelLMHead.weight_loader before quantization
            # in process_weights_after_loading().
            super().__setattr__(
                "head", ParallelLMHead(config.vocab_size, config.hidden_size)
            )

    def __setattr__(self, name, value):
        if (
            name == "head"
            and value is not None
            and isinstance(value, nn.Module)
            and getattr(value, "weight", None) is not None
            and value.weight.is_cuda
            and value.weight.dtype == torch.bfloat16
            and value.weight.ndim == 2
            and ilu_envs.VLLM_ILU_GLM5NEXT_DRAFT_HEAD_W8A8
            and not is_ivcore30()
        ):
            from vllm_iluvatar.models.glm5next.mtp import _make_draft_head_w8a8

            value = _make_draft_head_w8a8(value)
            logger.info_once(
                "GLM-Loop ivcore11 MTP: attached draft-only W8A8 lm_head %s",
                tuple(value.weight.shape),
            )
        super().__setattr__(name, value)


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
        from vllm.distributed import get_pp_group

        defer_head = torch.device(device).type == "cuda" and get_pp_group().is_last_rank
        self.shared_head = GlmLoopMTPHead(config, defer_lm_head=defer_head)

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

            eh_w_dtype = getattr(getattr(self.eh_proj, "weight", None), "dtype", None)
            if (
                not is_ivcore30()
                and eh_w_dtype == torch.int8
                and hasattr(ixf_ops, "mtp_enorm_hnorm_cat_int8")
            ):
                logger.info_once(
                    "GlmLoopMTPLayer: using 1-kernel fused mtp_enorm_hnorm_cat_int8 for W8A8 eh_proj"
                )
                eh_q, eh_s = ixf_ops.mtp_enorm_hnorm_cat_int8(
                    embeddings,
                    previous,
                    text_positions.contiguous(),
                    self.enorm.weight.data,
                    self.hnorm.weight.data,
                    float(self.enorm.variance_epsilon),
                )
                eh_in = (eh_q, eh_s, embeddings.dtype)
            elif hasattr(ixf_ops, "mtp_enorm_hnorm_cat"):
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
        if (
            not is_ivcore30()
            and hidden.is_cuda
            and residual is not None
            and hidden.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and hidden.ndim == 2
            and hidden.shape[0] > 0
            and hidden.is_contiguous()
            and residual.is_contiguous()
            and (hidden.shape[1] % 8) == 0
            and getattr(getattr(self.shared_head.head, "weight", None), "dtype", None)
            == torch.int8
        ):
            import ixformer.inference.functions as ixf_ops

            from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
                register_activation_prequant,
                unregister_activation_prequant,
            )

            prev_ref = getattr(self, "_last_head_prequant_ref", None)
            if prev_ref is not None:
                unregister_activation_prequant(prev_ref[0])
                self._last_head_prequant_ref = None
            h_q, h_norm, _, h_s = ixf_ops.residual_rmsnorm_with_quant(
                hidden,
                self.shared_head.norm.weight.data,
                residual=residual,
                eps=float(self.shared_head.norm.variance_epsilon),
                return_normed=True,
            )
            register_activation_prequant(h_norm, h_q, h_s)
            self._last_head_prequant_ref = (h_norm, h_q, h_s)
            logger.info_once(
                "GlmLoopMTPLayer: fused shared_head.norm + INT8 prequant for W8A8 draft lm_head"
            )
            return h_norm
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


class GlmLoopMTPModel(nn.Module, SupportsPP, GlmLoopTextMRoPE, GlmLoopMoEModel):
    packed_modules_mapping = GlmLoopForCausalLM.packed_modules_mapping
    supports_draft_local_argmax = True
    supports_fused_all_step_draft_graph = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        draft = vllm_config.speculative_config.draft_model_config
        self.quant_config = vllm_config.quant_config
        self.config = config = draft.hf_text_config
        self.physical_layers = GlmLoopLayout.from_config(config).physical_layers
        from vllm.distributed import get_pp_group

        self.model = _GlmLoopMTPInnerModel()
        default_dev = torch.empty((), dtype=torch.bfloat16).device
        defer_embed = default_dev.type == "cuda" and get_pp_group().world_size == 1
        if defer_embed:
            # Shared with target model via llm_base_proposer._maybe_share_embeddings.
            self.model.embed_tokens = None
            layer_device = default_dev
        else:
            self.model.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size
            )
            layer_device = self.model.embed_tokens.weight.device
        model_prefix = maybe_prefix(prefix, "model")
        self.model.layers = nn.ModuleDict(
            {
                str(physical): GlmLoopMTPLayer(
                    vllm_config,
                    config,
                    f"{model_prefix}.layers.{physical}",
                    physical,
                    layer_device,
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
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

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
        layer = self._layer(spec_step_idx)
        proxy = getattr(layer, "_fp8_head_proxy", None)
        if (
            proxy is not None
            and hidden_states.is_cuda
            and self.logits_processor.head_dtype in (None, hidden_states.dtype)
        ):
            return _compute_logits(self.logits_processor, proxy, hidden_states)
        try:
            return _compute_logits(
                self.logits_processor,
                layer.shared_head.head,
                hidden_states,
            )
        finally:
            prev_ref = getattr(layer, "_last_head_prequant_ref", None)
            if prev_ref is not None:
                from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
                    unregister_activation_prequant,
                )

                unregister_activation_prequant(prev_ref[0])
                layer._last_head_prequant_ref = None

    def _get_greedy_metadata(
        self, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = logits.shape[0]
        capacity = 1 << (batch - 1).bit_length()
        key = (logits.device, capacity)
        cache = getattr(self, "_draft_greedy_metadata", None)
        if cache is None:
            cache = self._draft_greedy_metadata = {}
        metadata = cache.get(key)
        if metadata is None:
            metadata = (
                torch.arange(capacity, device=logits.device, dtype=torch.int32),
                torch.zeros(capacity, device=logits.device, dtype=torch.float32),
                torch.zeros(capacity, device=logits.device, dtype=torch.int64),
                torch.zeros(capacity, device=logits.device, dtype=torch.int64),
            )
            if not torch.cuda.is_current_stream_capturing():
                cache[key] = metadata
        return metadata

    def get_top_tokens(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        """Vocab-parallel greedy draft argmax with O(batch * 2 * tp) communication.

        Mathematically bit-exact to full-vocab ``all_gather + argmax`` (including
        lowest-index tie-breaking and NaN precedence) while avoiding full-vocab
        communication and full-vocab reduction kernels on every draft step.
        """
        layer = self._layer(spec_step_idx)
        proxy = getattr(layer, "_fp8_head_proxy", None)
        if (
            proxy is not None
            and hidden_states.is_cuda
            and self.logits_processor.head_dtype in (None, hidden_states.dtype)
        ):
            head = proxy
            cleanup_prequant = False
        else:
            head = layer.shared_head.head
            cleanup_prequant = True

        try:
            if not hidden_states.is_cuda:
                return _compute_logits(
                    self.logits_processor, head, hidden_states
                ).argmax(dim=-1)

            lp = self.logits_processor
            if lp.scale <= 0.0 and lp.scale != 1.0:
                raise ValueError(
                    "Local argmax reduction is not supported for non-positive "
                    "logit scaling factors."
                )
            logits = lp._apply_head(head, hidden_states, None)
            if lp.soft_cap is not None:
                logits = torch.tanh(logits / lp.soft_cap) * lp.soft_cap
            if lp.scale != 1.0:
                logits = logits * lp.scale
            num_pad = head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")

            tp_size = head.tp_size
            vocab_start = head.shard_indices.org_vocab_start_index
            if (
                logits.dtype in (torch.float32, torch.bfloat16)
                and logits.ndim == 2
                and logits.shape[0] > 0
                and logits.shape[1] > 0
                and logits.stride(1) == 1
                and head.shard_indices.org_vocab_end_index <= (1 << 24)
            ):
                from vllm.distributed import tensor_model_parallel_all_gather

                from vllm_iluvatar.model_executor.layers.greedy_tp import (
                    greedy_local_pair,
                    greedy_rank_winner,
                )

                local_pair = greedy_local_pair(
                    logits,
                    self._get_greedy_metadata(logits),
                    vocab_start,
                )
                if tp_size == 1:
                    return local_pair[:, 1].to(torch.int64)
                gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
                return greedy_rank_winner(
                    gathered.view(hidden_states.shape[0], tp_size, 2)
                )

            local_max_vals, local_max_indices = logits.max(dim=-1)
            global_indices = local_max_indices + vocab_start
            if tp_size == 1:
                return global_indices
            from vllm.distributed import tensor_model_parallel_all_gather

            local_pair = torch.stack(
                [local_max_vals.float(), global_indices.float()], dim=-1
            )
            gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
            gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
            max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
            top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
            return top_tokens.squeeze(-1).to(torch.int64)
        finally:
            if cleanup_prequant:
                prev_ref = getattr(layer, "_last_head_prequant_ref", None)
                if prev_ref is not None:
                    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
                        unregister_activation_prequant,
                    )

                    unregister_activation_prequant(prev_ref[0])
                    layer._last_head_prequant_ref = None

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
        elif ilu_envs.VLLM_ILU_GLM5NEXT_DRAFT_HEAD_W8A8 and not is_ivcore30():
            from vllm_iluvatar.models.glm5next.mtp import _make_draft_head_w8a8

            for layer in self.model.layers.values():
                _convert_draft_eh_proj_w8a8(layer.eh_proj)
                head = layer.shared_head.head
                weight = getattr(head, "weight", None)
                if (
                    weight is not None
                    and weight.is_cuda
                    and weight.dtype == torch.bfloat16
                    and weight.ndim == 2
                ):
                    layer.shared_head.head = _make_draft_head_w8a8(head)
                    logger.info_once(
                        "GLM-Loop ivcore11 MTP: built draft-only W8A8 lm_head %s",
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
                    if getattr(self.model, "embed_tokens", True) is not None:
                        base_embed = weight
                elif name.startswith("model.layers."):
                    layer = name.split(".", 3)[2]
                    if layer in self.model.layers:
                        name = name.replace(".mtp_block.", ".")
                        if name.endswith(".shared_head.head.weight"):
                            separate_heads.add(layer)
                            if self.model.layers[layer].shared_head.head is None:
                                continue
                        if name.endswith(".embed_tokens.weight"):
                            if getattr(self.model, "embed_tokens", True) is None:
                                continue
                            has_separate_embed = True
                            name = "model.embed_tokens.weight"
                        yield name, weight
            if base_embed is not None and not has_separate_embed:
                yield "model.embed_tokens.weight", base_embed
            if lm_head is not None:
                for layer in self.model.layers.keys() - separate_heads:
                    if self.model.layers[layer].shared_head.head is not None:
                        yield f"model.layers.{layer}.shared_head.head.weight", lm_head

        num_redundant = getattr(self, "num_redundant_experts", 0)
        if num_redundant > 0:
            return load_decoder_weights(
                self,
                draft_weights(),
                self.config.n_routed_experts,
                num_redundant_experts=num_redundant,
            )
        return load_decoder_weights(
            self,
            draft_weights(),
            self.config.n_routed_experts,
        )


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GlmLoopMTPModel",
        "vllm_iluvatar.models.glm_loop.mtp:GlmLoopMTPModel",
    )
