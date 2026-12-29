# SPDX-License-Identifier: Apache-2.0
"""Next-token predictor for GLM-5.4 speculative decoding."""

import copy
import weakref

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
from vllm_iluvatar.model_executor.layers.utils import _weight_version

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


def _compute_aligned_vocab_shard(
    vocab_size: int, dp_size: int, dp_rank: int
) -> tuple[int, int] | None:
    """Partition ``[0, vocab_size)`` across ``dp_size`` ranks with 128-row
    (fallback 32-row) alignment and zero padding."""
    if dp_size <= 1 or dp_rank < 0 or dp_rank >= dp_size:
        return None
    align = 128 if vocab_size % 128 == 0 else (32 if vocab_size % 32 == 0 else 0)
    if align == 0:
        return None
    n_blocks = vocab_size // align
    if n_blocks < dp_size:
        return None
    base, rem = divmod(n_blocks, dp_size)
    start_blk = dp_rank * base + min(dp_rank, rem)
    count_blk = base + (1 if dp_rank < rem else 0)
    return start_blk * align, (start_blk + count_blk) * align


def _register_fp8_head_proxy(head: object, proxy: object) -> None:
    """Track bound MTP FP8 proxies weakly on ``head`` for target-side reloads."""
    existing_refs = getattr(head, "_ilu_fp8_proxies", None)
    alive: list[weakref.ref] = []
    already = False
    if existing_refs:
        for ref in existing_refs:
            obj = ref()
            if obj is None:
                continue
            if obj is proxy:
                already = True
            alive.append(ref)
    if not already:
        alive.append(weakref.ref(proxy))
    head._ilu_fp8_proxies = alive


def refresh_bound_fp8_head_proxies(head: object) -> int:
    """Refresh all live MTP FP8 proxies bound to ``head`` in place after reload."""
    refs = getattr(head, "_ilu_fp8_proxies", None)
    if not refs:
        return 0
    weight = getattr(head, "weight", None)
    weight_version = (
        _weight_version(weight)
        if isinstance(weight, torch.Tensor)
        else getattr(weight, "_version", None)
    )
    load_gen = getattr(head, "_ilu_load_generation", 0)
    alive: list[weakref.ref] = []
    refreshed = 0
    for ref in refs:
        proxy = ref()
        if proxy is None:
            continue
        alive.append(ref)
        if getattr(proxy, "_source_weight_id", None) == id(weight):
            proxy.refresh_from_head(head)
            proxy._source_weight_version = weight_version
            proxy._source_load_generation = load_gen
            refreshed += 1
    head._ilu_fp8_proxies = alive
    return refreshed


class _Fp8DraftLMHeadProxy:
    """Draft-only FP8 per-channel LM head proxy (replicated or DP-sharded)."""

    def __init__(
        self,
        head: torch.nn.Module,
        quant_config,
        *,
        dp_group=None,
    ) -> None:
        import ixformer.inference.functions as ixf_ops

        from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.linear.native_to_fp8 import (
            IluFp8PerChannelOnlineLinearMethod,
        )

        self.tp_size = head.tp_size
        self.shard_indices = head.shard_indices
        full_vocab, hidden_size = head.weight.shape
        self.is_dp_sharded = False
        self.vocab_start = 0
        self.vocab_end = full_vocab
        self.dp_size = 1
        self.dp_rank = 0
        self.dp_comm = None
        self._ixf_ops = ixf_ops

        shard_bounds = None
        dp_comm = (
            getattr(dp_group, "device_communicator", None)
            if dp_group is not None
            else None
        )
        if (
            dp_group is not None
            and dp_group.world_size > 1
            and head.tp_size == 1
            and getattr(dp_comm, "all_gather_into_tensor", None) is not None
        ):
            shard_bounds = _compute_aligned_vocab_shard(
                full_vocab, dp_group.world_size, dp_group.rank_in_group
            )

        if shard_bounds is not None:
            self.vocab_start, self.vocab_end = shard_bounds
            self.is_dp_sharded = True
            self.dp_size = dp_group.world_size
            self.dp_rank = dp_group.rank_in_group
            self.dp_comm = dp_comm
            weight_src = head.weight.data[
                self.vocab_start : self.vocab_end
            ].contiguous()
        else:
            weight_src = head.weight.data

        self.output_size_per_partition, self.input_size_per_partition = weight_src.shape
        self.weight, scale = ixf_ops.fp8_per_token_dynamic_scaled(weight_src)
        self.weight_scale = scale.reshape(-1)
        self._can_use_gemm = self.tp_size > 1
        method_config = copy.copy(quant_config)
        method_config.weight_block_size = None
        method_config.gemm_format = "TN"
        self.quant_method = IluFp8PerChannelOnlineLinearMethod(method_config)

        if self.is_dp_sharded:
            # One-time local warmup outside CUDA graph capture so ixmm and
            # packed argmax kernels initialize before graph capture runs.
            dummy = torch.zeros(
                (self.dp_size, hidden_size),
                dtype=head.weight.dtype,
                device=head.weight.device,
            )
            dummy_logits = self.quant_method.apply(self, dummy)
            dummy_keys = ixf_ops.vocab_row_argmax_key(
                dummy_logits, vocab_offset=self.vocab_start
            )
            ixf_ops.vocab_reduce_max_unpack_argmax(
                dummy_keys.unsqueeze(0).expand(self.dp_size, -1).contiguous()
            )

    def is_compatible_with_head(self, head) -> bool:
        """True when ``head.weight`` matches this proxy's sharded/replicated layout."""
        weight = getattr(head, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            return False
        full_vocab, hidden = weight.shape
        if (
            hidden != self.input_size_per_partition
            or weight.device != self.weight.device
            or getattr(head, "tp_size", 1) != self.tp_size
        ):
            return False
        if self.is_dp_sharded:
            bounds = _compute_aligned_vocab_shard(
                full_vocab, self.dp_size, self.dp_rank
            )
            return bounds == (self.vocab_start, self.vocab_end)
        return full_vocab == self.output_size_per_partition

    def refresh_from_head(self, head) -> None:
        """Re-quantize ``head.weight`` into existing FP8 buffers in place."""
        weight_src = (
            head.weight.data[self.vocab_start : self.vocab_end].contiguous()
            if self.is_dp_sharded
            else head.weight.data
        )
        new_weight, new_scale = self._ixf_ops.fp8_per_token_dynamic_scaled(weight_src)
        new_scale = new_scale.reshape(-1)
        if (
            self.weight.shape == new_weight.shape
            and self.weight.dtype == new_weight.dtype
            and self.weight.device == new_weight.device
            and self.weight_scale.shape == new_scale.shape
            and self.weight_scale.dtype == new_scale.dtype
            and self.weight_scale.device == new_scale.device
        ):
            ctx = (
                torch.inference_mode()
                if self.weight.is_inference()
                else torch.no_grad()
            )
            with ctx:
                self.weight.copy_(new_weight)
                self.weight_scale.copy_(new_scale)
        else:
            self.weight = new_weight
            self.weight_scale = new_scale

    def top_tokens_dp_sharded(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """DP-sharded FP8 LM head + packed int64 global argmax (requires DP lockstep)."""
        x = hidden_states.contiguous()
        num_local = x.shape[0]
        dp_size = self.dp_size
        gathered = torch.empty(
            (dp_size * num_local, x.shape[1]),
            dtype=x.dtype,
            device=x.device,
        )
        self.dp_comm.all_gather_into_tensor(gathered, x)
        logits_shard = self.quant_method.apply(self, gathered)
        packed_keys = self._ixf_ops.vocab_row_argmax_key(
            logits_shard, vocab_offset=self.vocab_start
        )
        gathered_keys = torch.empty(
            (dp_size, dp_size * num_local),
            dtype=torch.int64,
            device=x.device,
        )
        self.dp_comm.all_gather_into_tensor(gathered_keys.view(-1), packed_keys)
        local_keys = gathered_keys[
            :, self.dp_rank * num_local : (self.dp_rank + 1) * num_local
        ]
        return self._ixf_ops.vocab_reduce_max_unpack_argmax(local_keys)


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
    def __init__(
        self, vllm_config, config, prefix, physical, device, topk_indices_buffer=None
    ):
        super().__init__(
            vllm_config,
            config,
            f"{prefix}.mtp_block",
            (
                topk_indices_buffer
                if topk_indices_buffer is not None
                else _allocate_topk(vllm_config, config, device)
            ),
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
        seen: set[int] = set()
        for layer in self.layers.values():
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None:
                buf = getattr(self_attn, "topk_indices_buffer", None)
                if buf is not None and id(buf) not in seen:
                    seen.add(id(buf))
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
        shared_topk = _allocate_topk(vllm_config, config, layer_device)
        self.model.layers = nn.ModuleDict(
            {
                str(physical): GlmLoopMTPLayer(
                    vllm_config,
                    config,
                    f"{model_prefix}.layers.{physical}",
                    physical,
                    layer_device,
                    topk_indices_buffer=shared_topk,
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
        self._load_weights_called = False
        self._loaded_lm_head_layers: set[str] = set()
        self._in_dp_lockstep_capture = False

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
            and not proxy.is_dp_sharded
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
            and proxy.is_dp_sharded
            and hidden_states.is_cuda
            and (
                torch.cuda.is_current_stream_capturing()
                or getattr(self, "_in_dp_lockstep_capture", False)
            )
            and self.logits_processor.head_dtype in (None, hidden_states.dtype)
        ):
            return proxy.top_tokens_dp_sharded(hidden_states)
        if (
            proxy is not None
            and not proxy.is_dp_sharded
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

    def prepare_fp8_draft_lm_head(
        self,
        *,
        only_loaded: bool = False,
        allow_dp_shard: bool = False,
        force_refresh: bool = False,
    ) -> None:
        """Build (or finalize after target_lm_head attachment) FP8 draft LM head proxies."""
        from vllm.distributed import parallel_state as pstate

        from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import (
            IluFp8Config,
        )

        self.supports_dp_sharded_top_tokens = False
        if not (
            ilu_envs.VLLM_ILU_GLM_MTP_FP8_LM_HEAD
            and is_ivcore30()
            and isinstance(self.quant_config, IluFp8Config)
        ):
            return

        lp = self.logits_processor
        can_shard_lp = (
            allow_dp_shard
            and ilu_envs.VLLM_ILU_GLM_MTP_DP_SHARDED_LM_HEAD
            and not lp.logits_as_input
            and lp.soft_cap is None
            and lp.scale == 1.0
        )
        dp_group = getattr(pstate, "_DP", None) if can_shard_lp else None
        loaded_layers = getattr(self, "_loaded_lm_head_layers", set())
        all_sharded = True
        for layer_key, layer in self.model.layers.items():
            if layer_key not in loaded_layers and (
                only_loaded or not ilu_envs.VLLM_ILU_GLM_MTP_DP_SHARDED_LM_HEAD
            ):
                # Keep original shared target_lm_head unless DP-sharded draft
                # head opt-in is enabled (avoids +907 MiB replicated FP8 copy
                # on default paths after delayed target_lm_head mount).
                all_sharded = False
                continue
            head = layer.shared_head.head
            weight = getattr(head, "weight", None)
            dp_comm = (
                getattr(dp_group, "device_communicator", None)
                if dp_group is not None
                else None
            )
            use_dp = (
                dp_group
                if (
                    dp_group is not None
                    and dp_group.world_size > 1
                    and getattr(head, "tp_size", 1) == 1
                    and getattr(dp_comm, "all_gather_into_tensor", None) is not None
                    and weight is not None
                    and weight.ndim == 2
                    and lp.org_vocab_size == weight.shape[0]
                    and getattr(head, "bias", None) is None
                    and _compute_aligned_vocab_shard(
                        weight.shape[0], dp_group.world_size, dp_group.rank_in_group
                    )
                    is not None
                )
                else None
            )
            want_dp_shard = use_dp is not None
            weight_version = (
                _weight_version(weight)
                if isinstance(weight, torch.Tensor)
                else getattr(weight, "_version", None)
            )
            load_gen = getattr(head, "_ilu_load_generation", 0)
            existing = getattr(layer, "_fp8_head_proxy", None)
            if (
                existing is not None
                and getattr(existing, "_source_weight_id", None) == id(weight)
                and existing.is_dp_sharded == want_dp_shard
            ):
                unchanged = (
                    not force_refresh
                    and getattr(existing, "_source_weight_version", None)
                    == weight_version
                    and getattr(existing, "_source_load_generation", 0) == load_gen
                )
                _register_fp8_head_proxy(head, existing)
                if not unchanged:
                    existing.refresh_from_head(head)
                    existing._source_weight_version = weight_version
                    existing._source_load_generation = load_gen
                if not existing.is_dp_sharded:
                    all_sharded = False
                continue
            if (
                weight is not None
                and weight.is_cuda
                and weight.dtype in (torch.bfloat16, torch.float16)
                and weight.ndim == 2
                and weight.shape[0] % 32 == 0
                and weight.shape[1] % 64 == 0
            ):
                proxy = _Fp8DraftLMHeadProxy(head, self.quant_config, dp_group=use_dp)
                proxy._source_weight_id = id(weight)
                proxy._source_weight_version = weight_version
                proxy._source_load_generation = load_gen
                _register_fp8_head_proxy(head, proxy)
                layer._fp8_head_proxy = proxy
                if proxy.is_dp_sharded:
                    logger.info_once(
                        "GLM-Loop FP8 MTP: built DP-sharded FP8 lm_head shard=[%d:%d) (%d/%d rows, dp=%d)",
                        proxy.vocab_start,
                        proxy.vocab_end,
                        proxy.output_size_per_partition,
                        weight.shape[0],
                        proxy.dp_size,
                    )
                else:
                    all_sharded = False
                    logger.info_once(
                        "GLM-Loop FP8 MTP: built draft-only FP8 lm_head %s using FP8 Linear",
                        tuple(weight.shape),
                    )
            else:
                all_sharded = False
        self.supports_dp_sharded_top_tokens = len(self.model.layers) > 0 and all_sharded

    def process_weights_after_loading(self):
        for layer in self.model.layers.values():
            layer.self_attn.prepare_absorbed_weights()
        if (
            self.quant_config is not None
            and ilu_envs.VLLM_ILU_GLM_MTP_FP8_LM_HEAD
            and is_ivcore30()
        ):
            self.prepare_fp8_draft_lm_head(
                only_loaded=getattr(self, "_load_weights_called", False),
                allow_dp_shard=False,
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
        self._load_weights_called = True
        loaded_heads: set[str] = set()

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
                            loaded_heads.add(layer)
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
                        loaded_heads.add(layer)
                        yield f"model.layers.{layer}.shared_head.head.weight", lm_head

        loaded = load_decoder_weights(
            self, draft_weights(), self.config.n_routed_experts
        )
        for layer_key in loaded_heads:
            if layer_key in self.model.layers:
                layer = self.model.layers[layer_key]
                if self._refresh_or_invalidate_layer_fp8_proxy(layer):
                    head = layer.shared_head.head
                    weight = getattr(head, "weight", None)
                    head._ilu_skip_next_post_reload = (
                        id(weight),
                        _weight_version(weight)
                        if isinstance(weight, torch.Tensor)
                        else getattr(weight, "_version", None),
                    )
        self._loaded_lm_head_layers = loaded_heads
        return loaded

    def _refresh_or_invalidate_layer_fp8_proxy(self, layer: object) -> bool:
        """Refresh a compatible draft FP8 proxy in place, or invalidate if layout changed."""
        proxy = getattr(layer, "_fp8_head_proxy", None)
        if proxy is None:
            return False
        shared_head = getattr(layer, "shared_head", None)
        head = getattr(shared_head, "head", None)
        refresh_fn = getattr(proxy, "refresh_from_head", None)
        if head is None or not callable(refresh_fn):
            layer._fp8_head_proxy = None
            self.supports_dp_sharded_top_tokens = False
            return False
        compat_fn = getattr(proxy, "is_compatible_with_head", None)
        if callable(compat_fn):
            compatible = bool(compat_fn(head))
        else:
            weight = getattr(head, "weight", None)
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                compatible = False
            elif getattr(proxy, "is_dp_sharded", False):
                expected_in = getattr(proxy, "input_size_per_partition", None)
                compatible = expected_in is None or weight.shape[1] == expected_in
            else:
                expected_out = getattr(proxy, "output_size_per_partition", None)
                expected_in = getattr(proxy, "input_size_per_partition", None)
                compatible = (
                    expected_out is None or weight.shape[0] == expected_out
                ) and (expected_in is None or weight.shape[1] == expected_in)
        if not compatible:
            layer._fp8_head_proxy = None
            self.supports_dp_sharded_top_tokens = False
            return False
        weight = getattr(head, "weight", None)
        head._ilu_load_generation = getattr(head, "_ilu_load_generation", 0) + 1
        refresh_fn(head)
        proxy._source_weight_id = id(weight)
        proxy._source_weight_version = (
            _weight_version(weight)
            if isinstance(weight, torch.Tensor)
            else getattr(weight, "_version", None)
        )
        proxy._source_load_generation = head._ilu_load_generation
        _register_fp8_head_proxy(head, proxy)
        return True

    def _ilu_post_weight_reload(self) -> None:
        """Refresh bound draft FP8 proxies after independent draft reload / finish_weight_update."""
        for layer in self.model.layers.values():
            if getattr(layer, "_fp8_head_proxy", None) is None:
                continue
            shared_head = getattr(layer, "shared_head", None)
            head = getattr(shared_head, "head", None)
            if head is None:
                layer._fp8_head_proxy = None
                self.supports_dp_sharded_top_tokens = False
                continue
            skip_token = getattr(head, "_ilu_skip_next_post_reload", None)
            head._ilu_skip_next_post_reload = None
            weight = getattr(head, "weight", None)
            cur_token = (
                id(weight),
                _weight_version(weight)
                if isinstance(weight, torch.Tensor)
                else getattr(weight, "_version", None),
            )
            if skip_token is not None and skip_token == cur_token:
                continue
            self._refresh_or_invalidate_layer_fp8_proxy(layer)


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GlmLoopMTPModel",
        "vllm_iluvatar.models.glm_loop.mtp:GlmLoopMTPModel",
    )
