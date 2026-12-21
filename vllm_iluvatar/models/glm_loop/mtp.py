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


class GlmLoopMTPHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = GlmLoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.head = ParallelLMHead(config.vocab_size, config.hidden_size)


class GlmLoopMTPLayer(GlmLoopDecoderLayer):
    def __init__(
        self, vllm_config, config, prefix, physical, device, topk_indices_buffer=None
    ):
        super().__init__(
            vllm_config,
            config,
            prefix,
            (
                topk_indices_buffer
                if topk_indices_buffer is not None
                else _allocate_topk(vllm_config, config, device)
            ),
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
        seen: set[int] = set()
        for layer in self.layers.values():
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None:
                buf = getattr(self_attn, "topk_indices_buffer", None)
                if buf is not None and id(buf) not in seen:
                    seen.add(id(buf))
                    buf[:num_slots] = buf[slot_ids]


class GlmLoopMTPModel(nn.Module, GlmLoopTextMRoPE, GlmLoopMoEModel):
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
        shared_topk = _allocate_topk(
            vllm_config, config, self.model.embed_tokens.weight.device
        )
        self.model.layers = nn.ModuleDict(
            {
                str(physical): GlmLoopMTPLayer(
                    vllm_config,
                    config,
                    f"{model_prefix}.layers.{physical}",
                    physical,
                    self.model.embed_tokens.weight.device,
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
        return _compute_logits(
            self.logits_processor,
            layer.shared_head.head,
            hidden_states,
        )

    def get_top_tokens(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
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
        return self.compute_logits(hidden_states, spec_step_idx).argmax(dim=-1)

    def prepare_fp8_draft_lm_head(
        self, *, only_loaded: bool = False, allow_dp_shard: bool = True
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
            and not lp.logits_as_input
            and lp.soft_cap is None
            and lp.scale == 1.0
        )
        dp_group = getattr(pstate, "_DP", None) if can_shard_lp else None
        loaded_layers = getattr(self, "_loaded_lm_head_layers", set())
        all_sharded = True
        for layer_key, layer in self.model.layers.items():
            head = layer.shared_head.head
            weight = getattr(head, "weight", None)
            use_dp = (
                dp_group
                if (
                    dp_group is not None
                    and weight is not None
                    and weight.ndim == 2
                    and lp.org_vocab_size == weight.shape[0]
                    and getattr(head, "bias", None) is None
                )
                else None
            )
            existing = getattr(layer, "_fp8_head_proxy", None)
            if (
                existing is not None
                and getattr(existing, "_source_weight_id", None) in (None, id(weight))
                and (not existing.is_dp_sharded or allow_dp_shard)
            ):
                if not existing.is_dp_sharded:
                    all_sharded = False
                continue
            if only_loaded and layer_key not in loaded_layers:
                # Defer until load_eagle_model attaches target_lm_head to sh.head.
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
        self.prepare_fp8_draft_lm_head(
            only_loaded=getattr(self, "_load_weights_called", False)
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
                    base_embed = weight
                elif name.startswith("model.layers."):
                    layer = name.split(".", 3)[2]
                    if layer in self.model.layers:
                        name = name.replace(".mtp_block.", ".")
                        if name.endswith(".shared_head.head.weight"):
                            separate_heads.add(layer)
                            loaded_heads.add(layer)
                        if name.endswith(".embed_tokens.weight"):
                            has_separate_embed = True
                            name = "model.embed_tokens.weight"
                        yield name, weight
            if base_embed is not None and not has_separate_embed:
                yield "model.embed_tokens.weight", base_embed
            if lm_head is not None:
                for layer in self.model.layers.keys() - separate_heads:
                    loaded_heads.add(layer)
                    yield f"model.layers.{layer}.shared_head.head.weight", lm_head

        loaded = load_decoder_weights(
            self, draft_weights(), self.config.n_routed_experts
        )
        self._loaded_lm_head_layers = loaded_heads
        return loaded


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GlmLoopMTPModel",
        "vllm_iluvatar.models.glm_loop.mtp:GlmLoopMTPModel",
    )
