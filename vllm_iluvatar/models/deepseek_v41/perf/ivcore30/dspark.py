# SPDX-License-Identifier: Apache-2.0
"""V4.1 CQ draft context projection with vLLM-owned SWA pages."""

from functools import partial

import ixformer.inference.functions as ixf
import torch
from dsv41_kernels.ivcore30 import attention_writer
from vllm import _custom_ops as ops
from vllm import envs
from vllm.distributed import get_dp_group

from vllm_iluvatar.models.deepseek_v41.dspark import (
    DSparkMarkovHead,
    IluDSparkV41DraftModel,
    IluDSparkV41Model,
    LogitsProcessor,
    ParallelLMHead,
    ReplicatedLinear,
    RMSNorm,
    VllmConfig,
    VocabParallelEmbedding,
    _make_vocab_layer,
    copy,
    current_platform,
    deepcopy,
    get_pp_group,
    maybe_prefix,
    nn,
)

from ...dspark import _insert_context_kv
from . import ep_p2p
from .markov import BoundedGreedyMarkov
from .sharded_vocab import sample as sample_sharded_vocab


def _sample_small_greedy(sampler, spec, hidden, num_reqs):
    if (
        not 1 <= num_reqs <= 64
        or spec.draft_logits is not None
        or spec._draft_topk is not None
        or spec.use_confidence_head
        or getattr(spec, "use_acceptance_estimator", False)
    ):
        return False
    if sample_sharded_vocab(spec, hidden, num_reqs, sampler=sampler):
        return True
    if num_reqs > 16:
        return False
    logits = spec.model.compute_draft_logits_local(hidden)
    logits = logits.view(num_reqs, spec.num_speculative_steps, logits.shape[-1])
    return sampler.sample(spec, logits, num_reqs)


class CQDSparkModel(IluDSparkV41Model):
    def __init__(
        self, *, vllm_config: VllmConfig, prefix: str = "", owns_embedding: bool = True
    ) -> None:
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        self.num_hidden_layers = config.num_hidden_layers
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.num_dspark_layers = config.num_nextn_predict_layers
        if self.num_dspark_layers != 3 or any(
            config.compress_ratios[self.num_hidden_layers :]
        ):
            raise ValueError("V4.1 DSpark expects three pure-SWA draft layers")

        self.embed_tokens = _make_vocab_layer(
            VocabParallelEmbedding,
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
            owns_weight=owns_embedding,
        )
        self.main_proj = ReplicatedLinear(
            config.hidden_size * len(self.target_layer_ids),
            config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "main_proj"),
        )
        self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.topk_indices_buffer = torch.full(
            (vllm_config.scheduler_config.max_num_batched_tokens, config.index_topk),
            -1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        draft_config = deepcopy(config)
        draft_config.n_routed_experts = config.dspark_n_routed_experts
        draft_config.num_experts_per_tok = config.dspark_num_experts_per_tok
        draft_config.vision_n_layers = 0
        current_vllm_config = copy(vllm_config)
        current_vllm_config.model_config = copy(vllm_config.model_config)
        current_vllm_config.model_config.hf_config = draft_config
        current_vllm_config.model_config.hf_text_config = draft_config
        from . import cq_decoder_layer

        decoder_layer_cls = cq_decoder_layer(vllm_config)
        self.layers = nn.ModuleList(
            [
                decoder_layer_cls(
                    current_vllm_config,
                    maybe_prefix(prefix, f"layers.{self.num_hidden_layers + i}"),
                    topk_indices_buffer=self.topk_indices_buffer,
                )
                for i in range(self.num_dspark_layers)
            ]
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.confidence_head = None
        self._initial_pre_mix = torch.zeros(
            vllm_config.scheduler_config.max_num_batched_tokens,
            self.hc_mult,
            dtype=torch.float32,
            device=current_platform.device_type,
        )
        self._initial_pre_mix[:, 0] = 1
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            getattr(config, "draft_vocab_size", None) or config.vocab_size,
            config.dspark_markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
        )

    @staticmethod
    def prepare_greedy_draft(spec, model):
        sampler = BoundedGreedyMarkov.prepare(spec, model)
        return sampler

    @torch.no_grad()
    def prepare_context_projection(self) -> None:
        if envs.VLLM_BATCH_INVARIANT:
            raise ValueError(
                "V4.1 CQ joined projection requires dynamic W8A8 quantization"
            )
        weights = []
        scales = []
        layouts = []
        for layer in self.layers:
            attn = layer.attn
            linear = attn.fused_wqa_wkv
            weight = getattr(linear, "weight", None)
            scale = getattr(linear, "weight_scale", None)
            start = attn.q_lora_rank
            width = start + attn.head_dim
            if (
                not isinstance(weight, torch.Tensor)
                or weight.dtype != torch.int8
                or not isinstance(scale, torch.Tensor)
                or scale.dtype != torch.float32
                or scale.device != weight.device
                or tuple(scale.shape) not in ((width,), (width, 1))
                or getattr(linear, "bias", None) is not None
                or getattr(linear, "input_scale", None) is not None
                or attn.head_dim != 512
                or attn.kv_cache_dtype != "fp8_e4m3"
            ):
                raise ValueError("Unsupported V4.1 CQ draft context projection weights")
            if weight.shape == (self.hidden_size, width):
                layouts.append("NN")
                weights.append(weight[:, start:])
            elif weight.shape == (width, self.hidden_size):
                layouts.append("TN")
                weights.append(weight[start:, :])
            else:
                raise ValueError(f"Unexpected draft W8A8 weight shape {weight.shape}")
            scales.append(scale[start:].reshape(-1))
        layout = layouts[0]
        if len(set(layouts)) != 1 or len({w.device for w in weights}) != 1:
            raise ValueError(
                "Joined draft projections require a shared layout and device"
            )
        axis = 1 if layout == "NN" else 0
        if not hasattr(self, "_joined_weight"):
            self._joined_layout = layout
            self.register_buffer(
                "_joined_weight", torch.cat(weights, axis), persistent=False
            )
            self.register_buffer("_joined_scale", torch.cat(scales), persistent=False)
            return
        if (
            layout != self._joined_layout
            or weights[0].device != self._joined_weight.device
        ):
            raise ValueError("Draft W8A8 layout or device changed during weight reload")
        # Captured graphs reference these allocations across weight reloads.
        for i, (weight, scale) in enumerate(zip(weights, scales)):
            self._joined_weight.narrow(axis, i * 512, 512).copy_(weight)
            self._joined_scale.narrow(0, i * 512, 512).copy_(scale)
            attn = self.layers[i].attn
            if getattr(attn, "_context_wkv_weight", None) is not None:
                attn._context_wkv_weight.copy_(weight)
                attn._context_wkv_scale.copy_(scale.reshape_as(attn._context_wkv_scale))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        main_x: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        if context_slot_mappings is None or main_x.shape[0] == 0:
            return
        mappings = context_slot_mappings
        if isinstance(mappings, list):
            if len(mappings) != len(self.layers):
                raise ValueError("Expected one context slot mapping per draft layer")
            if all(mapping is None for mapping in mappings):
                return
        if main_x.ndim != 2 or main_x.dtype != torch.bfloat16:
            return super().precompute_and_store_context_kv(
                main_x, context_positions, context_slot_mappings
            )
        quantized, input_scale, _ = ops.scaled_int8_quant(
            main_x.contiguous(), None, None, symmetric=True
        )
        projected = main_x.new_empty((main_x.shape[0], self._joined_scale.numel()))
        ixf.w8a8(
            quantized,
            self._joined_weight,
            input_scale,
            self._joined_scale,
            None,
            format=self._joined_layout,
            output=projected,
            out_dtype=main_x.dtype,
        )
        if projected.is_cuda and self._insert_joined_context(
            projected, context_positions, mappings
        ):
            return
        for i, layer in enumerate(self.layers):
            slots = mappings[i] if isinstance(mappings, list) else mappings
            if slots is not None:
                attn = layer.attn
                kv = attn.kv_norm(projected.narrow(1, i * 512, 512).contiguous())
                _insert_context_kv(attn, kv, context_positions, slots)

    def _insert_joined_context(self, projected, positions, mappings):
        slots = (
            mappings if isinstance(mappings, list) else [mappings] * len(self.layers)
        )
        if (
            positions.ndim != 1
            or not positions.is_contiguous()
            or any(slot is None or not slot.is_contiguous() for slot in slots)
        ):
            return False
        atts = [layer.attn for layer in self.layers]
        # vLLM may rebind pages for a new cache plan. Read the current tensors
        # on each invocation, including the invocation used for graph capture.
        caches = [a.swa_cache_layer.kv_cache for a in atts]
        tables = [a.cos_sin for a in atts]
        scales = [a.kv_scale for a in atts]
        if (
            any(c.ndim != 3 or c.size(-1) != 512 or c.stride(1) != 512 for c in caches)
            or any(
                t is None or t.ndim != 2 or t.size(1) != 64 or t.dtype != torch.float32
                for t in tables
            )
            or any(not isinstance(s, (float, int)) for s in scales)
        ):
            return False
        attention_writer.context_kv_insert(
            projected,
            positions,
            [a.kv_norm.weight for a in atts],
            tables,
            caches,
            slots,
            scales,
            [a.eps for a in atts],
        )
        return True


class CQDraftModel(IluDSparkV41DraftModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Same Hybrid-EP budget as the target; draft MoE may init its own NVSM
        # communicator (different topk / expert count) during CUDA graph capture.
        from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
            _decode_max_tokens_per_rank_from_config,
            set_max_num_seqs,
        )

        set_max_num_seqs(_decode_max_tokens_per_rank_from_config(vllm_config))
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        self._vllm_config = vllm_config
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self.quant_config = vllm_config.quant_config
        # The drafter is built with pipeline_parallel_size=1, but it only runs
        # on the last PP rank. That rank's target embedding is a PPMissingLayer,
        # so the draft has to keep the checkpoint embedding instead of aliasing.
        self.load_own_embed_tokens = get_pp_group().world_size > 1
        if self.load_own_embed_tokens:
            self.has_own_embed_tokens = True
        # Block-FP8 shared experts round the intermediate axis up to a whole
        # number of TP shards, same as fp8_model / fp8_mtp.
        self.pad_shared_expert = (
            getattr(self.quant_config, "weight_block_size", None) is not None
            and not vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.model = CQDSparkModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            owns_embedding=self.load_own_embed_tokens or self.has_own_embed_tokens,
        )
        self.lm_head = _make_vocab_layer(
            ParallelLMHead,
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
            owns_weight=self.has_own_lm_head,
        )
        self._draft_steps = vllm_config.speculative_config.num_speculative_tokens
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def process_weights_after_loading(self) -> None:
        from vllm.config.compilation import CUDAGraphMode

        from .layer import prepare_cq_layer_weights

        prepare = getattr(self.model, "prepare_context_projection", None)
        if prepare is not None:
            prepare()
        prepare_cq_layer_weights(self.model.layers)
        cfg = getattr(self, "_vllm_config", None)
        if (
            cfg is None
            or cfg.parallel_config.use_ubatching
            or cfg.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        ):
            return
        try:
            dp_group = get_dp_group()
            if dp_group.world_size in (8, 16):
                ep_p2p.get_ep_p2p_context(
                    dp_group, 128 // dp_group.world_size, 3, vllm_config=cfg
                )
        except (AssertionError, RuntimeError):
            pass


def _capture_with_vocab_warmup(spec, capture):
    # The sharded sampler skips eager forwards. Warm its first BLAS call on
    # the stream vLLM selects for this descriptor, before capture begins.
    manager = spec.query_cudagraph_manager
    select_stream = manager._capture_stream
    group = get_dp_group()
    weight = spec.model.lm_head.weight
    width = weight.size(0) // group.world_size
    shard = weight.narrow(0, group.rank_in_group * width, width)
    warmed = set()

    def capture_stream(desc):
        stream = select_stream(desc)
        num_reqs = desc.num_reqs or min(desc.num_tokens, manager.max_num_reqs)
        key = (stream.cuda_stream, num_reqs)
        if 1 <= num_reqs <= 64 and key not in warmed:
            rows = num_reqs * spec.num_speculative_steps * group.world_size
            with torch.inference_mode(), torch.cuda.stream(stream):
                torch.nn.functional.linear(
                    weight.new_zeros((rows, weight.size(1))), shard
                )
            stream.synchronize()
            warmed.add(key)
        return stream

    manager._capture_stream = capture_stream
    try:
        return capture(spec)
    finally:
        manager._capture_stream = select_stream


def install_draft_sampling(spec):
    parallel = spec.vllm_config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.use_ubatching
        or spec.vllm_config.lora_config is not None
    ):
        return
    sampler = spec.model.model.prepare_greedy_draft(spec, spec.model)
    if sampler is None:
        return
    from .policy import dspark_steps

    allowed_steps = dspark_steps(spec.vllm_config)
    if (
        parallel.enable_expert_parallel
        and parallel.tensor_parallel_size == 1
        and parallel.data_parallel_size in (8, 16)
        and spec.num_speculative_steps in allowed_steps
        and spec.model.get_draft_vocab_shard() == (0, 0)
        and spec.model.lm_head.weight.dtype == torch.bfloat16
    ):
        spec._ilu_capture_with_vocab_warmup = partial(_capture_with_vocab_warmup, spec)
    spec._cq_markov_sampler = sampler
    original = spec._sample_sequential

    def sample_sequential(num_reqs, head_hidden):
        active_sampler = spec._cq_markov_sampler
        if (
            active_sampler is not None
            and 1 <= num_reqs <= 64
            and spec.draft_logits is None
            and spec._draft_topk is None
            and not spec.use_confidence_head
            and not getattr(spec, "use_acceptance_estimator", False)
        ):
            indices = spec.sample_indices[: num_reqs * spec.num_speculative_steps]
            if _sample_small_greedy(
                active_sampler, spec, head_hidden[indices], num_reqs
            ):
                return
        return original(num_reqs, head_hidden)

    spec._sample_sequential = sample_sequential


def _invalidate_draft_graphs(spec) -> bool:
    manager = getattr(spec, "query_cudagraph_manager", None)
    if manager is None:
        return False
    captured = manager._graphs_captured
    manager._graphs_captured = False
    manager.graphs.clear()
    return captured


def refresh_draft_sampling(spec):
    model = getattr(spec, "model", None)
    backbone = getattr(model, "model", None)
    try:
        prepare_context = getattr(backbone, "prepare_context_projection", None)
        if prepare_context is not None:
            prepare_context()

        sampler = getattr(spec, "_cq_markov_sampler", None)
        if sampler is None:
            return
        head = backbone.markov_head
        weight, embed = head.markov_w2.weight, head.markov_w1.weight
        if isinstance(sampler, BoundedGreedyMarkov):
            refreshed = sampler.refresh(weight, embed, model.markov_bias_local)
        else:
            sampler.refresh(weight, embed)
            refreshed = sampler
        torch.cuda.current_stream(weight.device).synchronize()
        if refreshed is not sampler:
            spec._cq_markov_sampler = refreshed
            if _invalidate_draft_graphs(spec):
                spec.capture()
    except Exception:
        # The weight transfer has already committed. Do not replay graphs with
        # pre-update bounds if refreshing or recapturing fails.
        spec._cq_markov_sampler = None
        _invalidate_draft_graphs(spec)
        raise
