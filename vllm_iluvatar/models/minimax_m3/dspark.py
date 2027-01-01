# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 DSpark: dense MiniMax decoder and shared vLLM DSpark protocol.

Reuse the context-cache/proposal interface, Markov head and confidence head;
the decoder preserves MiniMax's Gemma norms, partial RoPE and SwiGLU-OAI.
"""

import functools

import ixformer.inference.functions as ixf_ops
import torch
import torch.nn.functional as F
import vllm.model_executor.models.qwen3_dflash as qwen3_dflash
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3Attention,
    DFlashQwen3DecoderLayer,
    _add_global_draft_layer_exclusions,
    _get_dflash_fc_input_size,
    _resolve_layer_attention,
)
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.model_executor.models.utils import get_draft_quant_config, maybe_prefix

from .mxfp8.attention import MiniMAXGemmaRMSNorm
from .mxfp8.model import MiniMaxM3MLP

logger = init_logger(__name__)


@functools.lru_cache(maxsize=1)
def _ixmm_fp8_per_channel_available() -> bool:
    """True iff this build can run the context-KV projection on ixmm.

    The fast path below calls the FP8 per-channel GEMM directly instead of the
    QKV layers' own quant method, so it needs that op to exist in ixmm --
    ivcore11 offers only the ``torch`` backend for it, and executes MXFP8
    linears as INT8 anyway. Probing the registry rather than the architecture
    keeps this tied to what the kernel call actually requires.
    """
    try:
        import ixformer.inference.backend_registry as registry
    except ImportError:
        return False
    try:
        return all(
            "ixmm" in registry.registry.available_backends(op)
            for op in ("fp8_per_channel_mm", "fp8_per_channel_gemv")
        )
    except Exception:  # noqa: BLE001
        logger.warning(
            "Failed to probe the ixmm FP8 per-channel GEMM; projecting the "
            "DSpark context KV through the QKV layers instead.",
            exc_info=True,
        )
        return False


class IluMiniMaxDSparkDecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config,
        *,
        config,
        layer_idx,
        cache_config=None,
        quant_config=None,
        prefix="",
    ):
        torch.nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        window, causal = _resolve_layer_attention(config, layer_idx)
        self.self_attn = DFlashQwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            rope_parameters=config.rope_parameters,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            sliding_window=window,
            causal=causal,
            is_neox_style=True,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.self_attn.q_norm = MiniMAXGemmaRMSNorm(
            config.head_dim, config.rms_norm_eps
        )
        self.self_attn.k_norm = MiniMAXGemmaRMSNorm(
            config.head_dim, config.rms_norm_eps
        )
        self.mlp = MiniMaxM3MLP(
            config,
            config.dense_intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = MiniMAXGemmaRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = MiniMAXGemmaRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )


class IluMiniMaxDSparkModel(Qwen3DSparkModel):
    decoder_layer_cls = IluMiniMaxDSparkDecoderLayer

    def __init__(self, *, vllm_config, start_layer_id=0, prefix=""):
        # Mirrors DFlashQwen3Model and Qwen3DSparkModel construction, with
        # embed_tokens built on meta. The checkpoint omits both vocab weights;
        # load_dspark_model aliases the target embedding after construction.
        torch.nn.Module.__init__(self)
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.config = speculative_config.draft_model_config.hf_config
        self.vocab_size = self.config.vocab_size
        self.quant_config = get_draft_quant_config(vllm_config)
        _add_global_draft_layer_exclusions(
            self.quant_config,
            start_layer_id,
            self.config.num_hidden_layers,
        )
        drafter_config = getattr(self.config, "eagle_config", {})
        drafter_config.update(getattr(self.config, "dflash_config", {}))
        self.use_aux_hidden_state = drafter_config.get(
            "use_aux_hidden_state",
            getattr(self.config, "use_aux_hidden_state", True),
        )
        current_vllm_config = get_current_vllm_config()

        with torch.device("meta"):
            self.embed_tokens = qwen3_dflash.VocabParallelEmbedding(
                self.config.vocab_size,
                self.config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )

        self.mask_token_id = drafter_config.get(
            "mask_token_id", getattr(self.config, "mask_token_id", None)
        )
        self.mask_embedding = torch.nn.Parameter(
            torch.zeros(
                self.config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            ),
            requires_grad=False,
        )
        self.has_separate_mask_embedding = False
        self.layers = torch.nn.ModuleList(
            [
                self.decoder_layer_cls(
                    current_vllm_config,
                    config=self.config,
                    layer_idx=layer_idx,
                    cache_config=current_vllm_config.cache_config,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(
                        prefix, f"layers.{layer_idx + start_layer_id}"
                    ),
                )
                for layer_idx in range(self.config.num_hidden_layers)
            ]
        )
        if self.use_aux_hidden_state:
            self.fc = ReplicatedLinear(
                input_size=_get_dflash_fc_input_size(vllm_config),
                output_size=self.config.hidden_size,
                bias=False,
                params_dtype=vllm_config.model_config.dtype,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "fc"),
                return_bias=False,
            )
        self.hidden_norm = MiniMAXGemmaRMSNorm(
            self.config.hidden_size, self.config.rms_norm_eps
        )
        self.norm = MiniMAXGemmaRMSNorm(
            self.config.hidden_size, self.config.rms_norm_eps
        )
        self._context_kv_weights = None
        self._context_kv_scales = None

        config = self.config
        draft_vocab_size = (
            getattr(config, "draft_vocab_size", None) or config.vocab_size
        )
        self.markov_head = DSparkMarkovHead(
            config.vocab_size,
            draft_vocab_size,
            config.markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
            quant_config=self.quant_config,
            retain_weight_for_gather=(
                getattr(config, "dspark_draft_topk", None) is not None
            ),
        )
        self.confidence_head: DSparkConfidenceHead | None = None
        if getattr(config, "enable_confidence_head", False):
            with_markov = getattr(config, "confidence_head_with_markov", False)
            input_dim = config.hidden_size
            if with_markov:
                input_dim += config.markov_rank
            self.confidence_head = DSparkConfidenceHead(
                input_dim,
                prefix=maybe_prefix(prefix, "confidence_head"),
                bias=True,
                with_markov=with_markov,
            )

    def _build_context_kv_buffers(self, layers_attn, has_bias):
        super()._build_context_kv_buffers(layers_attn, has_bias)
        if (
            has_bias
            or not _ixmm_fp8_per_channel_available()
            or any(
                proj.weight.dtype is not torch.float8_e4m3fn
                or not hasattr(proj, "weight_scale")
                or proj.weight_scale.ndim not in (1, 2)
                for proj in self._context_qkv_projs
            )
        ):
            # Keep the existing projection path for other quantization methods.
            logger.info("MiniMax DSpark context KV-only MXFP8 path unavailable")
            return

        # This hook runs before the QKV layer's normal post-load requant. Copy
        # only KV rows, then apply that same block-to-channel requant to the
        # copy. The decoder's full QKV weight is processed independently later.
        kv_weights = []
        kv_scales = []
        for attn, proj in zip(layers_attn, self._context_qkv_projs, strict=True):
            start = attn.q_size
            assert proj.weight.shape[0] - start == 2 * attn.kv_size
            weight = proj.weight.detach()[start:].clone()
            scale = proj.weight_scale.detach()[start:]
            assert scale.shape[0] == weight.shape[0]
            if scale.ndim == 2:
                assert scale.shape[1] == weight.shape[1] // 32
                assert scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
                block_scale = (
                    scale
                    if scale.dtype is torch.float8_e8m0fnu
                    else scale.view(torch.float8_e8m0fnu)
                )
                weight, scale = ixf_ops.fp8_weight_block_to_channel_requant(
                    weight,
                    block_scale,
                    1,
                    32,
                    fp8_output=weight,
                )
            else:
                scale = scale.clone()
            kv_weights.append(weight)
            kv_scales.append(scale)
        self._context_kv_weights = tuple(kv_weights)
        self._context_kv_scales = tuple(kv_scales)
        self._context_k_norm_weights = torch.stack(
            [layer.self_attn.k_norm.weight.detach() for layer in self.layers]
        )
        logger.info(
            "MiniMax DSpark context uses %d KV-only MXFP8 projections with shared input quantization",
            len(kv_weights),
        )

    def _project_context_kv(
        self, context_states, num_ctx, num_layers, num_kv_heads, head_dim
    ):
        context = self.hidden_norm(context_states)
        if self._context_kv_weights is None:
            values = []
            for proj, q_size in zip(
                self._context_qkv_projs, self._context_q_sizes, strict=True
            ):
                qkv, _ = proj(context)
                values.append(qkv[:, q_size:].view(num_ctx, 2, num_kv_heads, head_dim))
            kv = torch.stack(values, dim=1).permute(2, 1, 0, 3, 4).contiguous()
            return kv[0], kv[1]
        else:
            # K/V are views; the cache writer accepts V's token stride.
            packed = torch.empty(
                (num_layers, num_ctx, 2, num_kv_heads, head_dim),
                device=context.device,
                dtype=context.dtype,
            )
            if num_ctx == 0:
                return packed[:, :, 0], packed[:, :, 1]
            qcontext, scale_context = ixf_ops.fp8_per_token_dynamic_scaled(
                context.reshape(-1, context.shape[-1])
            )
            for i, (weight, scale_weight) in enumerate(
                zip(self._context_kv_weights, self._context_kv_scales, strict=True)
            ):
                output = packed[i].view(num_ctx, 2 * num_kv_heads * head_dim)
                if num_ctx <= 16 and weight.shape[0] % 32 == 0:
                    ixf_ops.fp8_per_channel_gemv(
                        qcontext,
                        weight,
                        scale_context,
                        scale_weight,
                        output,
                        format="TN",
                        backend="ixmm",
                    )
                else:
                    ixf_ops.fp8_per_channel_mm(
                        qcontext,
                        weight,
                        scale_context,
                        scale_weight,
                        output,
                        backend="ixmm",
                    )
        return packed[:, :, 0], packed[:, :, 1]

    def _normalize_context_k(self, all_k):
        if self._context_kv_weights is not None:
            from vllm_iluvatar.model_executor.layers.layernorm import (
                batched_gemma_rms_norm,
            )

            return batched_gemma_rms_norm(
                all_k,
                self._context_k_norm_weights,
                self.layers[0].self_attn.k_norm.variance_epsilon,
            )
        return torch.stack(
            [layer.self_attn.k_norm(all_k[i]) for i, layer in enumerate(self.layers)],
            dim=0,
        )


class IluMiniMaxDSparkForCausalLM(Qwen3DSparkForCausalLM):
    model_cls = IluMiniMaxDSparkModel

    def __init__(self, *, vllm_config, prefix=""):
        # Mirrors DFlashQwen3ForCausalLM with the shared lm_head built on meta.
        # The DFlash constructor allocates the full vocab table only to discard
        # it when load_dspark_model aliases the target head.
        torch.nn.Module.__init__(self)
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.draft_model_config = speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        if getattr(self.config, "draft_vocab_size", None) is None:
            self.config.draft_vocab_size = getattr(self.config, "vocab_size", None)
        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = self.model_cls(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=target_layer_num,
        )

        logit_scale = getattr(self.config, "logit_scale", 1.0)
        with torch.device("meta"):
            self.lm_head = qwen3_dflash.ParallelLMHead(
                self.config.draft_vocab_size,
                self.config.hidden_size,
                quant_config=(
                    get_draft_quant_config(vllm_config)
                    if getattr(self.config, "has_own_lm_head", False)
                    else None
                ),
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        self.logits_processor = LogitsProcessor(
            self.config.draft_vocab_size, scale=logit_scale
        )
        self.target_vocab_size = vllm_config.model_config.get_vocab_size()
        if self.config.draft_vocab_size != self.target_vocab_size:
            self.draft_id_to_target_id = torch.nn.Parameter(
                torch.zeros(self.config.draft_vocab_size, dtype=torch.long),
                requires_grad=False,
            )
        else:
            self.draft_id_to_target_id = None

    def try_bind_target_context(self, target_model, output: torch.Tensor) -> bool:
        """Opt in only when the target can publish our projected auxiliary states.

        The runner guarantees sequential PP1/CP1 execution and owns ``output``
        until proposal finishes. Targets without this capability use the usual
        auxiliary-state export and community draft projection.
        """
        language = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        target = getattr(language, "model", None)
        bind = getattr(target, "bind_draft_context", None)
        return bool(bind(self.model.fc, output)) if callable(bind) else False

    def _finish_local_logits(self, logits: torch.Tensor) -> torch.Tensor:
        soft_cap = self.logits_processor.soft_cap
        if soft_cap is not None:
            logits = torch.tanh(logits / soft_cap) * soft_cap
        scale = self.logits_processor.scale
        if scale != 1.0:
            logits = logits * scale
        return logits

    def compute_draft_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.logits_processor._apply_head(self.lm_head, hidden_states, None)
        return self._finish_local_logits(logits)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def get_draft_vocab_shard(self) -> tuple[int, int]:
        indices = self.lm_head.shard_indices
        return indices.org_vocab_start_index, indices.num_org_vocab_padding

    def markov_bias_local(self, markov_embed: torch.Tensor) -> torch.Tensor:
        markov_w2 = self.model.markov_head.markov_w2
        indices = self.lm_head.shard_indices
        start = indices.org_vocab_start_index
        local_size = self.lm_head.num_embeddings_per_partition
        weight = markov_w2.weight
        if weight.shape[0] != local_size:
            if start + local_size > weight.shape[0]:
                raise ValueError(
                    f"MiniMax DSpark cannot select Markov rows [{start}:{start + local_size}] "
                    f"from weight shape {tuple(weight.shape)}"
                )
            weight = weight.narrow(0, start, local_size)

        head_dtype = self.logits_processor.head_dtype
        if head_dtype is None or head_dtype == markov_embed.dtype:
            logits = F.linear(markov_embed, weight)
        elif (
            head_dtype == torch.float32
            and markov_embed.is_cuda
            and markov_embed.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            flat = markov_embed.reshape(-1, markov_embed.shape[-1])
            logits = ixf_ops.gemm_bf16_bf16_fp32(flat, weight, format="TN")
            logits = logits.reshape(*markov_embed.shape[:-1], -1)
        else:
            logits = F.linear(markov_embed.to(head_dtype), weight.to(head_dtype))
        return self._finish_local_logits(logits)

    def load_weights(self, weights):
        expected = {
            "fc.weight",
            "hidden_norm.weight",
            "norm.weight",
            "markov_head.markov_w1.weight",
            "markov_head.markov_w2.weight",
            "confidence_head.proj.weight",
            "confidence_head.proj.bias",
        }
        # Projections must ship ``.weight_scale`` only when the draft module
        # was actually built with a scale-carrying linear method (MXFP8 on
        # ivcore30, W8A8 via the ``minimax_m31_dspark_w8a8`` recipe on
        # ivcore11). Deriving the contract from the module instead of
        # hardcoding the MXFP8 shape keeps the loader correct for either
        # construction and turns a module/checkpoint mismatch into an
        # actionable error rather than a generic "missing weights" list.
        module_param_names = {name for name, _ in self.model.named_parameters()}
        module_param_names.update(name for name, _ in self.model.named_buffers())
        has_scale_params = any(
            name.endswith(".weight_scale") for name in module_param_names
        )
        proj_suffixes = (
            (".weight", ".weight_scale") if has_scale_params else (".weight",)
        )
        for i in range(self.config.num_hidden_layers):
            stem = f"layers.{i}."
            expected.update(
                stem + name + ".weight"
                for name in (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "self_attn.q_norm",
                    "self_attn.k_norm",
                )
            )
            expected.update(
                stem + name + suffix
                for name in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                )
                for suffix in proj_suffixes
            )
        seen = set()

        def remap():
            for name, weight in weights:
                prefix = "language_model.model.dspark."
                if not name.startswith(prefix):
                    raise ValueError(
                        f"Unexpected MiniMax DSpark checkpoint tensor: {name}"
                    )
                name = name.removeprefix(prefix).replace(".decoder_layer.", ".")
                if name.startswith("final_norm."):
                    name = "norm." + name.removeprefix("final_norm.")
                name = name.replace("weight_scale_inv", "weight_scale")
                if name in seen or name not in expected:
                    if name.endswith(".weight_scale") and not has_scale_params:
                        raise ValueError(
                            "MiniMax DSpark checkpoint ships weight scales but "
                            "the draft projections were built unquantized; serve "
                            "a draft matching the module construction (e.g. the "
                            "minimax_m31_dspark_w8a8 recipe on ivcore11, or the "
                            "original MXFP8 draft on ivcore30)"
                        )
                    raise ValueError(
                        f"Duplicate/unexpected MiniMax DSpark tensor: {name}"
                    )
                seen.add(name)
                yield name, weight

        result = super().load_weights(remap())
        if seen != expected:
            raise ValueError(
                f"Missing MiniMax DSpark weights: {sorted(expected - seen)}"
            )
        logger.info(
            "MiniMax DSpark loaded %d/%d checkpoint tensors; target layers=%s",
            len(seen),
            len(expected),
            self.config.dspark_target_layer_ids,
        )
        return result


def register_model():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "DSparkMiniMaxDraftModel",
        "vllm_iluvatar.models.minimax_m3.dspark:IluMiniMaxDSparkForCausalLM",
    )
