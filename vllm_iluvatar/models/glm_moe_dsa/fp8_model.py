# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 on the official ZhipuAI FP8 weights (``GlmMoeDsaForCausalLM``).

The W4A8 chain in :mod:`.model` is reused wholesale; this module only swaps in
the FP8 attention variant and fixes up the two places where the official FP8
checkpoint's tensor set differs from the converted W4A8 one:

1. ``indexer.wk`` ships as FP8 (``weight`` + 128x128 ``weight_scale_inv``)
   while its fusion partner ``weights_proj`` stays BF16. The fused
   ``wk_weights_proj`` GEMM is an unquantised BF16 layer with no slot for a
   scale, so ``wk`` is dequantised to BF16 while streaming the checkpoint
   (:func:`dequant_indexer_wk`). Keeping the fusion is worth it: ``wk`` is
   tiny (tens of MiB across all layers) and splitting it back into two GEMMs
   would cost a kernel launch per layer in the indexer hot path.

2. ``kv_b_proj`` has no ``mla_bmm_w8a16`` entry to route it to the W4A8
   grouped-Marlin method, so the absorbed up-proj is rebuilt from the FP8
   weight -- see :mod:`.fp8_attention`.

Everything else the FP8 checkpoint needs is already handled by
``IluFp8Config``: dense linears requantise 128x128 block scale to per-channel
FP8 at load time, and MoE experts convert to ix30 FP4.

With ``additional_config.ilu_quant`` (guide 8 §8.6) the checkpoint instead
loads into the offline W4A8 NN layout: routed experts become W4A8 NN, the dense
and shared-expert Linears become per-channel W8A8, and ``kv_b_proj`` becomes
W8A16. Both deltas above then disappear -- ``fp8_attention`` hands
``kv_b_proj`` back to the base grouped-Marlin path, and the decoder re-arms the
fused RMSNorm+INT8 path below. Nothing here infers that conversion from the
checkpoint; it happens only when a group explicitly selects it.

Registered under the community arch name ``GlmMoeDsaForCausalLM``, which
overrides vLLM's own (NV-kernel) implementation.
"""

from collections.abc import Iterable

import torch
from vllm.logger import init_logger

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (  # noqa: E501
    supports_fp8_linear_input,
)
from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
    selected_native_backend,
)
from vllm_iluvatar.models.glm_moe_dsa.fp8_attention import IluGlmMoeDsaFp8MLAAttention
from vllm_iluvatar.models.glm_moe_dsa.model import (
    IluGlmMoeDsaDecoderLayer,
    IluGlmMoeDsaForCausalLM,
    IluGlmMoeDsaModel,
    _fuse_norm_quant_enabled,
)

logger = init_logger(__name__)


def _has_native_fused_add_rms_norm_fp8_quant() -> bool:
    """Avoid routing fused normalization through a reference-only backend."""
    return selected_native_backend("fused_add_rms_norm_fp8_quant")


_FP8_BLOCK = 128
_WK_WEIGHT_SUFFIX = ".indexer.wk.weight"
_WK_SCALE_SUFFIX = ".indexer.wk.weight_scale_inv"


def _block_dequant(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block: int = _FP8_BLOCK,
) -> torch.Tensor:
    """Dequantise a 128x128 block-scaled FP8 weight to BF16."""
    n, k = weight.shape
    expected = ((n + block - 1) // block, (k + block - 1) // block)
    if tuple(scale_inv.shape) != expected:
        raise ValueError(
            f"block scale shape {tuple(scale_inv.shape)} != {expected} "
            f"expected for a {n}x{k} weight at block size {block}"
        )
    expanded = (
        scale_inv.to(torch.float32)
        .repeat_interleave(block, dim=0)
        .repeat_interleave(block, dim=1)[:n, :k]
    )
    return (weight.to(torch.float32) * expanded).to(torch.bfloat16)


def dequant_indexer_wk(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Fold ``indexer.wk.weight_scale_inv`` into its weight, yielding BF16.

    Rewrites the stream so the downstream loader never sees the scale: by the
    time a name reaches ``stacked_params_mapping`` it looks exactly like the
    BF16 ``wk`` the W4A8 checkpoint ships. Weight and scale are paired
    whichever order they arrive in, since nothing guarantees they share a
    safetensors shard.
    """
    pending_weight: dict[str, torch.Tensor] = {}
    pending_scale: dict[str, torch.Tensor] = {}
    n_folded = 0

    for name, tensor in weights:
        if name.endswith(_WK_SCALE_SUFFIX):
            base = name[: -len(_WK_SCALE_SUFFIX)]
            weight = pending_weight.pop(base, None)
            if weight is None:
                pending_scale[base] = tensor
            else:
                n_folded += 1
                yield base + _WK_WEIGHT_SUFFIX, _block_dequant(weight, tensor)
            continue

        if name.endswith(_WK_WEIGHT_SUFFIX):
            base = name[: -len(_WK_WEIGHT_SUFFIX)]
            if tensor.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                # Already BF16 (e.g. a layer left out of the FP8 conversion).
                yield name, tensor
                continue
            scale = pending_scale.pop(base, None)
            if scale is None:
                pending_weight[base] = tensor
            else:
                n_folded += 1
                yield name, _block_dequant(tensor, scale)
            continue

        yield name, tensor

    if pending_weight or pending_scale:
        raise ValueError(
            "[GLM-5.2 FP8] unpaired indexer.wk tensors after streaming the "
            f"checkpoint: {sorted(pending_weight)} have no scale, "
            f"{sorted(pending_scale)} have no weight."
        )
    logger.info("[GLM-5.2 FP8] dequantised %d indexer.wk weights to BF16", n_folded)


def _consumer_quant_method(module: object) -> object:
    """The quant method that will actually consume ``module``'s input.

    ``FusedMoEFactory`` hands back a ``MoERunner``, which keeps the method on
    the nested ``RoutedExperts`` and exposes it only as the private
    ``_quant_method``. Reading ``quant_method`` off the runner silently yields
    ``None``, which would disarm the fusion for every MoE layer, so resolve
    through ``routed_experts`` first and refuse to guess when neither holds a
    method.
    """
    routed = getattr(module, "routed_experts", None)
    holder = module if routed is None else routed
    method = getattr(holder, "quant_method", None)
    if method is None:
        raise RuntimeError(
            f"{type(module).__name__} exposes no quant_method "
            f"(resolved through {type(holder).__name__}); cannot tell whether "
            "it can unpack the fused RMSNorm+INT8 triple"
        )
    return method


def _consumes_int8_tuple(module: object) -> bool:
    """True when ``module`` can unpack the fused ``(q, scales, ...)`` triple."""
    from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
        IluW4A8NNMoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
        IluW8A8Int8LinearBackend,
    )

    if isinstance(getattr(module, "scheme", None), IluW8A8Int8LinearBackend):
        return True
    # Routed experts carry no ``scheme``; W4A8 NN is the method that unpacks.
    method = _consumer_quant_method(module)
    return (
        isinstance(method, IluW4A8NNMoEMethod)
        or getattr(method, "supports_prequantized_input", False) is True
    )


class IluGlmMoeDsaFp8DecoderLayer(IluGlmMoeDsaDecoderLayer):
    mla_attention_cls = IluGlmMoeDsaFp8MLAAttention

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Runtime conversion can produce a mix of INT8 and FP8 consumers.
        # The inherited INT8 path requires every consumer to accept the triple.
        consumers = {"fused_qkv_a_proj": self.self_attn.fused_qkv_a_proj}
        if self.is_moe_layer:
            consumers["experts"] = self.mlp.experts
            if self.mlp.shared_experts is not None:
                consumers["shared_experts.gate_up_proj"] = (
                    self.mlp.shared_experts.gate_up_proj
                )
        else:
            consumers["gate_up_proj"] = self.mlp.gate_up_proj
        split = [name for name, m in consumers.items() if not _consumes_int8_tuple(m)]
        self.fuse_norm_quant_int8 = not split
        if self.fuse_norm_quant_int8:
            logger.info_once(
                "GLM-5.2 FP8: runtime quant converted every RMSNorm consumer; "
                "enabling the fused RMSNorm+INT8 path"
            )
        else:
            # Silence here is expensive: an unconverted consumer costs the
            # fused kernel on both norms of every layer it appears in.
            logger.info_once(
                "GLM-5.2 FP8: skipping INT8 RMSNorm fusion; these consumers "
                "cannot unpack the INT8 triple: %s",
                ", ".join(split),
            )

        tg300 = is_ivcore30()
        if tg300 and self.is_moe_layer and self.mlp.shared_experts is not None:
            self.mlp.experts.fold_packed_shared_residual = True

        native_norm_fp8 = tg300 and _has_native_fused_add_rms_norm_fp8_quant()
        self._fuse_input_norm_fp8 = native_norm_fp8 and supports_fp8_linear_input(
            self.self_attn.fused_qkv_a_proj
        )
        # Routed experts quantize their own inputs. Only a dense or shared
        # gate/up projection can reuse the norm's per-token FP8 result.
        mlp = self.mlp.shared_experts if self.is_moe_layer else self.mlp
        self._fuse_post_norm_fp8 = (
            native_norm_fp8
            and mlp is not None
            and supports_fp8_linear_input(mlp.gate_up_proj)
        )

    @staticmethod
    def _norm_forward(norm, consumer, x, residual, fuse, *args):
        if (
            not fuse
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.shape[0] <= 0
            or x.shape[1] % 8
            or (
                residual is not None
                and (
                    residual.shape != x.shape
                    or residual.dtype != x.dtype
                    or not residual.is_contiguous()
                )
            )
        ):
            if residual is None:
                normed, residual = norm(x), x
            else:
                normed, residual = norm(x, residual)
            return consumer(*args, normed), residual

        import ixformer.inference.functions as ixf_ops

        from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (  # noqa: E501
            register_activation_prequant,
            unregister_activation_prequant,
        )

        normed, updated, q, scale = ixf_ops.fused_add_rms_norm_fp8_quant(
            x,
            norm.weight,
            norm.variance_epsilon,
            residual=residual,
            norm_out=torch.empty_like(x),
        )
        register_activation_prequant(normed, q, scale)
        try:
            return consumer(*args, normed), x if residual is None else updated
        finally:
            unregister_activation_prequant(normed)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.fuse_norm_quant_int8
            or not (self._fuse_input_norm_fp8 or self._fuse_post_norm_fp8)
            or not _fuse_norm_quant_enabled()
            or not isinstance(hidden_states, torch.Tensor)
            or hidden_states.ndim != 2
            or hidden_states.shape[0] <= 0
        ):
            return super().forward(positions, hidden_states, residual)

        hidden_states, residual = self._norm_forward(
            self.input_layernorm,
            self.self_attn,
            hidden_states,
            residual,
            self._fuse_input_norm_fp8,
            positions,
        )
        fuse_post = self._fuse_post_norm_fp8 and (
            not self.is_moe_layer or hidden_states.shape[0] > 16
        )
        return self._norm_forward(
            self.post_attention_layernorm,
            self.mlp,
            hidden_states,
            residual,
            fuse_post,
        )


class IluGlmMoeDsaFp8Model(IluGlmMoeDsaModel):
    decoder_layer_cls = IluGlmMoeDsaFp8DecoderLayer

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(dequant_indexer_wk(weights))


class _W8A8TargetLMHeadLinearMethod:
    """Per-token dynamic INT8 x per-channel INT8 (TN) target LM head."""

    def apply(
        self,
        layer: "_W8A8TargetLMHeadProxy",
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import ixformer.inference.functions as ixf_ops

        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        n = layer.output_size_per_partition
        x_2d = x.reshape(-1, k).contiguous()
        if x_2d.shape[0] == 0:
            return torch.empty((*orig_shape, n), dtype=x.dtype, device=x.device)
        x_q, x_s = ixf_ops.scaled_int8_quant(x_2d)
        out = ixf_ops.w8a8(
            x_q,
            layer.weight,
            x_s,
            layer.weight_scale,
            bias=bias,
            format="TN",
            out_dtype=x.dtype,
        )
        return out.reshape(*orig_shape, n)


def _quantize_target_lm_head_w8a8(
    weight: torch.Tensor,
    *,
    qweight: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = weight.shape
    if qweight is None:
        qweight = torch.empty((n, k), dtype=torch.int8, device=weight.device)
    if scales is None:
        scales = torch.empty((n,), dtype=torch.float32, device=weight.device)
    step = 8192
    for n0 in range(0, n, step):
        n1 = min(n0 + step, n)
        wf = weight[n0:n1].float()
        amax = wf.abs().amax(dim=1)
        sc = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        scales[n0:n1] = sc
        qweight[n0:n1] = (
            torch.round(wf / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        )
    return qweight, scales


class _W8A8TargetLMHeadProxy:
    """Target-only W8A8 INT8 LM head proxy; original lm_head stays untouched."""

    def __init__(self, head: torch.nn.Module) -> None:
        self.tp_size = head.tp_size
        self.shard_indices = head.shard_indices
        w = head.weight.detach()
        self.output_size_per_partition, self.input_size_per_partition = w.shape
        self.weight, self.weight_scale = _quantize_target_lm_head_w8a8(w)
        self.quant_method = _W8A8TargetLMHeadLinearMethod()

    @torch.inference_mode()
    def refresh(self, head: torch.nn.Module) -> None:
        """Keep captured CUDA Graph tensor addresses intact across weight reloads."""
        if (
            head.weight.shape != self.weight.shape
            or head.weight.device != self.weight.device
            or head.tp_size != self.tp_size
            or head.shard_indices != self.shard_indices
        ):
            raise ValueError("W8A8 target lm_head layout changed during weight reload")
        _quantize_target_lm_head_w8a8(
            head.weight.detach(), qweight=self.weight, scales=self.weight_scale
        )


class IluGlmMoeDsaFp8ForCausalLM(IluGlmMoeDsaForCausalLM):
    """Top-level causal-LM for the official GLM-5.2 FP8 weights."""

    model_cls = IluGlmMoeDsaFp8Model
    _w8a8_lm_head_proxy: _W8A8TargetLMHeadProxy | None = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        if any(
            name == "lm_head.weight" or name.endswith(".lm_head.weight")
            for name in loaded
        ):
            self.refresh_w8a8_target_head(allow_meta=True)
        return loaded

    @torch.inference_mode()
    def refresh_w8a8_target_head(self, *, allow_meta: bool = False) -> None:
        """Build or refresh the target W8A8 LM head proxy in place."""
        import vllm.envs as vllm_envs

        import vllm_iluvatar.envs as ilu_envs
        from vllm_iluvatar.ilu_util.arch import is_ivcore30

        requested = ilu_envs.VLLM_ILU_GLM_TARGET_W8A8_LM_HEAD and is_ivcore30()
        if requested and getattr(vllm_envs, "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0) > 0:
            logger.warning_once(
                "GLM FP8 Target: skipping VLLM_ILU_GLM_TARGET_W8A8_LM_HEAD "
                "because VLLM_ILU_DP_VOCAB_GROUP_SIZE > 0 owns target lm_head "
                "projection."
            )
            requested = False
        if not requested and self._w8a8_lm_head_proxy is None:
            return
        weight = getattr(self.lm_head, "weight", None)
        if weight is not None and weight.device.type == "meta":
            if allow_meta:
                return
            raise ValueError("W8A8 target lm_head was not materialized after transfer")
        supported = (
            requested
            and weight is not None
            and weight.is_cuda
            and weight.dtype in (torch.bfloat16, torch.float16)
            and weight.ndim == 2
            and weight.shape[0] % 16 == 0
            and weight.shape[1] % 16 == 0
        )
        if self._w8a8_lm_head_proxy is not None:
            if not supported:
                raise ValueError(
                    "Cannot disable the active W8A8 target lm_head on reload"
                )
            self._w8a8_lm_head_proxy.refresh(self.lm_head)
        elif supported:
            self._w8a8_lm_head_proxy = _W8A8TargetLMHeadProxy(self.lm_head)
            logger.info_once(
                "GLM FP8 Target: built W8A8 INT8 lm_head proxy %s (TN)",
                tuple(weight.shape),
            )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        proxy = self._w8a8_lm_head_proxy
        if proxy is not None and self.logits_processor.head_dtype in (
            None,
            hidden_states.dtype,
        ):
            return self.logits_processor(proxy, hidden_states)
        return super().compute_logits(hidden_states)


def register_model() -> None:
    """Point the community ``GlmMoeDsaForCausalLM`` arch at the ilu FP8 impl.

    The official ZhipuAI FP8 checkpoint declares the community arch name, so
    unlike the converted W4A8 weights (``IluGlmMoeDsaForCausalLM``) there is no
    ilu-specific name to key off -- this override is what keeps the load off
    vLLM's NV-kernel path.

    The MTP draft is the opposite case: it gets its own ``IluGlmMoeDsaFp8MTPModel``
    name because the community router sends ``glm_moe_dsa`` drafts to the
    *generic* ``DeepSeekMTPModel``, shared with real DeepSeek checkpoints, so
    overriding that name would hijack them. ``config.speculative``'s
    ``_ILU_MTP_ARCH_MAP`` re-points the draft here instead.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GlmMoeDsaForCausalLM",
        "vllm_iluvatar.models.glm_moe_dsa.fp8_model:IluGlmMoeDsaFp8ForCausalLM",
    )
    ModelRegistry.register_model(
        "IluGlmMoeDsaFp8MTPModel",
        "vllm_iluvatar.models.glm_moe_dsa.fp8_mtp:IluGlmMoeDsaFp8MTP",
    )
