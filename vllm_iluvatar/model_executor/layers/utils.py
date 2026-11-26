# SPDX-License-Identifier: Apache-2.0
"""Iluvatar overrides for ``vllm.model_executor.layers.utils``."""

from __future__ import annotations

import logging
import os

import ixformer.inference.functions as ixf_ops
import torch

# Prefill FP8 path: M larger than this uses dynamic-act quant + fp8_per_channel_mm.
# Aligns with IXFORMER_W16A16_GEMV_MAX_BATCH default (decode / small-M stays BF16).
_PREFILL_FP8_MIN_M_DEFAULT = 16
logger = logging.getLogger(__name__)
_LOGGED_PREFILL_FP8 = False
_LOGGED_DECODE_FP8 = False


def process_unquantized_weights_after_loading(
    self: object,
    layer: torch.nn.Module,
) -> None:
    from vllm.model_executor.parameter import ModelWeightParameter

    # Missing stages can forward weight lookup to a module they do not own.
    # Only convert checkpoint parameters registered directly on this layer.
    weight = layer._parameters.get("weight")
    if not isinstance(weight, ModelWeightParameter):
        return

    new_weight = torch.nn.Parameter(
        weight.as_subclass(torch.Tensor),
        requires_grad=weight.requires_grad,
    )
    new_weight.__dict__.update(getattr(weight, "__dict__", {}))
    layer.register_parameter("weight", new_weight)


def _prefill_fp8_gemm_enabled() -> bool:
    return os.environ.get("VLLM_ILU_PREFILL_FP8_GEMM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _prefill_fp8_min_m() -> int:
    return int(
        os.environ.get(
            "VLLM_ILU_PREFILL_FP8_GEMM_MIN_M",
            str(_PREFILL_FP8_MIN_M_DEFAULT),
        )
    )


def _quant_weight_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16/FP16 weight [N,K] -> FP8 e4m3 + per-row (output-channel) scale [N]."""
    w = weight.detach()
    if not w.is_contiguous():
        w = w.contiguous()
    return ixf_ops.fp8_per_token_dynamic_scaled(w)


def _get_or_create_fp8_weight(
    layer: torch.nn.Module,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache per-channel FP8 weight on the layer (invalidated if data_ptr changes)."""
    ptr = weight.data_ptr()
    cached_ptr = getattr(layer, "_ilu_fp8_w_ptr", None)
    w_fp8 = getattr(layer, "_ilu_fp8_w", None)
    w_scale = getattr(layer, "_ilu_fp8_ws", None)
    if w_fp8 is not None and w_scale is not None and cached_ptr == ptr:
        return w_fp8, w_scale
    w_fp8, w_scale = _quant_weight_per_channel(weight)
    layer._ilu_fp8_w = w_fp8
    layer._ilu_fp8_ws = w_scale
    layer._ilu_fp8_w_ptr = ptr
    return w_fp8, w_scale


def _prefill_fp8_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Dynamic per-token act quant + cached per-channel weight FP8 GEMM."""
    orig_shape = x.shape
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()

    w_fp8, w_scale = _get_or_create_fp8_weight(layer, weight)
    global _LOGGED_PREFILL_FP8
    if not _LOGGED_PREFILL_FP8:
        _LOGGED_PREFILL_FP8 = True
        logger.info(
            "ILU: prefill FP8 GEMM M=%d K=%d N=%d",
            x2d.shape[0],
            x2d.shape[1],
            w_fp8.shape[0],
        )
    a_fp8, a_scale = ixf_ops.fp8_per_token_dynamic_scaled(x2d)

    bias_bf16 = None
    if bias is not None:
        bias_bf16 = bias if bias.dtype == torch.bfloat16 else bias.to(torch.bfloat16)

    out = ixf_ops.fp8_per_channel_mm(
        a_fp8,
        w_fp8,
        a_scale,
        w_scale,
        bias=bias_bf16,
    )
    # Kernel returns BF16; match caller dtype (usually BF16 for ASR).
    if out.dtype != x.dtype:
        out = out.to(x.dtype)
    return out.view(*orig_shape[:-1], weight.shape[0])


def _decode_fp8_gemv_enabled() -> bool:
    return os.environ.get("VLLM_ILU_DECODE_FP8_GEMV", "1").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _can_use_decode_fp8_gemv(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Use the fused low-M kernel for BF16 decoder projections."""
    if not (_prefill_fp8_gemm_enabled() and _decode_fp8_gemv_enabled()):
        return False
    if not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        return False
    m = x.numel() // x.shape[-1]
    n, k = weight.shape
    return 1 <= m <= 5 and n > 0 and n % 32 == 0 and 64 <= k <= 8192 and k % 64 == 0


def _decode_fp8_gemv(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    w_fp8, w_scale = _get_or_create_fp8_weight(layer, weight)
    out = torch.empty(
        (x2d.shape[0], w_fp8.shape[0]),
        dtype=torch.bfloat16,
        device=x.device,
    )
    bias_bf16 = None
    if bias is not None:
        bias_bf16 = bias if bias.dtype == torch.bfloat16 else bias.to(torch.bfloat16)
    ixf_ops.per_channel_gemv_bf16_fp8_bf16(
        x2d,
        w_fp8,
        w_scale,
        out,
        bias_bf16,
    )
    global _LOGGED_DECODE_FP8
    if not _LOGGED_DECODE_FP8:
        _LOGGED_DECODE_FP8 = True
        logger.info(
            "ILU: decode fused FP8 GEMV M=%d K=%d N=%d",
            x2d.shape[0],
            x2d.shape[1],
            w_fp8.shape[0],
        )
    return out.view(*orig_shape[:-1], weight.shape[0])


def _can_use_prefill_fp8(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not _prefill_fp8_gemm_enabled():
        return False
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if weight.dtype not in (torch.float16, torch.bfloat16):
        return False
    if x.ndim < 1 or weight.ndim != 2:
        return False
    k = x.shape[-1]
    if k != weight.shape[1]:
        return False
    # fp8_per_channel_mm: K >= 64 and K % 64 == 0
    if k < 64 or k % 64 != 0:
        return False
    m = x.numel() // k
    return m > _prefill_fp8_min_m()


def default_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    if (
        bias is None
        and x.dtype in (torch.half, torch.bfloat16)
        and weight.dtype == torch.float32
    ):
        return ixf_ops.mixed_type_linear(input=x, weight=layer.weight)
    if x.dtype == torch.float32:
        return torch.nn.functional.linear(x, weight, bias)

    # Low-M decode uses a fused BF16-input / FP8-weight GEMV. Larger prefill
    # batches retain the separate activation quantization + FP8 GEMM path.
    if _can_use_decode_fp8_gemv(x, weight):
        return _decode_fp8_gemv(layer, x, weight, bias)
    if _can_use_prefill_fp8(x, weight):
        return _prefill_fp8_linear(layer, x, weight, bias)

    # Route through the registered ixf_ops::linear custom op (has a fake impl)
    # so Dynamo can trace it for CUDA Graph capture instead of falling into
    # the raw C++ op which cannot run on symbolic/FakeTensor shapes.
    return ixf_ops.linear(x, weight, bias)
