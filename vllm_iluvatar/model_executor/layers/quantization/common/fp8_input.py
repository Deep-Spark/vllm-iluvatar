# SPDX-License-Identifier: Apache-2.0
"""Shared per-token FP8 activation contract."""

from collections.abc import Callable
from typing import NamedTuple

import torch

_CLAMPED_SWIGLU_QUANTIZER: (
    Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor | None] | None
) = None


def register_clamped_swiglu_quantizer(
    fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor | None],
) -> None:
    """Register an optional fast clamped-SwiGLU FP8 quantizer hook."""
    global _CLAMPED_SWIGLU_QUANTIZER
    _CLAMPED_SWIGLU_QUANTIZER = fn


def unregister_clamped_swiglu_quantizer() -> None:
    """Clear the optional fast clamped-SwiGLU FP8 quantizer hook."""
    global _CLAMPED_SWIGLU_QUANTIZER
    _CLAMPED_SWIGLU_QUANTIZER = None


class IluFP8Input(NamedTuple):
    """Contiguous CUDA E4M3 [..., K], FP32 [..., 1] dequantization scales.

    The consumer owns bias, output conversion and tensor-parallel reduction.
    Row-parallel consumers must already own the local input shard.
    """

    values: torch.Tensor
    scales: torch.Tensor
    output_dtype: torch.dtype = torch.bfloat16


def try_quantize_clamped_swiglu(
    layer: torch.nn.Module, gate_up: torch.Tensor, limit: float
) -> IluFP8Input | None:
    """Fuse activation and quantization only for a local BF16 down projection."""
    import ixformer.inference.functions as ixfops

    if not (
        hasattr(ixfops, "clamped_swiglu_bf16_fp8")
        and 0 < limit < float("inf")
        and gate_up.is_cuda
        and gate_up.dtype == torch.bfloat16
        and gate_up.ndim == 2
        and gate_up.is_contiguous()
        and 0 < gate_up.shape[1] <= 16384
        and gate_up.shape[1] % 16 == 0
        and layer.tp_size == 1
        and layer.bias is None
        and not layer.reduce_results
        and layer.weight.dtype == torch.float8_e4m3fn
        and layer.weight.shape[1] * 2 == gate_up.shape[1]
    ):
        return None
    rows = gate_up.shape[0]
    scales = ixfops.alloc_readsafe_scale(1, rows, device=gate_up.device)[0]
    if _CLAMPED_SWIGLU_QUANTIZER is not None:
        values = _CLAMPED_SWIGLU_QUANTIZER(gate_up, scales, float(limit))
        if values is not None:
            return IluFP8Input(values, scales.view(rows, 1))
    values, scales = ixfops.clamped_swiglu_bf16_fp8(
        gate_up, limit, output_scales=scales, backend="ixformer_perf"
    )
    return IluFP8Input(values, scales.view(rows, 1))
