# SPDX-License-Identifier: Apache-2.0
"""Lossless weight decomposition for the native eager iHC prefill path."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_iluvatar.ilu_util.arch import is_ivcore11

if TYPE_CHECKING:
    from .hc import HYV4HCPreLayer

_GEMM_DIMS = (8, 24576)
_POST_ROWS = (4096, 4480, 6144)


def _packed(module: HYV4HCPreLayer) -> torch.Tensor | None:
    weight = module.hc_fn.weight
    # Inference tensors supplied by a replacement loader can change in place
    # without a version counter. They must not share packed data across calls.
    key = None if weight.is_inference() else (weight.data_ptr(), weight._version)
    cached = getattr(module, "_hy4_split_projection", None)
    if cached is not None and cached[0] is weight and cached[1] == key:
        return cached[2]
    high = weight.detach().bfloat16()
    remainder = weight.detach() - high.float()
    middle = remainder.bfloat16()
    residual = remainder - middle.float()
    low = residual.bfloat16()
    # Reconstruct every weight exactly, or keep the production projection.
    lossless = bool((residual == low.float()).all())
    packed = torch.cat((high, middle, low), dim=0) if lossless else None
    module._hy4_split_projection = (weight, key, packed) if key is not None else None
    return packed


def _split_input(x: torch.Tensor, *, with_post: bool) -> bool:
    rows = x.shape[0]
    return (
        is_ivcore11()
        and (rows in _POST_ROWS or (not with_post and rows == 2048))
        and x.shape == (rows, 4, 6144)
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and x.data_ptr() % 4 == 0
        and not torch.cuda.is_current_stream_capturing()
    )


def _post_inputs(branch: torch.Tensor, x: torch.Tensor, gates: torch.Tensor) -> bool:
    return (
        branch.shape == (x.shape[0], 6144)
        and gates.shape == (x.shape[0], 4)
        and branch.dtype == torch.bfloat16
        and gates.dtype == torch.float32
        and all(
            t.device == x.device and t.is_contiguous() and t.data_ptr() % 4 == 0
            for t in (branch, gates)
        )
    )


def try_projection(
    module: HYV4HCPreLayer,
    x: torch.Tensor,
    branch: torch.Tensor | None = None,
    post_in: torch.Tensor | None = None,
    *,
    row_stats: torch.Tensor | None = None,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | None
):
    """Return (reduced, gates[, updated_residual]) or None for native FP32."""
    if not _split_input(x, with_post=branch is not None):
        return None
    if (branch is None) != (post_in is None):
        return None
    if (
        branch is not None
        and post_in is not None
        and not _post_inputs(branch, x, post_in)
    ):
        return None
    if row_stats is not None and (
        branch is not None
        or row_stats.shape != (x.shape[0],)
        or row_stats.dtype != torch.float32
        or row_stats.device != x.device
        or not row_stats.is_contiguous()
    ):
        return None
    weight = module.hc_fn.weight
    if (
        weight.shape != _GEMM_DIMS
        or weight.dtype != torch.float32
        or weight.device != x.device
    ):
        return None
    packed = _packed(module)
    if packed is None:
        return None

    from ixformer.inference.functions.models.hy4.ihc.float.ihc_split import (
        ihc_prefill_statistics,
        ihc_split_projection,
    )

    residual = x
    if row_stats is None:
        updated, row_stats = ihc_prefill_statistics(
            x, branch, post_in, backend="ixformer_native"
        )
        residual = x if branch is None else updated
    reduced, gates = ihc_split_projection(
        residual,
        packed,
        module.hc_scale,
        module.hc_base,
        row_stats,
        module.layernorm_epsilon,
        module.hc_eps,
        module.magnitude,
        backend="ixformer_native",
    )
    return (reduced, gates) if branch is None else (reduced, gates, residual)


def try_post_with_statistics(
    branch: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (updated_residual, row_stats) for the next local layer."""
    if not _split_input(residual, with_post=True) or not _post_inputs(
        branch, residual, gates
    ):
        return None

    from ixformer.inference.functions.models.hy4.ihc.float.ihc_split import (
        ihc_prefill_statistics,
    )

    return ihc_prefill_statistics(residual, branch, gates, backend="ixformer_native")
