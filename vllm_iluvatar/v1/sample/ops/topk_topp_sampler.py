# SPDX-License-Identifier: Apache-2.0
"""Weighted-radix top-p masking shared by V1 and V2."""

from __future__ import annotations

import torch
from vllm.v1.sample.ops import topk_topp_sampler as _community

_original_apply_top_k_top_p = _community.apply_top_k_top_p


def apply_top_k_top_p(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> torch.Tensor:
    """Weighted-radix mask for supported V1 and V2 distributions."""
    if _native_top_p_available(logits, k, p):
        from ixformer.inference.functions import apply_top_p_radix

        return apply_top_p_radix(logits, p)
    return _original_apply_top_k_top_p(logits, k, p)


def _native_top_p_available(logits, k, p):
    # Keep Torch's unstable small-sort tie policy on the original path.
    # The radix mask follows the large-sort bit and token-ID ordering.
    if (
        k is not None
        or p is None
        or not logits.is_cuda
        or logits.dtype != torch.float32
        or logits.ndim != 2
        or not logits.is_contiguous()
        or logits.shape[1] <= 4096
        or not 0 < logits.shape[0] <= 65535
        or logits.numel() > 2**31 - 256
        or p.dtype != torch.float32
        or p.ndim != 1
        or p.shape[0] != logits.shape[0]
        or not p.is_contiguous()
        or p.device != logits.device
    ):
        return False
    from ixformer.inference import functions as F
    from ixformer.inference.backend_registry import current_cuda_arch

    return current_cuda_arch() in ("ivcore11", "ivcore30") and hasattr(
        F, "apply_top_p_radix"
    )
