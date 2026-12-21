# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) BS2 fused router gate + top-k softplus-sqrt selection.

Defaults to 100% lossless top-6 routing. Optional 3-tier DSpark-safe adaptive
weight-threshold pruning activates only when explicit router pruning env knobs
(such as ``VLLM_ILU_DSV41_ROUTER_CORE_MIN_K`` / ``VLLM_ILU_DSV41_ROUTER_CORE_THRESH``)
are set.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from vllm import envs as vllm_envs

from . import (
    bs2_enabled,
    bs2_router_core_hi,
    bs2_router_core_lo,
    bs2_router_core_min_k,
    bs2_router_core_thresh,
    bs2_router_deep_hi,
    bs2_router_deep_lo,
    bs2_router_deep_min_k,
    bs2_router_deep_thresh,
    bs2_router_mid_hi,
    bs2_router_mid_lo,
    bs2_router_mid_min_k,
    bs2_router_mid_thresh,
    load_ivcore11_kernels,
)

# Pre-allocated OUTSIDE CUDA Graph capture by ``preallocate_router_buffers``;
# never lazily populated while a CUDA Graph capture stream is active.
_PREALLOC_BUFS: dict[int, tuple[torch.Tensor, ...]] = {}


def preallocate_router_buffers(device: torch.device | int) -> None:
    """Pre-allocate persistent router scratch outside CUDA Graph capture."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "preallocate_router_buffers must be called outside CUDA Graph capture"
        )
    dev = torch.device("cuda", device) if isinstance(device, int) else device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx in _PREALLOC_BUFS:
        return
    iv11 = load_ivcore11_kernels(strict=True)
    _PREALLOC_BUFS[idx] = (
        iv11.router.make_router_partials(12, dev),
        torch.empty((12, 6), dtype=torch.float32, device=dev),
        torch.empty((12, 6), dtype=torch.int32, device=dev),
        torch.empty((12, 6), dtype=torch.int32, device=dev),
    )


def release_router_buffers() -> None:
    """Release pre-allocated router scratch on worker shutdown."""
    _PREALLOC_BUFS.clear()


def _extract_layer_id(layer_name: str) -> int:
    m = re.search(r"layers\.(\d+)", layer_name or "")
    return int(m.group(1)) if m else -1


def _resolve_prune_params(layer_name: str) -> tuple[int, float]:
    """Return ``(min_k, min_thresh)`` for ``layer_name`` (defaults to lossless 6, 0.0)."""
    lid = _extract_layer_id(layer_name)
    if lid < 0:
        return 6, 0.0
    if (
        bs2_router_core_lo() <= lid < bs2_router_core_hi()
        and bs2_router_core_min_k() < 6
        and bs2_router_core_thresh() > 0.0
    ):
        return bs2_router_core_min_k(), bs2_router_core_thresh()
    if (
        bs2_router_deep_lo() <= lid < bs2_router_deep_hi()
        and bs2_router_deep_min_k() < 6
        and bs2_router_deep_thresh() > 0.0
    ):
        return bs2_router_deep_min_k(), bs2_router_deep_thresh()
    if (
        bs2_router_mid_lo() <= lid < bs2_router_mid_hi()
        and bs2_router_mid_min_k() < 6
        and bs2_router_mid_thresh() > 0.0
    ):
        return bs2_router_mid_min_k(), bs2_router_mid_thresh()
    return 6, 0.0


def try_fused_gate_route(
    hidden_states: torch.Tensor,
    gate_mod: Any,
    router: Any,
    ctx: Any,
    layer_name: str = "",
    *,
    input_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not bs2_enabled():
        return None
    if (
        hidden_states.shape != (12, 5120)
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or not hidden_states.is_contiguous()
    ):
        return None
    w = getattr(gate_mod, "weight", None)
    if (
        w is None
        or getattr(gate_mod, "bias", None) is not None
        or w.shape != (384, 5120)
        or w.dtype != torch.bfloat16
        or w.device != hidden_states.device
        or not w.is_contiguous()
    ):
        return None
    if (
        not getattr(router, "renormalize", False)
        or getattr(router, "routed_scaling_factor", 1.0) != 1.5
        or getattr(router, "_hash_indices_table", None) is not None
        or getattr(router, "capture_fn", None) is not None
    ):
        return None
    bias = getattr(router, "e_score_correction_bias", None)
    if bias is None:
        return None
    bias_t = bias.data if hasattr(bias, "data") else bias
    if (
        bias_t.shape != (384,)
        or bias_t.dtype != torch.float32
        or bias_t.device != hidden_states.device
        or not bias_t.is_contiguous()
    ):
        return None

    # Guard multimodal VL routing: fall back whenever image tokens may be present.
    if ctx is not None and (
        getattr(ctx, "ilu_v41_has_image_tokens", False)
        or getattr(ctx, "ilu_v41_image_token_pred", None) is not None
    ):
        return None
    if getattr(router, "bias_vl", None) is not None and input_ids is None:
        return None

    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None

    pad_slice: torch.Tensor | None = None
    if getattr(vllm_envs, "VLLM_MOE_SKIP_PADDING", False) and ctx is not None:
        is_pad = getattr(ctx, "is_padding", None)
        if is_pad is not None:
            if (
                not isinstance(is_pad, torch.Tensor)
                or is_pad.ndim != 1
                or is_pad.shape[0] < 12
                or is_pad.dtype != torch.bool
                or not is_pad.is_cuda
                or is_pad.device != hidden_states.device
                or not is_pad.is_contiguous()
            ):
                return None
            pad_slice = is_pad[:12]

    dev = hidden_states.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    bufs = _PREALLOC_BUFS.get(dev_idx)
    if bufs is None:
        # Allocate graph-private / call-scoped buffers without caching globally.
        bufs = (
            iv11.router.make_router_partials(12, dev),
            torch.empty((12, 6), dtype=torch.float32, device=dev),
            torch.empty((12, 6), dtype=torch.int32, device=dev),
            torch.empty((12, 6), dtype=torch.int32, device=dev),
        )
    partials, wt, ids, tei = bufs

    min_k, min_thresh = _resolve_prune_params(layer_name)
    iv11.router.router_gate_project_bs2(hidden_states, w, partials)
    if min_k < 6 and min_thresh > 0.0:
        iv11.router.router_select_pruned_bs2(
            partials,
            bias_t,
            wt,
            ids,
            tei,
            pad_slice,
            12,
            0,
            12,
            1.5,
            4,
            min_k,
            min_thresh,
        )
    else:
        iv11.router.router_select_bs2(
            partials,
            bias_t,
            wt,
            ids,
            tei,
            pad_slice,
            12,
            0,
            12,
            1.5,
            4,
        )
    return wt, ids
