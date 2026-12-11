# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) BS2 fused router gate + top-k softplus-sqrt selection.

Defaults to 100% lossless top-6 routing. Optional 3-tier DSpark-safe adaptive
weight-threshold pruning activates only when explicit
``VLLM_ILU_DSV41_ROUTER_{CORE,DEEP,MID}_{MIN_K,THRESH}`` env knobs are set.
"""

from __future__ import annotations

import re
from typing import Any

import torch

from vllm_iluvatar import envs

from . import ivcore11_bs2_enabled, load_ivcore11_kernels

_TMP_BUFS: dict[torch.device, tuple[torch.Tensor, ...]] = {}


def _extract_layer_id(layer_name: str) -> int:
    m = re.search(r"layers\.(\d+)", layer_name or "")
    return int(m.group(1)) if m else -1


def _resolve_prune_params(layer_name: str) -> tuple[int, float]:
    """Return ``(min_k, min_thresh)`` for ``layer_name`` (defaults to lossless 6, 0.0)."""
    lid = _extract_layer_id(layer_name)
    if lid < 0:
        return 6, 0.0
    if (
        envs.VLLM_ILU_DSV41_ROUTER_CORE_LO <= lid < envs.VLLM_ILU_DSV41_ROUTER_CORE_HI
        and envs.VLLM_ILU_DSV41_ROUTER_CORE_MIN_K < 6
        and envs.VLLM_ILU_DSV41_ROUTER_CORE_THRESH > 0.0
    ):
        return (
            envs.VLLM_ILU_DSV41_ROUTER_CORE_MIN_K,
            envs.VLLM_ILU_DSV41_ROUTER_CORE_THRESH,
        )
    if (
        envs.VLLM_ILU_DSV41_ROUTER_DEEP_LO <= lid < envs.VLLM_ILU_DSV41_ROUTER_DEEP_HI
        and envs.VLLM_ILU_DSV41_ROUTER_DEEP_MIN_K < 6
        and envs.VLLM_ILU_DSV41_ROUTER_DEEP_THRESH > 0.0
    ):
        return (
            envs.VLLM_ILU_DSV41_ROUTER_DEEP_MIN_K,
            envs.VLLM_ILU_DSV41_ROUTER_DEEP_THRESH,
        )
    if (
        envs.VLLM_ILU_DSV41_ROUTER_MID_LO <= lid < envs.VLLM_ILU_DSV41_ROUTER_MID_HI
        and envs.VLLM_ILU_DSV41_ROUTER_MID_MIN_K < 6
        and envs.VLLM_ILU_DSV41_ROUTER_MID_THRESH > 0.0
    ):
        return (
            envs.VLLM_ILU_DSV41_ROUTER_MID_MIN_K,
            envs.VLLM_ILU_DSV41_ROUTER_MID_THRESH,
        )
    return 6, 0.0


def try_fused_gate_route(
    hidden_states: torch.Tensor,
    gate_mod: Any,
    router: Any,
    ctx: Any,
    layer_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not ivcore11_bs2_enabled():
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
        or not w.is_contiguous()
    ):
        return None
    if (
        not getattr(router, "renormalize", False)
        or getattr(router, "routed_scaling_factor", 1.0) != 1.5
        or getattr(router, "_hash_indices_table", None) is not None
    ):
        return None
    bias = getattr(router, "e_score_correction_bias", None)
    if bias is None:
        return None
    bias_t = bias.data if hasattr(bias, "data") else bias
    if (
        bias_t.shape != (384,)
        or bias_t.dtype != torch.float32
        or not bias_t.is_contiguous()
    ):
        return None
    if getattr(ctx, "has_v41_image_tokens", False):
        return None

    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None

    is_pad = getattr(ctx, "is_padding", None) if ctx is not None else None
    pad_slice: torch.Tensor | None = None
    if is_pad is not None:
        pad_slice = is_pad[:12]
        if (
            pad_slice.dtype != torch.bool
            or not pad_slice.is_cuda
            or not pad_slice.is_contiguous()
        ):
            return None

    dev = hidden_states.device
    bufs = _TMP_BUFS.get(dev)
    if bufs is None:
        bufs = (
            iv11.router.make_router_partials(12, dev),
            torch.empty((12, 6), dtype=torch.float32, device=dev),
            torch.empty((12, 6), dtype=torch.int32, device=dev),
            torch.empty((12, 6), dtype=torch.int32, device=dev),
        )
        _TMP_BUFS[dev] = bufs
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
