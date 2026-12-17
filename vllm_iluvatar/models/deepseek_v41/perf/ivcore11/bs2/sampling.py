# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) exact BF16 value-domain SMEM top-p sampling fast path."""

from __future__ import annotations

from typing import Any

import torch

from . import bs2_enabled, bs2_smem_topp_enabled, load_ivcore11_kernels

# Single high-water workspace per device (sliced to ``rows``), pre-allocated
# outside CUDA Graph capture and released on shutdown (zero unbounded VRAM).
_HIGH_WATER: dict[int, tuple[int, tuple[torch.Tensor, ...]]] = {}


def preallocate_sampling_workspace(device: torch.device | int, max_rows: int) -> None:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "preallocate_sampling_workspace must be called outside CUDA Graph capture"
        )
    if max_rows <= 0:
        return
    dev = torch.device("cuda", device) if isinstance(device, int) else device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    existing = _HIGH_WATER.get(idx)
    if existing is not None and existing[0] >= max_rows:
        return
    iv11 = load_ivcore11_kernels(strict=True)
    ws_map = iv11.dspark.make_bf16_smem_top_p_workspaces(max_rows, dev)
    _HIGH_WATER[idx] = (
        max_rows,
        (
            ws_map["chunk_max"],
            ws_map["cut_info"],
            ws_map["chunk_ties"],
            ws_map["hist65k"],
        ),
    )


def release_sampling_workspaces() -> None:
    _HIGH_WATER.clear()


def _slice_workspace(
    ws: tuple[torch.Tensor, ...], rows: int
) -> tuple[torch.Tensor, ...]:
    return tuple(t[:rows] for t in ws)


def try_bf16_smem_top_p(
    sampler: Any,
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
) -> torch.Tensor | None:
    if not (bs2_enabled() and bs2_smem_topp_enabled()):
        return None
    if (
        not isinstance(logits, torch.Tensor)
        or logits.ndim != 2
        or logits.dtype != torch.bfloat16
        or not logits.is_cuda
        or not logits.is_contiguous()
    ):
        return None
    rows, cols = int(logits.shape[0]), int(logits.shape[1])
    if rows <= 0 or cols <= 0 or cols > 262144:
        return None
    if (
        not isinstance(expanded_idx_mapping, torch.Tensor)
        or expanded_idx_mapping.ndim != 1
        or expanded_idx_mapping.shape[0] != rows
        or not expanded_idx_mapping.is_cuda
        or expanded_idx_mapping.device != logits.device
    ):
        return None

    states = getattr(sampler, "sampling_states", None)
    if states is None:
        return None
    temps = getattr(getattr(states, "temperature", None), "gpu", None)
    top_ps = getattr(getattr(states, "top_p", None), "gpu", None)
    if (
        not isinstance(temps, torch.Tensor)
        or not isinstance(top_ps, torch.Tensor)
        or temps.ndim != 1
        or top_ps.ndim != 1
        or temps.dtype != torch.float32
        or top_ps.dtype != torch.float32
        or not temps.is_cuda
        or not top_ps.is_cuda
        or temps.device != logits.device
        or top_ps.device != logits.device
        or not temps.is_contiguous()
        or not top_ps.is_contiguous()
    ):
        return None

    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None

    idx = expanded_idx_mapping.to(torch.int32).contiguous()
    dev = logits.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    entry = _HIGH_WATER.get(dev_idx)
    if entry is not None and entry[0] >= rows:
        ws = _slice_workspace(entry[1], rows)
    elif torch.cuda.is_current_stream_capturing():
        # Allocate call-scoped graph-private workspace without caching globally.
        ws_map = iv11.dspark.make_bf16_smem_top_p_workspaces(rows, dev)
        ws = (
            ws_map["chunk_max"],
            ws_map["cut_info"],
            ws_map["chunk_ties"],
            ws_map["hist65k"],
        )
    else:
        # Grow single high-water buffer cleanly outside capture.
        preallocate_sampling_workspace(dev, rows)
        ws = _slice_workspace(_HIGH_WATER[dev_idx][1], rows)

    out = torch.empty((rows, cols), dtype=torch.float32, device=dev)
    iv11.dspark.bf16_smem_top_p(logits, out, idx, temps, top_ps, *ws)
    return out
