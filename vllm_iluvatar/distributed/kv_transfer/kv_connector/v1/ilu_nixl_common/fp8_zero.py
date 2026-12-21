# SPDX-License-Identifier: Apache-2.0
"""Dtype-safe KV zeroing for Iluvatar FP8 caches.

E4M3 ``index_fill_`` is unimplemented on CoreX. Contiguous tensors, dense
last-dim slices, and other 8-bit layouts all go through a uint8 view of the
same storage so decode post-process does not clone per page.
"""

from __future__ import annotations

import torch


def _byte_view(tensor: torch.Tensor) -> torch.Tensor:
    """uint8 view of ``tensor`` that keeps shape and strides."""
    if tensor.dtype == torch.uint8:
        return tensor
    try:
        return tensor.view(torch.uint8)
    except RuntimeError:
        view = torch.empty(0, dtype=torch.uint8, device=tensor.device)
        view.set_(
            tensor.untyped_storage(),
            tensor.storage_offset(),
            tensor.size(),
            tensor.stride(),
        )
        return view


def zero_tensor(tensor: torch.Tensor) -> None:
    """Zero ``tensor`` without an FP8 fill kernel."""
    if tensor.numel() == 0:
        return
    if tensor.dtype == torch.uint8 or tensor.element_size() != 1:
        tensor.zero_()
        return
    _byte_view(tensor).zero_()


def zero_cache_rows(cache: torch.Tensor, rows: torch.Tensor) -> None:
    """Zero whole cache pages (block-outermost dim 0)."""
    if cache.element_size() == 1:
        _byte_view(cache).index_fill_(0, rows, 0)
        return
    cache.index_fill_(0, rows, 0)


def zero_cache_block_tail(cache: torch.Tensor, block_id: int, zero_from: int) -> None:
    """Zero tokens ``[zero_from:]`` of one cache page.

    Production receive post-process calls this directly. Tests also cover
    the helper on its own so a later caller does not have to go through
    the worker method.
    """
    zero_tensor(cache[block_id, zero_from:])
