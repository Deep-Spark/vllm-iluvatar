# SPDX-License-Identifier: Apache-2.0
"""Preserve sparse MLA index order while computing valid lengths."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseMetadata,
    )


@triton.jit
def remap_and_count(
    req,
    blocks,
    logical,
    physical,
    counts,
    width: tl.constexpr,
    block_size: tl.constexpr,
    table_width: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, width)
    request = tl.load(req + row)
    tokens = tl.load(logical + row * width + columns)
    pages = tokens // block_size
    valid = (tokens >= 0) & (pages < table_width)
    slot = tl.load(blocks + request * table_width + pages, mask=valid, other=0)
    mapped = tl.where(valid, slot * block_size + tokens % block_size, -1)
    tl.store(physical + row * width + columns, mapped)
    tl.store(counts + row, tl.sum((mapped >= 0).to(tl.int32), axis=0))


def try_fused_prefill_remap(
    indices: torch.Tensor, metadata: IluFlashMLASparseMetadata
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return physical indices and per-row valid counts for supported prefill batches."""
    request_ids = metadata.req_id_per_token
    block_table = metadata.block_table
    rows = indices.shape[0]
    if (
        metadata.num_decodes != 0
        or metadata.num_prefills == 0
        or metadata.block_size != 64
        or rows not in (4096, 4480, 6144)
        or indices.shape != (rows, 2048)
        or request_ids.shape != (rows,)
        or block_table.ndim != 2
        or any(
            tensor.dtype != torch.int32
            or not tensor.is_contiguous()
            or tensor.device != indices.device
            for tensor in (indices, request_ids, block_table)
        )
        or not indices.is_cuda
    ):
        return None

    mapped = torch.empty_like(indices)
    counts = torch.empty(rows, device=indices.device, dtype=torch.int32)
    remap_and_count[(rows,)](
        request_ids,
        block_table,
        indices,
        mapped,
        counts,
        2048,
        64,
        block_table.shape[1],
        num_warps=4,
    )
    return mapped, counts
