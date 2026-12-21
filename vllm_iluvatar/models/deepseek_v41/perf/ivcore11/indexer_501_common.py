# SPDX-License-Identifier: Apache-2.0
"""Role-agnostic split-INT8 helpers shared by Prefill and Decode 501 indexers."""

from __future__ import annotations

import torch
from dsv41_kernels.ivcore11 import sparse_indexer as dsv41_idx

_TOPK_SHORTLIST_CHUNK = 128


def _select_candidate_blocks_501(
    logits: torch.Tensor,
    row_ke: torch.Tensor,
    out: torch.Tensor,
    scratch: dict[str, torch.Tensor] | None = None,
) -> None:
    rows, width = logits.shape
    if rows == 0:
        return
    if width == 0:
        out.fill_(-1)
        return
    nblocks = (width + 7) // 8
    if nblocks < 2048:
        dsv41_idx.v41_fill_all_candidate_blocks(row_ke, 8, 1, out)
        return
    if (
        scratch is not None
        and rows <= scratch["l20_scores"].shape[0]
        and nblocks <= scratch["l20_scores"].shape[1]
        and 2 * rows <= scratch["l20_bounds_flat"].numel()
    ):
        scores = scratch["l20_scores"][:rows, :nblocks]
        bounds = scratch["l20_bounds_flat"][: 2 * rows].view(2, rows)
        dsv41_idx.v41_candidate_block_scores_bounded(
            logits, None, row_ke, 8, 1, scores, bounds
        )
        dsv41_idx.dsa_update_topk_indices(scores, bounds[0], bounds[1], 2048, out)
        dsv41_idx.v41_finalize_bounded_candidates(scores, bounds, out)
        return

    stride = (nblocks + 31) // 32 * 32
    for r0 in range(0, rows, _TOPK_SHORTLIST_CHUNK):
        r1 = min(rows, r0 + _TOPK_SHORTLIST_CHUNK)
        scores = logits.new_empty((r1 - r0, stride))[:, :nblocks]
        bounds = torch.empty((2, r1 - r0), dtype=torch.int32, device=logits.device)
        try:
            dsv41_idx.v41_candidate_block_scores_bounded(
                logits[r0:r1], None, row_ke[r0:r1], 8, 1, scores, bounds
            )
            dsv41_idx.dsa_update_topk_indices(
                scores, bounds[0], bounds[1], 2048, out[r0:r1]
            )
            dsv41_idx.v41_finalize_bounded_candidates(scores, bounds, out[r0:r1])
        finally:
            del scores, bounds


def _run_dsv41_logits_chunk(
    *,
    chunk,
    q_chunk: torch.Tensor,
    w_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    topk_tokens: int,
    candidate_blocks_chunk: torch.Tensor | None = None,
) -> None:
    """Compute one split-INT8 chunk and drop ``logits`` before returning.

    Keeping ``logits`` inside this per-chunk scope (with explicit ``del`` in
    ``finally``) guarantees consecutive long-context prefill and Decode SWA
    replay chunks never hold two full logits buffers simultaneously.
    """
    logits = dsv41_idx.dsa_indexer_mqa_logits_split(
        q_chunk,
        chunk.cu_seqlens_q,
        chunk.cu_seq_lens,
        kv_cache,
        kv_scales,
        chunk.block_table,
        w_chunk,
        max_q_len=chunk.max_q_len,
        max_kv_len=chunk.max_kv_len,
        max_context_len=chunk.max_context_len,
        valid_lens=chunk.valid_lens,
        bounded=True,
    )
    try:
        if candidate_blocks_chunk is not None:
            row_ke = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
            _select_candidate_blocks_501(
                logits, row_ke, candidate_blocks_chunk, scratch=None
            )
        dsv41_idx.dsa_update_topk_indices(
            logits,
            chunk.cu_seqlen_ks,
            chunk.cu_seqlen_ke,
            topk_tokens,
            out_chunk,
        )
    finally:
        del logits


def _can_use_501_split_int8(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_scales: torch.Tensor | None,
    weights: torch.Tensor,
    topk_tokens: int,
    out: torch.Tensor,
) -> bool:
    rows = q.shape[0]
    return bool(
        0 < rows <= 65535
        and q.dtype is torch.int8
        and q.ndim == 3
        and q.shape[1:] == (32, 128)
        and q.is_contiguous()
        and q.data_ptr() % 64 == 0
        and kv_scales is not None
        and kv_cache.dtype is torch.uint8
        and kv_cache.ndim == 3
        and kv_cache.shape[1] in (64, 256)
        and kv_cache.shape[2] == 128
        and kv_cache.data_ptr() % 64 == 0
        and weights.dtype is torch.float32
        and weights.shape == (rows, 32)
        and weights.is_contiguous()
        and topk_tokens == 512
        and out.shape == (rows, 512)
        and out.dtype is torch.int32
        and out.is_contiguous()
    )
