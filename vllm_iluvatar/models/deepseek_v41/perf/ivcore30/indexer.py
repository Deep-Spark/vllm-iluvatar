# SPDX-License-Identifier: Apache-2.0
"""Select 512 tokens directly from the CQ H32 FP8 candidate blocks."""

import os
import re

import ixformer.inference.functions as ixfops
import torch
from dsv41_kernels.ivcore30 import sparse_indexer
from vllm import envs
from vllm.forward_context import get_forward_context

from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
    _indexer_logits_and_topk,
    _mqa_logits_for_candidates,
    _two_level_filter,
)

from . import settings


def _has_topk_slices_override() -> bool:
    match = re.match(
        r"[ \t\n\r\v\f]*([+-]?[0-9]+)", os.environ.get("IXFORMER_DSA_TOPK_SLICES", "")
    )
    return bool(match) and int(match[1]) != 0


def _direct_topk_enabled() -> bool:
    return (
        bool(settings.VLLM_ILU_DSV41_DECODE_DIRECT_TOPK)
        and not _has_topk_slices_override()
        and hasattr(torch.ops.dsv41_ivcore30, "decode_two_topk_out")
        and hasattr(torch.ops.dsv41_ivcore30, "steady_row_topk_out")
        and hasattr(torch.ops.dsv41_ivcore30, "prefill_row_topk_out")
    )


def _dense(tensor, dtype, shape, device):
    return (
        tensor is not None
        and tensor.dtype == dtype
        and tensor.shape == shape
        and tensor.device == device
        and tensor.is_contiguous()
    )


def _matrix(tensor, shape, device):
    rows, width = shape
    return (
        tensor.device == device
        and tensor.dtype == torch.int32
        and tensor.shape == shape
        and tensor.stride(1) == 1
        and 0 < width <= tensor.stride(0) <= (2**32 - 1) // rows
    )


def _candidate_scores(
    *,
    candidate_blocks,
    candidate_write,
    candidate_block_size,
    topk_tokens,
    owned_logits,
    previous_extent,
    initialized_decode,
    packed_queries,
    kv_scales,
    q,
    cu_seqlens_q,
    cu_seqlens_kv,
    kv_cache,
    block_table,
    weights,
    cu_seqlen_ks,
    cu_seqlen_ke,
    topk_indices_buffer,
    max_q_len,
    max_context_len,
    valid_lens,
    token_start,
    token_end,
    logits,
    **unused,
):
    if (
        candidate_blocks is None
        or candidate_write
        or candidate_block_size != 8
        or topk_tokens != 512
        or initialized_decode
        or packed_queries
        or kv_scales is not None
        or owned_logits is not None
        or previous_extent is not None
        or not q.is_cuda
        or q.ndim != 3
    ):
        return False
    device, rows = q.device, q.shape[0]
    requests, width = cu_seqlens_q.numel() - 1, max_context_len
    if not (
        1 <= rows <= 256
        and 1 <= max_q_len <= 6
        and rows == requests * max_q_len
        # Older CQ wheels only implement the original 64K-128K interval.
        and (
            65536 <= width <= 131072
            or (8 <= width <= 1048576 and settings.VLLM_ILU_DSV41_EXTENDED_INDEXER)
        )
        and width % 8 == 0
        and _dense(q, torch.float8_e4m3fn, (rows, 32, 128), device)
        and q.data_ptr() % 64 == 0
        and kv_cache.ndim == 3
        and kv_cache.device == device
        and kv_cache.dtype == torch.uint8
        and kv_cache.shape[1:] == (128, 132)
        and 0 < kv_cache.shape[0] < 2**32
        and kv_cache.stride()[1:] == (132, 1)
        and 128 * 132 <= kv_cache.stride(0) < 2**32
        and kv_cache.stride(0) % 4 == 0
        and kv_cache.data_ptr() % 4 == 0
        and _dense(weights, torch.float32, (rows, 32), device)
        and block_table.ndim == 2
        and _matrix(block_table, (requests, block_table.shape[1]), device)
        and _dense(cu_seqlens_q, torch.int32, (requests + 1,), device)
        and _dense(cu_seqlens_kv, torch.int32, (requests + 1,), device)
        and all(
            _dense(t, torch.int32, (rows,), device)
            for t in (cu_seqlen_ks, cu_seqlen_ke, valid_lens)
        )
        and _dense(topk_indices_buffer, torch.int32, (rows, 512), device)
    ):
        return False
    ids = candidate_blocks[token_start:token_end]
    if not _matrix(ids, (rows, 2048), device):
        return False
    slices = sparse_indexer.topk_slices(rows, width)
    # CQ fused kernels implement 4-slice (row_order=False) and 1-slice row-per-block
    # (row_order=True) tie ordering. Dispatching slices=2 (rows=33..48) and slices=8
    # (rows<=4) with row_order=True preserves score-exact Top-512 while avoiding fallback.
    if width <= 131072 and slices not in (0, 2, 4, 8):
        return False
    sparse_indexer.candidate_mqa_topk_out(
        q,
        kv_cache,
        weights,
        block_table,
        cu_seqlens_kv,
        valid_lens,
        cu_seqlen_ks,
        cu_seqlen_ke,
        ids,
        topk_indices_buffer,
        max_q_len,
        width,
        width > 131072 or slices != 4,
    )
    return True


def _select_topk(scores, starts, ends, k, out):
    if scores.ndim == 2 and scores.is_cuda and k == 512:
        rows, width = scores.shape
        if (
            6 <= rows <= 24
            and 65536 <= width <= 131072
            and width % 2 == 0
            and scores.dtype == torch.bfloat16
            and scores.is_contiguous()
            and scores.data_ptr() % 4 == 0
            and _dense(starts, torch.int32, (rows,), scores.device)
            and _dense(ends, torch.int32, (rows,), scores.device)
            and _dense(out, torch.int32, (rows, 512), scores.device)
            and sparse_indexer.topk_slices(rows, width) == 4
        ):
            sparse_indexer.window_topk_out(scores, starts, ends, out)
            return
    ixfops.dsa_update_topk_indices(scores, starts, ends, k, out)


def _dense_scores(
    *,
    candidate_blocks,
    candidate_write,
    candidate_block_size,
    topk_tokens,
    owned_logits,
    previous_extent,
    initialized_decode,
    packed_queries,
    kv_scales,
    q,
    cu_seqlens_q,
    cu_seqlens_kv,
    kv_cache,
    block_table,
    weights,
    cu_seqlen_ks,
    cu_seqlen_ke,
    topk_indices_buffer,
    max_q_len,
    max_kv_len,
    max_context_len,
    valid_lens,
    token_start,
    token_end,
    logits,
    **unused,
):
    if (
        (candidate_blocks is not None and not candidate_write)
        or max_q_len not in (4, 6)
        or topk_tokens != 512
        or not q.is_cuda
        or initialized_decode
        or packed_queries
        or kv_scales is not None
        or owned_logits is not None
        or previous_extent is not None
        or q.ndim != 3
        or kv_cache.ndim != 3
    ):
        return False
    rows, device = q.shape[0], q.device
    page, width = kv_cache.shape[1], max_context_len
    requests = cu_seqlens_q.numel() - 1
    if not (
        (page, candidate_write, candidate_blocks is not None)
        in ((64, False, False), (128, True, True))
        and (page == 64 or candidate_block_size == 8)
        and (width == page * 1024 or (page == 64 and width == 131072))
        and 4 <= rows <= 256
        and rows == max_q_len * requests
        # Keep benchmarked EP8 MTP-3 buckets unconditionally enabled;
        # VLLM_ILU_DSV41_DECODE_DIRECT_TOPK widens coverage to all 4-query batches with 4 <= rows <= 128.
        and (
            max_q_len == 6
            or rows in (4, 8, 16, 32, 64, 128)
            or (
                bool(settings.VLLM_ILU_DSV41_DECODE_DIRECT_TOPK)
                and not _has_topk_slices_override()
                and 4 <= rows <= 128
            )
        )
        and _dense(q, torch.float8_e4m3fn, (rows, 32, 128), device)
        and q.data_ptr() % 64 == 0
        and kv_cache.device == device
        and kv_cache.dtype == torch.uint8
        and kv_cache.shape[2] == 132
        and kv_cache.stride()[1:] == (132, 1)
        and 0 < kv_cache.shape[0] < 2**32
        and page * 132 <= kv_cache.stride(0) < 2**32
        and kv_cache.stride(0) % 4 == 0
        and kv_cache.data_ptr() % 4 == 0
        and _dense(weights, torch.float32, (rows, 32), device)
        and block_table.ndim == 2
        and page * block_table.shape[1] < 2**32
        and _matrix(block_table, (requests, block_table.shape[1]), device)
        and _dense(cu_seqlens_q, torch.int32, (requests + 1,), device)
        and _dense(cu_seqlens_kv, torch.int32, (requests + 1,), device)
        and all(
            _dense(t, torch.int32, (rows,), device)
            for t in (cu_seqlen_ks, cu_seqlen_ke, valid_lens)
        )
        and _dense(topk_indices_buffer, torch.int32, (rows, 512), device)
        and (
            logits is None
            or (
                _dense(logits, torch.bfloat16, (rows, width), device)
                and logits.data_ptr() % 16 == 0
            )
        )
    ):
        return False

    tokens = sparse_indexer.topk_slices(rows, width)
    blocks = sparse_indexer.topk_slices(rows, width // 8)
    if max_q_len == 4:
        expected_slices = (
            (8, 8)
            if rows <= 4
            else ((4, 4) if rows <= 32 else ((2, 2) if rows <= 48 else (0, 0)))
        )
        if (tokens, blocks) != expected_slices:
            return False
    full_six_query = rows in (102, 120) and tokens == 0 and (page == 64 or blocks == 0)

    candidates = None
    if candidate_blocks is not None:
        candidates = candidate_blocks[token_start:token_end]
        if not _dense(candidates, torch.int32, (rows, 2048), device):
            return False
    if tokens not in (0, 2, 4, 8) or blocks not in (0, 2, 4, 8):
        return False
    direct_topk = _direct_topk_enabled()
    direct_128k_op = getattr(sparse_indexer, "decode_two_topk_128k_out", None)
    has_direct_128k = (
        direct_topk
        and page == 64
        and width == 131072
        and tokens == 2
        and rows <= 192
        and callable(direct_128k_op)
        and hasattr(torch.ops.dsv41_ivcore30, "decode_two_topk_128k_out")
    )
    if page == 64 and width == 131072 and not has_direct_128k:
        return False
    if logits is None:
        logits = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    score_args = q, kv_cache, weights, block_table, cu_seqlens_kv, valid_lens, logits
    if (
        page == 64 and width == 65536 and (direct_topk or tokens == 4 or full_six_query)
    ) or has_direct_128k:
        sparse_indexer.dense_mqa_scores_out(*score_args)
        if has_direct_128k:
            direct_128k_op(logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices_buffer)
            return True
        if direct_topk:
            if tokens == 2:
                torch.ops.dsv41_ivcore30.decode_two_topk_out(
                    logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices_buffer
                )
                return True
            if tokens == 0:
                if (
                    (56 <= rows <= 80 and rows % 8 == 0)
                    if max_q_len == 4
                    else (48 < rows <= 120 and rows % 12 == 0)
                ):
                    torch.ops.dsv41_ivcore30.steady_row_topk_out(
                        logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices_buffer
                    )
                    return True
                if 64 <= rows <= 2048:
                    torch.ops.dsv41_ivcore30.prefill_row_topk_out(
                        logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices_buffer
                    )
                    return True
        _select_topk(logits, cu_seqlen_ks, cu_seqlen_ke, 512, topk_indices_buffer)
    else:
        if candidates is None:
            candidates = torch.empty((rows, 2048), dtype=torch.int32, device=device)
        pooled = torch.empty((rows, width // 8), dtype=torch.bfloat16, device=device)
        bounds = torch.empty((2, rows), dtype=torch.int32, device=device)
        sparse_indexer.dense_mqa_scores_out(*score_args, pooled, bounds)
        # Map slices != 4 (0, 2, 8) to 1-slice row_order=True for score-exact Top-512.
        sparse_indexer.dense_mqa_select_out(
            logits,
            cu_seqlen_ks,
            cu_seqlen_ke,
            pooled,
            bounds,
            candidates,
            topk_indices_buffer,
            tokens != 4,
            blocks != 4,
        )
    return True


def decode_score_and_select(**args):
    if not (_candidate_scores(**args) or _dense_scores(**args)):
        if args["candidate_blocks"] is None:
            _indexer_logits_and_topk(**args)
            return
        logits = _mqa_logits_for_candidates(
            args["candidate_blocks"],
            args["q"],
            args["cu_seqlens_q"],
            args["cu_seqlens_kv"],
            args["kv_cache"],
            args["block_table"],
            args["weights"],
            **{
                name: args[name]
                for name in (
                    "logits",
                    "max_q_len",
                    "max_kv_len",
                    "max_context_len",
                    "valid_lens",
                    "owned_logits",
                    "previous_extent",
                    "kv_scales",
                    "packed_queries",
                )
            },
        )
        _two_level_filter(
            logits,
            args["cu_seqlen_ks"],
            args["cu_seqlen_ke"],
            args["candidate_blocks"],
            args["candidate_block_size"],
            args["candidate_write"],
            args["token_start"],
            args["token_end"],
            initialized_decode=args["initialized_decode"],
        )
        _select_topk(
            logits,
            args["cu_seqlen_ks"],
            args["cu_seqlen_ke"],
            args["topk_tokens"],
            args["topk_indices_buffer"],
        )


def run_cq_indexer(indexer, hidden_states, q, k, weights):
    cache = indexer.k_cache
    metadata = get_forward_context().attn_metadata
    md = metadata.get(cache.prefix) if isinstance(metadata, dict) else None
    if (
        md is None
        or md.num_prefills
        or not md.num_decodes
        or md.decode is None
        or md.decode.requires_padding
        or not md.decode.max_context_len
        or not indexer.skip_k_cache_insert
        or not isinstance(q, torch.Tensor)
        or q.dtype != torch.float8_e4m3fn
        or cache.kv_cache.dtype != torch.uint8
        or getattr(cache, "split_indexer", False)
        or md.num_decode_tokens in indexer._owned_decode_tokens
        or (
            envs.VLLM_ILU_DS4_CANDIDATE_FILTER
            and indexer.candidate_blocks is not None
            and not indexer.candidate_write
        )
    ):
        return indexer(hidden_states, q, k, weights)
    d = md.decode
    n = md.num_decode_tokens
    logits = getattr(cache, "logits_buffer", None)
    if logits is not None:
        if n > logits.shape[0]:
            raise ValueError("FP8 indexer decode exceeds preallocated logits rows")
        logits = logits[:n, : d.max_context_len]
    decode_score_and_select(
        candidate_blocks=indexer.candidate_blocks,
        candidate_block_size=indexer.candidate_block_size,
        candidate_write=indexer.candidate_write,
        q=q[:n],
        cu_seqlens_q=d.cu_seqlens_q,
        packed_queries=False,
        cu_seqlens_kv=d.cu_seqlens_kv,
        kv_cache=cache.kv_cache,
        block_table=d.block_table,
        weights=weights[:n],
        cu_seqlen_ks=d.cu_seqlen_ks,
        cu_seqlen_ke=d.cu_seqlen_ke,
        topk_tokens=indexer.topk_tokens,
        topk_indices_buffer=indexer.topk_indices_buffer[:n],
        max_q_len=d.max_q_len,
        max_kv_len=d.max_kv_len,
        max_context_len=d.max_context_len,
        valid_lens=d.valid_lens,
        token_start=0,
        token_end=n,
        logits=logits,
        owned_logits=None,
        previous_extent=None,
        initialized_decode=False,
        kv_scales=None,
    )
    return indexer.topk_indices_buffer
