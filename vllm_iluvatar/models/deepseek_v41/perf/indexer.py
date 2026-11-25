# SPDX-License-Identifier: Apache-2.0
"""Select 512 tokens directly from the CQ H32 FP8 candidate blocks."""

import ctypes
import os
from functools import lru_cache

import dsv41_kernels as kernels
import ixformer.inference.functions as ixfops
import torch
from vllm import envs
from vllm.forward_context import get_forward_context

from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
    _indexer_logits_and_topk,
    _mqa_logits_for_candidates,
    _two_level_filter,
)


@lru_cache(maxsize=1)
def _slice_selector():
    # Use the resident IxFormer policy to keep the ordering of tied scores,
    # including the process-wide IXFORMER_DSA_TOPK_SLICES override.
    try:
        native = ctypes.CDLL(
            "libixformer_kernels.so", mode=os.RTLD_NOW | os.RTLD_NOLOAD
        )
        choose = native._ZN8ixformer7kernels5infer30dsa_update_topk_indices_slicesEii
    except (AttributeError, OSError):
        return None
    choose.argtypes = [ctypes.c_int, ctypes.c_int]
    choose.restype = ctypes.c_int
    return choose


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
        1 <= rows <= 128
        and 1 <= max_q_len <= 6
        and rows == requests * max_q_len
        and 65536 <= width <= 131072
        and width % 8 == 0
        and _dense(q, torch.float8_e4m3fn, (rows, 32, 128), device)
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
        and (logits is None or _dense(logits, torch.bfloat16, (rows, width), device))
    ):
        return False
    ids = candidate_blocks[token_start:token_end]
    if not _matrix(ids, (rows, 2048), device):
        return False
    choose = _slice_selector()
    slices = choose(rows, width) if choose is not None else None
    if slices not in (0, 4):
        return False
    kernels.candidate_mqa_topk_out(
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
        slices == 0,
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
        ):
            choose = _slice_selector()
            if choose is not None and choose(rows, width) == 4:
                kernels.window_topk_out(scores, starts, ends, out)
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
        or max_q_len != 6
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
        and (
            page == 64
            or (candidate_block_size == 8 and (rows <= 96 or rows in (102, 120)))
        )
        and width == page * 1024
        and 6 <= rows <= 128
        and rows == 6 * requests
        and _dense(q, torch.float8_e4m3fn, (rows, 32, 128), device)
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
        and (logits is None or _dense(logits, torch.bfloat16, (rows, width), device))
    ):
        return False

    choose = _slice_selector()
    full_six_query = (
        rows in (102, 120)
        and choose is not None
        and choose(rows, width) == 0
        and (page == 64 or choose(rows, width // 8) == 0)
    )
    # The two-slice selector at intermediate batch sizes consumes resident
    # logits. Keep the scorer separate so it can parallelize a long KV prefix.
    two_slice = (
        page == 64
        and rows in (36, 42, 48)
        and choose is not None
        and choose(rows, width) == 2
    )
    if two_slice or (rows > 96 and not full_six_query):
        if page != 64:
            return False
        scores = ixfops.dsa_indexer_mqa_logits_with_kvcache_fp8(
            q,
            cu_seqlens_q,
            cu_seqlens_kv,
            kv_cache,
            block_table,
            weights,
            logits=logits,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            max_context_len=width,
            valid_lens=valid_lens,
            backend="ixformer_native",
        )
        _select_topk(scores, cu_seqlen_ks, cu_seqlen_ke, 512, topk_indices_buffer)
        return True

    candidates = None
    if candidate_blocks is not None:
        candidates = candidate_blocks[token_start:token_end]
        if not _dense(candidates, torch.int32, (rows, 2048), device):
            return False
    if choose is None:
        return False
    tokens, blocks = choose(rows, width), choose(rows, width // 8)
    if tokens not in (0, 4) or blocks not in (0, 4):
        return False
    if logits is None:
        logits = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    score_args = q, kv_cache, weights, block_table, cu_seqlens_kv, valid_lens, logits
    if page == 64 and (tokens == 4 or full_six_query):
        kernels.dense_mqa_scores_out(*score_args)
        _select_topk(logits, cu_seqlen_ks, cu_seqlen_ke, 512, topk_indices_buffer)
    else:
        if candidates is None:
            candidates = torch.empty((rows, 2048), dtype=torch.int32, device=device)
        pooled = torch.empty((rows, width // 8), dtype=torch.bfloat16, device=device)
        bounds = torch.empty((2, rows), dtype=torch.int32, device=device)
        kernels.dense_mqa_scores_out(*score_args, pooled, bounds)
        kernels.dense_mqa_select_out(
            logits,
            cu_seqlen_ks,
            cu_seqlen_ke,
            pooled,
            bounds,
            candidates,
            topk_indices_buffer,
            tokens == 0,
            blocks == 0,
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
