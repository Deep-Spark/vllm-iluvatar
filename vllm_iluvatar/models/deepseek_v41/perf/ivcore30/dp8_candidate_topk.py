# SPDX-License-Identifier: Apache-2.0
"""Compact FP8 candidate Top-512 for DP8 offload prefill."""

import ixformer.inference.functions as ixfops
import torch
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs

logger = init_logger(__name__)


def try_candidate_topk(
    chunk,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    cands: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    *,
    block_size: int,
    topk: int,
) -> bool:
    """Return False to recompute the whole chunk with the stock indexer."""
    if (
        block_size != 8
        or topk != 512
        or ilu_envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND != "ixformer_native"
    ):
        return False
    block_table = chunk.block_table
    max_context_len = chunk.max_context_len
    compact_topk = getattr(ixfops, "try_indexer_mqa_candidate_topk_fp8", None)
    if compact_topk is None:
        return False
    width = ((max_context_len + 7) // 8) * 8
    if not (65536 <= width <= 131072):
        return False
    n_q = q.shape[0]
    if n_q < 48 or cands.shape != (n_q, 2048) or not cands.is_contiguous():
        return False
    if not (
        q.dtype == torch.float8_e4m3fn
        and kv_cache.dtype == torch.uint8
        and q.ndim == 3
        and q.shape[1:] == (32, 128)
        and q.is_contiguous()
        and block_table.is_contiguous()
        and block_table.shape[1] > 0
        and topk_indices_buffer.shape == (n_q, 512)
        and topk_indices_buffer.is_contiguous()
    ):
        return False
    device = q.device
    # Metadata buffers can be refilled in place on the next step. Keep one
    # table on this forward only and match the actual chunk, not its pointers.
    ctx = get_forward_context()
    cached = getattr(ctx, "_dp8_candidate_table", None)
    if cached is not None and cached[0] is chunk:
        _, per_q_table, chunk_specs = cached
    else:
        cu_seqlens_q = chunk.cu_seqlens_q
        cu_seqlens_kv = chunk.cu_seq_lens
        indices = torch.arange(n_q + 1, dtype=torch.int32, device=device)
        if block_table.shape[0] == 1:
            per_q_table = block_table.expand(n_q, -1).contiguous()
            req_kv_len = cu_seqlens_kv[1] - cu_seqlens_kv[0]
            per_q_kv_len = req_kv_len.expand(n_q)
        else:
            q_idx = indices[:n_q]
            req_of_q = torch.searchsorted(cu_seqlens_q[1:], q_idx, right=True)
            per_q_table = block_table.index_select(0, req_of_q).contiguous()
            req_kv_lens = cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
            per_q_kv_len = req_kv_lens.index_select(0, req_of_q)
        n_chunks = (n_q + 255) // 256
        base = n_q // n_chunks
        rem = n_q % n_chunks
        start = 0
        chunk_specs = []
        for ci in range(n_chunks):
            m = base + (1 if ci < rem else 0)
            end = start + m
            c_cu_q = indices[: m + 1]
            c_cu_kv = torch.zeros(m + 1, dtype=torch.int32, device=device)
            c_cu_kv[1:] = torch.cumsum(per_q_kv_len[start:end], 0, dtype=torch.int32)
            chunk_specs.append((start, end, c_cu_q, c_cu_kv))
            start = end
        ctx._dp8_candidate_table = (chunk, per_q_table, chunk_specs)
    for start, end, c_cu_q, c_cu_kv in chunk_specs:
        ok = compact_topk(
            q[start:end],
            kv_cache,
            c_cu_q,
            c_cu_kv,
            per_q_table[start:end],
            weights[start:end],
            chunk.cu_seqlen_ks[start:end],
            chunk.cu_seqlen_ke[start:end],
            chunk.valid_lens[start:end],
            cands[start:end],
            topk_indices_buffer[start:end],
            1,
            width,
        )
        if not ok:
            return False
    logger.info_once("DP8_REPLAY_CAND_COMPACT_TOPK_ACTIVE", scope="process")
    return True
