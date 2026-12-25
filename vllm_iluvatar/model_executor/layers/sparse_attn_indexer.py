# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Iluvatar Sparse Attention Indexer custom op layer."""

from __future__ import annotations

import ixformer.inference.functions as ixfops
import torch
import torch.distributed as dist
import torch.nn.functional as F
from ixformer.cuda import cuda_arch
from ixformer.inference.functions.models.deepseek_v41.indexer.fp8.indexer_mqa_topk_fp8 import (
    indexer_mqa_topk_fp8,
)
from vllm import _custom_ops as ops
from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.kernels.attention.dsa.ilu_candidate_blocks import (
    apply_candidate_mask,
    apply_initialized_decode_candidate_mask,
    select_candidate_blocks,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
    _dcp_local_lengths,
)

logger = init_logger(__name__)


def _dp8_flag(name: str, default: str = "0") -> bool:
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

    return dp8_getenv(name, default) == "1"


_DP8_REPLAY_CAND_TOPK = _dp8_flag("DP8_REPLAY_CAND_TOPK", "0")
_DP8_REPLAY_CAND_PUBLISH = _dp8_flag("DP8_REPLAY_CAND_PUBLISH", "0")
_DP8_REPLAY_CAND_WRITE_FAST = _dp8_flag("DP8_REPLAY_CAND_WRITE_FAST", "0")
_DP8_REPLAY_CAND_WRITE_REUSE_LOGITS = _dp8_flag(
    "DP8_REPLAY_CAND_WRITE_REUSE_LOGITS", "1"
)
_DP8_REPLAY_CAND_WRITE_TOPK512 = _dp8_flag("DP8_REPLAY_CAND_WRITE_TOPK512", "0")


_INDEXER_TOPK_EXTENSION = None


def register_indexer_topk(implementation) -> None:
    """Register an optional fused FP8 indexer top-k implementation for this layer."""
    global _INDEXER_TOPK_EXTENSION
    _INDEXER_TOPK_EXTENSION = implementation


def unregister_indexer_topk() -> None:
    """Restore the default FP8 indexer top-k implementation."""
    global _INDEXER_TOPK_EXTENSION
    _INDEXER_TOPK_EXTENSION = None


def _fused_indexer_topk():
    if _INDEXER_TOPK_EXTENSION is None:
        return indexer_mqa_topk_fp8
    return _INDEXER_TOPK_EXTENSION


@triton.jit
def _pack_dcp_topk_candidates_kernel(
    logits_ptr,
    logits_stride,
    topk_ptr,
    topk_stride,
    packed_ptr,
    packed_stride,
    topk,
    dcp_rank,
    dcp_world_size,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < topk
    local_idx = tl.load(topk_ptr + row * topk_stride + offs, mask=mask, other=-1)
    valid = mask & (local_idx >= 0)
    safe_idx = tl.where(valid, local_idx, 0)
    score = tl.load(
        logits_ptr + row * logits_stride + safe_idx,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    if CP_INTERLEAVE == 1:
        global_id = tl.where(valid, local_idx * dcp_world_size + dcp_rank, -1)
    else:
        group = dcp_world_size * CP_INTERLEAVE
        global_id = tl.where(
            valid,
            (local_idx // CP_INTERLEAVE) * group
            + dcp_rank * CP_INTERLEAVE
            + (local_idx % CP_INTERLEAVE),
            -1,
        )
    score_bits = score.to(tl.int32, bitcast=True)
    out_base = packed_ptr + row * packed_stride + offs * 2
    tl.store(out_base, score_bits, mask=mask)
    tl.store(out_base + 1, global_id.to(tl.int32), mask=mask)


@triton.jit
def _gather_dcp_global_ids_kernel(
    ids_all_ptr,
    ids_stride,
    sel_pos_ptr,
    sel_stride,
    out_ptr,
    out_stride,
    topk,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < topk
    pos = tl.load(sel_pos_ptr + row * sel_stride + offs, mask=mask, other=-1)
    valid = mask & (pos >= 0)
    safe_pos = tl.where(valid, pos, 0)
    gid = tl.load(ids_all_ptr + row * ids_stride + safe_pos, mask=valid, other=-1)
    tl.store(out_ptr + row * out_stride + offs, tl.where(valid, gid, -1), mask=mask)


_DCP_TOPK_SPAN_CACHE: dict[
    tuple[torch.device, int, int], tuple[torch.Tensor, torch.Tensor]
] = {}


@triton.jit
def _pack_dcp_topk_candidates_soa_kernel(
    logits_ptr,
    logits_stride,
    topk_ptr,
    topk_stride,
    packed_scores_ptr,
    packed_scores_stride,
    packed_ids_ptr,
    packed_ids_stride,
    topk,
    dcp_rank,
    dcp_world_size,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Coalesced SoA pack of native-dtype scores and int32 global IDs."""
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < topk
    local_idx = tl.load(topk_ptr + row * topk_stride + offs, mask=mask, other=-1)
    valid = mask & (local_idx >= 0)
    safe_idx = tl.where(valid, local_idx, 0)
    score = tl.load(
        logits_ptr + row * logits_stride + safe_idx,
        mask=valid,
        other=-float("inf"),
    )
    if CP_INTERLEAVE == 1:
        global_id = tl.where(valid, local_idx * dcp_world_size + dcp_rank, -1)
    else:
        group = dcp_world_size * CP_INTERLEAVE
        global_id = tl.where(
            valid,
            (local_idx // CP_INTERLEAVE) * group
            + dcp_rank * CP_INTERLEAVE
            + (local_idx % CP_INTERLEAVE),
            -1,
        )
    tl.store(
        packed_scores_ptr + row * packed_scores_stride + offs,
        score.to(packed_scores_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(
        packed_ids_ptr + row * packed_ids_stride + offs,
        global_id.to(tl.int32),
        mask=mask,
    )


@triton.jit
def _unpack_dcp_topk_scores_soa_kernel(
    gathered_scores_ptr,
    gathered_scores_stride,
    scores_ptr,
    num_tokens,
    topk,
    N_RANKS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Coalesced unpack of SoA [N_RANKS*T, K] scores into [T, N_RANKS*K] (no ids copy)."""
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < topk
    total_k = N_RANKS * topk
    for r in tl.static_range(N_RANKS):
        src_row = r * num_tokens + row
        score = tl.load(
            gathered_scores_ptr + src_row * gathered_scores_stride + offs,
            mask=mask,
            other=-float("inf"),
        )
        dst_off = row * total_k + r * topk + offs
        tl.store(scores_ptr + dst_off, score, mask=mask)


@triton.jit
def _gather_dcp_global_ids_soa_kernel(
    gathered_ids_ptr,
    gathered_ids_stride,
    sel_pos_ptr,
    sel_stride,
    out_ptr,
    out_stride,
    num_tokens,
    topk,
    BLOCK_K: tl.constexpr,
):
    """Gather winning global IDs directly from AllGather SoA [N_RANKS*T, K] buffer."""
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < topk
    pos = tl.load(sel_pos_ptr + row * sel_stride + offs, mask=mask, other=-1)
    valid = mask & (pos >= 0)
    safe_pos = tl.where(valid, pos, 0)
    rank_idx = safe_pos // topk
    col_idx = safe_pos - rank_idx * topk
    src_row = rank_idx * num_tokens + row
    gid = tl.load(
        gathered_ids_ptr + src_row * gathered_ids_stride + col_idx,
        mask=valid,
        other=-1,
    )
    tl.store(out_ptr + row * out_stride + offs, tl.where(valid, gid, -1), mask=mask)


@triton.jit
def _unpack_dcp_topk_candidates_kernel(
    gathered_ptr,
    scores_ptr,
    ids_ptr,
    num_tokens,
    topk,
    N_RANKS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Unpack [N_RANKS, T, K, 2] int32 directly into contiguous [T, N_RANKS*K] scores & ids."""
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < topk
    total_k = N_RANKS * topk
    for r in tl.static_range(N_RANKS):
        src_base = ((r * num_tokens + row) * topk + offs) * 2
        score_bits = tl.load(gathered_ptr + src_base, mask=mask, other=0)
        gid = tl.load(gathered_ptr + src_base + 1, mask=mask, other=-1)
        score_f32 = score_bits.to(tl.float32, bitcast=True)
        dst_off = row * total_k + r * topk + offs
        tl.store(
            scores_ptr + dst_off, score_f32.to(scores_ptr.dtype.element_ty), mask=mask
        )
        tl.store(ids_ptr + dst_off, gid, mask=mask)


def _get_dcp_topk_spans(
    device: torch.device, num_tokens: int, total_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, num_tokens, total_k)
    cached = _DCP_TOPK_SPAN_CACHE.get(key)
    if cached is None:
        zero_ks = torch.zeros((num_tokens,), dtype=torch.int32, device=device)
        all_ke = torch.full((num_tokens,), total_k, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _DCP_TOPK_SPAN_CACHE[key] = (zero_ks, all_ke)
        return zero_ks, all_ke
    return cached


def _dcp_empty_score_dtype(q: torch.Tensor, kv_cache: torch.Tensor) -> torch.dtype:
    """Resolve the logits dtype other DCP ranks use when a local shard is empty."""
    if q.dtype is torch.int8 or kv_cache.dtype == torch.uint8:
        return torch.bfloat16
    return q.dtype


def _merge_dcp_topk_global_ilu(
    logits: torch.Tensor | None,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int = 1,
    score_dtype: torch.dtype | None = None,
) -> None:
    """Exact global top-K merge across DCP ranks without CuteDSL.

    Packs each rank's local ``(score, global_id)`` candidates in coalesced SoA
    layout (compact native BF16/FP16 scores + int32 ids saving 25% AllGather
    volume when scores are 16-bit and ``topk_tokens`` is even), exchanges them
    with one zero-copy ``dim=0`` ``all_gather``, unpacks into contiguous
    ``[T, N_RANKS*K]`` scores + ids, runs ``ixfops.dsa_update_topk_indices``,
    and writes global token ids (``-1`` for padding) back into ``topk_indices``
    in place.
    """
    if dcp_world_size <= 1:
        return
    num_tokens = topk_indices.shape[0]
    if num_tokens == 0:
        return

    from vllm.distributed import get_dcp_group

    device = topk_indices.device
    resolved_dtype = (
        score_dtype
        if score_dtype is not None
        else (
            logits.dtype
            if (logits is not None and logits.dtype in (torch.bfloat16, torch.float16))
            else torch.float32
        )
    )
    use_compact_16b = (
        resolved_dtype in (torch.bfloat16, torch.float16) and (topk_tokens % 2) == 0
    )
    block_k = 256 if topk_tokens >= 256 else 128
    grid = (num_tokens, (topk_tokens + block_k - 1) // block_k)
    total_k = dcp_world_size * topk_tokens
    zero_ks, all_ke = _get_dcp_topk_spans(device, num_tokens, total_k)
    sel_pos = torch.empty((num_tokens, topk_tokens), dtype=torch.int32, device=device)

    if use_compact_16b:
        half_k = topk_tokens // 2
        packed = torch.empty(
            (num_tokens, half_k + topk_tokens), dtype=torch.int32, device=device
        )
        packed_scores = packed[:, :half_k].view(resolved_dtype)
        packed_ids = packed[:, half_k:]
        if logits is None or logits.shape[1] == 0:
            packed_scores.fill_(-float("inf"))
            packed_ids.fill_(-1)
        else:
            _pack_dcp_topk_candidates_soa_kernel[grid](
                logits,
                logits.stride(0),
                topk_indices,
                topk_indices.stride(0),
                packed_scores,
                packed_scores.stride(0),
                packed_ids,
                packed_ids.stride(0),
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                CP_INTERLEAVE=cp_interleave,
                BLOCK_K=block_k,
            )
        gathered = get_dcp_group().all_gather(packed, dim=0)
        gathered_scores = gathered[:, :half_k].view(resolved_dtype)
        gathered_ids = gathered[:, half_k:]
        scores_all = torch.empty(
            (num_tokens, total_k), dtype=resolved_dtype, device=device
        )
        _unpack_dcp_topk_scores_soa_kernel[grid](
            gathered_scores,
            gathered_scores.stride(0),
            scores_all,
            num_tokens,
            topk_tokens,
            N_RANKS=dcp_world_size,
            BLOCK_K=block_k,
        )
        ixfops.dsa_update_topk_indices(
            scores_all, zero_ks, all_ke, topk_tokens, sel_pos
        )
        _gather_dcp_global_ids_soa_kernel[grid](
            gathered_ids,
            gathered_ids.stride(0),
            sel_pos,
            sel_pos.stride(0),
            topk_indices,
            topk_indices.stride(0),
            num_tokens,
            topk_tokens,
            BLOCK_K=block_k,
        )
    else:
        packed = torch.empty(
            (num_tokens, topk_tokens, 2), dtype=torch.int32, device=device
        )
        if logits is None or logits.shape[1] == 0:
            packed[..., 0].view(torch.float32).fill_(-float("inf"))
            packed[..., 1].fill_(-1)
        else:
            _pack_dcp_topk_candidates_kernel[grid](
                logits,
                logits.stride(0),
                topk_indices,
                topk_indices.stride(0),
                packed,
                packed.stride(0),
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                CP_INTERLEAVE=cp_interleave,
                BLOCK_K=block_k,
            )
        gathered = get_dcp_group().all_gather(packed, dim=0)
        scores_all = torch.empty(
            (num_tokens, total_k), dtype=resolved_dtype, device=device
        )
        ids_all = torch.empty((num_tokens, total_k), dtype=torch.int32, device=device)
        _unpack_dcp_topk_candidates_kernel[grid](
            gathered,
            scores_all,
            ids_all,
            num_tokens,
            topk_tokens,
            N_RANKS=dcp_world_size,
            BLOCK_K=block_k,
        )
        ixfops.dsa_update_topk_indices(
            scores_all, zero_ks, all_ke, topk_tokens, sel_pos
        )
        _gather_dcp_global_ids_kernel[grid](
            ids_all,
            ids_all.stride(0),
            sel_pos,
            sel_pos.stride(0),
            topk_indices,
            topk_indices.stride(0),
            topk_tokens,
            BLOCK_K=block_k,
        )


def _pad_dim0_indexer(
    t: torch.Tensor, target: int, value: float | int = 0
) -> torch.Tensor:
    if t.shape[0] == target:
        return t.contiguous()
    pad = (0, 0) * (t.ndim - 1) + (0, target - t.shape[0])
    return F.pad(t, pad, value=value).contiguous()


def _run_pcp_dcp_prefill_indexer(
    *,
    attn_metadata: IluDeepseekV32IndexerMetadata,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    kv_scales: torch.Tensor | None,
) -> None:
    """Exact prefill indexer under PCP > 1 and 1 < DCP <= PCP.

    Each rank in ``dcp_group`` owns a disjoint 1/DCP shard of the indexer
    K-cache and a disjoint subset of prefill Q tokens. We gather prefill
    ``(q, weights, causal_lens, seg_counts)`` along ``dim=0`` across
    ``dcp_group``, score all gathered queries against this rank's local K-cache
    shard, exchange only each rank's own query candidates via
    ``all_to_all_single``, and merge into exact global top-K token ids.
    """
    from vllm.distributed import get_dcp_group

    dcp_group = get_dcp_group()
    dcp_size = attn_metadata.dcp_world_size
    dcp_rank = attn_metadata.dcp_rank
    pcp_size = attn_metadata.pcp_world_size
    cp_interleave = attn_metadata.cp_kv_cache_interleave_size
    num_decodes = attn_metadata.num_decodes
    num_prefills = attn_metadata.num_prefills
    num_decode_tokens = attn_metadata.num_decode_tokens
    num_prefill_tokens = attn_metadata.num_prefill_tokens
    device = q.device

    local_slot_cap = attn_metadata.slot_mapping.shape[0] // pcp_size
    t_pad = max(1, local_slot_cap - num_decode_tokens)
    n_all = dcp_size * t_pad

    q_loc = _pad_dim0_indexer(
        q[num_decode_tokens : num_decode_tokens + num_prefill_tokens], t_pad, 0
    )
    w_loc = _pad_dim0_indexer(
        weights[num_decode_tokens : num_decode_tokens + num_prefill_tokens], t_pad, 0
    )

    causal_loc = torch.zeros((t_pad,), dtype=torch.int32, device=device)
    if num_prefill_tokens > 0:
        tok_idx = torch.arange(
            num_decode_tokens,
            num_decode_tokens + num_prefill_tokens,
            dtype=torch.int32,
            device=device,
        )
        segs = attn_metadata.token_to_req_indices[
            num_decode_tokens : num_decode_tokens + num_prefill_tokens
        ].long()
        ends = attn_metadata.query_start_loc[segs + 1].to(torch.int32)
        seq_l = attn_metadata.seq_lens[segs].to(torch.int32)
        causal_loc[:num_prefill_tokens] = (seq_l - (ends - 1 - tok_idx)).clamp_min(0)

    qsl_pref = attn_metadata.query_start_loc[
        num_decodes : num_decodes + num_prefills + 1
    ].to(torch.int32)
    seg_counts_loc = (qsl_pref[1:] - qsl_pref[:-1]).contiguous()
    pad_tail = t_pad - num_prefill_tokens
    if pad_tail > 0 and seg_counts_loc.numel() > 0:
        seg_counts_loc = seg_counts_loc.clone()
        seg_counts_loc[-1] += pad_tail

    q_all = dcp_group.all_gather(q_loc, dim=0)
    w_all = dcp_group.all_gather(w_loc, dim=0)
    causal_all = dcp_group.all_gather(causal_loc, dim=0)
    seg_counts_all = dcp_group.all_gather(seg_counts_loc, dim=0)

    valid_all = _dcp_local_lengths(
        causal_all.long(), dcp_size, dcp_rank, cp_interleave
    ).to(torch.int32)
    packed_all = torch.empty((n_all, topk_tokens, 2), dtype=torch.int32, device=device)
    max_kv_local = int(valid_all.max().item()) if n_all > 0 else 0

    block_k = 128
    if max_kv_local == 0 or num_prefills == 0:
        packed_all[..., 0].view(torch.float32).fill_(-float("inf"))
        packed_all[..., 1].fill_(-1)
    else:
        bt_pref = attn_metadata.block_table[num_decodes : num_decodes + num_prefills]
        counts_cpu = seg_counts_all.cpu().tolist()
        max_logits_elems = (envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024) // 4
        q_cursor = 0
        for seg_global_idx, seg_len in enumerate(counts_cpu):
            if seg_len <= 0:
                continue
            seg_end = q_cursor + seg_len
            local_seg_id = seg_global_idx % num_prefills
            seg_valid = valid_all[q_cursor:seg_end]
            seg_max_kv = int(seg_valid.max().item())
            if seg_max_kv == 0:
                packed_all[q_cursor:seg_end, :, 0].view(torch.float32).fill_(
                    -float("inf")
                )
                packed_all[q_cursor:seg_end, :, 1].fill_(-1)
                q_cursor = seg_end
                continue
            bt_row = bt_pref[local_seg_id : local_seg_id + 1]
            cu_kv_row = torch.tensor([0, seg_max_kv], dtype=torch.int32, device=device)
            step_q = max(1, min(seg_len, max_logits_elems // max(1, seg_max_kv)))
            for off in range(0, seg_len, step_q):
                sub_s = q_cursor + off
                sub_e = min(seg_end, sub_s + step_q)
                sub_m = sub_e - sub_s
                sub_valid = valid_all[sub_s:sub_e]
                cu_q_sub = torch.tensor([0, sub_m], dtype=torch.int32, device=device)
                logits_sub = _mqa_logits(
                    q_all[sub_s:sub_e],
                    cu_q_sub,
                    cu_kv_row,
                    kv_cache,
                    bt_row,
                    w_all[sub_s:sub_e],
                    max_q_len=sub_m,
                    max_kv_len=seg_max_kv,
                    max_context_len=seg_max_kv,
                    valid_lens=sub_valid,
                    kv_scales=kv_scales,
                    packed_queries=True,
                )
                sub_ks = torch.zeros((sub_m,), dtype=torch.int32, device=device)
                sub_topk = torch.empty(
                    (sub_m, topk_tokens), dtype=torch.int32, device=device
                )
                ixfops.dsa_update_topk_indices(
                    logits_sub, sub_ks, sub_valid, topk_tokens, sub_topk
                )
                grid = (sub_m, (topk_tokens + block_k - 1) // block_k)
                _pack_dcp_topk_candidates_kernel[grid](
                    logits_sub,
                    logits_sub.stride(0),
                    sub_topk,
                    sub_topk.stride(0),
                    packed_all[sub_s:sub_e],
                    packed_all.stride(0),
                    topk_tokens,
                    dcp_rank,
                    dcp_size,
                    CP_INTERLEAVE=cp_interleave,
                    BLOCK_K=block_k,
                )
            q_cursor = seg_end

    # Each rank receives only its own t_pad queries' candidates from all dcp_size shards.
    send_buf = packed_all.view(dcp_size, t_pad, topk_tokens, 2).contiguous()
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=dcp_group.device_group)

    if num_prefill_tokens == 0:
        return

    # [dcp_size, num_prefill_tokens, topk, 2] -> [num_prefill_tokens, dcp_size * topk, 2]
    local_cands = (
        recv_buf[:, :num_prefill_tokens]
        .permute(1, 0, 2, 3)
        .reshape(num_prefill_tokens, dcp_size * topk_tokens, 2)
        .contiguous()
    )
    scores_all = local_cands[..., 0].contiguous().view(torch.float32)
    ids_all = local_cands[..., 1].contiguous()
    zero_ks = torch.zeros((num_prefill_tokens,), dtype=torch.int32, device=device)
    all_ke = torch.full(
        (num_prefill_tokens,), dcp_size * topk_tokens, dtype=torch.int32, device=device
    )
    sel_pos = torch.empty(
        (num_prefill_tokens, topk_tokens), dtype=torch.int32, device=device
    )
    ixfops.dsa_update_topk_indices(scores_all, zero_ks, all_ke, topk_tokens, sel_pos)
    out_slice = topk_indices_buffer[
        num_decode_tokens : num_decode_tokens + num_prefill_tokens
    ]
    grid_out = (num_prefill_tokens, (topk_tokens + block_k - 1) // block_k)
    _gather_dcp_global_ids_kernel[grid_out](
        ids_all,
        ids_all.stride(0),
        sel_pos,
        sel_pos.stride(0),
        out_slice,
        out_slice.stride(0),
        topk_tokens,
        BLOCK_K=block_k,
    )


def _mqa_logits(*args, **kwargs):
    """Paged MQA logits for one chunk.

    Callers pass the same ``[cu_seqlen_ks, cu_seqlen_ke)`` span that top-k
    consumes. The logits kernels on this ixformer take that visibility as
    ``valid_lens`` (``ke - ks``): column 0 of a row is the request's first
    visible key, and the length is the only bound either side uses. A uint8
    cache with a bf16/fp8 query is the FP8 record.
    """
    q = args[0] if args else kwargs["q"]
    kv_cache = args[3] if len(args) > 3 else kwargs["kv_cache"]
    ks = kwargs.pop("cu_seqlen_ks", None)
    ke = kwargs.pop("cu_seqlen_ke", None)
    owned_logits = kwargs.pop("owned_logits", None)
    previous_extent = kwargs.pop("previous_extent", None)
    kv_scales = kwargs.pop("kv_scales", None)
    packed_queries = kwargs.pop("packed_queries", False)
    if kwargs.get("valid_lens") is None and ks is not None and ke is not None:
        kwargs["valid_lens"] = ke - ks
    # INT8 stores K in the same uint8 pages as FP8. Check the query first:
    # INT8 has local split/owned kernels and the legacy packed dispatch path.
    if q.dtype is torch.int8:
        if kv_scales is not None:
            return ixfops.dsa_indexer_mqa_logits_split(
                q,
                args[1],
                args[2],
                kv_cache,
                kv_scales,
                args[4],
                args[5],
                max_q_len=kwargs["max_q_len"],
                max_kv_len=kwargs["max_kv_len"],
                max_context_len=kwargs.get("max_context_len"),
                valid_lens=kwargs["valid_lens"],
                logits=owned_logits,
                previous_extent=previous_extent,
            )
        if owned_logits is not None and previous_extent is not None:
            return ixfops.dsa_indexer_mqa_logits_owned(
                q,
                args[1],
                args[2],
                kv_cache,
                args[4],
                args[5],
                owned_logits,
                previous_extent,
                max_q_len=kwargs["max_q_len"],
                max_kv_len=kwargs["max_kv_len"],
                valid_lens=kwargs["valid_lens"],
            )
        kwargs["backend"] = "ixinfer"
        return ixfops.dsa_indexer_mqa_logits_with_kvcache(*args, **kwargs)
    if kv_cache.dtype == torch.uint8:
        # The IxFormer facade registry owns FP8 backend selection.
        # ixinfer supports only 64/256-row pages. Ratio1's 128 rows use native.
        if owned_logits is not None:
            kwargs["logits"] = owned_logits
        if previous_extent is not None:
            kwargs["previous_extent"] = previous_extent
        return ixfops.dsa_indexer_mqa_logits_with_kvcache_fp8(*args, **kwargs)
    kwargs["packed_queries"] = packed_queries
    if envs.VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS:
        kwargs.setdefault("backend", "ixformer_native")
    return ixfops.dsa_indexer_mqa_logits_with_kvcache(*args, **kwargs)


def _mqa_logits_for_candidates(candidate_blocks, *args, **kwargs):
    del candidate_blocks
    # Visibility has to reach the producer (``valid_lens`` / ks-ke). Keep a
    # single dispatch so fp8 vs int8 vs bf16 does not fork here.
    return _mqa_logits(*args, **kwargs)


def _two_level_filter(
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    token_start: int,
    token_end: int,
    *,
    initialized_decode: bool = False,
) -> None:
    if candidate_blocks is None:
        return
    assert candidate_block_size > 0
    row_ke = cu_seqlen_ke - cu_seqlen_ks
    rows = candidate_blocks[token_start:token_end]
    if candidate_write:
        select_candidate_blocks(
            logits,
            None,
            row_ke,
            rows.shape[1],
            candidate_block_size,
            rows,
        )
    elif initialized_decode and candidate_block_size == 8:
        apply_initialized_decode_candidate_mask(logits, row_ke, rows)
    else:
        apply_candidate_mask(
            logits,
            None,
            row_ke,
            rows,
            candidate_block_size,
        )


def _should_use_fused_fp8_mqa_topk(topk_tokens: int) -> bool:
    mode = ilu_envs.VLLM_ILU_FUSED_FP8_INDEXER_MQA_TOPK
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    # Auto: preserve DeepSeek-V4.1 fused MQA+TopK (topk<=512),
    # while routing large-topk models (e.g. GLM-5.4 topk=2048) to the faster,
    # deterministic 2-step ixformer_native path.
    return topk_tokens <= 512


def _fp8_mqa_supports_skip_exterior() -> bool:
    """True when installed ixformer accepts empty int32[0] previous_extent sentinel.

    Fails closed (returns ``False``) when the op is absent or capability
    metadata/docstrings are unavailable (e.g. ``python -OO`` with older ixformer),
    so callers safely fall back to ``previous_extent=None`` instead of triggering
    a runtime ``TORCH_CHECK`` failure.
    """
    explicit = getattr(ixfops, "FP8_INDEXER_SUPPORTS_SKIP_EXTERIOR", None)
    if explicit is not None:
        return bool(explicit)
    fn = getattr(ixfops, "dsa_indexer_mqa_logits_with_kvcache_fp8", None)
    if fn is None:
        return False
    fn_flag = getattr(fn, "_supports_skip_exterior", None)
    if fn_flag is not None:
        return bool(fn_flag)
    doc = getattr(fn, "__doc__", None)
    if not doc:
        return False
    return "skip-exterior" in doc


_EMPTY_PREVIOUS_EXTENT_BY_DEVICE: dict[torch.device, torch.Tensor] = {}
_ARANGE_I32_BY_DEVICE: dict[torch.device, torch.Tensor] = {}


def _get_arange_i32(device: torch.device, n: int) -> torch.Tensor:
    buf = _ARANGE_I32_BY_DEVICE.get(device)
    if buf is None or buf.numel() < n:
        cap = max(1024, 1 << (n - 1).bit_length())
        buf = torch.arange(cap, dtype=torch.int32, device=device)
        _ARANGE_I32_BY_DEVICE[device] = buf
    return buf[:n]


_COMPACT_TOPK_TABLE_CACHE: dict[
    torch.device,
    tuple[
        tuple[int, ...], torch.Tensor, list[tuple[int, int, torch.Tensor, torch.Tensor]]
    ],
] = {}


def _try_prefill_candidate_compact_topk(
    *,
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    valid_lens: torch.Tensor,
    cands: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    max_context_len: int,
    step_key: int = 0,
) -> bool:
    """Chunked compact FP8 candidate Top-512 for prefill/replay without logits buffer."""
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
    cache_key = (
        step_key,
        int(cu_seqlens_q.data_ptr()),
        int(cu_seqlens_kv.data_ptr()),
        int(block_table.data_ptr()),
        int(block_table.shape[0]),
        int(block_table.shape[1]),
        n_q,
        width,
    )
    cached = _COMPACT_TOPK_TABLE_CACHE.get(device)
    if step_key != 0 and cached is not None and cached[0] == cache_key:
        per_q_table = cached[1]
        chunk_specs = cached[2]
    else:
        if block_table.shape[0] == 1:
            per_q_table = block_table.expand(n_q, -1).contiguous()
            req_kv_len = cu_seqlens_kv[1] - cu_seqlens_kv[0]
            per_q_kv_len = req_kv_len.expand(n_q)
        else:
            q_idx = _get_arange_i32(device, n_q)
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
            c_cu_q = _get_arange_i32(device, m + 1)
            c_cu_kv = torch.zeros(m + 1, dtype=torch.int32, device=device)
            c_cu_kv[1:] = torch.cumsum(per_q_kv_len[start:end], 0, dtype=torch.int32)
            chunk_specs.append((start, end, c_cu_q, c_cu_kv))
            start = end
        if step_key != 0:
            _COMPACT_TOPK_TABLE_CACHE[device] = (cache_key, per_q_table, chunk_specs)
    for start, end, c_cu_q, c_cu_kv in chunk_specs:
        ok = compact_topk(
            q[start:end],
            kv_cache,
            c_cu_q,
            c_cu_kv,
            per_q_table[start:end],
            weights[start:end],
            cu_seqlen_ks[start:end],
            cu_seqlen_ke[start:end],
            valid_lens[start:end],
            cands[start:end],
            topk_indices_buffer[start:end],
            1,
            width,
        )
        if not ok:
            return False
    return True


def _try_prefill_candidate_publish_blocks(
    *,
    q: torch.Tensor,
    cu_seqlens_q_cpu: torch.Tensor | None,
    cu_seqlens_kv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    valid_lens: torch.Tensor,
    cands: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    max_kv_len: int,
    max_context_len: int,
) -> bool:
    """Chunked fused FP8 scoring + block maxima + Top-512 for L20 prefill replay."""
    publish = getattr(ixfops, "try_publish_fp8_candidate_blocks", None)
    if publish is None or cu_seqlens_q_cpu is None:
        return False
    if max_context_len != max_kv_len or max_context_len not in (65536, 131072):
        return False
    n_q = q.shape[0]
    if n_q < 4 or (n_q % 4) != 0:
        return False
    if not (
        q.dtype == torch.float8_e4m3fn
        and kv_cache.dtype == torch.uint8
        and q.ndim == 3
        and q.shape[1:] == (32, 128)
        and q.is_contiguous()
        and block_table.is_contiguous()
        and block_table.shape[1] > 0
        and cands.shape == (n_q, 2048)
        and cands.is_contiguous()
        and topk_indices_buffer.shape == (n_q, 512)
        and topk_indices_buffer.is_contiguous()
    ):
        return False
    cu_list = (
        cu_seqlens_q_cpu.tolist()
        if hasattr(cu_seqlens_q_cpu, "tolist")
        else list(cu_seqlens_q_cpu)
    )
    q_lens_cpu = [
        int(cu_list[i + 1]) - int(cu_list[i]) for i in range(len(cu_list) - 1)
    ]
    if not q_lens_cpu or any((ql <= 0 or (ql % 4) != 0) for ql in q_lens_cpu):
        return False
    if sum(q_lens_cpu) != n_q:
        return False
    device = q.device
    num_groups = n_q // 4
    if len(q_lens_cpu) == 1:
        group_table = block_table.expand(num_groups, -1).contiguous()
        req_kv_len = cu_seqlens_kv[1] - cu_seqlens_kv[0]
        group_kv_len = req_kv_len.expand(num_groups)
    else:
        req_list: list[int] = []
        for r_idx, ql in enumerate(q_lens_cpu):
            req_list.extend([r_idx] * (ql // 4))
        req_of_g = torch.tensor(req_list, dtype=torch.int64, device=device)
        group_table = block_table.index_select(0, req_of_g).contiguous()
        req_kv_lens = cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
        group_kv_len = req_kv_lens.index_select(0, req_of_g)
    g_start = 0
    while g_start < num_groups:
        cg = min(32, num_groups - g_start)
        g_end = g_start + cg
        t0 = g_start * 4
        t1 = g_end * 4
        c_cu_q = _get_arange_i32(device, cg + 1) * 4
        c_cu_kv = torch.zeros(cg + 1, dtype=torch.int32, device=device)
        c_cu_kv[1:] = torch.cumsum(group_kv_len[g_start:g_end], 0, dtype=torch.int32)
        ok = publish(
            q[t0:t1],
            kv_cache,
            c_cu_q,
            c_cu_kv,
            group_table[g_start:g_end],
            weights[t0:t1],
            cu_seqlen_ks[t0:t1],
            cu_seqlen_ke[t0:t1],
            valid_lens[t0:t1],
            cands[t0:t1],
            topk_indices_buffer[t0:t1],
            4,
            max_context_len,
        )
        if not ok:
            return False
        g_start = g_end
    return True


def _try_prefill_candidate_write_fast(
    *,
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    valid_lens: torch.Tensor,
    candidate_blocks: torch.Tensor,
    candidate_block_size: int,
    token_start: int,
    token_end: int,
    topk_indices_buffer: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    max_context_len: int,
    logits: torch.Tensor | None,
) -> bool:
    """Fast H32 FP8 MQA + select_candidate_blocks + topk512_onepass for L20 write."""
    if not (
        q.shape[0] >= 128
        and 4096 <= max_context_len <= 131072
        and max_context_len % 8 == 0
        and q.dtype == torch.float8_e4m3fn
        and kv_cache.dtype == torch.uint8
    ):
        return False
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops

    if not (dp8_fast_ops.FAST_INDEXER_MQA and dp8_fast_ops.FAST_TOPK512):
        return False
    if logits is None:
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
            _CompactArena,
        )

        need_bytes = q.shape[0] * max_context_len * 2 + 512
        buf = _CompactArena._cache.get((q.device, "p1_comb"))
        if buf is not None and buf.numel() >= need_bytes:
            logits, _ = _CompactArena.view_at(
                buf, 0, (q.shape[0], max_context_len), torch.bfloat16
            )
    scores = dp8_fast_ops.dsa_indexer_mqa_logits_fp8_h32(
        q,
        cu_seqlens_q,
        cu_seqlens_kv,
        kv_cache,
        block_table,
        weights,
        logits=logits,
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
        max_context_len=max_context_len,
        valid_lens=valid_lens,
    )
    if scores is None:
        return False
    _two_level_filter(
        scores,
        cu_seqlen_ks,
        cu_seqlen_ke,
        candidate_blocks,
        candidate_block_size,
        True,
        token_start,
        token_end,
        initialized_decode=False,
    )
    dp8_fast_ops.topk512_onepass(
        scores, cu_seqlen_ks, cu_seqlen_ke, topk_indices_buffer
    )
    return True


def _should_use_fused_fp8_mqa_topk(topk_tokens: int) -> bool:
    mode = ilu_envs.VLLM_ILU_FUSED_FP8_INDEXER_MQA_TOPK
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    # Auto: preserve DeepSeek-V4.1 fused MQA+TopK (topk<=512),
    # while routing large-topk models (e.g. GLM-5.4 topk=2048) to the faster,
    # deterministic 2-step ixformer_native path.
    return topk_tokens <= 512


def _fp8_mqa_supports_skip_exterior() -> bool:
    """True when installed ixformer accepts empty int32[0] previous_extent sentinel.

    Fails closed (returns ``False``) when the op is absent or capability
    metadata/docstrings are unavailable (e.g. ``python -OO`` with older ixformer),
    so callers safely fall back to ``previous_extent=None`` instead of triggering
    a runtime ``TORCH_CHECK`` failure.
    """
    explicit = getattr(ixfops, "FP8_INDEXER_SUPPORTS_SKIP_EXTERIOR", None)
    if explicit is not None:
        return bool(explicit)
    fn = getattr(ixfops, "dsa_indexer_mqa_logits_with_kvcache_fp8", None)
    if fn is None:
        return False
    fn_flag = getattr(fn, "_supports_skip_exterior", None)
    if fn_flag is not None:
        return bool(fn_flag)
    doc = getattr(fn, "__doc__", None)
    if not doc:
        return False
    return "skip-exterior" in doc


def _indexer_logits_and_topk(
    *,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    max_context_len: int,
    valid_lens: torch.Tensor,
    token_start: int,
    token_end: int,
    logits: torch.Tensor | None = None,
    owned_logits: torch.Tensor | None = None,
    previous_extent: torch.Tensor | None = None,
    initialized_decode: bool = False,
    kv_scales: torch.Tensor | None = None,
    is_prefill: bool = False,
    packed_queries: bool = False,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
    cp_interleave: int = 1,
    skip_prefill_invalid_mask: bool = False,
    cu_seqlens_q_cpu: torch.Tensor | None = None,
) -> None:
    """Score the indexer, mask to candidate blocks, then select the top-k.

    Under default ``VLLM_ILU_FUSED_FP8_INDEXER_MQA_TOPK="auto"``, models with
    ``topk_tokens <= 512`` (e.g. DeepSeek-V4.1) keep the fused
    ``indexer_mqa_topk_fp8`` entry when no candidate-block stage is active, while
    large-topk models (e.g. GLM-5.4 ``topk=2048``) use the faster, deterministic
    two-step ``ixformer_native`` path. Explicit ``1`` / ``0`` overrides force
    the fused path on or off.
    Supported FP8 shapes apply the candidate mask during scoring. Other
    shapes apply it before top-k in a separate step.
    """
    if (
        _should_use_fused_fp8_mqa_topk(topk_tokens)
        and dcp_world_size == 1
        and candidate_blocks is None
        and kv_cache.dtype == torch.uint8
        and q.dtype == torch.float8_e4m3fn
    ):
        _fused_indexer_topk()(
            q,
            cu_seqlens_q,
            cu_seqlens_kv,
            kv_cache,
            block_table,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            topk_tokens,
            topk_indices_buffer,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            max_context_len=max_context_len,
            valid_lens=valid_lens,
            logits=logits,
            backend=envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND,
            previous_extent=previous_extent,
        )
        return

    if (
        candidate_write
        and not is_prefill
        and candidate_blocks is not None
        and envs.VLLM_ILU_DS4_CANDIDATE_FILTER
        and candidate_block_size == 8
        and topk_tokens == 512
        and kv_scales is None
        and owned_logits is None
        and previous_extent is None
        and envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND == "ixformer_native"
        and max_context_len == max_kv_len
    ):
        publish = getattr(ixfops, "try_publish_fp8_candidate_blocks", None)
        if publish is not None and publish(
            q,
            kv_cache,
            cu_seqlens_q,
            cu_seqlens_kv,
            block_table,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            valid_lens,
            candidate_blocks[token_start:token_end],
            topk_indices_buffer,
            max_q_len,
            max_context_len,
        ):
            logger.info_once(
                "Using grouped FP8 scoring with block maxima.", scope="process"
            )
            return

    if (
        is_prefill
        and _DP8_REPLAY_CAND_TOPK
        and cuda_arch == "ivcore30"
        and candidate_blocks is not None
        and candidate_block_size == 8
        and topk_tokens == 512
        and dcp_world_size == 1
        and kv_scales is None
        and owned_logits is None
        and previous_extent is None
        and envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND == "ixformer_native"
    ):
        if candidate_write:
            _COMPACT_TOPK_TABLE_CACHE.pop(q.device, None)
            if _DP8_REPLAY_CAND_PUBLISH and _try_prefill_candidate_publish_blocks(
                q=q,
                cu_seqlens_q_cpu=cu_seqlens_q_cpu,
                cu_seqlens_kv=cu_seqlens_kv,
                kv_cache=kv_cache,
                block_table=block_table,
                weights=weights,
                cu_seqlen_ks=cu_seqlen_ks,
                cu_seqlen_ke=cu_seqlen_ke,
                valid_lens=valid_lens,
                cands=candidate_blocks[token_start:token_end],
                topk_indices_buffer=topk_indices_buffer,
                max_kv_len=max_kv_len,
                max_context_len=max_context_len,
            ):
                logger.info_once("DP8_REPLAY_CAND_PUBLISH_ACTIVE", scope="process")
                return
            if _DP8_REPLAY_CAND_WRITE_FAST and _try_prefill_candidate_write_fast(
                q=q,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                kv_cache=kv_cache,
                block_table=block_table,
                weights=weights,
                cu_seqlen_ks=cu_seqlen_ks,
                cu_seqlen_ke=cu_seqlen_ke,
                valid_lens=valid_lens,
                candidate_blocks=candidate_blocks,
                candidate_block_size=candidate_block_size,
                token_start=token_start,
                token_end=token_end,
                topk_indices_buffer=topk_indices_buffer,
                max_q_len=max_q_len,
                max_kv_len=max_kv_len,
                max_context_len=max_context_len,
                logits=logits,
            ):
                logger.info_once("DP8_REPLAY_CAND_WRITE_FAST_ACTIVE", scope="process")
                return
        else:
            _fc = get_forward_context()
            _step_key = id(_fc.attn_metadata) if _fc.attn_metadata is not None else 0
            if _try_prefill_candidate_compact_topk(
                q=q,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                kv_cache=kv_cache,
                block_table=block_table,
                weights=weights,
                cu_seqlen_ks=cu_seqlen_ks,
                cu_seqlen_ke=cu_seqlen_ke,
                valid_lens=valid_lens,
                cands=candidate_blocks[token_start:token_end],
                topk_indices_buffer=topk_indices_buffer,
                max_context_len=max_context_len,
                step_key=_step_key,
            ):
                logger.info_once("DP8_REPLAY_CAND_COMPACT_TOPK_ACTIVE", scope="process")
                return

    masked_prefill = (
        is_prefill
        and envs.VLLM_ILU_V41_PREFILL_SCORE_MASK
        and 128 < q.shape[0] <= 16384
        and 16384 < max_context_len <= 32768
    )
    masked_decode = False
    if (
        not is_prefill
        and candidate_blocks is not None
        and not candidate_write
        and envs.VLLM_ILU_DS4_CANDIDATE_FILTER
    ):
        supports_decode = getattr(ixfops, "supports_fp8_candidate_decode", None)
        masked_decode = (
            supports_decode is not None
            and not initialized_decode
            and kv_scales is None
            and owned_logits is None
            and previous_extent is None
            and cu_seqlens_q.numel() <= 257
            and block_table.is_contiguous()
            and envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND == "ixformer_native"
            and (
                logits is None
                or (
                    logits.dtype == torch.bfloat16
                    and logits.stride(1) == 1
                    and logits.stride(0) % 8 == 0
                    and logits.data_ptr() % 16 == 0
                )
            )
            and supports_decode(
                q,
                kv_cache,
                candidate_blocks[token_start:token_end],
                max_q_len,
                max_context_len,
            )
        )
    if (
        (masked_prefill or masked_decode)
        and cuda_arch == "ivcore30"
        and candidate_blocks is not None
        and not candidate_write
        and candidate_block_size == 8
        and q.dtype == torch.float8_e4m3fn
        and kv_cache.dtype == torch.uint8
        and q.shape[1] == 32
        and candidate_blocks.is_contiguous()
    ):
        compact_topk = getattr(ixfops, "try_indexer_mqa_candidate_topk_fp8", None)
        if (
            masked_decode
            and topk_tokens == 512
            and compact_topk is not None
            and compact_topk(
                q,
                kv_cache,
                cu_seqlens_q,
                cu_seqlens_kv,
                block_table,
                weights,
                cu_seqlen_ks,
                cu_seqlen_ke,
                valid_lens,
                candidate_blocks[token_start:token_end],
                topk_indices_buffer,
                max_q_len,
                max_context_len,
            )
        ):
            logger.info_once(
                "Using compact FP8 candidate Top-512 for decode.", scope="process"
            )
            return
        logits = ixfops.dsa_indexer_mqa_logits_with_candidate_mask_fp8(
            q,
            cu_seqlens_q,
            cu_seqlens_kv,
            kv_cache,
            block_table,
            weights,
            candidate_blocks[token_start:token_end],
            logits=logits,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            max_context_len=max_context_len,
            valid_lens=valid_lens,
            backend="ixformer_native",
        )
        logger.info_once(
            "Using H32 FP8 candidate scoring for %s.",
            "prefill" if is_prefill else "decode",
            scope="process",
        )
    else:
        eff_previous_extent = previous_extent
        if (
            eff_previous_extent is None
            and owned_logits is None
            and not is_prefill
            and candidate_blocks is None
            and dcp_world_size == 1
            and kv_cache.dtype == torch.uint8
            and q.dtype == torch.float8_e4m3fn
            and ilu_envs.VLLM_ILU_SKIP_FP8_INDEXER_EXTERIOR_FILL
            and _fp8_mqa_supports_skip_exterior()
        ):
            eff_previous_extent = _EMPTY_PREVIOUS_EXTENT_BY_DEVICE.get(q.device)
            if eff_previous_extent is None:
                eff_previous_extent = torch.empty(
                    (0,), dtype=torch.int32, device=q.device
                )
                _EMPTY_PREVIOUS_EXTENT_BY_DEVICE[q.device] = eff_previous_extent
            logger.info_once(
                "FP8 decode indexer skipping exterior -inf fill (dcp=1, no candidate_blocks)"
            )
        mqa_extra_kwargs = {}
        if (
            q.dtype == torch.int8
            and not is_prefill
            and candidate_blocks is None
            and owned_logits is None
            and previous_extent is None
        ):
            # Decode top-k (dsa_update_topk_indices) only reads [0, valid_len)
            # and _pack_dcp_topk_candidates_kernel only reads local_idx >= 0,
            # so skipping exterior -inf fill is exact for both DCP=1 and DCP>1.
            mqa_extra_kwargs["mask_invalid"] = False
        if (
            candidate_blocks is None
            and dcp_world_size == 1
            and kv_cache.dtype in (torch.bfloat16, torch.float16)
            and cuda_arch == "ivcore30"
            and ilu_envs.VLLM_ILU_SKIP_BF16_INDEXER_EXTERIOR_FILL
        ):
            mqa_extra_kwargs["mask_invalid"] = False
        # The packed prefill consumer scans only the visible prefix of each
        # row. Candidate filters and caller-owned logits may expose the tail.
        if (
            skip_prefill_invalid_mask
            and is_prefill
            and cuda_arch == "ivcore30"
            and not envs.VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS
            and valid_lens is not None
            and candidate_blocks is None
            and logits is None
            and owned_logits is None
            and previous_extent is None
            and q.dtype == torch.bfloat16
            and kv_cache.dtype == torch.bfloat16
            and dcp_world_size == 1
            and kv_scales is None
        ):
            mqa_extra_kwargs["mask_invalid"] = False
        logits = _mqa_logits_for_candidates(
            candidate_blocks,
            q,
            cu_seqlens_q,
            cu_seqlens_kv,
            kv_cache,
            block_table,
            weights,
            logits=logits,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            max_context_len=max_context_len,
            valid_lens=valid_lens,
            owned_logits=owned_logits,
            previous_extent=eff_previous_extent,
            kv_scales=kv_scales,
            packed_queries=is_prefill or packed_queries,
            **mqa_extra_kwargs,
        )
        _two_level_filter(
            logits,
            cu_seqlen_ks,
            cu_seqlen_ke,
            candidate_blocks,
            candidate_block_size,
            candidate_write,
            token_start,
            token_end,
            initialized_decode=initialized_decode,
        )
    ixfops.dsa_update_topk_indices(
        logits,
        cu_seqlen_ks,
        cu_seqlen_ke,
        topk_tokens,
        topk_indices_buffer,
    )
    if dcp_world_size > 1:
        _merge_dcp_topk_global_ilu(
            logits,
            topk_indices_buffer,
            topk_tokens,
            dcp_rank,
            dcp_world_size,
            cp_interleave,
        )


def ilu_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    owned_logits: torch.Tensor | None = None,
    previous_extent: torch.Tensor | None = None,
) -> torch.Tensor:
    # attn_metadata is unavailable during dummy/profiling runs.
    assert topk_indices_buffer is not None
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return ilu_sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q,
            k,
            weights,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            candidate_blocks,
            candidate_block_size,
            candidate_write,
            owned_logits,
            previous_extent,
        )

    forward_ctx = get_forward_context()
    no_compile_layers = getattr(forward_ctx, "no_compile_layers", None)
    cache_layer = (
        no_compile_layers.get(k_cache_prefix)
        if isinstance(no_compile_layers, dict)
        else None
    )
    kv_scales = (
        cache_layer.kv_cache_scales
        if getattr(cache_layer, "split_indexer", False)
        else None
    )
    if getattr(cache_layer, "split_indexer", False) and kv_scales is None:
        raise RuntimeError("Split indexer payload is missing its scale plane")
    attn_metadata = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata, IluDeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata.slot_mapping
    has_decode = attn_metadata.num_decodes > 0
    has_prefill = attn_metadata.num_prefills > 0
    num_decode_tokens = attn_metadata.num_decode_tokens
    dcp_world_size = attn_metadata.dcp_world_size
    dcp_rank = attn_metadata.dcp_rank
    cp_interleave = attn_metadata.cp_kv_cache_interleave_size

    # Grid follows slot_mapping's (CUDA-graph padded) length; truncate k if it
    # is longer. Padding rows carry slot_mapping == -1 and are skipped in the
    # kernel (see vllm_indexer_k_cache.cu ``if (slot_idx < 0) return;``).
    if not skip_k_cache_insert:
        assert k is not None
        num_tokens = slot_mapping.shape[0]
        use_pcp = attn_metadata.pcp_world_size > 1
        if use_pcp:
            num_tokens //= attn_metadata.pcp_world_size
        k = k[:num_tokens]
        k, slot_mapping = maybe_gather_indexer_k(
            k, slot_mapping, num_decode_tokens, use_pcp
        )
        grouped_fp8 = (
            q.dtype == torch.float8_e4m3fn
            and kv_cache.dtype == torch.uint8
            and kv_scales is None
            and kv_cache.ndim == 3
            and k.ndim == 2
            and kv_cache.shape[-1] == k.shape[-1] + torch.float32.itemsize
        )
        if getattr(cache_layer, "grouped_fp8_indexer", False) and not (
            grouped_fp8
            and k.dtype == torch.bfloat16
            and k.shape[1] == 128
            and slot_mapping.dtype == torch.int64
            and slot_mapping.shape == (k.shape[0],)
            and q.device == k.device == kv_cache.device == slot_mapping.device
        ):
            raise ValueError("Incompatible grouped FP8 indexer cache insert")
        if grouped_fp8:
            # The grouped cache scatter consumes K after the model's own norm/RoPE.
            ixfops.hy4_indexer_k_fp8_insert(
                k.contiguous(),
                kv_cache,
                slot_mapping.contiguous(),
                backend="ixformer_native",
            )
        else:
            ops.indexer_k_cache(k, kv_cache, slot_mapping)

    if has_prefill:
        if (
            attn_metadata.pcp_world_size > 1
            and 1 < dcp_world_size <= attn_metadata.pcp_world_size
            and candidate_blocks is None
        ):
            _run_pcp_dcp_prefill_indexer(
                attn_metadata=attn_metadata,
                kv_cache=kv_cache,
                q=q,
                weights=weights,
                topk_tokens=topk_tokens,
                topk_indices_buffer=topk_indices_buffer,
                kv_scales=kv_scales,
            )
            has_prefill = False
        elif (
            attn_metadata.pcp_world_size > 1
            and dcp_world_size > attn_metadata.pcp_world_size
        ):
            raise NotImplementedError(
                f"IluSparseAttnIndexer PCP+DCP requires dcp_size <= pcp_size "
                f"(got pcp={attn_metadata.pcp_world_size}, dcp={dcp_world_size})"
            )

    if has_prefill:
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata is not None
        for chunk in prefill_metadata.chunks:
            if chunk.token_start == chunk.token_end:
                continue
            if chunk.max_context_len == 0:
                rows = topk_indices_buffer[chunk.token_start : chunk.token_end]
                if dcp_world_size > 1:
                    _merge_dcp_topk_global_ilu(
                        None,
                        rows,
                        topk_tokens,
                        dcp_rank,
                        dcp_world_size,
                        cp_interleave,
                        score_dtype=_dcp_empty_score_dtype(q, kv_cache),
                    )
                else:
                    # The buffer survives across steps. No key is visible here.
                    rows[:, :topk_tokens].fill_(-1)
                continue
            if (
                candidate_blocks is not None
                and not candidate_write
                and envs.VLLM_ILU_DS4_CANDIDATE_FILTER
            ):
                from vllm_iluvatar.model_executor.kernels.attention.dsa.ilu_sparse_candidate_indexer import (
                    maybe_topk,
                )

                if maybe_topk(
                    q[chunk.token_start : chunk.token_end],
                    chunk.cu_seqlens_q,
                    chunk.cu_seq_lens,
                    kv_cache,
                    kv_scales,
                    chunk.block_table,
                    weights[chunk.token_start : chunk.token_end],
                    chunk.valid_lens,
                    candidate_blocks[chunk.token_start : chunk.token_end],
                    topk_indices_buffer[chunk.token_start : chunk.token_end],
                    max_q_len=chunk.max_q_len,
                    max_kv_len=chunk.max_kv_len,
                    group=candidate_block_size,
                    topk=topk_tokens,
                    decode=False,
                ):
                    continue
            _indexer_logits_and_topk(
                is_prefill=True,
                candidate_blocks=candidate_blocks,
                candidate_block_size=candidate_block_size,
                candidate_write=candidate_write,
                q=q[chunk.token_start : chunk.token_end],
                cu_seqlens_q=chunk.cu_seqlens_q,
                cu_seqlens_q_cpu=getattr(chunk, "cu_seqlens_q_cpu", None),
                cu_seqlens_kv=chunk.cu_seq_lens,
                kv_cache=kv_cache,
                block_table=chunk.block_table,
                weights=weights[chunk.token_start : chunk.token_end],
                cu_seqlen_ks=chunk.cu_seqlen_ks,
                cu_seqlen_ke=chunk.cu_seqlen_ke,
                topk_tokens=topk_tokens,
                topk_indices_buffer=topk_indices_buffer[
                    chunk.token_start : chunk.token_end
                ],
                max_q_len=chunk.max_q_len,
                max_kv_len=chunk.max_kv_len,
                max_context_len=chunk.max_context_len,
                valid_lens=chunk.valid_lens,
                token_start=chunk.token_start,
                token_end=chunk.token_end,
                kv_scales=kv_scales,
                dcp_world_size=dcp_world_size,
                dcp_rank=dcp_rank,
                cp_interleave=cp_interleave,
                skip_prefill_invalid_mask=bool(
                    getattr(cache_layer, "skip_prefill_invalid_mask", False)
                ),
            )

    if has_decode:
        decode_metadata = attn_metadata.decode
        assert decode_metadata is not None
        if decode_metadata.max_context_len == 0:
            # Early decode steps can have no KV entries yet: no top-k
            # candidates, and the logits kernel cannot materialize a matrix
            # with zero columns. Under DCP, ranks with empty local shards must
            # still join the collective merge so non-empty ranks never stall.
            if dcp_world_size > 1:
                _merge_dcp_topk_global_ilu(
                    None,
                    topk_indices_buffer[:num_decode_tokens],
                    topk_tokens,
                    dcp_rank,
                    dcp_world_size,
                    cp_interleave,
                    score_dtype=_dcp_empty_score_dtype(q, kv_cache),
                )
            else:
                topk_indices_buffer[:num_decode_tokens].fill_(-1)
            return topk_indices_buffer

        if (
            candidate_blocks is not None
            and not candidate_write
            and envs.VLLM_ILU_DS4_CANDIDATE_FILTER
        ):
            from vllm_iluvatar.model_executor.kernels.attention.dsa.ilu_sparse_candidate_indexer import (
                maybe_topk,
            )

            if maybe_topk(
                q[:num_decode_tokens],
                decode_metadata.cu_seqlens_q,
                decode_metadata.cu_seqlens_kv,
                kv_cache,
                kv_scales,
                decode_metadata.block_table,
                weights[:num_decode_tokens],
                decode_metadata.valid_lens,
                candidate_blocks[:num_decode_tokens],
                topk_indices_buffer[:num_decode_tokens],
                max_q_len=decode_metadata.max_q_len,
                max_kv_len=decode_metadata.max_kv_len,
                group=candidate_block_size,
                topk=topk_tokens,
                decode=True,
            ):
                return topk_indices_buffer

        # Ragged MTP decode batches (for example query lengths [4, 1]) are
        # represented by cu_seqlens_q plus one causal [ks, ke) span per query
        # token. The same variable-query logits kernel used for prefill can
        # therefore handle requires_padding=True without an explicit pack step.
        use_owned = (
            not has_prefill
            and not decode_metadata.requires_padding
            and q.dtype in (torch.int8, torch.float8_e4m3fn)
            and q.shape[1:] == (32, 128)
            and num_decode_tokens in (6, 12, 18, 24)
            and decode_metadata.max_q_len == 6
            and decode_metadata.cu_seqlens_q.numel() == num_decode_tokens // 6 + 1
            and owned_logits is not None
            and previous_extent is not None
            and owned_logits.shape
            == (num_decode_tokens, decode_metadata.max_context_len)
            and owned_logits.dtype == torch.bfloat16
            and previous_extent.shape == (num_decode_tokens,)
            and previous_extent.dtype == torch.int32
            and owned_logits.device == previous_extent.device == q.device
        )

        decode_logits = None
        if not use_owned and kv_cache.dtype == torch.uint8:
            cache_layer = get_forward_context().no_compile_layers[k_cache_prefix]
            logits_buffer = getattr(cache_layer, "logits_buffer", None)
        else:
            logits_buffer = None
        if logits_buffer is not None:
            if num_decode_tokens > logits_buffer.shape[0]:
                raise ValueError("FP8 indexer decode exceeds preallocated logits rows")
            decode_logits = logits_buffer[
                :num_decode_tokens, : decode_metadata.max_context_len
            ]
        score_q, packed_queries = decode_metadata.cu_seqlens_q, False
        if kv_cache.dtype in (torch.bfloat16, torch.float16):
            score_q, packed_queries = decode_metadata.float_score_queries()
        _indexer_logits_and_topk(
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
            q=q[:num_decode_tokens],
            cu_seqlens_q=score_q,
            packed_queries=packed_queries,
            cu_seqlens_kv=decode_metadata.cu_seqlens_kv,
            kv_cache=kv_cache,
            block_table=decode_metadata.block_table,
            weights=weights[:num_decode_tokens],
            cu_seqlen_ks=decode_metadata.cu_seqlen_ks,
            cu_seqlen_ke=decode_metadata.cu_seqlen_ke,
            topk_tokens=topk_tokens,
            topk_indices_buffer=topk_indices_buffer[:num_decode_tokens],
            max_q_len=decode_metadata.max_q_len,
            max_kv_len=decode_metadata.max_kv_len,
            max_context_len=decode_metadata.max_context_len,
            valid_lens=decode_metadata.valid_lens,
            token_start=0,
            token_end=num_decode_tokens,
            logits=owned_logits if use_owned else decode_logits,
            owned_logits=owned_logits if use_owned else None,
            previous_extent=previous_extent if use_owned else None,
            initialized_decode=q.dtype == torch.int8,
            kv_scales=kv_scales,
            dcp_world_size=dcp_world_size,
            dcp_rank=dcp_rank,
            cp_interleave=cp_interleave,
        )

    return topk_indices_buffer


def ilu_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    owned_logits: torch.Tensor | None = None,
    previous_extent: torch.Tensor | None = None,
) -> torch.Tensor:
    assert topk_indices_buffer is not None
    return topk_indices_buffer


direct_register_custom_op(
    op_name="ilu_sparse_attn_indexer",
    op_func=ilu_sparse_attn_indexer,
    mutates_args=[
        "kv_cache",
        "topk_indices_buffer",
        "candidate_blocks",
        "owned_logits",
        "previous_extent",
    ],
    fake_impl=ilu_sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


@SparseAttnIndexer.register_oot()
class IluSparseAttnIndexer(SparseAttnIndexer):
    """Sparse Attention Indexer Custom Op Layer for Iluvatar DSA models."""

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        compress_ratio: int = 1,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        owned_decode_state: bool = False,
        max_num_decode_seqs: int = 2,
    ):
        CustomOp.__init__(self)
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        self.compress_ratio = compress_ratio
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_write = candidate_write
        self.skip_k_cache_insert = skip_k_cache_insert
        # Width is already compressed; owners are outside graph-pool scratch.
        # Reserve only shapes allowed by the scheduler. Larger configurations
        # keep the public logits path without allocating owned decode state.
        self._owned_decode_tokens = (
            tuple(6 * batch for batch in range(1, min(max_num_decode_seqs, 4) + 1))
            if owned_decode_state and 1 <= max_num_decode_seqs <= 5
            else ()
        )
        if self._owned_decode_tokens:
            tokens = self._owned_decode_tokens[-1]
            device = topk_indices_buffer.device
            stride = (max_model_len + 31) // 32 * 32
            logits = torch.empty((tokens, stride), dtype=torch.bfloat16, device=device)
            extent = torch.full((tokens,), -1, dtype=torch.int32, device=device)
            # Sequential graph shapes reuse physical rows. Exterior validity
            # therefore belongs to that storage, not to a graph's row count.
            # Register only owners; derive views after module/device transforms.
            self.register_buffer("_owned_decode_logits", logits, persistent=False)
            self.register_buffer("_owned_decode_extent", extent, persistent=False)

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
        skip_k_cache_insert: bool = False,
    ):
        if current_platform.is_cuda():
            return self.forward_cuda(
                hidden_states, q_quant, k, weights, skip_k_cache_insert
            )
        raise NotImplementedError(
            "SparseAttnIndexer native forward is only implemented for CUDA platforms."
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
        skip_k_cache_insert: bool = False,
    ):
        owned_logits = previous_extent = None
        if self._owned_decode_tokens:
            metadata = get_forward_context().attn_metadata
            if isinstance(metadata, dict):
                md = metadata.get(self.k_cache.prefix)
                if (
                    isinstance(md, IluDeepseekV32IndexerMetadata)
                    and md.num_prefills == 0
                    and md.decode is not None
                    and not md.decode.requires_padding
                    and md.num_decode_tokens in self._owned_decode_tokens
                ):
                    owned_logits = self._owned_decode_logits[
                        : md.num_decode_tokens, : self.max_model_len
                    ]
                    previous_extent = self._owned_decode_extent[: md.num_decode_tokens]
        return torch.ops.vllm.ilu_sparse_attn_indexer(
            hidden_states,
            self.k_cache.prefix,
            self.k_cache.kv_cache,
            q_quant,
            k,
            weights,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert or skip_k_cache_insert,
            self.candidate_blocks,
            self.candidate_block_size,
            self.candidate_write,
            owned_logits,
            previous_extent,
        )
