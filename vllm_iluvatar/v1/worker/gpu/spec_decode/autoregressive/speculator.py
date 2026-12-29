# SPDX-License-Identifier: Apache-2.0
"""Iluvatar ``AutoRegressiveSpeculator`` draft CUDA graph & DCP fusion overrides.

Corresponds to: vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py ::
``AutoRegressiveSpeculator.__init__`` / ``capture`` / ``propose`` /
``_multi_step_decode`` / ``init_cudagraph_manager``

Provides four coordinated capabilities on Iluvatar GPUs:
1. Option B graph-safe draft decode when TP>1 uses ixfd all_gather (captures
   model forward only and runs sampling eagerly in the tail).
2. Full draft CUDA graph capture when TP=1 or when TP>1 uses graph-safe NCCL
   all_gather (``VLLM_ILU_NCCL_FULL_DRAFT_GRAPH=1`` +
   ``IXFORMER_COMM_ALL_GATHER_ALGO=NCCL``), including DCP-aware in-graph
   attention metadata updates for ``IluFlashMLASparseMetadataBuilder`` and
   ``IluDeepseekV32IndexerMetadataBuilder`` (enabling
   ``use_fused_multi_step_decode=True`` under DCP >= 1).
3. All-step single CUDA graph fusion (Step 0 prefill + in-graph transition +
   Steps 1..K-1 fused decode in one graph replay) during FULL uniform decode,
   eliminating inter-step eager kernels and multi-graph launch overhead while
   retaining the (K-1)-step fused decode graph for non-FULL Step-0 fallbacks.
4. Automatic greedy local argmax reduction (``use_local_argmax_reduction=True``)
   whenever the draft model implements ``get_top_tokens`` and draft sampling is
   pure greedy without draft logits, acceptance estimation, or watermarking.

Baseline : v0.31.0 (db9527a468)
"""

from __future__ import annotations

import functools
import os
import types
from collections.abc import Callable
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    prepare_inputs_to_capture,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    update_draft_inputs,
)

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore11, is_ivcore30

logger = init_logger(__name__)


class _FusedAllStepsCompleted(Exception):
    """Internal control-flow signal: all draft steps ran inside the Step-0 graph."""


def _use_tp1_full_draft_graph(speculator: Any) -> bool:
    """True when draft routine can be captured end-to-end without Option B eager tail.

    Always enabled for TP=1 (no logits all_gather). Also opt-in for TP>1 when
    ``VLLM_ILU_NCCL_FULL_DRAFT_GRAPH=1`` and ``IXFORMER_COMM_ALL_GATHER_ALGO=NCCL``
    (pure NCCL all_gather, bypassing ixfd).
    """
    vllm_config = getattr(speculator, "vllm_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    tp = getattr(parallel_config, "tensor_parallel_size", None)
    if tp == 1 and ilu_envs.VLLM_ILU_TP1_FULL_DRAFT_GRAPH:
        return True
    return bool(
        tp is not None
        and tp > 1
        and ilu_envs.VLLM_ILU_NCCL_FULL_DRAFT_GRAPH
        and os.environ.get("IXFORMER_COMM_ALL_GATHER_ALGO", "").upper() == "NCCL"
    )


def _maybe_enable_local_argmax_reduction(speculator: Any) -> bool:
    """Enable greedy vocab-parallel local argmax when mathematically exact and safe."""
    if not ilu_envs.VLLM_ILU_DRAFT_LOCAL_ARGMAX:
        return False
    if getattr(speculator, "use_local_argmax_reduction", False):
        return True
    if getattr(speculator, "draft_logits", None) is not None:
        return False
    spec_cfg = getattr(speculator, "speculative_config", None)
    if getattr(spec_cfg, "draft_sample_method", "greedy") == "probabilistic":
        return False
    if (
        getattr(speculator, "use_acceptance_estimator", False)
        or getattr(speculator, "acceptance_estimator", None) is not None
        or getattr(speculator, "draft_watermarker", None) is not None
    ):
        return False
    if not is_ivcore11():
        return False
    model = getattr(speculator, "model", None)
    if getattr(model, "supports_draft_local_argmax", False) is not True or not callable(
        getattr(model, "get_top_tokens", None)
    ):
        return False
    speculator.use_local_argmax_reduction = True
    logger.info_once(
        "AutoRegressiveSpeculator: enabled local argmax reduction for greedy "
        "draft sampling (%s.get_top_tokens)",
        type(model).__name__,
    )
    return True


def _is_ilu_dcp_indexer_builder(builder: Any) -> bool:
    """True for uncompressed CUDA IluDeepseekV32IndexerMetadataBuilder (DCP >= 1)."""
    return (
        type(builder).__name__ == "IluDeepseekV32IndexerMetadataBuilder"
        and getattr(builder, "compress_ratio", 0) == 1
        and getattr(builder, "pcp_world_size", 0) == 1
        and getattr(builder, "dcp_world_size", 0) >= 1
        and getattr(getattr(builder, "device", None), "type", None) == "cuda"
        and hasattr(builder, "cu_seqlens_kv_buffer")
    )


def _uses_in_graph_local_argmax(speculator: Any) -> bool:
    """True when the draft model opts in and uses IluLogitsProcessor's graph-safe all_reduce."""
    if not (
        is_ivcore11()
        and getattr(speculator, "use_local_argmax_reduction", False)
        and getattr(speculator, "draft_logits", None) is None
    ):
        return False
    from vllm_iluvatar.model_executor.layers.logits_processor import (
        IluLogitsProcessor,
    )

    model = getattr(speculator, "model", None)
    candidates = (model, getattr(model, "model", None))
    has_opt_in = any(
        getattr(candidate, "supports_in_graph_local_argmax", False) is True
        for candidate in candidates
    )
    if not has_opt_in:
        return False
    return any(
        isinstance(getattr(candidate, "logits_processor", None), IluLogitsProcessor)
        for candidate in candidates
    )


def _is_ilu_dcp_flashmla_sparse_builder(builder: Any) -> bool:
    """True for uncompressed IluFlashMLASparseMetadataBuilder (DCP >= 1)."""
    return (
        type(builder).__name__ == "IluFlashMLASparseMetadataBuilder"
        and getattr(builder, "compress_ratio", 0) == 1
        and getattr(builder, "pcp_world_size", 0) == 1
        and getattr(builder, "dcp_world_size", 0) >= 1
        and not getattr(builder, "is_deepseek_v4", False)
    )


def _get_attn_group_builder(attn_group: Any) -> Any:
    """Return the primary AttentionMetadataBuilder of an AttentionGroup."""
    get_builder = getattr(attn_group, "get_metadata_builder", None)
    if callable(get_builder):
        try:
            return get_builder()
        except Exception:
            return None
    builders = getattr(attn_group, "metadata_builders", None)
    if builders:
        return builders[0]
    return getattr(attn_group, "metadata_builder", None)


def _supports_ilu_dcp_draft_decode_update(attn_group: Any) -> bool:
    """True if an AttentionGroup supports in-graph draft decode metadata updates."""
    if getattr(attn_group, "supports_draft_decode_metadata_update", False):
        return True
    builder = _get_attn_group_builder(attn_group)
    if builder is None:
        return False
    return _is_ilu_dcp_flashmla_sparse_builder(builder) or _is_ilu_dcp_indexer_builder(
        builder
    )


def _can_enable_dcp_fused_multi_step_decode(speculator: Any) -> bool:
    """True when all draft attn groups support in-graph updates (including DCP)."""
    if not is_ivcore11():
        return False
    model = getattr(speculator, "model", None)
    if getattr(model, "supports_fused_all_step_draft_graph", False) is not True:
        return False
    if getattr(speculator, "num_speculative_steps", 1) <= 1:
        return False
    attn_groups_nested = getattr(speculator, "attn_groups", None)
    if not attn_groups_nested:
        return False
    groups = [g for groups in attn_groups_nested for g in groups]
    if not groups:
        return False
    return all(_supports_ilu_dcp_draft_decode_update(g) for g in groups)


def _use_fused_all_steps_draft_graph(speculator: Any) -> bool:
    """True when Step 0 + Steps 1..K-1 can be captured into ONE single CUDA graph."""
    if _should_skip_kv_producer_draft_steps(speculator):
        return False
    if not ilu_envs.VLLM_ILU_FUSED_ALL_STEP_DRAFT_GRAPH or not is_ivcore11():
        return False
    model = getattr(speculator, "model", None)
    if getattr(model, "supports_fused_all_step_draft_graph", False) is not True:
        return False
    if not _use_tp1_full_draft_graph(speculator):
        return False
    if not getattr(speculator, "use_fused_multi_step_decode", False):
        return False
    if getattr(speculator, "num_speculative_steps", 1) <= 1:
        return False
    if getattr(speculator, "pcp_manager", None) is not None:
        return False
    if getattr(speculator, "dp_size", 1) != 1:
        return False
    prefill_mgr = getattr(speculator, "prefill_cudagraph_manager", None)
    decode_mgr = getattr(speculator, "decode_cudagraph_manager", None)
    if (
        prefill_mgr is None
        or decode_mgr is None
        or prefill_mgr.cudagraph_mode == CUDAGraphMode.NONE
    ):
        return False
    if not getattr(speculator, "attn_groups", None) or not getattr(
        speculator, "target_attn_groups", None
    ):
        return False
    return hasattr(speculator, "block_tables") and hasattr(speculator, "input_buffers")


@triton.jit
def _dcp_local_len_triton(
    length,
    DCP_WS: tl.constexpr,
    dcp_rank,
    CP_INTERLEAVE: tl.constexpr,
):
    if DCP_WS <= 1:
        return tl.maximum(length, 0)
    if CP_INTERLEAVE == 1:
        return tl.where(length > 0, (length + (DCP_WS - 1 - dcp_rank)) // DCP_WS, 0)
    group = DCP_WS * CP_INTERLEAVE
    full = (length // group) * CP_INTERLEAVE
    rem = (length % group) - dcp_rank * CP_INTERLEAVE
    rem = tl.maximum(tl.minimum(rem, CP_INTERLEAVE), 0)
    return tl.where(length > 0, full + rem, 0)


@triton.jit(do_not_specialize=["B", "dcp_rank"])
def _update_dcp_indexer_decode_metadata_kernel(
    Q,
    S,
    dcp_local_ptr,
    CQ,
    CK,
    PerReq,
    Comp,
    Legacy,
    KS,
    KE,
    Valid,
    B,
    dcp_rank,
    DCP_WS: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    FLAT: tl.constexpr,
    HAS_DCP_LOCAL: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Single-CTA in-place update of indexer decode metadata for DCP >= 1.

    Designed for uniform 1-token-per-request draft decode (``P == B``) where
    padded CUDA-graph rows have ``q_len == 0``. Clamps padded ``seq_lens`` back
    to 0 so ``_update_draft_inputs_kernel`` incrementing padded rows inside a
    captured graph cannot leak non-zero KV spans into ``cu_seqlens_kv``.
    """
    reqs = tl.arange(0, BLOCK_B)
    mask_b = reqs < B
    base = tl.load(Q)
    starts = tl.load(Q + reqs, mask_b, base) - base
    ends = tl.load(Q + reqs + 1, mask_b, base) - base
    q_lens = ends - starts
    live = mask_b & (q_lens > 0)

    raw_seq = tl.load(S + reqs, mask_b, 0)
    seq = tl.where(live, tl.maximum(raw_seq, 0), 0)
    tl.store(S + reqs, seq, mask_b)

    local_seq = _dcp_local_len_triton(seq, DCP_WS, dcp_rank, CP_INTERLEAVE)

    tl.store(CQ, 0)
    tl.store(CQ + reqs + 1, ends, mask_b)
    tl.store(PerReq + reqs, q_lens, mask_b)
    tl.store(Comp + reqs, local_seq, mask_b)
    if HAS_DCP_LOCAL:
        tl.store(dcp_local_ptr + reqs, local_seq, mask_b)
    if not FLAT:
        tl.store(Legacy + reqs, q_lens, mask_b)
    else:
        tl.store(Legacy + reqs, 1, mask_b)

    kv_ends = tl.cumsum(tl.where(mask_b, local_seq, 0), axis=0)
    kv_starts = kv_ends - local_seq
    tl.store(CK, 0)
    tl.store(CK + reqs + 1, kv_ends, mask_b)

    tl.store(KS + reqs, tl.where(live, kv_starts, 0), mask_b)
    tl.store(KE + reqs, tl.where(live, kv_ends, 0), mask_b)
    tl.store(Valid + reqs, tl.where(live, local_seq, 0), mask_b)


def update_dcp_indexer_decode_metadata(
    builder: Any,
    metadata: Any,
    dcp_local_seq_lens: torch.Tensor | None = None,
) -> None:
    """In-place graph-safe update of ``IluDeepseekV32IndexerMetadata.decode``."""
    dec = getattr(metadata, "decode", None)
    num_decodes = int(getattr(metadata, "num_decodes", 0))
    if dec is None or num_decodes <= 0:
        return
    assert dec.per_req_decode_lens is not None
    assert dec.valid_lens.numel() == num_decodes, (
        f"DCP draft decode updater expects 1 token per request "
        f"(valid_lens={dec.valid_lens.numel()} vs num_decodes={num_decodes})"
    )
    block_b = triton.next_power_of_2(max(num_decodes, 1))
    has_dcp_local = dcp_local_seq_lens is not None
    dcp_local_arg = dcp_local_seq_lens if has_dcp_local else dec.seq_lens
    _update_dcp_indexer_decode_metadata_kernel[(1,)](
        metadata.query_start_loc[: num_decodes + 1],
        metadata.seq_lens[:num_decodes],
        dcp_local_arg,
        dec.cu_seqlens_q,
        dec.cu_seqlens_kv,
        dec.per_req_decode_lens,
        dec.seq_lens,
        dec.decode_lens,
        dec.cu_seqlen_ks,
        dec.cu_seqlen_ke,
        dec.valid_lens,
        num_decodes,
        int(getattr(builder, "dcp_rank", 0)),
        DCP_WS=int(getattr(builder, "dcp_world_size", 1)),
        CP_INTERLEAVE=int(getattr(builder, "cp_kv_cache_interleave_size", 1)),
        FLAT=(dec.decode_lens.numel() != num_decodes),
        HAS_DCP_LOCAL=has_dcp_local,
        BLOCK_B=block_b,
        num_warps=4,
    )


def _update_draft_decode_metadata_all(
    speculator: Any,
    attn_metadata: dict[str, Any] | None,
) -> None:
    """Update all draft attention groups' decode metadata in-place (DCP-aware)."""
    if attn_metadata is None:
        return
    attn_groups = [g for groups in speculator.attn_groups for g in groups]
    dcp_local_buf = (
        speculator.input_buffers.dcp_local_seq_lens
        if getattr(speculator, "dcp_size", 1) > 1
        else None
    )
    dcp_local_updated = False
    for attn_group in attn_groups:
        builder = _get_attn_group_builder(attn_group)
        if _is_ilu_dcp_indexer_builder(builder):
            md = None
            for layer_name in attn_group.layer_names:
                md = attn_metadata.get(layer_name)
                if md is not None:
                    break
            if md is not None:
                update_dcp_indexer_decode_metadata(
                    builder,
                    md,
                    dcp_local_seq_lens=None if dcp_local_updated else dcp_local_buf,
                )
                if dcp_local_buf is not None:
                    dcp_local_updated = True
        elif _is_ilu_dcp_flashmla_sparse_builder(builder):
            # IluFlashMLASparseMetadata aliases input_buffers.seq_lens and
            # block_tables.slot_mappings directly; no additional update needed.
            continue
        else:
            attn_group.update_draft_decode_metadata(attn_metadata)


@triton.jit(do_not_specialize=["num_reqs_padded", "max_model_len"])
def _prepare_fused_step0_to_decode_kernel(
    idx_mapping_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    num_rejected_ptr,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    req_id_ptr_0,
    req_id_ptr_1,
    num_reqs_padded,
    max_model_len,
    HAS_REQ_ID_0: tl.constexpr,
    HAS_REQ_ID_1: tl.constexpr,
    ADVANCE_DRAFT_POSITIONS: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    """In-graph transition from Step-0 draft prefill to Step-1 draft decode.

    Infers live request count directly from ``idx_mapping[:R] >= 0`` without
    CPU-GPU synchronization, populates Step-1 ``input_ids`` / ``positions`` /
    ``sample_src_positions`` / ``seq_lens`` / ``query_start_loc``, and updates
    draft ``req_id_per_token`` buffers so padded rows remain harmless no-ops.
    """
    idx = tl.arange(0, BLOCK_Q)
    mask_r = idx < num_reqs_padded
    mask_q = idx <= num_reqs_padded

    req_slot = tl.load(idx_mapping_ptr + idx, mask_r, -1)
    is_live = mask_r & (req_slot >= 0)
    live_count = tl.sum(is_live.to(tl.int32), axis=0)

    # query_start_loc[:R+1] = [0, 1, ..., live_count, live_count, ..., live_count]
    tl.store(query_start_loc_ptr + idx, tl.minimum(idx, live_count), mask_q)

    # Draft token 0 -> Step-1 input_id.
    draft_tok = tl.load(draft_tokens_ptr + idx * draft_tokens_stride, mask_r, 0)
    tl.store(input_ids_ptr + idx, draft_tok, mask_r)

    # Advance sampling position key.
    sample_pos = tl.load(sample_src_positions_ptr + idx, mask_r, 0)
    tl.store(sample_src_positions_ptr + idx, sample_pos + 1, mask_r)

    # Compute Step-1 seq_lens and positions.
    # prepare_prefill_inputs already wrote target_seq_lens into seq_lens_ptr
    # and Step 0 (_prefill) does not modify self.input_buffers.seq_lens.
    target_sl = tl.load(seq_lens_ptr + idx, mask_r, 0)
    num_rej = tl.load(num_rejected_ptr + idx, mask_r, 0)
    sl = tl.maximum(target_sl - num_rej, 0)

    if ADVANCE_DRAFT_POSITIONS:
        pos = tl.load(positions_ptr + idx, mask_r, 0)
        pos = tl.minimum(pos + 1, max_model_len - 1)
        tl.store(positions_ptr + idx, tl.where(is_live, pos, 0), mask_r)
        sl = tl.minimum(sl + 1, max_model_len)
    tl.store(seq_lens_ptr + idx, tl.where(is_live, sl, 0), mask_r)

    req_id_val = tl.where(is_live, idx, 0).to(tl.int32)
    if HAS_REQ_ID_0:
        tl.store(req_id_ptr_0 + idx, req_id_val, mask_r)
    if HAS_REQ_ID_1:
        tl.store(req_id_ptr_1 + idx, req_id_val, mask_r)


@triton.jit(do_not_specialize=["num_reqs_padded"])
def _fill_req_id_from_idx_mapping_kernel(
    idx_mapping_ptr,
    req_id_ptr,
    num_reqs_padded,
    BLOCK_R: tl.constexpr,
):
    idx = tl.arange(0, BLOCK_R)
    mask_r = idx < num_reqs_padded
    is_live = mask_r & (tl.load(idx_mapping_ptr + idx, mask_r, -1) >= 0)
    tl.store(req_id_ptr + idx, tl.where(is_live, idx, 0).to(tl.int32), mask_r)


def _collect_decode_req_id_buffers(
    decode_attn_metadata: dict[str, Any] | None, num_reqs_padded: int
) -> list[torch.Tensor]:
    """Collect unique persistent ``req_id_per_token`` / ``token_to_req_indices`` views."""
    if decode_attn_metadata is None:
        return []
    seen_ptrs: set[int] = set()
    buffers: list[torch.Tensor] = []
    for md in decode_attn_metadata.values():
        if md is None:
            continue
        for attr in ("req_id_per_token", "token_to_req_indices"):
            t = getattr(md, attr, None)
            if (
                isinstance(t, torch.Tensor)
                and t.is_cuda
                and t.dtype == torch.int32
                and t.numel() >= num_reqs_padded
            ):
                ptr = t.data_ptr()
                if ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    buffers.append(t)
    return buffers


def prepare_fused_step0_to_decode(
    idx_mapping: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_rejected: torch.Tensor,
    input_buffers: Any,
    sample_src_positions: torch.Tensor,
    num_reqs_padded: int,
    max_model_len: int,
    *,
    advance_draft_positions: bool = True,
    req_id_buffers: list[torch.Tensor] | None = None,
) -> None:
    """Launch the 1-CTA in-graph transition kernel from Step 0 to Step 1."""
    req_bufs = req_id_buffers or []
    has_0 = len(req_bufs) >= 1
    has_1 = len(req_bufs) >= 2
    dummy_buf = input_buffers.query_start_loc
    block_q = triton.next_power_of_2(max(num_reqs_padded + 1, 2))
    _prepare_fused_step0_to_decode_kernel[(1,)](
        idx_mapping,
        draft_tokens,
        draft_tokens.stride(0),
        num_rejected,
        input_buffers.input_ids,
        input_buffers.positions,
        sample_src_positions,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        req_bufs[0] if has_0 else dummy_buf,
        req_bufs[1] if has_1 else dummy_buf,
        num_reqs_padded,
        max_model_len,
        HAS_REQ_ID_0=has_0,
        HAS_REQ_ID_1=has_1,
        ADVANCE_DRAFT_POSITIONS=advance_draft_positions,
        BLOCK_Q=block_q,
        num_warps=4,
    )
    for extra_buf in req_bufs[2:]:
        _fill_req_id_from_idx_mapping_kernel[(1,)](
            idx_mapping,
            extra_buf,
            num_reqs_padded,
            BLOCK_R=block_q,
            num_warps=4,
        )


def _ilu_generate_fused_drafts(
    self: Any,
    num_reqs: int,
    num_tokens_padded: int,
    attn_metadata: dict[str, Any] | None,
    slot_mappings: dict[str, torch.Tensor] | None,
    num_tokens_across_dp: torch.Tensor | None,
    cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
) -> None:
    """DCP-aware ``_generate_fused_drafts`` updating attention metadata in-graph."""
    idx_mapping = self.idx_mapping[:num_reqs]
    positions = self.input_buffers.positions[:num_reqs]
    query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]

    for step in range(1, self.num_speculative_steps):
        self.current_draft_step.fill_(step)
        self._generate_draft(
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        if (
            step < self.num_speculative_steps - 1
            and attn_metadata is not None
            and self.advance_draft_positions
        ):
            self.block_tables.compute_slot_mappings(
                idx_mapping,
                query_start_loc,
                positions,
                num_tokens_padded,
            )
            _update_draft_decode_metadata_all(self, attn_metadata)


def _prefill_and_fused_decode(
    self: Any,
    num_reqs: int,
    num_tokens: int,
    prefill_attn_metadata: dict[str, Any] | None,
    prefill_slot_mappings: dict[str, torch.Tensor] | None,
    prefill_num_tokens_across_dp: torch.Tensor | None,
    decode_attn_metadata: dict[str, Any] | None,
    decode_slot_mappings: dict[str, torch.Tensor] | None,
    decode_num_tokens_across_dp: torch.Tensor | None,
    cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.FULL,
) -> None:
    """All-step single-graph draft routine: Step 0 + transition + Steps 1..K-1."""
    req_id_buffers = _collect_decode_req_id_buffers(decode_attn_metadata, num_reqs)

    self.on_prefill_begin(num_reqs)
    self._prefill(
        num_reqs,
        num_tokens,
        prefill_attn_metadata,
        prefill_slot_mappings,
        num_tokens_across_dp=prefill_num_tokens_across_dp,
        cudagraph_runtime_mode=cudagraph_runtime_mode,
    )
    self.on_prefill_end(num_reqs)

    self.on_multi_step_decode_begin(num_reqs)
    try:
        prepare_fused_step0_to_decode(
            self.idx_mapping,
            self.draft_tokens,
            self._cg_num_rejected,
            self.input_buffers,
            self.sample_src_positions,
            num_reqs,
            self.max_model_len,
            advance_draft_positions=self.advance_draft_positions,
            req_id_buffers=req_id_buffers,
        )
        if decode_attn_metadata is not None:
            self.block_tables.compute_slot_mappings(
                self.idx_mapping[:num_reqs],
                self.input_buffers.query_start_loc[: num_reqs + 1],
                self.input_buffers.positions[:num_reqs],
                num_reqs,
            )
            _update_draft_decode_metadata_all(self, decode_attn_metadata)
        self._generate_fused_drafts(
            num_reqs,
            num_reqs,
            decode_attn_metadata,
            decode_slot_mappings,
            decode_num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
    finally:
        self.on_multi_step_decode_end(num_reqs)


def _capture_prefill_with_fused_all_steps(speculator: Any) -> None:
    """Capture FULL prefill descriptors as all-step single graphs, others as Step 0."""
    mgr = speculator.prefill_cudagraph_manager
    assert mgr is not None
    if mgr.use_breakable_cg:
        mgr.init_breakable_cg_runner(speculator.model)

    def create_forward_fn(
        desc: BatchExecutionDescriptor,
        warmup: bool,
    ) -> Callable[[CUDAGraphMode], None]:
        num_tokens = desc.num_tokens
        num_reqs = desc.num_reqs or min(num_tokens, mgr.max_num_reqs)
        prefill_num_tokens_across_dp = (
            torch.full((mgr.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
            if mgr.dp_size > 1
            else None
        )
        if desc.cg_mode == CUDAGraphMode.FULL:
            # Build draft-decode metadata FIRST (populates self.input_buffers &
            # draft attn_groups persistent buffers), then target Step-0 metadata
            # SECOND (populates target_input_buffers & shared slot_mappings).
            decode_attn_metadata, decode_slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_reqs,
                speculator.model_state,
                speculator.input_buffers,
                speculator.block_tables,
                speculator.attn_groups,
                speculator.kv_cache_config,
                full_cudagraph=True,
                max_query_len=1,
            )
            prefill_attn_metadata, prefill_slot_mappings = prepare_inputs_to_capture(
                num_reqs,
                num_tokens,
                speculator.model_state,
                speculator.target_input_buffers,
                speculator.block_tables,
                speculator.target_attn_groups,
                speculator.kv_cache_config,
                full_cudagraph=True,
                max_query_len=desc.max_query_len or desc.uniform_token_count,
            )
            decode_num_tokens_across_dp = (
                torch.full((mgr.dp_size,), num_reqs, dtype=torch.int32, device="cpu")
                if mgr.dp_size > 1
                else None
            )
            # Reset mutable draft state before each warmup / capture pass so
            # warmup mutations never bleed into the captured graph.
            speculator.input_buffers.positions[:num_tokens].zero_()
            speculator.input_buffers.input_ids[:num_tokens].zero_()
            speculator.current_draft_step.zero_()
            speculator._cg_num_rejected.zero_()
            speculator.last_token_indices.zero_()
            speculator.idx_mapping.zero_()
            return lambda cg_mode: _prefill_and_fused_decode(
                speculator,
                num_reqs,
                num_tokens,
                prefill_attn_metadata,
                prefill_slot_mappings,
                prefill_num_tokens_across_dp,
                decode_attn_metadata,
                decode_slot_mappings,
                decode_num_tokens_across_dp,
                cg_mode,
            )

        prefill_attn_metadata, prefill_slot_mappings = prepare_inputs_to_capture(
            num_reqs,
            num_tokens,
            speculator.model_state,
            speculator.target_input_buffers,
            speculator.block_tables,
            speculator.target_attn_groups,
            speculator.kv_cache_config,
            full_cudagraph=False,
            max_query_len=desc.max_query_len or desc.uniform_token_count,
        )
        return lambda cg_mode: speculator._prefill(
            num_reqs,
            num_tokens,
            prefill_attn_metadata,
            prefill_slot_mappings,
            prefill_num_tokens_across_dp,
            cg_mode,
        )

    # Delegate directly to CudaGraphManager.capture (parent of SpeculatorCudaGraphManager).
    desc_msg = (
        f"Capturing {speculator.num_speculative_steps}-step fused draft CUDA graphs"
    )
    if isinstance(mgr, SpeculatorCudaGraphManager):
        super(SpeculatorCudaGraphManager, mgr).capture(create_forward_fn, desc_msg)
    else:
        super(type(mgr), mgr).capture(create_forward_fn, desc_msg)


_BATCH_REMOTE_DECODE_CONNECTOR_NAMES = frozenset(
    {
        "IluNixlPushConnector",
        "IluNixlConnector",
        "IluNixlPullConnector",
    }
)


def _is_pure_kv_producer(speculator: Any) -> bool:
    """True when this worker is strictly a PD prefill producer (not a consumer)."""
    vllm_config = getattr(speculator, "vllm_config", None)
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    return bool(
        kv_cfg is not None
        and getattr(kv_cfg, "is_kv_producer", False)
        and not getattr(kv_cfg, "is_kv_consumer", False)
    )


def _get_active_kv_connector() -> Any:
    """Return the active worker KV connector instance, or None if uninitialized."""
    try:
        from vllm.distributed.kv_transfer import (
            get_kv_transfer_group,
            has_kv_transfer_group,
        )

        if not has_kv_transfer_group():
            return None
        return get_kv_transfer_group()
    except Exception:
        return None


def _connector_obj_supports_batch_remote_decode(connector: Any) -> bool:
    """Recursively check whether an initialized KV connector emits ``all_remote_decode``."""
    if connector is None:
        return False
    flag = getattr(connector, "supports_batch_remote_decode_metadata", None)
    if isinstance(flag, bool):
        return flag
    children = getattr(connector, "_connectors", None)
    if isinstance(children, (list, tuple)):
        return any(
            _connector_obj_supports_batch_remote_decode(child) for child in children
        )
    return False


def _kv_transfer_config_supports_batch_remote_decode(kv_cfg: Any) -> bool:
    """Static config fallback when checking batch ``all_remote_decode`` support."""
    if kv_cfg is None:
        return False
    if isinstance(kv_cfg, dict):
        explicit = kv_cfg.get("supports_batch_remote_decode_metadata")
        if isinstance(explicit, bool):
            return explicit
        name = kv_cfg.get("kv_connector")
        extra = kv_cfg.get("kv_connector_extra_config")
    else:
        explicit = getattr(kv_cfg, "supports_batch_remote_decode_metadata", None)
        if isinstance(explicit, bool):
            return explicit
        name = getattr(kv_cfg, "kv_connector", None)
        extra = getattr(kv_cfg, "kv_connector_extra_config", None)

    if isinstance(name, str) and name in _BATCH_REMOTE_DECODE_CONNECTOR_NAMES:
        return True
    if name == "MultiConnector" and isinstance(extra, dict):
        connectors = extra.get("connectors")
        if isinstance(connectors, (list, tuple)):
            return any(
                _kv_transfer_config_supports_batch_remote_decode(entry)
                for entry in connectors
            )
    return False


def _connector_supports_batch_remote_decode(speculator: Any) -> bool:
    """DP-group-uniform static capability check for batch ``all_remote_decode``."""
    connector = _get_active_kv_connector()
    if connector is not None:
        return _connector_obj_supports_batch_remote_decode(connector)
    vllm_config = getattr(speculator, "vllm_config", None)
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    return _kv_transfer_config_supports_batch_remote_decode(kv_cfg)


def _should_skip_kv_producer_draft_steps(speculator: Any) -> bool:
    """Static capability check: pure PD ``kv_producer`` with a compatible connector.

    All checks here are static and identical across every rank in a DP group:
      - un-integrated connectors keep their fused all-step draft CUDA graph,
      - un-integrated DP>1 producers skip CPU ``all_reduce`` completely,
      - integrated DP>1 producers always enter the CPU collective together
        (including idle ``dummy_run`` ranks) without collective mismatch.
    """
    return (
        ilu_envs.VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS
        and _is_pure_kv_producer(speculator)
        and _connector_supports_batch_remote_decode(speculator)
    )


def _current_kv_connector_metadata() -> Any:
    """Return currently bound KV connector metadata for this forward step, or None."""
    try:
        connector = _get_active_kv_connector()
        if connector is None:
            return None
        has_meta = getattr(connector, "has_connector_metadata", None)
        if callable(has_meta) and not has_meta():
            return None
        get_meta = getattr(connector, "_get_connector_metadata", None)
        if not callable(get_meta):
            return None
        return get_meta()
    except Exception:
        return None


def _batch_all_remote_decode(
    speculator: Any,
    *,
    dummy_run: bool = False,
    is_profile: bool = False,
) -> bool:
    """Return True iff every active request across coordinated DP ranks is remote-decode.

    Fails closed (returns False -> full draft sampling & steps 1..K-1) when:
      - profiling / warmup (``is_profile=True``),
      - any request in the batch lacks ``do_remote_decode=True`` (local or mixed),
      - connector metadata is absent or does not declare ``all_remote_decode``,
      - ``dp_size > 1`` and cross-DP CPU coordination cannot be guaranteed.
    """
    if is_profile:
        return False

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.remote_decode import (
        extract_all_remote_decode_from_metadata,
    )

    meta = _current_kv_connector_metadata()
    local_all_remote = extract_all_remote_decode_from_metadata(meta) is True

    vllm_config = getattr(speculator, "vllm_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    dp_size = int(getattr(parallel_config, "data_parallel_size", 1) or 1)
    if dp_size <= 1:
        return bool((not dummy_run) and local_all_remote)

    try:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_dp_group
        from vllm.v1.worker.dp_utils import should_skip_dp_coordination

        if should_skip_dp_coordination() or not dist.is_initialized():
            return False
        dp_cpu_group = getattr(get_dp_group(), "cpu_group", None)
        if dp_cpu_group is None:
            return False
        vote_can_skip = 1 if (dummy_run or local_all_remote) else 0
        has_active_remote = 1 if ((not dummy_run) and local_all_remote) else 0
        sync_votes = torch.tensor([vote_can_skip, has_active_remote], dtype=torch.int32)
        dist.all_reduce(sync_votes, op=dist.ReduceOp.SUM, group=dp_cpu_group)
        return bool(
            int(sync_votes[0].item()) == dp_size and int(sync_votes[1].item()) > 0
        )
    except Exception:
        return False


def _should_skip_kv_producer_draft_steps_for_batch(
    speculator: Any,
    *,
    dummy_run: bool = False,
    is_profile: bool = False,
) -> bool:
    """Batch-level gate: skip draft sampling and steps 1..K-1 only for pure-remote batches."""
    if not _should_skip_kv_producer_draft_steps(speculator):
        return False
    return _batch_all_remote_decode(
        speculator,
        dummy_run=dummy_run,
        is_profile=is_profile,
    )


def make_init(orig_init: Callable[..., None]) -> Callable[..., None]:
    """Wrap ``__init__`` to allocate persistent graph buffers."""

    @functools.wraps(orig_init)
    def __init__(self, vllm_config, device):  # type: ignore[no-redef]
        orig_init(self, vllm_config, device)
        # Persistent buffers for the captured _run_model outputs. Allocated
        # here (regular pool, before any graph pool) so the address is stable
        # across capture and replay; sized for the decode batch (num_reqs).
        # Sampling consumes the LM head input. The recurrent state below
        # can be wider when the draft carries multiple HC residual streams.
        self._cg_out_last_hidden = torch.zeros(
            self.max_num_reqs,
            self.draft_model_config.get_hidden_size(),
            dtype=self.dtype,
            device=device,
        )
        self._cg_out_hidden = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )
        self._cg_num_rejected = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self._fused_all_steps_active = False
        draft_dtype = getattr(getattr(self, "draft_tokens", None), "dtype", torch.int32)
        self._producer_dummy_draft_token = torch.zeros(
            self.max_num_reqs,
            dtype=draft_dtype,
            device=device,
        )

    return __init__


def make_capture(orig_capture: Callable[..., None]) -> Callable[..., None]:
    """Enable DCP fused multi-step / all-step single-graph capture, or Option B."""

    @functools.wraps(orig_capture)
    def capture(self):  # type: ignore[no-redef]
        _maybe_enable_local_argmax_reduction(self)

        # Under TP=1 or graph-safe NCCL all_gather, the full draft loop
        # (including sample_draft + update_draft_inputs) is 100% graph-safe.
        if _use_tp1_full_draft_graph(self):
            dcp_supported = _can_enable_dcp_fused_multi_step_decode(self)
            if (
                not getattr(self, "use_fused_multi_step_decode", False)
                and dcp_supported
            ):
                self.use_fused_multi_step_decode = True
                logger.info_once(
                    "AutoRegressiveSpeculator: enabled DCP-aware fused "
                    "multi-step draft decode (%d steps)",
                    self.num_speculative_steps,
                )
            if getattr(self, "use_fused_multi_step_decode", False) and dcp_supported:
                self._generate_fused_drafts = types.MethodType(
                    _ilu_generate_fused_drafts, self
                )

            if _use_fused_all_steps_draft_graph(self):
                self._fused_all_steps_active = True
                logger.info_once(
                    "AutoRegressiveSpeculator: %d-step fused single-graph draft "
                    "CUDA graph active (fused_multi_step=True, local_argmax=%s)",
                    self.num_speculative_steps,
                    getattr(self, "use_local_argmax_reduction", False),
                )
                self.last_token_indices.zero_()
                self.idx_mapping.zero_()
                self.current_draft_step.zero_()
                self._cg_num_rejected.zero_()

                # 1. Capture ALL steps (Step 0 + transition + Steps 1..K-1) for FULL
                #    prefill descriptors; non-FULL descriptors remain Step-0 only.
                _capture_prefill_with_fused_all_steps(self)

                # 2. Also capture the Tier-1 (Steps 1..K-1) fused decode graph so
                #    mixed prefill/decode batches (eager Step 0) still run Steps 1..K-1
                #    in a single fused graph.
                self.on_multi_step_decode_begin(self.max_num_reqs)
                try:
                    assert self.decode_cudagraph_manager is not None
                    self.decode_cudagraph_manager.capture(
                        self._generate_fused_drafts,
                        self.model_state,
                        self.input_buffers,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        progress_bar_desc="Capturing fused decode CUDA graphs",
                    )
                finally:
                    self.on_multi_step_decode_end(self.max_num_reqs)
                return

            self._fused_all_steps_active = False
            logger.info_once(
                "AutoRegressiveSpeculator: TP=1 full draft CUDA graph active "
                "(fused_multi_step=%s, local_argmax=%s)",
                getattr(self, "use_fused_multi_step_decode", False),
                getattr(self, "use_local_argmax_reduction", False),
            )
            return orig_capture(self)
        if _uses_in_graph_local_argmax(self):
            return orig_capture(self)
        # Option B runs sample_draft + update_draft_inputs eagerly after each
        # per-step decode graph replay (_multi_step_decode). Fused multi-step
        # decode would loop _generate_draft_graph_part inside one graph without
        # sampling or updating draft_tokens[:, 1:]. Disable it for TP>1 Option B.
        self._fused_all_steps_active = False
        if getattr(self, "use_fused_multi_step_decode", False):
            logger.info_once(
                "AutoRegressiveSpeculator: disabling fused multi-step draft decode under TP>1 Option B"
            )
            self.use_fused_multi_step_decode = False
        # Shadow the instance attribute so community capture's
        # `decode_fn = ... else self._generate_draft` resolves to the
        # graph-safe part.
        self.__dict__["_prefill"] = self._prefill_graph_part
        self.__dict__["_generate_draft"] = self._generate_draft_graph_part
        try:
            orig_capture(self)
        finally:
            # Drop the shadow so self._generate_draft falls back to the real
            # class method (used by the eager fallback path).
            self.__dict__.pop("_prefill", None)
            self.__dict__.pop("_generate_draft", None)

    return capture


def _prefill_graph_part(
    self,
    num_reqs,
    num_tokens,
    attn_metadata,
    slot_mappings,
    num_tokens_across_dp,
    cudagraph_runtime_mode=CUDAGraphMode.NONE,
    mm_inputs=None,
):
    """Stage first-step sampling inputs while preserving upstream prefill state."""
    last = self.last_token_indices[:num_reqs]
    positions = self.input_buffers.positions[last]
    last_hidden, hidden = self._run_model(
        num_tokens,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp=num_tokens_across_dp,
        cudagraph_runtime_mode=cudagraph_runtime_mode,
        mm_inputs=mm_inputs,
    )
    if self.pcp_manager is not None:
        last_hidden, hidden = self.pcp_manager.restore_draft_prefill(
            last_hidden, hidden
        )

    sample_hidden = last_hidden[last]
    self._cg_out_last_hidden[:num_reqs].copy_(sample_hidden)
    self.hidden_states[:num_reqs].copy_(
        sample_hidden if hidden is last_hidden else hidden[last]
    )
    self.input_buffers.positions[:num_reqs].copy_(positions)
    self.sample_src_positions[:num_reqs].copy_(positions + 1)


def _extract_propose_runtime_args(args: tuple[Any, ...], kwargs: dict[str, Any]):
    """Extract (num_rejected, dummy_run, skip_attn, is_profile) from propose call."""
    # Positional layout after (self, input_batch):
    # 0: attn_metadata, 1: slot_mappings, 2: last_hidden_states,
    # 3: aux_hidden_states, 4: num_sampled, 5: num_rejected, ...
    # 11: dummy_run, 12: skip_attn_for_dummy_run, 13: mm_inputs, 14: is_profile
    num_rejected = kwargs.get("num_rejected", args[5] if len(args) > 5 else None)
    dummy_run = kwargs.get("dummy_run", args[11] if len(args) > 11 else False)
    skip_attn = kwargs.get(
        "skip_attn_for_dummy_run", args[12] if len(args) > 12 else False
    )
    is_profile = kwargs.get("is_profile", args[14] if len(args) > 14 else False)
    return num_rejected, bool(dummy_run), bool(skip_attn), bool(is_profile)


def make_propose(orig_propose):
    """Route FULL uniform decode to the all-step fused graph, or Option B tail.

    On pure PD ``kv_producer`` nodes (with ``VLLM_ILU_KV_PRODUCER_SKIP_DRAFT_STEPS=1``),
    when the scheduler confirms every active request in the step is
    ``do_remote_decode=True`` (and DP ranks agree when ``dp_size > 1``), Step 0
    ``_prefill`` still runs ``_run_model`` in full to populate and push the MTP
    layer KV cache to D while skipping unused draft LM-head sampling and steps
    ``1..num_speculative_steps-1``. Local, mixed, or unconfirmed batches execute
    the full draft sampling and multi-step decode path unchanged.
    """

    from vllm_iluvatar.v1.worker.gpu.dp_utils import draft_decode_query_len

    @functools.wraps(orig_propose)
    def propose(self, input_batch, *args, **kwargs):
        num_rejected, dummy_run, skip_attn, is_profile = _extract_propose_runtime_args(
            args, kwargs
        )
        skip_producer_drafts = _should_skip_kv_producer_draft_steps_for_batch(
            self, dummy_run=dummy_run, is_profile=is_profile
        )

        def _invoke_orig():
            # The draft graph manager can be absent during memory profiling.
            token = draft_decode_query_len.set(1 + self.num_speculative_steps)
            try:
                return run_propose(self, input_batch, *args, **kwargs)
            finally:
                draft_decode_query_len.reset(token)

        def run_propose(self, input_batch, *args, **kwargs):
            if not skip_producer_drafts:
                _maybe_enable_local_argmax_reduction(self)

            if _use_tp1_full_draft_graph(self):
                mgr = getattr(self, "prefill_cudagraph_manager", None)
                if (
                    not skip_producer_drafts
                    and getattr(self, "_fused_all_steps_active", False)
                    and mgr is not None
                    and mgr.cudagraph_mode != CUDAGraphMode.NONE
                    and getattr(self, "pcp_manager", None) is None
                    and num_rejected is not None
                    and not (dummy_run and skip_attn)
                ):
                    orig_replay = mgr.run_fullgraph

                    def replay_all_steps(desc):
                        n = input_batch.num_reqs
                        self._cg_num_rejected[:n].copy_(num_rejected)
                        orig_replay(desc)
                        raise _FusedAllStepsCompleted()

                    mgr.run_fullgraph = replay_all_steps
                    try:
                        return orig_propose(self, input_batch, *args, **kwargs)
                    except _FusedAllStepsCompleted:
                        return self.draft_tokens[: input_batch.num_reqs]
                    finally:
                        mgr.run_fullgraph = orig_replay
                return orig_propose(self, input_batch, *args, **kwargs)

            mgr = self.prefill_cudagraph_manager
            if (
                mgr is None
                or mgr.cudagraph_mode == CUDAGraphMode.NONE
                or _uses_in_graph_local_argmax(self)
            ):
                return orig_propose(self, input_batch, *args, **kwargs)

            replay = mgr.run_fullgraph

            def replay_and_sample(desc):
                replay(desc)
                n = input_batch.num_reqs
                self.draft_tokens[:n, 0] = self.sample_draft(
                    self._cg_out_last_hidden[:n],
                    self.sample_src_positions[:n],
                    self.idx_mapping[:n],
                    self.temperature,
                    self.seeds,
                    self.current_draft_step,
                    self.draft_logits,
                )

            mgr.run_fullgraph = replay_and_sample
            try:
                return orig_propose(self, input_batch, *args, **kwargs)
            finally:
                mgr.run_fullgraph = replay

        if not skip_producer_drafts:
            return _invoke_orig()

        logger.info_once(
            "AutoRegressiveSpeculator: pure kv_producer mode active; running "
            "Step-0 MTP KV prefill and skipping unused draft sampling / "
            "steps 1..%d autoregressive decode.",
            max(self.num_speculative_steps - 1, 0),
        )
        orig_steps = self.num_speculative_steps
        dummy_buf = getattr(self, "_producer_dummy_draft_token", None)
        if dummy_buf is None or dummy_buf.shape[0] < input_batch.num_reqs:
            dummy_buf = torch.zeros(
                max(self.max_num_reqs, input_batch.num_reqs),
                dtype=self.draft_tokens.dtype,
                device=self.draft_tokens.device,
            )
            self._producer_dummy_draft_token = dummy_buf

        def _noop_sample_draft(sample_hidden_states, *s_args, **s_kwargs):
            cnt = sample_hidden_states.shape[0]
            if cnt <= dummy_buf.shape[0]:
                return dummy_buf[:cnt]
            return torch.zeros(
                cnt,
                dtype=self.draft_tokens.dtype,
                device=self.draft_tokens.device,
            )

        had_sample_draft = "sample_draft" in self.__dict__
        prev_sample_draft = self.__dict__.get("sample_draft")
        self.__dict__["sample_draft"] = _noop_sample_draft
        self.num_speculative_steps = 1
        try:
            _invoke_orig()
        finally:
            self.num_speculative_steps = orig_steps
            if had_sample_draft:
                self.__dict__["sample_draft"] = prev_sample_draft
            else:
                self.__dict__.pop("sample_draft", None)

        n = input_batch.num_reqs
        if orig_steps > 1:
            self.draft_tokens[:n, 1:].zero_()
        return self.draft_tokens[:n]

    return propose


def _can_skip_subsequent_draft_attn_metadata(self) -> bool:
    """The model owns step-specific reuse. The worker checks backend constraints."""
    reuse = getattr(getattr(self, "model", None), "can_reuse_draft_attn_metadata", None)
    if not callable(reuse) or reuse() is not True:
        return False
    attn_groups = getattr(self, "attn_groups", None)
    if not attn_groups:
        return False
    for groups in attn_groups:
        for group in groups:
            backend_name = group.backend.get_name()
            if backend_name == "DEEPSEEK_V32_INDEXER":
                continue
            if backend_name == "FLASHMLA_SPARSE":
                builder = _get_attn_group_builder(group)
                if (
                    builder is None
                    or getattr(builder, "is_deepseek_v4", True)
                    or getattr(builder, "compress_ratio", 0) != 1
                    or getattr(builder, "pcp_world_size", 0) != 1
                ):
                    return False
                continue
            return False
    return True


def make_multi_step_decode(
    orig_msd: Callable[..., None],
) -> Callable[..., None]:
    """Wrap ``_multi_step_decode`` so each FULL-graph replay is followed by the
    eager tail (``_generate_draft_tail``), which runs the non-graph-safe
    all_gather + argmax + update.

    For GLM DSA MTP FULL graphs with ``skip_topk=True``, also avoids rebuilding
    unused per-step attention metadata and ``slot_mappings_by_layer`` dicts on
    draft steps 2..N-1.
    """

    @functools.wraps(orig_msd)
    def _multi_step_decode(  # type: ignore[no-redef]
        self,
        num_reqs,
        skip_attn,
        batch_desc,
        num_tokens_across_dp,
        seq_lens_cpu_upper_bound,
    ):
        use_tp1_full = _use_tp1_full_draft_graph(self)
        mgr = self.decode_cudagraph_manager
        if (
            mgr is not None
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and not skip_attn
            and _can_skip_subsequent_draft_attn_metadata(self)
        ):
            logger.info_once(
                "Using fast FULL draft decode loop (skipping redundant "
                "steps 2..%d attention metadata rebuilds, tp1_full=%s)",
                self.num_speculative_steps - 1,
                use_tp1_full,
            )
            positions = self.input_buffers.positions[:num_reqs]
            query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
            idx_mapping = self.idx_mapping[:num_reqs]
            for step in range(1, self.num_speculative_steps):
                if self.advance_draft_positions or step == 1:
                    self.block_tables.compute_slot_mappings(
                        idx_mapping,
                        query_start_loc,
                        positions,
                        batch_desc.num_tokens,
                    )
                    if step == 1:
                        self._build_uniform_attn_metadata(
                            num_reqs=num_reqs,
                            batch_desc=batch_desc,
                            num_query_per_req=1,
                            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                            step=step,
                        )
                self.current_draft_step.fill_(step)
                mgr.run_fullgraph(batch_desc)
                if not use_tp1_full:
                    self._generate_draft_tail(num_reqs)
            return
        if use_tp1_full:
            return orig_msd(
                self,
                num_reqs,
                skip_attn,
                batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
            )

        orig_rfg = None if mgr is None else mgr.run_fullgraph

        def run_fullgraph_with_tail(desc):
            assert orig_rfg is not None
            orig_rfg(desc)
            self._generate_draft_tail(num_reqs)

        if (
            mgr is not None
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and not _uses_in_graph_local_argmax(self)
        ):
            mgr.run_fullgraph = run_fullgraph_with_tail  # type: ignore[method-assign]
        try:
            orig_msd(
                self,
                num_reqs,
                skip_attn,
                batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
            )
        finally:
            if mgr is not None and orig_rfg is not None:
                mgr.run_fullgraph = orig_rfg  # type: ignore[method-assign]

    return _multi_step_decode


def _generate_draft_graph_part(
    self,
    num_reqs: int,
    num_tokens_padded: int,
    attn_metadata: dict[str, Any] | None,
    slot_mappings: dict[str, torch.Tensor] | None,
    num_tokens_across_dp: torch.Tensor | None,
    cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
) -> None:
    """Graph-captured part of ``_generate_draft``: ``_prepare_eplb_forward`` +
    ``_run_model`` only (collectives here are in-place all_reduce, graph-safe)
    and a copy of the two hidden-state outputs into persistent buffers. The TP
    all_gather (in ``compute_logits``) is deliberately excluded 鈥?it is not
    graph-safe on ixfd and runs eager in ``_generate_draft_tail``.
    """
    self._prepare_eplb_forward(num_reqs)
    last_hidden_states, hidden_states = self._run_model(
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode,
    )
    # Copy into pre-allocated persistent buffers (NOT graph-pool tensors). The
    # copy is captured, so on replay it writes the replayed _run_model outputs
    # here; the eager tail reads these. No graph-pool tensor is kept past
    # capture (holding those corrupts the shared graph pool's address reuse).
    self._cg_out_hidden[:num_reqs].copy_(hidden_states[:num_reqs])
    same_hidden = last_hidden_states is hidden_states
    self._cg_out_same_hidden = same_hidden
    if not same_hidden:
        self._cg_out_last_hidden[:num_reqs].copy_(last_hidden_states[:num_reqs])


def _generate_draft_tail(self, num_reqs: int) -> None:
    """Eager tail of ``_generate_draft``, run after the decode graph replay.
    Reads the persistent buffers filled by the captured graph and runs
    ``sample_draft`` (TP all_gather + argmax) + ``update_draft_inputs``, which
    are not captured because the all_gather is not graph-safe on ixfd.
    """
    idx_mapping = self.idx_mapping[:num_reqs]
    src_last = (
        self._cg_out_hidden
        if getattr(self, "_cg_out_same_hidden", False)
        else self._cg_out_last_hidden
    )
    sample_hidden_states = src_last[:num_reqs]
    sample_src_positions = self.sample_src_positions[:num_reqs]
    draft_tokens = self.sample_draft(
        sample_hidden_states,
        sample_src_positions,
        idx_mapping,
        self.temperature,
        self.seeds,
        self.current_draft_step,
        self.draft_logits,
    )

    update_draft_inputs(
        draft_tokens,
        self.current_draft_step,
        self._cg_out_hidden,
        self.draft_tokens,
        self.hidden_states,
        self.input_buffers,
        self.sample_src_positions,
        num_reqs,
        self.max_model_len,
        self.num_speculative_steps,
        advance_draft_positions=self.advance_draft_positions,
    )


def make_init_cudagraph_manager(
    orig_init_cg: Callable[..., None],
) -> Callable[..., None]:
    """Honor ``speculative_config.enforce_eager`` on autoregressive speculators.

    Community ``init_cudagraph_manager`` derives the draft's graph mode from the
    target's, so a FULL target decode graph forces FULL draft decode graphs with
    no way to separate them. Forcing ``NONE`` here runs the draft eagerly while
    the target keeps its own graphs.
    """

    @functools.wraps(orig_init_cg)
    def init_cudagraph_manager(  # type: ignore[no-redef]
        self, cudagraph_mode: CUDAGraphMode
    ) -> None:
        if getattr(self.speculative_config, "enforce_eager", False):
            logger.info(
                "%s has speculative_config.enforce_eager=True; running the "
                "draft eagerly (no CUDA graph for the draft model).",
                type(self).__name__,
            )
            cudagraph_mode = CUDAGraphMode.NONE
        orig_init_cg(self, cudagraph_mode)

    return init_cudagraph_manager


def _use_fast_argmax(speculator, draft_logits: torch.Tensor | None) -> bool:
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    return (
        isinstance(speculator, MTPSpeculator)
        and draft_logits is None
        and not speculator.use_local_argmax_reduction
        and ilu_envs.VLLM_ILU_FAST_ARGMAX
        and is_ivcore30()
    )


def make_capture_eager(orig_capture: Callable[..., None]) -> Callable[..., None]:
    """Skip draft CUDA graph capture when the draft runs eagerly.

    Wraps whatever ``capture`` is already installed (including Option B's), so
    the graph-safe routing stays in place for the non-eager path.
    """

    @functools.wraps(orig_capture)
    def capture(self) -> None:  # type: ignore[no-redef]
        mgr = self.prefill_cudagraph_manager
        if mgr is not None and mgr.cudagraph_mode == CUDAGraphMode.NONE:
            logger.info(
                "Skipping CUDA graph capture for %s (eager draft).",
                type(self).__name__,
            )
            return
        if _use_fast_argmax(self, self.draft_logits):
            from vllm_iluvatar.v1.worker.gpu.spec_decode.fast_argmax import (
                warmup_fast_vocab_argmax,
            )

            warmup_fast_vocab_argmax(self.device, self.vocab_size)
        orig_capture(self)

    return capture


def make_sample_draft(
    orig_sample_draft: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """Use 2-stage Triton vocab argmax for greedy MTP draft sampling on ivcore30."""

    @functools.wraps(orig_sample_draft)
    def sample_draft(
        self,
        hidden_states: torch.Tensor,
        sample_src_positions: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_step: torch.Tensor,
        draft_logits: torch.Tensor | None,
    ) -> torch.Tensor:
        if _use_fast_argmax(self, draft_logits):
            from vllm_iluvatar.v1.worker.gpu.spec_decode.fast_argmax import (
                fast_vocab_argmax,
            )

            logits = self.model.compute_logits(hidden_states)
            sampled = fast_vocab_argmax(logits)
            self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
            return sampled
        return orig_sample_draft(
            self,
            hidden_states,
            sample_src_positions,
            idx_mapping,
            temperature,
            seeds,
            draft_step,
            draft_logits,
        )

    return sample_draft
