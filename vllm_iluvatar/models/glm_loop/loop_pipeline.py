# SPDX-License-Identifier: Apache-2.0
"""Sub-ring micro-chunk pipelining for multi-stage GLM-Loop Pipeline Parallelism.

In GLM-5.4 Looped-PP (e.g. PP8xTP2 with 4 loop stages or PP16xTP1 with 6 loop
stages), running an entire prefill step through Cycle 0 before looping back to
Cycle 1 leaves (R - 1) / R of the loop stages idle at every instant.

Because attention is strictly causal within each physical layer, partitioning a
prefill batch of ``T`` tokens into ``M = R`` contiguous micro-chunks in token
order lets all ``R`` loop stages execute Cycle 0 and Cycle 1 concurrently in a
pipelined wave while preserving exact causal KV dependencies:

* Every stage runs chunks ``0 .. M - 1`` in ascending order for Cycle 0, then
  chunks ``0 .. M - 1`` in ascending order for Cycle 1.
* When stage ``r`` executes Cycle 0 for chunk ``c``, stages ``r``'s Cycle-0 KV
  and Indexer K-caches already contain all prior chunks ``0 .. c - 1``.
* Cycle 0 stores each chunk's top-k indices in disjoint slices ``[s_c : e_c]``
  of ``retained_buffers[anchor]`` so Cycle 1 reads them without interference.
* Deadlock freedom: ``last_loop_rank`` buffers its Cycle-0 loopback payload
  ``pending_loopback`` and sends it to ``first_loop_rank`` immediately after
  receiving the next incoming chunk from ``last_loop_rank - 1``. This breaks
  the synchronous NCCL send ring cycle for every ``R >= 2`` with ``M == R``.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist
from vllm.config.compilation import CUDAGraphMode

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
    IluFlashMLASparseMetadata,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepSeekV32IndexerDecodeMetadata,
    IluDeepseekV32IndexerMetadata,
    IluDeepseekV32IndexerPrefillChunkMetadata,
    IluDeepseekV32IndexerPrefillMetadata,
)

from .pp_plan import GlmLoopPPPlan

_TLS = threading.local()


def current_loop_subring_chunks() -> int:
    """Return active sub-ring chunk count (> 0) for the current forward, else 0."""
    return int(getattr(_TLS, "subring_chunks", 0))


@contextmanager
def loop_subring_pipeline_scope(num_chunks: int):
    prev = getattr(_TLS, "subring_chunks", 0)
    _TLS.subring_chunks = int(num_chunks)
    try:
        yield
    finally:
        _TLS.subring_chunks = prev


def get_glm_loop_pp_plan(model: Any) -> GlmLoopPPPlan | None:
    """Return the ``GlmLoopPPPlan`` if ``model`` is a multi-stage GLM-Loop model."""
    inner = getattr(model, "model", None)
    if inner is None:
        inner = getattr(getattr(model, "language_model", None), "model", None)
    plan = getattr(inner, "pp_plan", None)
    if isinstance(plan, GlmLoopPPPlan) and plan.in_multi_stage_loop:
        return plan
    return None


def is_pp2_dp_1f1b_statically_eligible(
    vllm_config: Any,
    plan: GlmLoopPPPlan | None,
) -> bool:
    """Single source of truth for static PP=2 DP>1 1F1B eligibility.

    Shared by worker ``should_use_loop_subring_pipeline`` and
    ``GlmLoopModel.forward`` so outer/inner PP P2P ownership never diverges.
    """
    if (
        not ilu_envs.VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE
        or not ilu_envs.VLLM_ILU_GLM_LOOP_SUBRING_DP
        or plan is None
        or plan.pp_size != 2
        or plan.layout.cycles != 2
    ):
        return False
    num_loop_stages = plan.last_loop_rank - plan.first_loop_rank + 1
    if num_loop_stages != 2:
        return False
    parallel = vllm_config.parallel_config
    dp_size = int(getattr(parallel, "data_parallel_size", 1) or 1)
    if (
        dp_size <= 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
    ):
        return False
    comp = getattr(vllm_config, "compilation_config", None)
    return comp is None or comp.cudagraph_mode == CUDAGraphMode.NONE


def normalize_pp2_1f1b_cfg_chunks() -> int:
    """Normalize ``SUBRING_CHUNKS`` identically on active and idle DP ranks."""
    env_chunks = int(ilu_envs.VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS)
    return max(2, env_chunks) if env_chunks > 0 else 4


def should_use_loop_subring_pipeline(
    vllm_config: Any,
    model: Any,
    scheduler_output: Any,
) -> int:
    """Deterministically decide whether all ranks activate sub-ring pipelining.

    Evaluated identically on every worker strictly from ``vllm_config``,
    static ``GlmLoopPPPlan``, and ``scheduler_output``. Returns ``M = R``
    (number of loop stages) when active, else ``0``.
    """
    if not ilu_envs.VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE:
        return 0
    plan = get_glm_loop_pp_plan(model)
    if plan is None or plan.layout.cycles != 2:
        return 0
    num_loop_stages = plan.last_loop_rank - plan.first_loop_rank + 1
    if num_loop_stages < 2:
        return 0

    parallel = vllm_config.parallel_config
    dp_size = int(getattr(parallel, "data_parallel_size", 1) or 1)
    if (
        getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
    ):
        return 0

    cfg_chunks = int(ilu_envs.VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS)
    if dp_size > 1:
        # Opt-in DP-aware 2-stage Looped-PP 1F1B mode: hand internal S0<->S1 P2P
        # to GlmLoopModel on every eager step so active and idle DP ranks decide
        # the identical microbatch count K after dp_metadata all-reduce.
        if not is_pp2_dp_1f1b_statically_eligible(vllm_config, plan):
            return 0
        return normalize_pp2_1f1b_cfg_chunks()

    rows = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0))
    # Custom chunk override is valid ONLY for PP=2 1F1B; PP>2 synchronous
    # sub-ring must stay locked to num_loop_stages to avoid P2P deadlock.
    target_chunks = (
        max(2, cfg_chunks)
        if (plan.pp_size == 2 and num_loop_stages == 2 and cfg_chunks >= 2)
        else num_loop_stages
    )
    min_tokens = max(
        int(ilu_envs.VLLM_ILU_GLM_LOOP_SUBRING_MIN_TOKENS),
        num_loop_stages * 256,
    )
    if rows < min_tokens:
        return 0

    # Only activate on pure prefill steps (no decode or MTP-decode tokens).
    # Match the Indexer decode threshold: 1 token without speculative decoding,
    # or 1 + num_speculative_tokens when MTP/speculative decoding is enabled.
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    num_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
    decode_max_tokens = 1 + max(0, num_spec)
    num_sched = getattr(scheduler_output, "num_scheduled_tokens", None)
    if not num_sched or any(int(n) <= decode_max_tokens for n in num_sched.values()):
        return 0

    # When CUDA graphs are enabled, only activate if this step runs eagerly
    # (i.e. exceeds the largest captured graph size).
    comp = vllm_config.compilation_config
    if comp.cudagraph_mode != CUDAGraphMode.NONE:
        cap_sizes = getattr(comp, "cudagraph_capture_sizes", None) or ()
        if cap_sizes and rows <= max(cap_sizes):
            return 0

    return target_chunks


def split_subring_token_ranges(
    num_tokens: int,
    num_chunks: int,
    *,
    align: int = 64,
) -> list[tuple[int, int]]:
    """Split ``[0, num_tokens)`` into ``num_chunks`` balanced contiguous ranges."""
    assert num_chunks >= 2 and num_tokens >= num_chunks
    ranges: list[tuple[int, int]] = []
    cur = 0
    for idx in range(num_chunks):
        if idx == num_chunks - 1:
            end = num_tokens
        else:
            rem_tokens = num_tokens - cur
            rem_chunks = num_chunks - idx
            target = (rem_tokens + rem_chunks - 1) // rem_chunks
            if align > 1 and rem_tokens >= align * rem_chunks:
                target = max(align, ((target + align // 2) // align) * align)
            max_end = num_tokens - (rem_chunks - 1)
            end = min(max_end, cur + max(1, target))
        ranges.append((cur, end))
        cur = end
    return ranges


def split_dp_microbatch_ranges(
    num_tokens: int,
    num_chunks: int,
    *,
    align: int = 64,
) -> list[tuple[int, int]]:
    """Split ``[0, num_tokens)`` into ``num_chunks`` contiguous slices, allowing
    trailing empty slices when ``num_tokens < num_chunks`` (e.g. idle DP ranks)."""
    if num_chunks <= 1:
        return [(0, num_tokens)]
    if num_tokens >= num_chunks:
        return split_subring_token_ranges(num_tokens, num_chunks, align=align)
    return [(min(num_tokens, i), min(num_tokens, i + 1)) for i in range(num_chunks)]


def resolve_dp_1f1b_chunks(
    dp_sizes: list[int],
    cfg_chunks: int,
    min_tokens: int,
    *,
    is_capturing: bool = False,
) -> int:
    """Deterministically choose global 1F1B microbatch count ``K`` from shared DP sizes."""
    max_dp_tokens = max(dp_sizes) if dp_sizes else 0
    if cfg_chunks <= 1 or max_dp_tokens < min_tokens or is_capturing:
        return 1
    return min(cfg_chunks, max(2, max_dp_tokens // max(1, min_tokens)))


def make_subring_dp_metadata(orig_dp_md: Any, mb_dp_sizes: list[int]) -> Any:
    """Build a per-microbatch ``DPMetadata`` with sliced per-DP token counts."""
    num_toks = torch.tensor(
        mb_dp_sizes,
        dtype=orig_dp_md.num_tokens_across_dp_cpu.dtype,
        device=orig_dp_md.num_tokens_across_dp_cpu.device,
    )
    sub_dp = replace(orig_dp_md, num_tokens_across_dp_cpu=num_toks, local_sizes=None)
    if hasattr(orig_dp_md, "all_ranks_decode_only"):
        sub_dp.all_ranks_decode_only = False
    return sub_dp


def slice_indexer_decode_metadata(
    dec: IluDeepSeekV32IndexerDecodeMetadata,
    start: int,
    end: int,
    num_decodes: int,
    num_decode_tokens: int,
) -> tuple[IluDeepSeekV32IndexerDecodeMetadata | None, int, int]:
    """Slice decode indexer metadata to token window ``[start, end)``."""
    ds = max(0, start)
    de = min(num_decode_tokens, end)
    if ds >= de:
        return None, 0, 0
    if ds == 0 and de == num_decode_tokens:
        return dec, num_decodes, num_decode_tokens

    device = dec.cu_seqlens_q.device
    cu_q_cpu = [int(x) for x in dec.cu_seqlens_q.cpu().tolist()]
    cu_kv_cpu = [int(x) for x in dec.cu_seqlens_kv.cpu().tolist()]
    kept_reqs: list[int] = []
    sub_q_lens: list[int] = []
    for r in range(len(cu_q_cpu) - 1):
        rs = max(cu_q_cpu[r], ds)
        re = min(cu_q_cpu[r + 1], de)
        if rs < re:
            kept_reqs.append(r)
            sub_q_lens.append(re - rs)
    assert kept_reqs, (
        f"Empty decode overlap for [{start}, {end}) in [0, {num_decode_tokens})"
    )
    r0, r1 = kept_reqs[0], kept_reqs[-1] + 1
    assert r1 - r0 == len(kept_reqs), "Kept decode requests must form a contiguous span"

    sub_cu_q_cpu = [0]
    for ql in sub_q_lens:
        sub_cu_q_cpu.append(sub_cu_q_cpu[-1] + ql)
    sub_cu_q = torch.tensor(sub_cu_q_cpu, dtype=torch.int32, device=device)

    delta = cu_kv_cpu[r0]
    sub_cu_kv_cpu = [cu_kv_cpu[r] - delta for r in range(r0, r1 + 1)]
    sub_cu_kv = torch.tensor(sub_cu_kv_cpu, dtype=torch.int32, device=device)
    sub_kv_lens = [
        sub_cu_kv_cpu[i + 1] - sub_cu_kv_cpu[i] for i in range(len(kept_reqs))
    ]
    sub_max_kv = max(sub_kv_lens)
    sub_max_q = max(sub_q_lens)

    sub_bt = dec.block_table[r0:r1].contiguous()
    sub_ks = (dec.cu_seqlen_ks[ds:de] - delta).contiguous()
    sub_ke = (dec.cu_seqlen_ke[ds:de] - delta).contiguous()
    sub_vlen = dec.valid_lens[ds:de].contiguous()
    sub_seq_lens = (
        dec.seq_lens[r0:r1].contiguous()
        if dec.seq_lens.ndim == 2
        else dec.seq_lens[ds:de].contiguous()
    )
    truncated = any(
        sub_q_lens[i] != (cu_q_cpu[r0 + i + 1] - cu_q_cpu[r0 + i])
        for i in range(len(kept_reqs))
    )
    if truncated:
        sub_dec_lens = torch.tensor(
            sub_q_lens, dtype=dec.decode_lens.dtype, device=device
        )
        sub_per_req = (
            torch.tensor(sub_q_lens, dtype=dec.per_req_decode_lens.dtype, device=device)
            if dec.per_req_decode_lens is not None
            else None
        )
    else:
        sub_dec_lens = (
            dec.decode_lens[r0:r1].contiguous()
            if dec.decode_lens.shape[0] == num_decodes
            else torch.tensor(sub_q_lens, dtype=dec.decode_lens.dtype, device=device)
        )
        sub_per_req = (
            dec.per_req_decode_lens[r0:r1].contiguous()
            if dec.per_req_decode_lens is not None
            else None
        )
    sub_dec = replace(
        dec,
        block_table=sub_bt,
        seq_lens=sub_seq_lens,
        decode_lens=sub_dec_lens,
        cu_seqlen_ks=sub_ks,
        cu_seqlen_ke=sub_ke,
        valid_lens=sub_vlen,
        cu_seqlens_kv=sub_cu_kv,
        cu_seqlens_q=sub_cu_q,
        max_context_len=min(int(dec.max_context_len), sub_max_kv),
        max_q_len=sub_max_q,
        max_kv_len=sub_max_kv,
        per_req_decode_lens=sub_per_req,
        decode_is_uniform=len(set(sub_q_lens)) == 1,
        uniform_score_q=None,
        score_q_is_complete=False,
    )
    return sub_dec, len(kept_reqs), de - ds


def slice_indexer_prefill_chunk(
    chunk: IluDeepseekV32IndexerPrefillChunkMetadata,
    start: int,
    end: int,
) -> IluDeepseekV32IndexerPrefillChunkMetadata | None:
    """Slice one prefill indexer chunk metadata to token window ``[start, end)``."""
    ov_s = max(chunk.token_start, start)
    ov_e = min(chunk.token_end, end)
    if ov_s >= ov_e:
        return None

    a = ov_s - chunk.token_start
    b = ov_e - chunk.token_start
    full_len = chunk.token_end - chunk.token_start
    if a == 0 and b == full_len:
        return replace(
            chunk,
            token_start=ov_s - start,
            token_end=ov_e - start,
        )

    device = chunk.cu_seqlens_q.device
    cu_q_cpu = (
        chunk.cu_seqlens_q_cpu
        if chunk.cu_seqlens_q_cpu is not None
        else [int(x) for x in chunk.cu_seqlens_q.cpu().tolist()]
    )
    seq_cpu = (
        chunk.seq_lens_comp_cpu
        if chunk.seq_lens_comp_cpu is not None
        else [
            int(chunk.cu_seq_lens[i + 1].item() - chunk.cu_seq_lens[i].item())
            for i in range(chunk.num_reqs)
        ]
    )

    kept_reqs: list[int] = []
    sub_q_lens: list[int] = []
    for r in range(len(cu_q_cpu) - 1):
        q0, q1 = cu_q_cpu[r], cu_q_cpu[r + 1]
        rs = max(q0, a)
        re = min(q1, b)
        if rs < re:
            kept_reqs.append(r)
            sub_q_lens.append(re - rs)

    assert kept_reqs, (
        f"Empty overlap for chunk [{chunk.token_start},{chunk.token_end}) in [{start},{end})"
    )
    sub_cu_q_cpu = [0]
    for ql in sub_q_lens:
        sub_cu_q_cpu.append(sub_cu_q_cpu[-1] + ql)
    sub_cu_q = torch.tensor(sub_cu_q_cpu, dtype=torch.int32, device=device)
    sub_max_q = max(sub_q_lens)

    r0, r1 = kept_reqs[0], kept_reqs[-1] + 1
    assert r1 - r0 == len(kept_reqs), "Kept requests must form a contiguous span"
    if r0 == 0 and r1 == chunk.num_reqs:
        sub_bt = chunk.block_table
        sub_cu_kv = chunk.cu_seq_lens
        sub_ks = chunk.cu_seqlen_ks[a:b].contiguous()
        sub_ke = chunk.cu_seqlen_ke[a:b].contiguous()
        sub_vlen = chunk.valid_lens[a:b].contiguous()
        sub_seq_cpu = seq_cpu
        sub_total_kv = chunk.total_seq_lens
        sub_max_kv = chunk.max_kv_len
        sub_max_ctx = chunk.max_context_len
    else:
        delta = sum(seq_cpu[:r0])
        sub_seq_cpu = seq_cpu[r0:r1]
        sub_cu_kv_cpu = [0]
        for sl in sub_seq_cpu:
            sub_cu_kv_cpu.append(sub_cu_kv_cpu[-1] + sl)
        sub_bt = chunk.block_table[r0:r1].contiguous()
        sub_cu_kv = torch.tensor(sub_cu_kv_cpu, dtype=torch.int32, device=device)
        sub_ks = (chunk.cu_seqlen_ks[a:b] - delta).contiguous()
        sub_ke = (chunk.cu_seqlen_ke[a:b] - delta).contiguous()
        sub_vlen = chunk.valid_lens[a:b].contiguous()
        sub_total_kv = sub_cu_kv_cpu[-1]
        sub_max_kv = max(sub_seq_cpu) if sub_seq_cpu else 0
        sub_max_ctx = sub_max_kv

    sub_t2s = (
        (chunk.token_to_seq[a:b] - r0).contiguous()
        if chunk.token_to_seq.numel() >= b
        else chunk.token_to_seq
    )
    return replace(
        chunk,
        token_to_seq=sub_t2s,
        block_table=sub_bt,
        cu_seqlen_ks=sub_ks,
        cu_seqlen_ke=sub_ke,
        valid_lens=sub_vlen,
        cu_seq_lens=sub_cu_kv,
        cu_seqlens_q=sub_cu_q,
        total_seq_lens=sub_total_kv,
        token_start=ov_s - start,
        token_end=ov_e - start,
        num_reqs=len(kept_reqs),
        max_context_len=sub_max_ctx,
        max_q_len=sub_max_q,
        max_kv_len=sub_max_kv,
        cu_seqlens_q_cpu=sub_cu_q_cpu,
        seq_lens_comp_cpu=sub_seq_cpu,
    )


def slice_attn_metadata_for_subring(
    attn_metadata: dict[str, Any],
    start: int,
    end: int,
) -> dict[str, Any]:
    """Build per-layer sliced attention metadata for token window ``[start, end)``."""
    length = end - start
    if length <= 0:
        return attn_metadata
    sliced: dict[str, Any] = {}
    # Deduplicate identical metadata objects (many layers share one metadata instance).
    memo: dict[int, Any] = {}
    for prefix, md in attn_metadata.items():
        mid = id(md)
        if mid in memo:
            sliced[prefix] = memo[mid]
            continue

        if isinstance(md, IluDeepseekV32IndexerMetadata):
            sub_dec = None
            sub_num_dec = 0
            sub_dec_toks = 0
            if md.decode is not None and md.num_decode_tokens > 0:
                sub_dec, sub_num_dec, sub_dec_toks = slice_indexer_decode_metadata(
                    md.decode,
                    start,
                    end,
                    int(md.num_decodes),
                    int(md.num_decode_tokens),
                )
            sub_chunks: list[IluDeepseekV32IndexerPrefillChunkMetadata] = []
            if md.prefill is not None:
                for ch in md.prefill.chunks:
                    sc = slice_indexer_prefill_chunk(ch, start, end)
                    if sc is not None:
                        sub_chunks.append(sc)
            sub_prefill_toks = sum(c.token_end - c.token_start for c in sub_chunks)
            sub_md = replace(
                md,
                slot_mapping=md.slot_mapping[start:end],
                num_decodes=sub_num_dec,
                num_decode_tokens=sub_dec_toks,
                num_prefills=md.num_prefills if sub_chunks else 0,
                num_prefill_tokens=sub_prefill_toks,
                decode=sub_dec,
                prefill=IluDeepseekV32IndexerPrefillMetadata(chunks=sub_chunks)
                if sub_chunks
                else None,
                num_actual_tokens=length,
                max_query_len=min(int(md.max_query_len or length), length),
                positions=md.positions[start:end]
                if md.positions is not None and md.positions.ndim == 1
                else (
                    md.positions[:, start:end]
                    if md.positions is not None and md.positions.ndim == 2
                    else md.positions
                ),
            )
            memo[mid] = sub_md
            sliced[prefix] = sub_md
        elif isinstance(md, IluFlashMLASparseMetadata):
            orig_dec_toks = int(getattr(md, "num_decode_tokens", 0) or 0)
            ds = max(0, start)
            de = min(orig_dec_toks, end)
            sub_dec_toks = max(0, de - ds)
            if sub_dec_toks == 0:
                sub_num_dec = 0
            elif sub_dec_toks == orig_dec_toks:
                sub_num_dec = int(md.num_decodes)
            else:
                qsl = (
                    md.query_start_loc_cpu.tolist()
                    if md.query_start_loc_cpu is not None
                    else md.query_start_loc.cpu().tolist()
                )
                sub_num_dec = sum(
                    1
                    for r in range(min(int(md.num_decodes), len(qsl) - 1))
                    if min(qsl[r + 1], de) > max(qsl[r], ds)
                )
            sub_num_pref = int(md.num_prefills) if end > orig_dec_toks else 0
            sub_md = replace(
                md,
                num_decodes=sub_num_dec,
                num_decode_tokens=sub_dec_toks,
                num_prefills=sub_num_pref,
                num_actual_tokens=length,
                max_query_len=min(int(md.max_query_len), length),
                query_start_loc=md.query_start_loc - start,
                query_start_loc_cpu=(
                    md.query_start_loc_cpu - start
                    if md.query_start_loc_cpu is not None
                    else None
                ),
                slot_mapping=md.slot_mapping[start:end],
                req_id_per_token=md.req_id_per_token[start:end],
            )
            # Share any pre-computed compact INT8 block map across sub-chunks.
            for attr in ("_ilu_int8_prefill_compact", "_ilu_int8_prefill_compact_swa"):
                val = getattr(md, attr, None)
                if val is not None:
                    setattr(sub_md, attr, val)
            memo[mid] = sub_md
            sliced[prefix] = sub_md
        else:
            memo[mid] = md
            sliced[prefix] = md
    return sliced


@contextmanager
def subring_pp_exchange(
    pp: Any,
    plan: GlmLoopPPPlan,
    rows: int,
    model: Any,
    dtype: torch.dtype,
    device: torch.device,
    *,
    raw_recv: Any | None = None,
    raw_send: Any | None = None,
):
    """Route outer Worker irecv/isend vs internal explicit-src/dst loop hops.

    ``GroupCoordinator.send_tensor_dict`` / ``recv_tensor_dict`` delegate to
    ``isend_tensor_dict`` / ``irecv_tensor_dict`` with explicit ``dst`` / ``src``
    arguments, whereas outer ``Worker.execute_model`` calls pass ``dst=None`` /
    ``src=None``.

    * Explicit ``src`` / ``dst`` calls always invoke the raw (unwrapped) P2P
      methods so internal sub-ring chunk hops never hit outer no-ops or
      ``schema_pp_exchange``.
    * Implicit ``src=None`` / ``dst=None`` outer calls are no-ops on interior
      sub-ring boundaries and forwarded to the active outer handler on outer
      boundaries (``prelude -> first_loop``, ``last_loop -> coda``).
    """
    outer_recv = pp.irecv_tensor_dict
    outer_send = pp.isend_tensor_dict
    direct_recv = outer_recv if raw_recv is None else raw_recv
    direct_send = outer_send if raw_send is None else raw_send

    def _routed_irecv(src=None, all_gather_group=None, all_gather_tensors=None):
        if src is not None:
            return direct_recv(
                src=src,
                all_gather_group=all_gather_group,
                all_gather_tensors=all_gather_tensors,
            )
        if not plan.is_first_loop_rank:
            inter = model.make_empty_intermediate_tensors(
                batch_size=rows, dtype=dtype, device=device
            )
            return inter.tensors, [], []
        return outer_recv(
            src=None,
            all_gather_group=all_gather_group,
            all_gather_tensors=all_gather_tensors,
        )

    def _routed_isend(
        tensors, dst=None, all_gather_group=None, all_gather_tensors=None
    ):
        if dst is not None:
            return direct_send(
                tensors,
                dst=dst,
                all_gather_group=all_gather_group,
                all_gather_tensors=all_gather_tensors,
            )
        if not plan.is_last_loop_rank:
            return [None]
        return outer_send(
            tensors,
            dst=None,
            all_gather_group=all_gather_group,
            all_gather_tensors=all_gather_tensors,
        )

    pp.irecv_tensor_dict = _routed_irecv
    pp.isend_tensor_dict = _routed_isend
    try:
        yield
    finally:
        pp.irecv_tensor_dict = outer_recv
        pp.isend_tensor_dict = outer_send


def pp2_pack_state(
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    cycle_input: torch.Tensor | None,
    beta: torch.Tensor | None,
) -> torch.Tensor:
    """Pack ``(hidden, residual, cycle_input, beta)`` into ``[T, 3*H + 1]``."""
    t, h = hidden.shape
    out = torch.empty((t, 3 * h + 1), dtype=hidden.dtype, device=hidden.device)
    if t == 0:
        return out
    out[:, :h].copy_(hidden)
    if residual is not None:
        out[:, h : 2 * h].copy_(residual)
    else:
        out[:, h : 2 * h].zero_()
    if cycle_input is not None:
        out[:, 2 * h : 3 * h].copy_(cycle_input)
    else:
        out[:, 2 * h : 3 * h].zero_()
    if beta is not None:
        out[:, 3 * h : 3 * h + 1].copy_(beta.to(hidden.dtype))
    else:
        out[:, 3 * h : 3 * h + 1].zero_()
    return out


def pp2_unpack_state(
    packed: torch.Tensor,
    hidden_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    h = hidden_size
    hidden = packed[:, :h].contiguous()
    residual = packed[:, h : 2 * h].contiguous()
    cycle_input = packed[:, 2 * h : 3 * h].contiguous()
    beta = packed[:, 3 * h : 3 * h + 1].contiguous()
    return hidden, residual, cycle_input, beta


def pp2_send_tensor(tensor: torch.Tensor, peer_global_rank: int, pg: Any) -> None:
    if tensor.numel() == 0:
        return
    dist.send(tensor.contiguous(), dst=peer_global_rank, group=pg)


def pp2_recv_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    peer_global_rank: int,
    pg: Any,
) -> torch.Tensor:
    out = torch.empty(shape, dtype=dtype, device=device)
    if out.numel() == 0:
        return out
    dist.recv(out, src=peer_global_rank, group=pg)
    return out


def pp2_swap_tensors(
    send_t: torch.Tensor,
    recv_shape: tuple[int, ...],
    recv_dtype: torch.dtype,
    peer_global_rank: int,
    pg: Any,
) -> torch.Tensor:
    """Full-duplex 2-rank P2P exchange via ``torch.distributed.batch_isend_irecv``."""
    recv_t = torch.empty(recv_shape, dtype=recv_dtype, device=send_t.device)
    has_send = send_t.numel() > 0
    has_recv = recv_t.numel() > 0
    if not has_send and not has_recv:
        return recv_t
    if has_send and has_recv:
        ops = [
            dist.P2POp(dist.isend, send_t.contiguous(), peer_global_rank, group=pg),
            dist.P2POp(dist.irecv, recv_t, peer_global_rank, group=pg),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        return recv_t
    if has_send:
        dist.send(send_t.contiguous(), dst=peer_global_rank, group=pg)
    else:
        dist.recv(recv_t, src=peer_global_rank, group=pg)
    return recv_t
