# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GLM-5.4 Micro-P PCP INT8 Indexer, DCP width compaction,
INT8 KV compact block dedup / h_local=8 SFA, and Looped-PP sub-ring pipelining.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from tests.conftest import requires_cuda
from vllm_iluvatar.models.glm_loop.attention import (
    _build_compact_int8_block_map,
    _global_indices,
    sequence_positions,
)
from vllm_iluvatar.models.glm_loop.kernels import (
    triton_glm_mrope,
    triton_indexer_k_int8_insert,
)
from vllm_iluvatar.models.glm_loop.layout import GlmLoopLayout
from vllm_iluvatar.models.glm_loop.loop_pipeline import (
    current_loop_subring_chunks,
    loop_subring_pipeline_scope,
    should_use_loop_subring_pipeline,
    slice_attn_metadata_for_subring,
    slice_indexer_prefill_chunk,
    split_subring_token_ranges,
    subring_pp_exchange,
)
from vllm_iluvatar.models.glm_loop.pp_plan import build_glm_loop_pp_plan
from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
    IluFlashMLASparseMetadata,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
    IluDeepseekV32IndexerPrefillChunkMetadata,
    IluDeepseekV32IndexerPrefillMetadata,
)


def _glm54_layout() -> GlmLoopLayout:
    return GlmLoopLayout(
        prelude_layers=26,
        loop_layers=28,
        cycles=2,
        coda_layers=24,
    )


def _dummy_indexer_chunk(
    cu_q: list[int],
    seq_lens: list[int],
    token_start: int = 0,
    block_size: int = 64,
) -> IluDeepseekV32IndexerPrefillChunkMetadata:
    num_reqs = len(seq_lens)
    total_q = cu_q[-1]
    cu_kv = [0]
    for sl in seq_lens:
        cu_kv.append(cu_kv[-1] + sl)
    max_blks = max((sl + block_size - 1) // block_size for sl in seq_lens)
    bt = torch.arange(num_reqs * max_blks, dtype=torch.int32).reshape(
        num_reqs, max_blks
    )
    ks = torch.empty(total_q, dtype=torch.int32)
    ke = torch.empty(total_q, dtype=torch.int32)
    vlen = torch.empty(total_q, dtype=torch.int32)
    for r in range(num_reqs):
        q0, q1 = cu_q[r], cu_q[r + 1]
        ql = q1 - q0
        ctx_before = seq_lens[r] - ql
        for i in range(ql):
            ks[q0 + i] = cu_kv[r]
            ke[q0 + i] = cu_kv[r] + ctx_before + i + 1
            vlen[q0 + i] = ctx_before + i + 1
    return IluDeepseekV32IndexerPrefillChunkMetadata(
        token_to_seq=torch.empty(0, dtype=torch.int32),
        block_table=bt,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
        valid_lens=vlen,
        cu_seq_lens=torch.tensor(cu_kv, dtype=torch.int32),
        cu_seqlens_q=torch.tensor(cu_q, dtype=torch.int32),
        total_seq_lens=cu_kv[-1],
        token_start=token_start,
        token_end=token_start + total_q,
        num_reqs=num_reqs,
        max_context_len=max(seq_lens),
        max_q_len=max(cu_q[i + 1] - cu_q[i] for i in range(num_reqs)),
        max_kv_len=max(seq_lens),
        cu_seqlens_q_cpu=cu_q,
        seq_lens_comp_cpu=seq_lens,
    )


# ---------------------------------------------------------------------------
# CPU tests: sub-ring chunking, metadata slicing, gating, PP routing, dedup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_tokens", "num_chunks"),
    [
        (2048, 4),
        (7885, 4),
        (6160, 4),
        (8192, 6),
        (1741, 6),
        (4096, 2),
        (257, 2),
    ],
)
def test_split_subring_token_ranges_balanced_and_aligned(num_tokens, num_chunks):
    ranges = split_subring_token_ranges(num_tokens, num_chunks, align=64)
    assert len(ranges) == num_chunks
    assert ranges[0][0] == 0
    assert ranges[-1][1] == num_tokens
    for i, (s, e) in enumerate(ranges):
        assert e > s
        if i > 0:
            assert s == ranges[i - 1][1]
    if num_tokens >= 64 * num_chunks:
        for s, e in ranges[:-1]:
            assert (e - s) % 64 == 0


def test_slice_indexer_prefill_chunk_single_and_multi_req():
    # Three requests of lengths 500, 700, 848 (total 2048) with prefix context
    chunk = _dummy_indexer_chunk(
        cu_q=[0, 500, 1200, 2048],
        seq_lens=[1000, 1500, 2000],
        token_start=0,
    )
    ranges = split_subring_token_ranges(2048, 4, align=64)
    # Chunk 0: [0, 512) spans req 0 (500 tok) + req 1 (12 tok)
    c0 = slice_indexer_prefill_chunk(chunk, *ranges[0])
    assert c0 is not None
    assert c0.num_reqs == 2
    assert c0.cu_seqlens_q_cpu == [0, 500, 512]
    assert c0.seq_lens_comp_cpu == [1000, 1500]
    assert c0.token_start == 0 and c0.token_end == 512
    assert torch.equal(c0.valid_lens, chunk.valid_lens[0:512])
    assert torch.equal(c0.cu_seqlen_ks, chunk.cu_seqlen_ks[0:512])
    assert torch.equal(c0.cu_seqlen_ke, chunk.cu_seqlen_ke[0:512])

    # Chunk 2: [1024, 1536) spans req 1 (176 tok) + req 2 (336 tok) -> r0=1, delta=1000
    c2 = slice_indexer_prefill_chunk(chunk, *ranges[2])
    assert c2 is not None
    assert c2.num_reqs == 2
    assert c2.cu_seqlens_q_cpu == [0, 176, 512]
    assert c2.seq_lens_comp_cpu == [1500, 2000]
    assert c2.total_seq_lens == 3500
    assert torch.equal(c2.block_table, chunk.block_table[1:3])
    assert torch.equal(c2.cu_seqlen_ks, chunk.cu_seqlen_ks[1024:1536] - 1000)
    assert torch.equal(c2.cu_seqlen_ke, chunk.cu_seqlen_ke[1024:1536] - 1000)
    assert torch.equal(c2.valid_lens, chunk.valid_lens[1024:1536])

    # Disjoint window returns None
    assert slice_indexer_prefill_chunk(chunk, 2048, 2560) is None


def test_slice_attn_metadata_for_subring_multi_req_positions():
    # 3 requests: q_lens=[500, 700, 848], total=2048, seq_lens=[4500, 5200, 6100]
    cu_q = [0, 500, 1200, 2048]
    seq_lens = torch.tensor([4500, 5200, 6100], dtype=torch.int32)
    req_id_per_token = torch.cat(
        [
            torch.full((500,), 0, dtype=torch.int32),
            torch.full((700,), 1, dtype=torch.int32),
            torch.full((848,), 2, dtype=torch.int32),
        ]
    )
    mla_md = IluFlashMLASparseMetadata(
        num_reqs=3,
        max_query_len=848,
        max_seq_len=6100,
        num_actual_tokens=2048,
        seq_lens=seq_lens,
        slot_mapping=torch.arange(2048, dtype=torch.int64),
        block_table=torch.zeros((3, 128), dtype=torch.int32),
        req_id_per_token=req_id_per_token,
        block_size=64,
        topk_tokens=2048,
        query_start_loc=torch.tensor(cu_q, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor(cu_q, dtype=torch.int32),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=3,
    )
    sentinel_compact = (10, torch.arange(10, dtype=torch.int32), torch.zeros((3, 128)))
    mla_md._ilu_int8_prefill_compact = sentinel_compact

    idx_chunk = _dummy_indexer_chunk(cu_q=cu_q, seq_lens=[4500, 5200, 6100])
    idx_md = IluDeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        num_reqs=3,
        max_query_len=848,
        max_seq_len=6100,
        num_actual_tokens=2048,
        slot_mapping=torch.arange(2048, dtype=torch.int64),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=3,
        num_prefill_tokens=2048,
        prefill=IluDeepseekV32IndexerPrefillMetadata(chunks=[idx_chunk]),
        positions=torch.arange(2048, dtype=torch.int64),
    )

    full_pos = sequence_positions(mla_md, 2048)
    full_md = {"l0": mla_md, "l1": mla_md, "idx": idx_md}
    for s, e in split_subring_token_ranges(2048, 4, align=64):
        sub = slice_attn_metadata_for_subring(full_md, s, e)
        # Shared metadata instances remain deduplicated
        assert sub["l0"] is sub["l1"]
        assert sub["l0"]._ilu_int8_prefill_compact is sentinel_compact
        sub_pos = sequence_positions(sub["l0"], e - s)
        assert torch.equal(sub_pos, full_pos[s:e])
        assert sub["idx"].num_actual_tokens == e - s
        assert torch.equal(
            sub["idx"].slot_mapping, torch.arange(s, e, dtype=torch.int64)
        )
        assert torch.equal(sub["idx"].positions, torch.arange(s, e, dtype=torch.int64))


def test_should_use_loop_subring_pipeline_gating(monkeypatch):
    layout = _glm54_layout()
    # PP8 partition "12,10,10,8,8,10,10,10" -> loop stages PP2..PP5 (R=4)
    plan_pp2 = build_glm_loop_pp_plan(
        layout,
        indexer_types=["full"] * 78,
        pp_rank=2,
        pp_size=8,
        partition_str="12,10,10,8,8,10,10,10",
    )
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(pp_plan=plan_pp2))
    )

    def _cfg(pcp=1, dcp=1, dp=1, cg_mode=CUDAGraphMode.NONE, cap_sizes=()):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=pcp,
                decode_context_parallel_size=dcp,
                data_parallel_size=dp,
            ),
            compilation_config=SimpleNamespace(
                cudagraph_mode=cg_mode,
                cudagraph_capture_sizes=cap_sizes,
            ),
        )

    sched_ok = SimpleNamespace(
        total_num_scheduled_tokens=4096,
        num_scheduled_tokens={"r0": 2048, "r1": 2048},
    )
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_MIN_TOKENS", "1024")
    assert should_use_loop_subring_pipeline(_cfg(), model, sched_ok) == 4

    # Disabled via env
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE", "0")
    assert should_use_loop_subring_pipeline(_cfg(), model, sched_ok) == 0
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE", "1")

    # Below min_tokens
    sched_small = SimpleNamespace(
        total_num_scheduled_tokens=512, num_scheduled_tokens={"r0": 512}
    )
    assert should_use_loop_subring_pipeline(_cfg(), model, sched_small) == 0

    # Mixed batch with decode token (len <= 1) is rejected
    sched_mixed = SimpleNamespace(
        total_num_scheduled_tokens=4096,
        num_scheduled_tokens={"r0": 4095, "r1": 1},
    )
    assert should_use_loop_subring_pipeline(_cfg(), model, sched_mixed) == 0

    # PCP / DCP / DP > 1 rejected
    assert should_use_loop_subring_pipeline(_cfg(pcp=2), model, sched_ok) == 0
    assert should_use_loop_subring_pipeline(_cfg(dcp=2), model, sched_ok) == 0
    assert should_use_loop_subring_pipeline(_cfg(dp=2), model, sched_ok) == 0

    # CUDA graph captured size covers batch -> rejected; exceeds max capture -> allowed
    assert (
        should_use_loop_subring_pipeline(
            _cfg(cg_mode=CUDAGraphMode.PIECEWISE, cap_sizes=[512, 4096]),
            model,
            sched_ok,
        )
        == 0
    )
    assert (
        should_use_loop_subring_pipeline(
            _cfg(cg_mode=CUDAGraphMode.PIECEWISE, cap_sizes=[512, 2048]),
            model,
            sched_ok,
        )
        == 4
    )

    # TLS scope nests and restores cleanly
    assert current_loop_subring_chunks() == 0
    with loop_subring_pipeline_scope(4):
        assert current_loop_subring_chunks() == 4
    assert current_loop_subring_chunks() == 0


def test_subring_pp_exchange_routing_and_restore():
    layout = _glm54_layout()
    partition = "12,10,10,8,8,10,10,10"
    calls: list[tuple[str, int | None]] = []

    def raw_recv(src=None, all_gather_group=None, all_gather_tensors=None):
        calls.append(("raw_recv", src))
        return {"raw": torch.zeros(1)}, [], []

    def raw_send(tensors, dst=None, all_gather_group=None, all_gather_tensors=None):
        calls.append(("raw_send", dst))
        return [None, "raw_handle"]

    def schema_recv(src=None, all_gather_group=None, all_gather_tensors=None):
        calls.append(("schema_recv", src))
        return {"schema": torch.zeros(1)}, [], []

    def schema_send(tensors, dst=None, all_gather_group=None, all_gather_tensors=None):
        calls.append(("schema_send", dst))
        return [None, "schema_handle"]

    class _DummyModel:
        def make_empty_intermediate_tensors(self, batch_size, dtype, device):
            return SimpleNamespace(
                tensors={"hidden_states": torch.empty((batch_size, 4), dtype=dtype)}
            )

    # Test first_loop_rank (PP2), interior (PP3), last_loop_rank (PP5)
    for rank, exp_outer_recv, exp_outer_send in [
        (2, "schema_recv", "noop"),
        (3, "noop", "noop"),
        (5, "noop", "schema_send"),
    ]:
        calls.clear()
        plan = build_glm_loop_pp_plan(layout, ["full"] * 78, rank, 8, partition)
        pp = SimpleNamespace(
            irecv_tensor_dict=schema_recv,
            isend_tensor_dict=schema_send,
        )
        with subring_pp_exchange(
            pp,
            plan,
            rows=64,
            model=_DummyModel(),
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            raw_recv=raw_recv,
            raw_send=raw_send,
        ):
            # Outer Worker calls pass src=None / dst=None
            td, _, _ = pp.irecv_tensor_dict(src=None)
            h = pp.isend_tensor_dict({"x": torch.zeros(1)}, dst=None)
            if exp_outer_recv == "noop":
                assert "hidden_states" in td and td["hidden_states"].shape == (64, 4)
            else:
                assert ("schema_recv", None) in calls
            if exp_outer_send == "noop":
                assert h == [None]
            else:
                assert ("schema_send", None) in calls

            # Internal sub-ring calls pass explicit src / dst -> ALWAYS hit raw
            pp.irecv_tensor_dict(src=rank - 1)
            pp.isend_tensor_dict({"x": torch.zeros(1)}, dst=rank + 1)
            assert ("raw_recv", rank - 1) in calls
            assert ("raw_send", rank + 1) in calls

        # Restored cleanly after context exit
        assert pp.irecv_tensor_dict is schema_recv
        assert pp.isend_tensor_dict is schema_send


def test_build_compact_int8_block_map_shared_prefix_dedup():
    # 4 concurrent requests sharing prefix blocks [10, 20, 30, 40] + unique suffix
    bt = torch.tensor(
        [
            [10, 20, 30, 40, 101, 102, 0, 0],
            [10, 20, 30, 40, 201, 0, 0, 0],
            [10, 20, 30, 40, 301, 302, 303, 0],
            [10, 20, 30, 40, 401, 402, 0, 0],
        ],
        dtype=torch.int32,
    )
    seq_lens = torch.tensor([6 * 64, 5 * 64, 7 * 64, 6 * 64], dtype=torch.int32)
    n_uniq, block_ids, compact_bt = _build_compact_int8_block_map(
        bt, seq_lens, block_size=64, skip_zero_blocks=False
    )
    # 4 shared + (2 + 1 + 3 + 2) unique = 12 (vs 24 raw!)
    assert n_uniq == 12
    assert block_ids is not None and compact_bt is not None
    assert block_ids.shape == (12,)
    for r, nb in enumerate([6, 5, 7, 6]):
        reconstructed = block_ids[compact_bt[r, :nb].long()]
        assert torch.equal(reconstructed, bt[r, :nb])

    # SWA path with evicted zero blocks
    bt_swa = torch.tensor(
        [
            [0, 0, 30, 40, 101, 0],
            [0, 0, 30, 40, 201, 202],
        ],
        dtype=torch.int32,
    )
    seq_swa = torch.tensor([5 * 64, 6 * 64], dtype=torch.int32)
    n_swa, ids_swa, cbt_swa = _build_compact_int8_block_map(
        bt_swa, seq_swa, block_size=64, skip_zero_blocks=True
    )
    # Unique non-zero blocks: {30, 40, 101, 201, 202} = 5
    assert n_swa == 5
    assert ids_swa is not None and cbt_swa is not None
    for r, cols in [(0, [2, 3, 4]), (1, [2, 3, 4, 5])]:
        for c in cols:
            assert int(ids_swa[cbt_swa[r, c]]) == int(bt_swa[r, c])


# ---------------------------------------------------------------------------
# CUDA / CoreX device tests: PCP INT8 insert, DCP width compaction, h=8 SFA
# ---------------------------------------------------------------------------


@requires_cuda
def test_triton_indexer_k_int8_insert_matches_cpp_kernel(cuda_device):
    import ixformer.inference.functions as ixf_ops

    torch.manual_seed(42)
    device = torch.device(cuda_device)
    n_tokens = 256
    block_size = 64
    num_blocks = 12
    width = 128
    rope_dim = 64

    k_in = torch.randn((n_tokens, width), dtype=torch.bfloat16, device=device)
    w_fp32 = torch.ones(width, dtype=torch.float32, device=device) * 1.1
    b_fp32 = torch.linspace(-0.2, 0.2, width, dtype=torch.float32, device=device)
    cos_sin = torch.randn((n_tokens, rope_dim), dtype=torch.float32, device=device)
    tok_pos = torch.arange(n_tokens, dtype=torch.int64, device=device)

    # Mix valid slots across blocks + negative (-1) skip slots
    slots = torch.arange(n_tokens, dtype=torch.int64, device=device) + 64
    slots[17] = -1
    slots[129] = -1

    # Strided non-contiguous pool slice matching real interleaved KV pool view
    pool_ref = torch.full(
        (num_blocks, 2, block_size, 132), 0x5A, dtype=torch.uint8, device=device
    )
    pool_tri = pool_ref.clone()
    cache_ref = pool_ref[:, 0]
    cache_tri = pool_tri[:, 0]

    ixf_ops.glm_dsa_indexer_k_norm_rope_int8_cache(
        k_in, w_fp32, b_fp32, tok_pos, cos_sin, cache_ref, slots, eps=1e-6
    )

    k_loc = ixf_ops.layer_norm(
        k_in.contiguous(),
        [width],
        w_fp32.to(torch.bfloat16).contiguous(),
        b_fp32.to(torch.bfloat16).contiguous(),
        1e-6,
    )
    triton_glm_mrope(
        k_loc[:, :rope_dim].unsqueeze(1),
        cos_sin,
        inplace=True,
    )
    triton_indexer_k_int8_insert(k_loc, cache_tri, slots)

    # Compare written pages (blocks 1..4); untouched sentinel blocks must stay 0x5A
    assert torch.equal(pool_tri[:, 1], pool_ref[:, 1])
    assert torch.equal(cache_tri[0], cache_ref[0])

    # Unpack int8 payloads & float32 scales on all valid slots
    for t in range(n_tokens):
        s = int(slots[t].item())
        if s < 0:
            continue
        blk, off = divmod(s, block_size)
        q_ref = cache_ref[blk].reshape(-1)[off * 128 : (off + 1) * 128].view(torch.int8)
        q_tri = cache_tri[blk].reshape(-1)[off * 128 : (off + 1) * 128].view(torch.int8)
        sc_ref = (
            cache_ref[blk]
            .reshape(-1)[block_size * 128 + off * 4 : block_size * 128 + (off + 1) * 4]
            .view(torch.float32)
            .item()
        )
        sc_tri = (
            cache_tri[blk]
            .reshape(-1)[block_size * 128 + off * 4 : block_size * 128 + (off + 1) * 4]
            .view(torch.float32)
            .item()
        )
        assert abs(sc_ref - sc_tri) < 1e-3
        assert int((q_ref.int() - q_tri.int()).abs().max().item()) <= 2


@requires_cuda
def test_dcp_global_indices_width_compaction_and_sparse_mla_parity(cuda_device):
    import ixformer.inference.functions as ixf_ops

    torch.manual_seed(7)
    device = torch.device(cuda_device)
    tokens = 128
    topk = 2048
    block_size = 64
    dcp_ws = 4
    num_blocks = 16  # 1024 local KV tokens -> 4096 virtual tokens across DCP=4
    h_local = 16

    md = SimpleNamespace(
        req_id_per_token=torch.zeros(tokens, dtype=torch.int32, device=device),
        block_table=torch.arange(
            num_blocks, dtype=torch.int32, device=device
        ).unsqueeze(0),
        block_size=block_size,
        dcp_world_size=dcp_ws,
        dcp_rank=1,
        cp_kv_cache_interleave_size=1,
        dcp_local_seq_lens=torch.tensor(
            [num_blocks * block_size], dtype=torch.int32, device=device
        ),
    )
    # Virtual positions 0..2047 -> exactly 512 belong to dcp_rank=1 (every 4th token)
    raw_idx = (
        torch.arange(topk, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(tokens, topk)
        .contiguous()
    )
    comp_idx, comp_lens = _global_indices(md, raw_idx, block_size)
    assert int(comp_lens.max().item()) == 512
    assert comp_idx.shape == (tokens, 512)

    # Pad back to 2048 with -1 and verify numerical parity on dsa_flash_mla_sparse_fwd_diff_kv
    full_idx = torch.full((tokens, topk), -1, dtype=torch.int32, device=device)
    full_idx[:, :512] = comp_idx

    q = torch.randn((tokens, h_local, 576), dtype=torch.bfloat16, device=device) * 0.2
    kv_bf16 = (
        torch.randn(
            (num_blocks * block_size, 1, 576), dtype=torch.bfloat16, device=device
        )
        * 0.2
    )
    # Quantize into 624B INT8 KV cache layout
    kv_int8 = torch.empty(
        (num_blocks, block_size, 624), dtype=torch.uint8, device=device
    )
    slots = torch.arange(num_blocks * block_size, dtype=torch.int64, device=device)
    ixf_ops.glm_dsa_quant_insert_int8(
        kv_bf16.squeeze(1)[:, :512].contiguous(),
        kv_bf16.squeeze(1)[:, 512:].contiguous(),
        kv_int8,
        slots,
    )
    kv_3d = kv_int8.reshape(num_blocks * block_size, 1, 624)

    sm_scale = (576) ** -0.5
    out_comp, lse_comp = ixf_ops.dsa_flash_mla_sparse_fwd_diff_kv(
        q, kv_3d, comp_idx.unsqueeze(1), sm_scale=sm_scale, d_v=512, return_lse=True
    )
    out_full, lse_full = ixf_ops.dsa_flash_mla_sparse_fwd_diff_kv(
        q, kv_3d, full_idx.unsqueeze(1), sm_scale=sm_scale, d_v=512, return_lse=True
    )
    cos = torch.nn.functional.cosine_similarity(
        out_comp.float().reshape(-1), out_full.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.99999
    assert float((lse_comp.float() - lse_full.float()).abs().max().item()) < 1e-3


@requires_cuda
def test_int8_prefill_sfa_h8_matches_dsa_sparse_mla(cuda_device):
    import ixformer.inference.functions as ixf_ops

    torch.manual_seed(13)
    device = torch.device(cuda_device)
    tokens = 128
    h_local = 8
    block_size = 64
    num_blocks = 8
    topk = 256

    q = torch.randn((tokens, h_local, 576), dtype=torch.bfloat16, device=device) * 0.2
    kv_src = (
        torch.randn((num_blocks * block_size, 576), dtype=torch.bfloat16, device=device)
        * 0.2
    )
    kv_int8 = torch.empty(
        (num_blocks, block_size, 624), dtype=torch.uint8, device=device
    )
    slots = torch.arange(num_blocks * block_size, dtype=torch.int64, device=device)
    ixf_ops.glm_dsa_quant_insert_int8(
        kv_src[:, :512].contiguous(), kv_src[:, 512:].contiguous(), kv_int8, slots
    )

    indices = torch.randint(
        0, num_blocks * block_size, (tokens, topk), dtype=torch.int32, device=device
    )
    sm_scale = (576) ** -0.5

    # Reference INT8 DSA sparse MLA kernel
    out_ref = ixf_ops.dsa_flash_mla_sparse_fwd_diff_kv(
        q, kv_int8.reshape(-1, 1, 624), indices.unsqueeze(1), sm_scale=sm_scale, d_v=512
    )

    # Dequantized BF16 + sparse_flash_attn path unlocked for h_local >= 8
    block_ids = torch.arange(num_blocks, dtype=torch.int32, device=device)
    kv_deq = torch.empty(
        (num_blocks * block_size, 1, 576), dtype=torch.bfloat16, device=device
    )
    ixf_ops.glm_dsa_dequant_paged_int8(kv_int8, block_ids, out=kv_deq)
    lengths = torch.full((tokens,), topk, dtype=torch.int32, device=device)
    out_sfa = ixf_ops.sparse_flash_attn(
        q,
        kv_deq,
        indices.unsqueeze(1),
        float(sm_scale),
        v_head_dim=512,
        topk_length=lengths,
    )
    cos = torch.nn.functional.cosine_similarity(
        out_ref.float().reshape(-1), out_sfa.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.9995


def test_should_use_loop_subring_pipeline_rejects_mtp_decode(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.glm_loop.loop_pipeline import (
        should_use_loop_subring_pipeline,
    )

    layout = _glm54_layout()
    plan_pp2 = build_glm_loop_pp_plan(
        layout,
        indexer_types=["full"] * 78,
        pp_rank=2,
        pp_size=8,
        partition_str="12,10,10,8,8,10,10,10",
    )
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(pp_plan=plan_pp2))
    )
    cfg_mtp3 = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_MIN_TOKENS", "1024")

    # Pure MTP=3 decode batch (4 tokens/req <= 1 + 3) must be rejected.
    sched_mtp_decode = SimpleNamespace(
        total_num_scheduled_tokens=2048,
        num_scheduled_tokens={f"r{i}": 4 for i in range(512)},
    )
    assert should_use_loop_subring_pipeline(cfg_mtp3, model, sched_mtp_decode) == 0

    # Mixed batch with one MTP=3 decode req must be rejected.
    sched_mtp_mixed = SimpleNamespace(
        total_num_scheduled_tokens=4096,
        num_scheduled_tokens={"r0": 4092, "r1": 4},
    )
    assert should_use_loop_subring_pipeline(cfg_mtp3, model, sched_mtp_mixed) == 0

    # Pure prefill batch (> 1 + 3 tokens/req) stays enabled.
    sched_prefill = SimpleNamespace(
        total_num_scheduled_tokens=4096,
        num_scheduled_tokens={"r0": 2048, "r1": 2048},
    )
    assert should_use_loop_subring_pipeline(cfg_mtp3, model, sched_prefill) == 4


def test_glm_loop_attention_step_invalidates_int8_prefill_caches():
    from vllm_iluvatar.models.glm_loop.attention import GlmLoopAttentionStep

    step = GlmLoopAttentionStep(rope=None)
    buf = torch.zeros((4, 8), dtype=torch.int32)
    other_buf = torch.zeros((4, 8), dtype=torch.int32)
    buf_id = id(buf)
    other_id = id(other_buf)

    v0 = step.topk_version(buf)
    assert v0 == 0
    step.indices[buf_id] = ("cached_indices",)
    step.indices[other_id] = ("keep_indices",)
    step.int8_prefill_indices[(1, buf_id, v0, 0, 4)] = ("stale_single",)
    step.int8_prefill_indices[(1, other_id, 0, 0, 4)] = ("keep_single",)
    step.int8_dual_prefill_indices[(1, 2, buf_id, v0, 0, 4, 2, 16)] = ("stale_dual",)
    step.int8_dual_prefill_indices[(1, 2, other_id, 0, 0, 4, 2, 16)] = ("keep_dual",)
    step.int8_dual_prefill_indices[("win", 2, 4, 16)] = ("keep_win",)

    step.invalidate_topk_buffer(buf)

    assert step.topk_version(buf) == 1
    assert buf_id not in step.indices
    assert other_id in step.indices
    assert (1, buf_id, v0, 0, 4) not in step.int8_prefill_indices
    assert (1, other_id, 0, 0, 4) in step.int8_prefill_indices
    assert (1, 2, buf_id, v0, 0, 4, 2, 16) not in step.int8_dual_prefill_indices
    assert (1, 2, other_id, 0, 0, 4, 2, 16) in step.int8_dual_prefill_indices
    assert ("win", 2, 4, 16) in step.int8_dual_prefill_indices
