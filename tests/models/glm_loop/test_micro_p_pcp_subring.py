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


def test_dp_1f1b_gating_ranges_and_dp_metadata(monkeypatch):
    from vllm.forward_context import DPMetadata

    from vllm_iluvatar.models.glm_loop.loop_pipeline import (
        make_subring_dp_metadata,
        pp2_pack_state,
        pp2_unpack_state,
        resolve_dp_1f1b_chunks,
        split_dp_microbatch_ranges,
    )

    layout = _glm54_layout()
    plan_s0 = build_glm_loop_pp_plan(
        layout,
        indexer_types=["full"] * 78,
        pp_rank=0,
        pp_size=2,
        partition_str="38,40",
    )
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(pp_plan=plan_s0))
    )
    cfg_dp8 = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=8,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=(),
        ),
    )
    sched_small = SimpleNamespace(
        total_num_scheduled_tokens=1,
        num_scheduled_tokens={"r0": 1},
    )

    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_DP", "0")
    assert should_use_loop_subring_pipeline(cfg_dp8, model, sched_small) == 0

    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_DP", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS", "8")
    # Under DP>1 opt-in, worker hands S0<->S1 P2P to model on all eager steps.
    assert should_use_loop_subring_pipeline(cfg_dp8, model, sched_small) == 8

    # Global K resolution agrees across active and idle DP ranks.
    assert resolve_dp_1f1b_chunks([9319, 1, 1, 1], cfg_chunks=8, min_tokens=1024) == 8
    assert resolve_dp_1f1b_chunks([2500, 1, 1, 1], cfg_chunks=8, min_tokens=1024) == 2
    assert resolve_dp_1f1b_chunks([512, 1, 1, 1], cfg_chunks=8, min_tokens=1024) == 1
    assert (
        resolve_dp_1f1b_chunks(
            [9319, 9319], cfg_chunks=8, min_tokens=1024, is_capturing=True
        )
        == 1
    )

    # Idle DP rank (1 dummy token) splits into 1 non-empty + trailing empty slices.
    assert split_dp_microbatch_ranges(1, 4) == [(0, 1), (1, 1), (1, 1), (1, 1)]
    assert split_dp_microbatch_ranges(0, 4) == [(0, 0), (0, 0), (0, 0), (0, 0)]

    # Per-microbatch DPMetadata resets all_ranks_decode_only and yields exact sizes.
    orig_dp = DPMetadata(
        num_tokens_across_dp_cpu=torch.tensor([9319, 1], dtype=torch.int32)
    )
    orig_dp.all_ranks_decode_only = True
    sub_dp = make_subring_dp_metadata(orig_dp, [1152, 0])
    assert sub_dp.all_ranks_decode_only is False
    with sub_dp.sp_local_sizes(
        sequence_parallel_size=1, pcp_size=1, use_ep=True
    ) as sizes:
        assert sizes == [1152, 0]

    # Packed 1F1B state round-trip (including 0-token microbatch).
    h = torch.randn((4, 8), dtype=torch.bfloat16)
    r = torch.randn((4, 8), dtype=torch.bfloat16)
    ci = torch.randn((4, 8), dtype=torch.bfloat16)
    bt = torch.rand((4, 1), dtype=torch.bfloat16)
    packed = pp2_pack_state(h, r, ci, bt)
    assert packed.shape == (4, 25)
    h2, r2, ci2, bt2 = pp2_unpack_state(packed, 8)
    assert torch.equal(h2, h) and torch.equal(r2, r)
    assert torch.equal(ci2, ci) and torch.equal(bt2, bt)
    empty_packed = pp2_pack_state(h[:0], None, None, None)
    assert empty_packed.shape == (0, 25)


def test_slice_attn_metadata_mixed_decode_prefill_and_empty_window():
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepSeekV32IndexerDecodeMetadata,
    )

    # Mixed batch: 2 decode tokens (2 reqs) + 2046 prefill tokens (1 req) = 2048 total
    cu_q = [0, 1, 2, 2048]
    seq_lens = torch.tensor([128, 256, 4096], dtype=torch.int32)
    req_id_per_token = torch.cat(
        [
            torch.tensor([0, 1], dtype=torch.int32),
            torch.full((2046,), 2, dtype=torch.int32),
        ]
    )
    mla_md = IluFlashMLASparseMetadata(
        num_reqs=3,
        max_query_len=2046,
        max_seq_len=4096,
        num_actual_tokens=2048,
        seq_lens=seq_lens,
        slot_mapping=torch.arange(2048, dtype=torch.int64),
        block_table=torch.zeros((3, 64), dtype=torch.int32),
        req_id_per_token=req_id_per_token,
        block_size=64,
        topk_tokens=2048,
        query_start_loc=torch.tensor(cu_q, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor(cu_q, dtype=torch.int32),
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=1,
    )
    dec_md = IluDeepSeekV32IndexerDecodeMetadata(
        block_table=torch.arange(16, dtype=torch.int32).reshape(2, 8),
        seq_lens=torch.tensor([128, 256], dtype=torch.int32),
        decode_lens=torch.tensor([1, 1], dtype=torch.int32),
        requires_padding=False,
        cu_seqlen_ks=torch.tensor([0, 128], dtype=torch.int32),
        cu_seqlen_ke=torch.tensor([128, 384], dtype=torch.int32),
        valid_lens=torch.tensor([128, 256], dtype=torch.int32),
        cu_seqlens_kv=torch.tensor([0, 128, 384], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_context_len=256,
        max_q_len=1,
        max_kv_len=256,
    )
    pref_chunk = _dummy_indexer_chunk(cu_q=[0, 2046], seq_lens=[4096], token_start=2)
    idx_md = IluDeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        num_reqs=3,
        max_query_len=2046,
        max_seq_len=4096,
        num_actual_tokens=2048,
        slot_mapping=torch.arange(2048, dtype=torch.int64),
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=1,
        num_prefill_tokens=2046,
        decode=dec_md,
        prefill=IluDeepseekV32IndexerPrefillMetadata(chunks=[pref_chunk]),
        positions=torch.arange(2048, dtype=torch.int64),
    )
    full_md = {"mla": mla_md, "idx": idx_md}

    # Empty window returns original dict safely without crashing.
    assert slice_attn_metadata_for_subring(full_md, 1, 1) is full_md

    # Window 0: [0, 512) contains both decode tokens + 510 prefill tokens.
    sub0 = slice_attn_metadata_for_subring(full_md, 0, 512)
    assert sub0["mla"].num_decodes == 2 and sub0["mla"].num_decode_tokens == 2
    assert sub0["mla"].num_prefills == 1
    assert sub0["idx"].decode is dec_md
    assert sub0["idx"].num_decodes == 2 and sub0["idx"].num_decode_tokens == 2
    assert sub0["idx"].num_prefill_tokens == 510
    assert sub0["idx"].prefill.chunks[0].token_start == 2
    assert sub0["idx"].prefill.chunks[0].token_end == 512

    # Window 1: [512, 1024) contains prefill tokens only.
    sub1 = slice_attn_metadata_for_subring(full_md, 512, 1024)
    assert sub1["mla"].num_decodes == 0 and sub1["mla"].num_decode_tokens == 0
    assert sub1["mla"].num_prefills == 1
    assert sub1["idx"].decode is None and sub1["idx"].num_decode_tokens == 0
    assert sub1["idx"].num_prefill_tokens == 512

    # Partial decode window [1, 10) slices only decode req 1 + 8 prefill tokens.
    sub_p = slice_attn_metadata_for_subring(full_md, 1, 10)
    assert sub_p["mla"].num_decodes == 1 and sub_p["mla"].num_decode_tokens == 1
    assert sub_p["idx"].num_decodes == 1 and sub_p["idx"].num_decode_tokens == 1
    assert sub_p["idx"].decode.cu_seqlen_ks.tolist() == [0]
    assert sub_p["idx"].decode.cu_seqlen_ke.tolist() == [256]
    assert sub_p["idx"].prefill.chunks[0].token_start == 1
    assert sub_p["idx"].prefill.chunks[0].token_end == 9


@pytest.mark.parametrize("k_chunks", [1, 2, 4])
@pytest.mark.parametrize("num_tokens", [16, 1])
def test_forward_pp2_1f1b_matches_serial_and_handles_zero_microbatches(
    monkeypatch, k_chunks, num_tokens
):
    import queue
    import threading

    import torch.nn as nn
    from vllm.forward_context import DPMetadata

    from vllm_iluvatar.models.glm_loop import model as glm_model

    # Tiny 2-cycle loop layout: prelude=2, loop=4, cycles=2, coda=2 -> 8 phys, 12 eff slots
    layout = GlmLoopLayout(prelude_layers=2, loop_layers=4, cycles=2, coda_layers=2)
    h_dim = 8
    torch.manual_seed(42)

    class _ToyLayer(nn.Module):
        def __init__(self, scale: float, is_moe: bool):
            super().__init__()
            self.scale = scale
            self.is_moe = is_moe
            self.mlp = None
            self.seen_dp_sizes: list[list[int]] = []

        def forward(self, hidden, residual, step, extra_add=None):
            if self.is_moe:
                dp_md = glm_model.get_forward_context().dp_metadata
                if dp_md is not None:
                    self.seen_dp_sizes.append(dp_md.num_tokens_across_dp_cpu.tolist())
            if hidden.shape[0] == 0:
                return hidden, residual
            if residual is None:
                residual = hidden.clone()
                h = hidden
            else:
                residual = residual + hidden
                h = residual
            return h * self.scale, residual

    # Build shared deterministic weights for serial reference vs 2-stage 1F1B.
    phys_scales = [0.5 + 0.05 * i for i in range(layout.physical_layers)]
    gates = nn.ModuleList(
        [nn.Linear(h_dim, 1, dtype=torch.bfloat16) for _ in range(layout.cycles)]
    )
    norm_w = torch.ones(h_dim, dtype=torch.bfloat16)

    def _norm(h, r=None):
        if r is not None:
            h = h + r
            return h * norm_w, h
        return h * norm_w

    # Serial reference over all 12 effective slots.
    x_in = torch.randn((num_tokens, h_dim), dtype=torch.bfloat16)
    h_ref = x_in.clone()
    r_ref = None
    st_ref = glm_model.GlmLoopRegionState()
    for slot in range(layout.effective_layers):
        if (reg := layout.region_boundary_index(slot)) is not None:
            g = gates[reg] if reg < layout.cycles else None
            h_ref = glm_model._enter_region(h_ref, r_ref, st_ref, g)
            r_ref = None
        phys = layout.slot_to_physical(slot)
        if r_ref is None:
            r_ref = h_ref.clone()
            h_cur = h_ref
        else:
            r_ref = r_ref + h_ref
            h_cur = r_ref
        h_ref = h_cur * phys_scales[phys]
    out_ref = _norm(h_ref, r_ref)[0]

    # Two-stage split "4,4" cuts inside loop (phys 0..3 on S0, phys 4..7 on S1).
    # In-memory full-duplex P2P channels between rank 0 and rank 1.
    ch: dict[tuple[int, int], queue.Queue] = {
        (0, 1): queue.Queue(),
        (1, 0): queue.Queue(),
    }

    def fake_send(tensor, peer, pg):
        if tensor.numel() > 0:
            ch[(1 - peer, peer)].put(tensor.contiguous().clone())

    def fake_recv(shape, dtype, device, peer, pg):
        out = torch.empty(shape, dtype=dtype, device=device)
        if out.numel() > 0:
            out.copy_(ch[(peer, 1 - peer)].get(timeout=5.0))
        return out

    def fake_swap(send_t, recv_shape, recv_dtype, peer, pg):
        if send_t.numel() > 0:
            ch[(1 - peer, peer)].put(send_t.contiguous().clone())
        out = torch.empty(recv_shape, dtype=recv_dtype, device=send_t.device)
        if out.numel() > 0:
            out.copy_(ch[(peer, 1 - peer)].get(timeout=5.0))
        return out

    monkeypatch.setattr(glm_model, "pp2_send_tensor", fake_send)
    monkeypatch.setattr(glm_model, "pp2_recv_tensor", fake_recv)
    monkeypatch.setattr(glm_model, "pp2_swap_tensors", fake_swap)
    monkeypatch.setenv(
        "VLLM_ILU_GLM_LOOP_SUBRING_MIN_TOKENS", "32" if k_chunks == 1 else "4"
    )
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS", str(k_chunks))

    tls = threading.local()
    monkeypatch.setattr(glm_model, "get_forward_context", lambda: tls.fwd_ctx)
    monkeypatch.setattr(glm_model, "get_pp_group", lambda: tls.pp_group)

    def _build_stage(pp_rank: int):
        plan = build_glm_loop_pp_plan(
            layout,
            indexer_types=["full"] * layout.physical_layers,
            pp_rank=pp_rank,
            pp_size=2,
            partition_str="4,4",
        )
        m = object.__new__(glm_model.GlmLoopModel)
        nn.Module.__init__(m)
        m.config = SimpleNamespace(hidden_size=h_dim, index_topk=4)
        m.layout = layout
        m.pp_plan = plan
        m.loop_damp_gates = gates
        m.norm = _norm
        m._exit_topk_buffer = None
        m._entry_topk_buffer = None
        m.layers = nn.ModuleList(
            [
                _ToyLayer(phys_scales[layout.slot_to_physical(s)], is_moe=(s >= 2))
                for s in range(layout.effective_layers)
            ]
        )
        return m

    s0 = _build_stage(0)
    s1 = _build_stage(1)
    dp_sizes = [
        num_tokens,
        16,
    ]  # peer DP rank always has 16 tokens -> exercises k_chunks
    results: dict[int, object] = {}
    errors: list[BaseException] = []

    def _worker(pp_rank: int, stage_mod):
        try:
            orig_attn = {"dummy": SimpleNamespace()}
            orig_dp = DPMetadata(
                num_tokens_across_dp_cpu=torch.tensor(dp_sizes, dtype=torch.int32)
            )
            orig_dp.all_ranks_decode_only = False
            tls.fwd_ctx = SimpleNamespace(attn_metadata=orig_attn, dp_metadata=orig_dp)
            tls.pp_group = SimpleNamespace(device_group=None, ranks=[0, 1])
            step = SimpleNamespace(
                rope=torch.zeros((num_tokens, 2)),
                cos_sin=torch.zeros((num_tokens, 2)),
                cos_sin_fp32=None,
                token_pos=torch.arange(num_tokens, dtype=torch.int64),
                topk_offset=0,
            )
            h_arg = x_in.clone() if pp_rank == 0 else torch.empty_like(x_in)
            out = stage_mod._forward_pp2_1f1b(k_chunks, num_tokens, h_arg, step)
            assert tls.fwd_ctx.attn_metadata is orig_attn
            assert tls.fwd_ctx.dp_metadata is orig_dp
            results[pp_rank] = out
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_worker, args=(0, s0))
    t1 = threading.Thread(target=_worker, args=(1, s1))
    t0.start()
    t1.start()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    assert not errors, f"Stage worker raised: {errors}"
    assert isinstance(results[1], torch.Tensor)
    torch.testing.assert_close(results[1], out_ref, atol=0.0, rtol=0.0)
    # Every owned MoE layer on both stages must have executed exactly k_chunks times
    # (including 0-token microbatches when num_tokens == 1 < k_chunks).
    assert len(s0.layers[2].seen_dp_sizes) == k_chunks
    assert len(s1.layers[4].seen_dp_sizes) == k_chunks
    assert sum(sz[0] for sz in s0.layers[2].seen_dp_sizes) == num_tokens


@pytest.mark.parametrize("dummy_attn_md", [None, {"dummy": SimpleNamespace()}])
def test_pp2_1f1b_idle_dp_rank_dummy_run_none_attn_metadata(monkeypatch, dummy_attn_md):
    """Idle DP ranks (_dummy_run with attn_metadata=None, num_tokens=1) must
    enter _forward_pp2_1f1b with the same K as active DP ranks so EP collectives
    and S0<->S1 P2P stay lockstep without deadlock."""
    import queue
    import threading
    from types import SimpleNamespace
    from typing import Any

    import torch.nn as nn
    from vllm.forward_context import DPMetadata

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.models.glm_loop import model as glm_model_mod
    from vllm_iluvatar.models.glm_loop.layout import GlmLoopLayout
    from vllm_iluvatar.models.glm_loop.pp_plan import build_glm_loop_pp_plan

    monkeypatch.setattr(ilu_envs, "VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE", True)
    monkeypatch.setattr(ilu_envs, "VLLM_ILU_GLM_LOOP_SUBRING_DP", True)
    monkeypatch.setattr(ilu_envs, "VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS", 4)
    monkeypatch.setattr(ilu_envs, "VLLM_ILU_GLM_LOOP_SUBRING_MIN_TOKENS", 64)

    h = 8
    layout = GlmLoopLayout(prelude_layers=1, loop_layers=2, cycles=2, coda_layers=1)
    indexer_types = ["full"] * layout.physical_layers
    torch.manual_seed(99)
    x = torch.randn(1, h, dtype=torch.bfloat16)

    q_0to1: queue.Queue[torch.Tensor] = queue.Queue()
    q_1to0: queue.Queue[torch.Tensor] = queue.Queue()

    def _send(tensor, peer, pg):
        if tensor.numel() == 0:
            return
        (q_0to1 if peer == 1 else q_1to0).put(tensor.clone())

    def _recv(shape, dtype, device, peer, pg):
        out = torch.empty(shape, dtype=dtype, device=device)
        if out.numel() == 0:
            return out
        return (q_1to0 if peer == 1 else q_0to1).get(timeout=5.0)

    def _swap(send_t, recv_shape, recv_dtype, peer, pg):
        if send_t.numel() > 0:
            (q_0to1 if peer == 1 else q_1to0).put(send_t.clone())
        out = torch.empty(recv_shape, dtype=recv_dtype, device=send_t.device)
        if out.numel() == 0:
            return out
        return (q_1to0 if peer == 1 else q_0to1).get(timeout=5.0)

    monkeypatch.setattr(glm_model_mod, "pp2_send_tensor", _send)
    monkeypatch.setattr(glm_model_mod, "pp2_recv_tensor", _recv)
    monkeypatch.setattr(glm_model_mod, "pp2_swap_tensors", _swap)
    monkeypatch.setattr(glm_model_mod, "current_loop_subring_chunks", lambda: 0)
    monkeypatch.setattr(glm_model_mod, "is_forward_context_available", lambda: True)

    layer_calls = {0: 0, 1: 0}

    class _DummyLayer(nn.Module):
        def __init__(self, stage_rank: int):
            super().__init__()
            self.stage_rank = stage_rank
            self.is_moe = True
            self.mlp = None

        def forward(self, hidden, residual, step, extra_add=None):
            layer_calls[self.stage_rank] += 1
            return hidden, residual

    class _DummyNorm(nn.Module):
        def forward(self, hidden, residual=None):
            return (hidden, residual) if residual is not None else hidden

    class _DummyModel(nn.Module):
        def __init__(self, pp_rank: int):
            super().__init__()
            self.layout = layout
            self.config = SimpleNamespace(hidden_size=h, index_topk=4)
            self.pp_plan = build_glm_loop_pp_plan(
                layout, indexer_types, pp_rank=pp_rank, pp_size=2, partition_str="2,2"
            )
            self.embed_tokens = lambda ids: x
            self.layers = {s: _DummyLayer(pp_rank) for s in self.pp_plan.owned_slots}
            self.loop_damp_gates = [None, None]
            self.norm = _DummyNorm()
            self._entry_topk_buffer = None
            self._exit_topk_buffer = None
            self._pp2_dp_1f1b_static_ok = True

        def _make_step(self, positions, hidden):
            return SimpleNamespace(
                rope=torch.zeros((hidden.shape[0], 2)),
                cos_sin=torch.zeros((hidden.shape[0], 2)),
                cos_sin_fp32=None,
                token_pos=torch.arange(hidden.shape[0]),
                topk_offset=0,
            )

        _make_subring_step = glm_model_mod.GlmLoopModel._make_subring_step
        _run_slot_sequence = glm_model_mod.GlmLoopModel._run_slot_sequence
        _forward_pp2_1f1b = glm_model_mod.GlmLoopModel._forward_pp2_1f1b
        forward = glm_model_mod.GlmLoopModel.forward

    dp_md = DPMetadata(
        num_tokens_across_dp_cpu=torch.tensor([1024, 1], dtype=torch.int32),
    )
    tls = threading.local()
    monkeypatch.setattr(glm_model_mod, "get_forward_context", lambda: tls.ctx)
    monkeypatch.setattr(glm_model_mod, "get_pp_group", lambda: tls.pp)

    results: dict[int, Any] = {}
    errors: list[BaseException] = []

    def _run_stage(r: int):
        try:
            tls.ctx = SimpleNamespace(attn_metadata=dummy_attn_md, dp_metadata=dp_md)
            tls.pp = SimpleNamespace(ranks=[0, 1], device_group=None)
            m = _DummyModel(r)
            inter = (
                None
                if r == 0
                else {
                    "hidden_states": torch.zeros_like(x),
                    "residual": torch.zeros_like(x),
                }
            )
            results[r] = m.forward(
                torch.zeros(1, dtype=torch.long),
                torch.zeros(1, dtype=torch.long),
                intermediate_tensors=inter,
            )
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_run_stage, args=(0,))
    t1 = threading.Thread(target=_run_stage, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    assert not errors, f"Stage raised: {errors}"
    assert results[1].shape == (1, h)
    # K=4 microbatches: stage 0 has 3 owned slots (1 prelude + 1 c0 + 1 c1) * 4 = 12;
    # stage 1 has 3 owned slots (1 c0 + 1 c1 + 1 coda) * 4 = 12.
    assert layer_calls[0] == 12
    assert layer_calls[1] == 12


@pytest.mark.parametrize("k_chunks", [1, 2, 3, 4])
def test_forward_pp2_1f1b_cross_stage_topk_both_cycles(monkeypatch, k_chunks):
    import queue
    import threading

    import torch.nn as nn
    from vllm.forward_context import DPMetadata

    from vllm_iluvatar.models.glm_loop import model as glm_model

    layout = GlmLoopLayout(prelude_layers=2, loop_layers=4, cycles=2, coda_layers=2)
    idx_types = [
        "full" if i % 2 == 0 else "shared" for i in range(layout.physical_layers)
    ]
    h_dim, top_k, num_tokens = 8, 4, 13
    torch.manual_seed(123)
    x_in = torch.randn((num_tokens, h_dim), dtype=torch.bfloat16)
    gates = nn.ModuleList(
        [nn.Linear(h_dim, 1, dtype=torch.bfloat16) for _ in range(layout.cycles)]
    )
    phys_scales = [0.5 + 0.04 * i for i in range(layout.physical_layers)]

    ch: dict[tuple[int, int], queue.Queue] = {
        (0, 1): queue.Queue(),
        (1, 0): queue.Queue(),
    }

    def fake_send(tensor, peer, pg):
        if tensor.numel() > 0:
            ch[(1 - peer, peer)].put(tensor.contiguous().clone())

    def fake_recv(shape, dtype, device, peer, pg):
        out = torch.empty(shape, dtype=dtype, device=device)
        if out.numel() > 0:
            out.copy_(ch[(peer, 1 - peer)].get(timeout=5.0))
        return out

    def fake_swap(send_t, recv_shape, recv_dtype, peer, pg):
        if send_t.numel() > 0:
            ch[(1 - peer, peer)].put(send_t.contiguous().clone())
        out = torch.empty(recv_shape, dtype=recv_dtype, device=send_t.device)
        if out.numel() > 0:
            out.copy_(ch[(peer, 1 - peer)].get(timeout=5.0))
        return out

    monkeypatch.setattr(glm_model, "pp2_send_tensor", fake_send)
    monkeypatch.setattr(glm_model, "pp2_recv_tensor", fake_recv)
    monkeypatch.setattr(glm_model, "pp2_swap_tensors", fake_swap)
    monkeypatch.setenv(
        "VLLM_ILU_GLM_LOOP_SUBRING_MIN_TOKENS", "32" if k_chunks == 1 else "4"
    )
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS", str(k_chunks))

    expected_c0 = torch.arange(num_tokens * top_k, dtype=torch.int32).reshape(
        num_tokens, top_k
    )
    expected_c1 = expected_c0 + 1000
    recv_c0: list[torch.Tensor] = []
    recv_c1: list[torch.Tensor] = []

    class _ToyLayer(nn.Module):
        def __init__(self, phys: int, slot: int, model_ref):
            super().__init__()
            self.scale = phys_scales[phys]
            self.slot = slot
            self.is_moe = False
            self.mlp = None
            self.model_ref = model_ref

        def forward(self, hidden, residual, step, extra_add=None):
            n = hidden.shape[0]
            if n == 0:
                return hidden, residual
            off = step.topk_offset
            if self.model_ref.pp_plan.sends_topk:
                if self.slot == 2:
                    self.model_ref._exit_topk_buffer[off : off + n].copy_(
                        expected_c0[off : off + n]
                    )
                elif self.slot == 6:
                    self.model_ref._exit_topk_buffer[off : off + n].copy_(
                        expected_c1[off : off + n]
                    )
            if self.model_ref.pp_plan.recvs_topk:
                if self.slot == 3:
                    recv_c0.append(
                        self.model_ref._entry_topk_buffer[off : off + n].clone()
                    )
                elif self.slot == 7:
                    recv_c1.append(
                        self.model_ref._entry_topk_buffer[off : off + n].clone()
                    )
            if residual is None:
                residual = hidden.clone()
                h = hidden
            else:
                residual = residual + hidden
                h = residual
            return h * self.scale, residual

    def _build_stage(r: int):
        plan = build_glm_loop_pp_plan(
            layout, idx_types, pp_rank=r, pp_size=2, partition_str="3,5"
        )
        m = object.__new__(glm_model.GlmLoopModel)
        nn.Module.__init__(m)
        m.config = SimpleNamespace(hidden_size=h_dim, index_topk=top_k)
        m.layout = layout
        m.pp_plan = plan
        m.loop_damp_gates = gates
        m.norm = lambda h, r=None: (h + r, h + r) if r is not None else h
        m._exit_topk_buffer = (
            torch.zeros((num_tokens, top_k), dtype=torch.int32)
            if plan.sends_topk
            else None
        )
        m._entry_topk_buffer = (
            torch.full((num_tokens, top_k), -1, dtype=torch.int32)
            if plan.recvs_topk
            else None
        )
        m.layers = nn.ModuleList(
            [
                _ToyLayer(layout.slot_to_physical(s), s, m)
                for s in range(layout.effective_layers)
            ]
        )
        return m

    s0, s1 = _build_stage(0), _build_stage(1)
    assert s0.pp_plan.sends_topk and s1.pp_plan.recvs_topk
    tls = threading.local()
    monkeypatch.setattr(glm_model, "get_forward_context", lambda: tls.ctx)
    monkeypatch.setattr(glm_model, "get_pp_group", lambda: tls.pp)
    errors: list[BaseException] = []

    def _run(r: int, mod):
        try:
            orig_dp = DPMetadata(
                num_tokens_across_dp_cpu=torch.tensor(
                    [num_tokens, 16], dtype=torch.int32
                )
            )
            orig_dp.all_ranks_decode_only = False
            tls.ctx = SimpleNamespace(
                attn_metadata={"dummy": SimpleNamespace()}, dp_metadata=orig_dp
            )
            tls.pp = SimpleNamespace(ranks=[0, 1], device_group=None)
            step = SimpleNamespace(
                rope=torch.zeros((num_tokens, 2)),
                cos_sin=torch.zeros((num_tokens, 2)),
                cos_sin_fp32=None,
                token_pos=torch.arange(num_tokens, dtype=torch.int64),
                topk_offset=0,
            )
            h_arg = x_in.clone() if r == 0 else torch.empty_like(x_in)
            mod._forward_pp2_1f1b(k_chunks, num_tokens, h_arg, step)
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_run, args=(0, s0))
    t1 = threading.Thread(target=_run, args=(1, s1))
    t0.start()
    t1.start()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    assert not errors, f"Stage raised: {errors}"
    assert torch.equal(torch.cat(recv_c0, dim=0), expected_c0)
    assert torch.equal(torch.cat(recv_c1, dim=0), expected_c1)


def test_pp2_dp_1f1b_review_regressions(monkeypatch):
    from vllm_iluvatar.models.glm_loop import model as glm_model
    from vllm_iluvatar.models.glm_loop.loop_pipeline import (
        is_pp2_dp_1f1b_statically_eligible,
        normalize_pp2_1f1b_cfg_chunks,
        slice_indexer_decode_metadata,
    )
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepSeekV32IndexerDecodeMetadata,
    )

    layout = _glm54_layout()

    # 1. PP>2 with 2 loop stages ignores custom SUBRING_CHUNKS (no P2P deadlock).
    plan_pp4 = build_glm_loop_pp_plan(
        layout, ["full"] * 78, pp_rank=1, pp_size=4, partition_str="26,14,14,24"
    )
    assert plan_pp4.last_loop_rank - plan_pp4.first_loop_rank + 1 == 2
    model_pp4 = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(pp_plan=plan_pp4))
    )
    cfg_dp1 = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=(),
        ),
    )
    sched_big = SimpleNamespace(
        total_num_scheduled_tokens=4096,
        num_scheduled_tokens={"r0": 4096},
    )
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_PIPELINE", "1")
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS", "4")
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_MIN_TOKENS", "1024")
    assert should_use_loop_subring_pipeline(cfg_dp1, model_pp4, sched_big) == 2

    # 2. Non-NONE cudagraph_mode rejects DP 1F1B symmetrically on worker and model.
    plan_pp2 = build_glm_loop_pp_plan(
        layout, ["full"] * 78, pp_rank=0, pp_size=2, partition_str="38,40"
    )
    model_pp2 = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(pp_plan=plan_pp2))
    )
    cfg_dp8_cg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=8,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 2, 4],
        ),
    )
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_DP", "1")
    assert is_pp2_dp_1f1b_statically_eligible(cfg_dp8_cg, plan_pp2) is False
    assert should_use_loop_subring_pipeline(cfg_dp8_cg, model_pp2, sched_big) == 0

    # 3. SUBRING_CHUNKS=1 normalizes identically to cfg_k=2 on active & idle ranks.
    monkeypatch.setenv("VLLM_ILU_GLM_LOOP_SUBRING_CHUNKS", "1")
    assert normalize_pp2_1f1b_cfg_chunks() == 2

    # 4. slice_indexer_decode_metadata updates decode_lens/per_req_decode_lens on q_len>1 truncation.
    dec_mtp = IluDeepSeekV32IndexerDecodeMetadata(
        block_table=torch.arange(16, dtype=torch.int32).reshape(2, 8),
        seq_lens=torch.tensor([128, 256], dtype=torch.int32),
        decode_lens=torch.tensor([3, 3], dtype=torch.int32),
        per_req_decode_lens=torch.tensor([3, 3], dtype=torch.int32),
        requires_padding=False,
        cu_seqlen_ks=torch.tensor([0, 0, 0, 128, 128, 128], dtype=torch.int32),
        cu_seqlen_ke=torch.tensor([126, 127, 128, 382, 383, 384], dtype=torch.int32),
        valid_lens=torch.tensor([126, 127, 128, 254, 255, 256], dtype=torch.int32),
        cu_seqlens_kv=torch.tensor([0, 128, 384], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 3, 6], dtype=torch.int32),
        max_context_len=256,
        max_q_len=3,
        max_kv_len=256,
    )
    sliced_dec, kept_reqs, kept_toks = slice_indexer_decode_metadata(
        dec_mtp, 1, 5, 2, 6
    )
    assert sliced_dec is not None
    assert kept_reqs == 2 and kept_toks == 4
    assert sliced_dec.seq_lens.tolist() == [128, 256]
    assert sliced_dec.decode_lens.tolist() == [2, 2]
    assert sliced_dec.per_req_decode_lens.tolist() == [2, 2]

    sliced_dec_req2, kept_reqs_2, kept_toks_2 = slice_indexer_decode_metadata(
        dec_mtp, 3, 6, 2, 6
    )
    assert sliced_dec_req2 is not None
    assert kept_reqs_2 == 1 and kept_toks_2 == 3
    assert sliced_dec_req2.seq_lens.tolist() == [256]
    assert sliced_dec_req2.decode_lens.tolist() == [3]
    assert sliced_dec_req2.per_req_decode_lens.tolist() == [3]

    # 5. GlmLoopMLP.forward preserves compute dtype on 0-row prequantized tuple.
    mlp = object.__new__(glm_model.GlmLoopMLP)
    empty_tuple = (
        torch.empty((0, 16), dtype=torch.int8),
        torch.empty((0, 1), dtype=torch.float32),
        torch.bfloat16,
    )
    out_empty = mlp.forward(empty_tuple)
    assert out_empty.shape == (0, 16)
    assert out_empty.dtype == torch.bfloat16
