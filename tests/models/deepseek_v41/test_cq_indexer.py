"""Candidate MQA routing and long-context physical-page selection."""

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE, requires_corex30

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import indexer


def make_args(rows, width, device, queries=6):
    requests = rows // queries

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.int32, device=device)

    return dict(
        candidate_blocks=zeros(rows, 2048),
        candidate_write=False,
        candidate_block_size=8,
        topk_tokens=512,
        owned_logits=None,
        previous_extent=None,
        initialized_decode=False,
        packed_queries=False,
        kv_scales=None,
        q=torch.zeros((rows, 32, 128), device=device).to(torch.float8_e4m3fn),
        cu_seqlens_q=torch.arange(requests + 1, device=device, dtype=torch.int32)
        * queries,
        cu_seqlens_kv=torch.arange(requests + 1, device=device, dtype=torch.int32)
        * width,
        kv_cache=torch.zeros(
            (width // 128, 128, 132), dtype=torch.uint8, device=device
        ),
        block_table=zeros(requests, width // 128),
        weights=torch.ones(rows, 32, device=device),
        cu_seqlen_ks=zeros(rows),
        cu_seqlen_ke=zeros(rows) + width,
        topk_indices_buffer=zeros(rows, 512),
        max_q_len=queries,
        max_kv_len=width,
        max_context_len=width,
        valid_lens=zeros(rows) + width,
        token_start=0,
        token_end=rows,
        logits=None,
    )


@pytest.mark.parametrize(
    ("change", "slices", "selected"),
    [
        ({}, 0, True),
        ({}, 4, True),
        ({}, 2, True),
        ({}, 3, False),
        ({}, 8, True),
        ({"candidate_write": True}, 0, False),
        ({"topk_tokens": 128}, 0, False),
        ({"initialized_decode": True}, 0, False),
        ({"packed_queries": True}, 0, False),
        ({"max_q_len": 4}, 0, False),
        ({"max_context_len": 32768}, 0, True),
        ({"max_context_len": 1048576}, 8, True),
        ({"max_context_len": 1048576}, 4, True),
        ({"max_context_len": 1048575}, 4, False),
        ({"max_context_len": 1048584}, 4, False),
        ({"max_context_len": 2097152}, 0, False),
    ],
)
def test_c160_candidate_dispatch(monkeypatch, change, slices, selected):
    monkeypatch.setattr(indexer.settings, "VLLM_ILU_DSV41_EXTENDED_INDEXER", True)
    args = make_args(120, 65536, "cpu")

    class QueryMetadata:
        is_cuda = True

        def __init__(self, tensor):
            self.tensor = tensor

        def __getattr__(self, name):
            return getattr(self.tensor, name)

    args["q"] = QueryMetadata(args["q"])
    args.update(change)
    calls = []
    monkeypatch.setattr(indexer.sparse_indexer, "topk_slices", lambda m, n: slices)
    monkeypatch.setattr(
        indexer.sparse_indexer, "candidate_mqa_topk_out", lambda *a: calls.append(a)
    )
    monkeypatch.setattr(
        indexer, "_indexer_logits_and_topk", lambda **kw: calls.append(kw)
    )
    scores = object()
    monkeypatch.setattr(indexer, "_mqa_logits_for_candidates", lambda *a, **kw: scores)
    monkeypatch.setattr(indexer, "_two_level_filter", lambda *a, **kw: None)
    monkeypatch.setattr(
        indexer,
        "_select_topk",
        lambda logits, starts, ends, k, out: calls.append(
            {"scores": logits, "topk_indices_buffer": out}
        ),
    )
    if selected and not 65536 <= args["max_context_len"] <= 131072:
        with monkeypatch.context() as disabled:
            disabled.setattr(indexer.settings, "VLLM_ILU_DSV41_EXTENDED_INDEXER", False)
            indexer.decode_score_and_select(**args)
            assert calls.pop()["topk_indices_buffer"] is args["topk_indices_buffer"]
    indexer.decode_score_and_select(**args)
    assert len(calls) == 1
    if selected:
        assert calls[0][0] is args["q"]
        assert calls[0][-4] is args["topk_indices_buffer"]
        expected_width = args["max_context_len"]
        expected_fast = (slices != 4) or (expected_width > 131072)
        assert calls[0][-3:] == (6, expected_width, expected_fast)
    else:
        assert calls[0]["topk_indices_buffer"] is args["topk_indices_buffer"]


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
def test_c160_candidate_physical_pages(monkeypatch):
    rows, width = 120, 65536
    args = make_args(rows, width, "cuda")
    # Each query scores only channel 0 of head 0, reproducing the per-key scale.
    args["q"].view(torch.uint8)[:, 0, 0] = 0x38
    records = args["kv_cache"].view(-1, 128 * 132)
    records[:, : 128 * 128].view(-1, 128, 128)[:, :, 0] = 0x38
    scale = records[:, 128 * 128 :].view(torch.float32)
    scale.fill_(1)
    scale[:4].fill_(2)
    pages = torch.arange(width // 128, device="cuda", dtype=torch.int32)
    args["block_table"][::2] = pages
    args["block_table"][1::2] = pages.roll(4)
    args["candidate_blocks"][:] = torch.arange(
        2047, -1, -1, dtype=torch.int32, device="cuda"
    )
    real = indexer.sparse_indexer.candidate_mqa_topk_out
    calls = []

    def select(*args):
        calls.append(args[-1])
        return real(*args)

    monkeypatch.setattr(indexer.sparse_indexer, "candidate_mqa_topk_out", select)
    indexer.decode_score_and_select(**args)
    assert calls == [True]
    offset = (torch.arange(rows, device="cuda") // 6 % 2)[:, None] * 512
    expected = (offset + torch.arange(512, device="cuda")[None, :]).int()
    torch.testing.assert_close(
        args["topk_indices_buffer"].sort(dim=1).values, expected, rtol=0, atol=0
    )


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
@pytest.mark.parametrize(
    "page,rows",
    [
        (64, 6),
        (64, 36),
        (64, 42),
        (64, 48),
        (64, 96),
        (64, 102),
        (64, 120),
        (128, 24),
        (128, 102),
        (128, 120),
    ],
)
def test_dense_decode_physical_pages(monkeypatch, page, rows):
    _check_dense_physical_pages(monkeypatch, page, rows, queries=6)


@requires_corex30
@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("rows", [4, 8, 16, 32, 64, 128])
def test_four_query_dense_physical_pages(monkeypatch, page, rows):
    _check_dense_physical_pages(monkeypatch, page, rows, queries=4)


@requires_corex30
def test_four_query_candidate_rows4(monkeypatch):
    rows, width = 4, 131072
    args = make_args(rows, width, "cuda", queries=4)
    args["q"].view(torch.uint8)[:, 0, 0] = 0x38
    records = args["kv_cache"].view(-1, 128 * 132)
    records[:, : 128 * 128].view(-1, 128, 128)[:, :, 0] = 0x38
    scale = records[:, 128 * 128 :].view(torch.float32)
    scale.fill_(1)
    scale[:4].fill_(2)
    pages = torch.arange(width // 128, device="cuda", dtype=torch.int32)
    args["block_table"][0] = pages
    args["candidate_blocks"][:] = torch.arange(
        2047, -1, -1, dtype=torch.int32, device="cuda"
    )
    real = indexer.sparse_indexer.candidate_mqa_topk_out
    calls = []

    def select(*a):
        calls.append(a[-1])
        return real(*a)

    monkeypatch.setattr(indexer.sparse_indexer, "candidate_mqa_topk_out", select)
    indexer.decode_score_and_select(**args)
    assert calls == [True]
    expected = torch.arange(512, device="cuda", dtype=torch.int32).expand(rows, 512)
    torch.testing.assert_close(
        args["topk_indices_buffer"].sort(dim=1).values, expected, rtol=0, atol=0
    )


@requires_corex30
@pytest.mark.parametrize(
    "rows,token_slices,block_slices,direct_topk",
    [
        (4, 4, 4, "1"),
        (12, 2, 2, "1"),
        (12, 4, 4, "0"),
        (32, 4, 2, "1"),
        (48, 4, 4, "1"),
        (48, 2, 2, "0"),
        (64, 4, 0, "1"),
        (128, 0, 4, "1"),
        (132, 0, 0, "1"),
    ],
)
def test_four_query_dense_fallback(
    monkeypatch, rows, token_slices, block_slices, direct_topk
):
    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_DIRECT_TOPK", direct_topk)
    width = 128 * 1024
    args = make_args(rows, width, "cuda", queries=4)
    args["candidate_write"] = True
    monkeypatch.setattr(
        indexer.sparse_indexer,
        "topk_slices",
        lambda n, size: token_slices if size == width else block_slices,
    )
    monkeypatch.setattr(
        indexer.sparse_indexer,
        "dense_mqa_scores_out",
        lambda *a: pytest.fail("unsupported layout reached Dense MQA"),
    )
    assert not indexer._dense_scores(**args)


def _check_dense_physical_pages(monkeypatch, page, rows, queries):
    width = page * 1024
    args = make_args(rows, width, "cuda", queries)
    storage = torch.zeros((1024, page, 132), dtype=torch.uint8, device="cuda")
    pages = torch.arange(1024, dtype=torch.int32, device="cuda")
    table = pages.repeat(rows // queries, 1)
    table[1::2] = pages.roll(512 // page)
    args.update(kv_cache=storage, block_table=table, candidate_write=(page == 128))
    if page == 64:
        args["candidate_blocks"] = None
    # Only head 0 contributes. Each request has exactly 512 winners on
    # physical pages starting at zero, mapped to two different logical spans.
    args["q"].view(torch.uint8)[:, 0, 0] = 0x38
    packed = storage.view(1024, page * 132)
    packed[:, : page * 128].view(-1, page, 128)[:, :, 0] = 0x38
    scales = packed[:, page * 128 :].view(torch.float32)
    scales.fill_(1)
    scales[: 512 // page].fill_(2)
    real = indexer.sparse_indexer.dense_mqa_scores_out
    calls = []

    def score(*args):
        calls.append(True)
        return real(*args)

    monkeypatch.setattr(indexer.sparse_indexer, "dense_mqa_scores_out", score)
    indexer.decode_score_and_select(**args)
    assert calls == [True]
    offset = (torch.arange(rows, device="cuda") // queries % 2)[:, None] * 512
    expected = offset + torch.arange(512, device="cuda")[None, :]
    torch.testing.assert_close(
        args["topk_indices_buffer"].sort(dim=1).values, expected.int(), rtol=0, atol=0
    )
    if page == 128:
        blocks = args["candidate_blocks"]
        assert torch.all((blocks >= 0) & (blocks < width // 8))
        selected = blocks.sort(dim=1).values
        assert torch.all(selected[:, 1:] > selected[:, :-1])
        winners = offset // 8 + torch.arange(64, device="cuda")[None, :]
        positions = torch.searchsorted(selected, winners.int()).clamp(max=2047)
        assert torch.equal(selected.gather(1, positions), winners.int())


@pytest.mark.parametrize(
    "rows,width,slices,aligned,expect_window",
    [
        (5, 65536, 4, True, False),
        (6, 65536, 4, True, True),
        (24, 131072, 4, True, True),
        (25, 65536, 4, True, False),
        (12, 65538, 4, True, True),
        (12, 65535, 4, True, False),
        (12, 65537, 4, True, False),
        (12, 131074, 4, True, False),
        (12, 65536, 2, True, False),
        (12, 65536, 4, False, False),
    ],
)
def test_window_dispatch(monkeypatch, rows, width, slices, aligned, expect_window):
    class Scores:
        shape = (rows, width)
        ndim = 2
        is_cuda = True
        dtype = torch.bfloat16
        device = torch.device("cpu")

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return 1024 if aligned else 1026

    bounds = torch.empty(rows, dtype=torch.int32)
    out = torch.empty(rows, 512, dtype=torch.int32)
    calls = []
    monkeypatch.setattr(indexer.sparse_indexer, "topk_slices", lambda m, n: slices)
    monkeypatch.setattr(
        indexer.sparse_indexer, "window_topk_out", lambda *a: calls.append("window")
    )
    monkeypatch.setattr(
        indexer.ixfops, "dsa_update_topk_indices", lambda *a: calls.append("main")
    )
    indexer._select_topk(Scores(), bounds, bounds, 512, out)
    assert calls == (["window"] if expect_window else ["main"])


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
def test_window_dispatch_matches_public_topk_at_cutoff(monkeypatch):
    rows, width = 6, 65536
    scores = torch.zeros((rows, width), dtype=torch.bfloat16, device="cuda")
    scores[:, 350:370] = 1
    starts = torch.arange(rows, dtype=torch.int32, device="cuda") * 7 + 103
    ends = starts + 3071
    reference = torch.empty((rows, 512), dtype=torch.int32, device="cuda")
    indexer.ixfops.dsa_update_topk_indices(scores, starts, ends, 512, reference)
    out = torch.empty_like(reference)
    real = indexer.sparse_indexer.window_topk_out
    calls = []

    def window(*args):
        calls.append(True)
        return real(*args)

    monkeypatch.setattr(indexer.sparse_indexer, "window_topk_out", window)
    indexer._select_topk(scores, starts, ends, 512, out)
    assert calls == [True]
    torch.testing.assert_close(out, reference, rtol=0, atol=0)


def test_indexer_fastpath_falls_back_on_unaligned_q_or_logits(monkeypatch):
    """Verify A2: unaligned q (% 64 != 0) or logits (% 16 != 0) falls back cleanly without calling ivcore30."""
    args = make_args(120, 65536, "cpu")

    class FakeQuery:
        is_cuda = True

        def __init__(self, tensor, ptr):
            self.tensor = tensor
            self._ptr = ptr

        def data_ptr(self):
            return self._ptr

        def __getattr__(self, name):
            return getattr(self.tensor, name)

    raw_q = args["q"]
    raw_logits = torch.zeros((120, 65536), dtype=torch.bfloat16)
    monkeypatch.setattr(indexer.sparse_indexer, "topk_slices", lambda m, n: 0)
    monkeypatch.setattr(
        indexer.sparse_indexer,
        "candidate_mqa_topk_out",
        lambda *a: (_ for _ in ()).throw(
            AssertionError("should not call candidate_mqa")
        ),
    )
    monkeypatch.setattr(
        indexer.sparse_indexer,
        "dense_mqa_scores_out",
        lambda *a: (_ for _ in ()).throw(AssertionError("should not call dense_mqa")),
    )
    fallback_calls = []
    monkeypatch.setattr(
        indexer, "_mqa_logits_for_candidates", lambda *a, **kw: raw_logits
    )
    monkeypatch.setattr(indexer, "_two_level_filter", lambda *a, **kw: None)
    monkeypatch.setattr(
        indexer, "_select_topk", lambda *a: fallback_calls.append("cand_fb")
    )
    monkeypatch.setattr(
        indexer,
        "_indexer_logits_and_topk",
        lambda **kw: fallback_calls.append("dense_fb"),
    )

    # 1) Candidate path with q misaligned (% 64 == 16) -> falls back
    args_q16 = dict(args, q=FakeQuery(raw_q, 4096 + 16))
    indexer.decode_score_and_select(**args_q16)
    assert fallback_calls == ["cand_fb"]

    # 2) Dense path (page=64, candidate_blocks=None) with logits misaligned (% 16 == 4) -> falls back
    fallback_calls.clear()
    args_dense = dict(
        args,
        q=FakeQuery(raw_q, 4096),
        candidate_blocks=None,
        kv_cache=FakeQuery(torch.zeros((1024, 64, 132), dtype=torch.uint8), 4096),
        logits=FakeQuery(raw_logits, 4096 + 4),
    )
    indexer.decode_score_and_select(**args_dense)
    assert fallback_calls == ["dense_fb"]


@requires_corex30
@pytest.mark.parametrize("num_reqs,q_len,ratio", [(1, 4, 2), (8, 4, 1), (32, 6, 2)])
def test_cq_decode_spans_and_compressed_slots_helpers(num_reqs, q_len, ratio):
    from types import SimpleNamespace

    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_compressed_slot_mapping,
    )

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import decode_meta

    device = torch.device("cuda")
    t = num_reqs * q_len
    qsl_cpu = torch.arange(0, t + 1, q_len, dtype=torch.int32)
    qsl = qsl_cpu.to(device)
    seq = torch.arange(
        q_len + 10, q_len + 10 + num_reqs * 7, 7, dtype=torch.int32, device=device
    )
    block_table = torch.arange(num_reqs * 8, dtype=torch.int32, device=device).view(
        num_reqs, 8
    )
    builder = SimpleNamespace(
        compress_ratio=ratio,
        dcp_world_size=1,
        max_decode_context_len=65536,
        supports_draft_decode_metadata_update=False,
        cu_seqlens_q_buffer=torch.zeros(num_reqs + 4, dtype=torch.int32, device=device),
        cu_seqlens_kv_buffer=torch.zeros(
            num_reqs + 4, dtype=torch.int32, device=device
        ),
        cu_seqlen_ks_buffer=torch.zeros(t + 8, dtype=torch.int32, device=device),
        cu_seqlen_ke_buffer=torch.zeros(t + 8, dtype=torch.int32, device=device),
        valid_lens_buffer=torch.zeros(t + 8, dtype=torch.int32, device=device),
        decode_compressed_seq_lens_buffer=torch.zeros(
            num_reqs + 4, dtype=torch.int32, device=device
        ),
        per_req_decode_lens_buffer=torch.full(
            (num_reqs + 4,), q_len, dtype=torch.int32, device=device
        ),
        uniform_score_offsets={q_len: qsl},
    )
    cm = SimpleNamespace(
        causal=True,
        max_query_len=q_len,
        num_actual_tokens=t,
        num_reqs=num_reqs,
        seq_lens=seq,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl_cpu,
        block_table_tensor=block_table,
    )
    meta_cls = lambda **kw: SimpleNamespace(**kw)
    decode_lens = torch.full((t,), 1, dtype=torch.int32, device=device)

    res = decode_meta.try_decode_indexer_spans(
        builder, cm, num_reqs, decode_lens, t, meta_cls
    )
    assert res is not None
    assert res.decode_is_uniform is True
    assert res.score_q_is_complete is True
    assert res.uniform_score_q is not None
    assert torch.equal(res.cu_seqlens_q, qsl)
    exp_compact = torch.div(seq, ratio, rounding_mode="floor")
    exp_kv = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            exp_compact.cumsum(0, dtype=torch.int32),
        ]
    )
    assert torch.equal(res.cu_seqlens_kv, exp_kv)
    # Verify exact elementwise ks, ke, valid_lens, and seq_lens against independent reference.
    exp_ks = torch.empty((t,), dtype=torch.int32, device=device)
    exp_ke = torch.empty((t,), dtype=torch.int32, device=device)
    exp_valid = torch.empty((t,), dtype=torch.int32, device=device)
    for r in range(num_reqs):
        b, e = r * q_len, (r + 1) * q_len
        prefix = int(exp_kv[r].item())
        length = int(seq[r].item())
        for i in range(b, e):
            pos = max(0, length - e + i + 1) // ratio
            exp_ks[i] = prefix
            exp_ke[i] = prefix + pos
            exp_valid[i] = pos
    assert torch.equal(res.cu_seqlen_ks, exp_ks)
    assert torch.equal(res.cu_seqlen_ke, exp_ke)
    assert torch.equal(res.valid_lens, exp_valid)
    assert torch.equal(res.seq_lens, exp_compact if ratio > 1 else seq)

    # Capturing mode, non-uniform qsl, and overlapping output buffers must fall back cleanly.
    assert (
        decode_meta.try_decode_indexer_spans(
            builder, cm, num_reqs, decode_lens, t, meta_cls, capturing=True
        )
        is None
    )
    bad_qsl_cpu = qsl_cpu.clone()
    bad_qsl_cpu[-1] += 1
    cm_nonuniform = SimpleNamespace(**{**vars(cm), "query_start_loc_cpu": bad_qsl_cpu})
    assert (
        decode_meta.try_decode_indexer_spans(
            builder, cm_nonuniform, num_reqs, decode_lens, t, meta_cls
        )
        is None
    )
    builder_overlap = SimpleNamespace(
        **{**vars(builder), "cu_seqlen_ke_buffer": builder.cu_seqlen_ks_buffer}
    )
    assert (
        decode_meta.try_decode_indexer_spans(
            builder_overlap, cm, num_reqs, decode_lens, t, meta_cls
        )
        is None
    )

    # Compressed slot mapping matches upstream Triton get_compressed_slot_mapping bit-exact
    # for both clamp_pages=True and clamp_pages=False (including negative padding page IDs).
    if ratio > 1:
        src = torch.arange(100, 100 + t, dtype=torch.int64, device=device)
        src[::5] = -1
        bt_neg = block_table.clone()
        bt_neg[0, 0] = -1
        for clamp_pages in (True, False):
            out_fast = torch.full((t + 16,), 999, dtype=torch.int64, device=device)
            out_ref = torch.full((t + 16,), 999, dtype=torch.int64, device=device)
            got = decode_meta.compressed_slot_mapping(
                lambda *a, **kw: pytest.fail("unexpected fallback"),
                t,
                src,
                qsl,
                seq,
                bt_neg,
                64,
                ratio,
                out=out_fast,
                clamp_pages=clamp_pages,
            )
            ref = get_compressed_slot_mapping(
                t,
                src,
                qsl,
                seq,
                bt_neg.clamp(min=0) if clamp_pages else bt_neg,
                64,
                ratio,
                out=out_ref,
            )
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
            torch.testing.assert_close(out_fast, out_ref, rtol=0, atol=0)


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
def test_candidate_physical_pages_wide_1m(monkeypatch):
    """Verify D1-1 wide-context (1M) candidate MQA + top-k fastpath on CQ GPU."""
    monkeypatch.setattr(indexer.settings, "VLLM_ILU_DSV41_EXTENDED_INDEXER", True)
    rows, width = 10, 1048576
    queries = 5
    requests = rows // queries
    args = make_args(rows, 65536, "cuda", queries=queries)
    args["max_kv_len"] = width
    args["max_context_len"] = width
    args["cu_seqlens_kv"] = (
        torch.arange(requests + 1, device="cuda", dtype=torch.int32) * 16384
    )
    args["cu_seqlen_ke"] = torch.full((rows,), 16384, dtype=torch.int32, device="cuda")
    args["valid_lens"] = torch.full((rows,), 16384, dtype=torch.int32, device="cuda")
    args["block_table"] = torch.zeros(
        (requests, width // 128), dtype=torch.int32, device="cuda"
    )
    pages = torch.arange(16384 // 128, device="cuda", dtype=torch.int32)
    args["block_table"][0, : pages.numel()] = pages
    args["block_table"][1, : pages.numel()] = pages.roll(4)
    args["q"].view(torch.uint8)[:, 0, 0] = 0x38
    records = args["kv_cache"].view(-1, 128 * 132)
    records[:, : 128 * 128].view(-1, 128, 128)[:, :, 0] = 0x38
    scale = records[:, 128 * 128 :].view(torch.float32)
    scale.fill_(1)
    scale[:4].fill_(2)
    args["candidate_blocks"][:] = torch.arange(
        2047, -1, -1, dtype=torch.int32, device="cuda"
    )
    real = indexer.sparse_indexer.candidate_mqa_topk_out
    calls = []

    def select(*call_args):
        calls.append(call_args[-2:])
        return real(*call_args)

    monkeypatch.setattr(indexer.sparse_indexer, "candidate_mqa_topk_out", select)
    indexer.decode_score_and_select(**args)
    assert len(calls) == 1 and calls[0][0] == width
    offset = (torch.arange(rows, device="cuda") // queries % 2)[:, None] * 512
    expected = (offset + torch.arange(512, device="cuda")[None, :]).int()
    torch.testing.assert_close(
        args["topk_indices_buffer"].sort(dim=1).values, expected, rtol=0, atol=0
    )


def test_decode_direct_topk_default_on_and_opt_out(monkeypatch):
    """Verify VLLM_ILU_DSV41_DECODE_DIRECT_TOPK defaults ON and disables cleanly."""
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import settings

    monkeypatch.delenv("VLLM_ILU_DSV41_DECODE_DIRECT_TOPK", raising=False)
    monkeypatch.delenv("IXFORMER_DSA_TOPK_SLICES", raising=False)
    assert settings.VLLM_ILU_DSV41_DECODE_DIRECT_TOPK is True

    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_DIRECT_TOPK", "0")
    monkeypatch.setenv("VLLM_ILU_DSV41_DECODE_DIRECT_TOPK", "0")
    assert settings.VLLM_ILU_DSV41_DECODE_DIRECT_TOPK is False
    assert indexer._direct_topk_enabled() is False

    monkeypatch.delenv("VLLM_ILU_DSV41_DECODE_DIRECT_TOPK", raising=False)
    monkeypatch.setenv("IXFORMER_DSA_TOPK_SLICES", "0")
    assert indexer._has_topk_slices_override() is False
    monkeypatch.setenv("IXFORMER_DSA_TOPK_SLICES", "4")
    assert indexer._has_topk_slices_override() is True


@requires_corex30
@pytest.mark.parametrize(
    "rows,queries,expected_op",
    [
        (48, 6, "decode_two_topk_out"),
        (96, 6, "steady_row_topk_out"),
        (120, 6, "steady_row_topk_out"),
        (192, 6, "prefill_row_topk_out"),
        (48, 4, "decode_two_topk_out"),
        (64, 4, "steady_row_topk_out"),
    ],
)
def test_page64_direct_topk_dispatch(monkeypatch, rows, queries, expected_op):
    """Verify page=64 direct top-k routes rows to the expected CQ single-CTA op with n > 512."""
    if not hasattr(torch.ops.dsv41_ivcore30, expected_op):
        pytest.skip(f"{expected_op} not available in loaded dsv41_ivcore30")
    monkeypatch.delenv("VLLM_ILU_DSV41_DECODE_DIRECT_TOPK", raising=False)
    monkeypatch.setenv("IXFORMER_DSA_TOPK_SLICES", "0")

    width = 65536
    kv_len = 1024
    requests = rows // queries
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(7000 + rows + queries)
    pages = 16
    kv_cache = torch.empty((pages, 64, 132), dtype=torch.uint8, device=dev)
    k_vals = (torch.randn((pages, 64, 128), generator=g) * 0.25).to(torch.float8_e4m3fn)
    s_vals = torch.rand((pages, 64), generator=g, dtype=torch.float32) * 0.5 + 0.25
    flat = kv_cache.view(pages, 64 * 132)
    flat[:, : 64 * 128].copy_(k_vals.view(torch.uint8).view(pages, -1).to(dev))
    flat[:, 64 * 128 :].copy_(s_vals.view(torch.uint8).view(pages, -1).to(dev))
    block_table = torch.zeros((requests, 1024), dtype=torch.int32, device=dev)
    block_table[:, :pages] = torch.arange(pages, dtype=torch.int32, device=dev)
    args = dict(
        candidate_blocks=None,
        candidate_write=False,
        candidate_block_size=8,
        topk_tokens=512,
        owned_logits=None,
        previous_extent=None,
        initialized_decode=False,
        packed_queries=False,
        kv_scales=None,
        q=(torch.randn((rows, 32, 128), generator=g) * 0.25)
        .to(torch.float8_e4m3fn)
        .to(dev),
        cu_seqlens_q=torch.arange(0, requests + 1, dtype=torch.int32, device=dev)
        * queries,
        cu_seqlens_kv=torch.arange(0, requests + 1, dtype=torch.int32, device=dev)
        * kv_len,
        kv_cache=kv_cache,
        block_table=block_table,
        weights=(torch.randn((rows, 32), generator=g, dtype=torch.float32) * 0.25).to(
            dev
        ),
        cu_seqlen_ks=torch.zeros((rows,), dtype=torch.int32, device=dev),
        cu_seqlen_ke=torch.full((rows,), kv_len, dtype=torch.int32, device=dev),
        topk_indices_buffer=torch.full((rows, 512), -7, dtype=torch.int32, device=dev),
        max_q_len=queries,
        max_kv_len=kv_len,
        max_context_len=width,
        valid_lens=torch.full((rows,), kv_len, dtype=torch.int32, device=dev),
        token_start=0,
        token_end=rows,
        logits=None,
    )
    called = []
    real_op = getattr(torch.ops.dsv41_ivcore30, expected_op)

    def spy(*call_args):
        called.append(expected_op)
        return real_op(*call_args)

    monkeypatch.setattr(torch.ops.dsv41_ivcore30, expected_op, spy)
    assert indexer._dense_scores(**args) is True
    assert called == [expected_op]
    out = args["topk_indices_buffer"].cpu()
    assert int(out.min().item()) >= 0 and int(out.max().item()) < kv_len
    for r in (0, rows // 2, rows - 1):
        assert out[r].unique().numel() == 512


def test_page64_128k_direct_topk_dispatch_and_r4_fallback(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import indexer as cq_idx

    calls = []

    def _make_si(slices: int, *, with_128k: bool = True):
        ns = SimpleNamespace(
            dense_mqa_scores_out=lambda *a: calls.append(("scores", a[-1].shape)),
            topk_slices=lambda m, n: slices,
        )
        if with_128k:
            ns.decode_two_topk_128k_out = lambda *a: calls.append(
                ("topk128k", a[0].shape)
            )
        return ns

    monkeypatch.setattr(cq_idx, "sparse_indexer", _make_si(2))
    monkeypatch.setattr(cq_idx, "_direct_topk_enabled", lambda: True)
    monkeypatch.setattr(
        torch.ops.dsv41_ivcore30,
        "decode_two_topk_128k_out",
        lambda *a: None,
        raising=False,
    )

    def _build_128k_args():
        rows = 48
        queries = 6
        reqs = rows // queries
        args = make_args(rows, 131072, "cuda", queries=queries)
        args["candidate_blocks"] = None
        args["kv_cache"] = torch.zeros((2, 64, 132), dtype=torch.uint8, device="cuda")
        args["block_table"] = torch.zeros(
            (reqs, 2048), dtype=torch.int32, device="cuda"
        )
        return args

    # topk_slices == 2 hits the dedicated 128K two-slice selector.
    assert cq_idx._dense_scores(**_build_128k_args()) is True
    assert calls == [("scores", (48, 131072)), ("topk128k", (48, 131072))]

    # topk_slices == 4 bypasses decode_two_topk_128k_out before calling
    # dense_mqa_scores_out so tie-breaking matches the 4-slice window Top-512 path.
    calls.clear()
    monkeypatch.setattr(cq_idx, "sparse_indexer", _make_si(4))
    assert cq_idx._dense_scores(**_build_128k_args()) is False
    assert calls == []

    # R4 fallback when sparse_indexer lacks decode_two_topk_128k_out:
    # zero native dense_mqa_scores_out calls (old ds4.1f expects width=65536).
    calls.clear()
    monkeypatch.setattr(cq_idx, "sparse_indexer", _make_si(2, with_128k=False))
    assert cq_idx._dense_scores(**_build_128k_args()) is False
    assert calls == []
