"""Candidate MQA routing and long-context physical-page selection."""

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import indexer


def make_args(rows, width, device):
    queries = 6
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
        ({}, 8, False),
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
    width = page * 1024
    args = make_args(rows, width, "cuda")
    storage = torch.zeros((1024, page, 132), dtype=torch.uint8, device="cuda")
    pages = torch.arange(1024, dtype=torch.int32, device="cuda")
    table = pages.repeat(rows // 6, 1)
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
    offset = (torch.arange(rows, device="cuda") // 6 % 2)[:, None] * 512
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


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
def test_candidate_physical_pages_wide_1m(monkeypatch):
    """Verify D1-1 wide-context (1M) candidate MQA + top-k fastpath on CQ GPU."""
    monkeypatch.setattr(indexer.settings, "VLLM_ILU_DSV41_EXTENDED_INDEXER", True)
    rows, width = 10, 1048576
    queries = 5
    requests = rows // queries
    args = make_args(rows, 65536, "cuda")
    args["max_q_len"] = queries
    args["max_kv_len"] = width
    args["max_context_len"] = width
    args["cu_seqlens_q"] = (
        torch.arange(requests + 1, device="cuda", dtype=torch.int32) * queries
    )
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
