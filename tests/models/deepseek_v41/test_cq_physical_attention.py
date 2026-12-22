"""Exercise the CQ reader entry point, including its SWA-only fallback."""

from types import SimpleNamespace

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.attention import (
    CQAttention,
    _index_rows,
)


def test_physical_index_view():
    storage = torch.empty((5, 256), dtype=torch.int32)
    tiled = storage[:, :128].view(5, 2, 64)
    result = _index_rows(tiled, 5, storage.device)
    assert result.data_ptr() == storage.data_ptr()
    assert result.stride() == (256, 1)
    assert _index_rows(storage[:, 1:129], 5, storage.device) is None
    assert _index_rows(tiled.transpose(1, 2), 5, storage.device) is None


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
@pytest.mark.parametrize(
    ("rows", "dual"),
    [(80, False), (81, False), (100, False), (120, False), (256, False), (120, True)],
)
def test_fused_int8_reader(rows, dual):
    device = torch.device("cuda", torch.cuda.current_device())
    fp8 = torch.float8_e4m3fn
    q = torch.zeros((rows, 64, 512), device=device, dtype=torch.bfloat16)
    qscale = torch.ones(rows, device=device)
    cache = torch.ones((1, 128, 512), device=device).to(fp8)
    idx = torch.arange(128, dtype=torch.int32, device=device).repeat(rows, 1)
    length = torch.full((rows,), 64, dtype=torch.int32, device=device)
    length[0] = 0
    pos = torch.arange(rows, device=device)
    rope = torch.zeros((rows, 64), device=device)
    rope[:, :32] = 1
    obj = SimpleNamespace(
        _fmha_woa=True,
        kv_cache_dtype="fp8_e4m3",
        _q_fp8_pt=q.to(fp8),
        _q_scale_pt=qscale,
        _prefill_q_source=(q.data_ptr(), rows, q.stride(0) * q.element_size()),
        swa_cache_layer=SimpleNamespace(kv_cache=cache),
        attn_sink=torch.zeros(64, device=device),
        _fmha_kv_scale=qscale[:1],
        cos_sin=rope,
        scale=512**-0.5,
        kv_scale=1.0,
    )
    extra = (
        (torch.full((1, 128, 512), 2.0, device=device).to(fp8), idx, length)
        if dual
        else (None,) * 3
    )
    obj._grouped_fp8_decode = CQAttention._grouped_fp8_decode.__get__(obj)
    result = CQAttention._cq_decode_mla(
        obj,
        q,
        idx,
        length,
        *extra,
        torch.empty_like(q),
        positions=pos,
        quantize_output=True,
    )
    assert result.inverse_rope_applied
    # Zero logits include one sink with unit weight. Every cache row is constant.
    reference = (length.float() * (3 if dual else 1)) / (
        1 + length.float() * (2 if dual else 1)
    )
    actual = result.values.float() * result.scales[:, :, None]
    torch.testing.assert_close(
        actual, reference[None, :, None].expand_as(actual), rtol=0.015, atol=1e-6
    )


@pytest.mark.parametrize(
    ("rows", "causal", "prefills", "use_local"),
    [
        (1, True, 0, True),
        (96, True, 0, True),
        (97, True, 0, True),
        (256, True, 0, True),
        (257, True, 0, False),
        (96, False, 0, False),
        (1, True, 1, False),
    ],
)
def test_local_reader_gate(monkeypatch, rows, causal, prefills, use_local):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.attention_forward import (
        CQAttentionForward,
    )

    calls = []

    def local(*args):
        calls.append("local")
        return "local result"

    def fallback(*args):
        calls.append("base")
        return "base result"

    monkeypatch.setattr(CQAttentionForward, "_forward_decode", fallback)
    obj = CQAttention.__new__(CQAttention)
    torch.nn.Module.__init__(obj)
    obj._fmha_woa = True
    obj._local_topk_decode = local
    meta = SimpleNamespace(num_prefills=prefills, num_decode_tokens=rows, causal=causal)
    args = (torch.empty(rows, 0), None, None, meta, object())
    assert obj._forward_decode(*args, quantize_output=True) == (
        "local result" if use_local else "base result"
    )
    assert calls == (["local"] if use_local else ["base"])
    # A rejected local layout must call the original physical mapping once.
    obj._local_topk_decode = lambda *args: None
    calls.clear()
    assert obj._forward_decode(*args, quantize_output=True) == "base result"
    assert calls == ["base"]


def test_local_index_matrix_allows_unaligned_strided_views():
    backing = torch.empty((4, 517), dtype=torch.int32)
    indices = backing[:, 1:513]
    assert _index_rows(indices, 4, indices.device) is None
    local = _index_rows(indices, 4, indices.device, local_width=512)
    assert local.data_ptr() == indices.data_ptr()
    assert local.stride() == (517, 1)
    assert _index_rows(indices, 4, indices.device, local_width=128) is None


def _make_local_request_page_fixture(device, rows, ratio):
    page = 128 // ratio
    q = torch.zeros((rows, 64, 512), device=device, dtype=torch.bfloat16)
    scale = torch.ones(rows, device=device)
    f8 = torch.float8_e4m3fn
    window = torch.ones((1, 128, 512), device=device).to(f8)
    extra = (
        torch.arange(5, device=device)
        .view(-1, 1, 1)
        .expand(-1, page, 512)
        .contiguous()
        .to(f8)
    )
    idx = torch.zeros((rows, 128), dtype=torch.int32, device=device)
    req = torch.arange(rows, dtype=torch.int32, device=device) % 2
    valid = torch.arange(rows, device=device) % 5 != 1
    positions = torch.full((rows,), 112640, dtype=torch.long, device=device)
    lens = torch.ones(rows, dtype=torch.int32, device=device)
    rope = torch.zeros((112641, 64), device=device)
    rope[:, :32] = 1
    local = torch.full((rows, 517), -1, device=device, dtype=torch.int32)[:, 1:513]
    local[:, 0] = 0
    local[:, 1] = page
    table = torch.tensor([[4, 2], [1, 3]], device=device, dtype=torch.int32)
    obj = CQAttention.__new__(CQAttention)
    torch.nn.Module.__init__(obj)
    obj.rotary_emb = SimpleNamespace(cos_sin_cache=rope)
    obj.compress_ratio, obj._fmha_woa = ratio, True
    obj._q_fp8_pt, obj._q_scale_pt = q.to(f8), scale
    obj._prefill_q_source = (q.data_ptr(), rows, q.stride(0) * q.element_size())
    obj.swa_cache_layer = SimpleNamespace(kv_cache=window)
    obj.attn_sink, obj._fmha_kv_scale = torch.zeros(64, device=device), scale[:1]
    obj.topk_indices_buffer = local
    swa = SimpleNamespace(
        decode_swa_indices=idx,
        decode_swa_lens=lens,
        token_to_req_indices=req,
        is_valid_token=valid,
        num_decodes=min(rows, 2),
        num_prefills=0,
        num_decode_tokens=rows,
    )
    main = SimpleNamespace(block_size=128, block_table=table)
    return obj, q, extra, positions, swa, main, window, local, table, req, valid, lens


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
@pytest.mark.parametrize(("rows", "ratio"), [(1, 1), (96, 2)])
def test_fused_local_request_pages(rows, ratio):
    device = torch.device("cuda", torch.cuda.current_device())
    obj, q, extra, positions, swa, main, _, _, table, req, valid, _ = (
        _make_local_request_page_fixture(device, rows, ratio)
    )
    result = obj._forward_decode(q, extra, positions, swa, main, quantize_output=True)
    # One SWA value, a zero-valued sink, and two mapped rows when valid.
    contributions = table[req.long()].sum(-1).float()
    expected = (1 + valid.float() * contributions) / (2 + 2 * valid.float())
    actual = result.values.float() * result.scales[:, :, None]
    torch.testing.assert_close(
        actual, expected[None, :, None].expand_as(actual), rtol=0.015, atol=1e-6
    )


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
@pytest.mark.parametrize(("rows", "ratio"), [(1, 1), (96, 2)])
def test_fused_local_request_pages_paged_dsa_reuse(monkeypatch, rows, ratio):
    """The same compressed selection is reused while physical SWA changes."""
    from unittest.mock import Mock

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import attention

    reader = attention.attention_reader
    if not hasattr(reader, "h64_smex_paged_int8_out"):
        pytest.skip("requires h64_smex_paged_int8_out")

    device = torch.device("cuda", torch.cuda.current_device())
    f8 = torch.float8_e4m3fn
    obj, q, extra, positions, swa, main, window, local, table, req, valid, lens = (
        _make_local_request_page_fixture(device, rows, ratio)
    )
    ctx = SimpleNamespace()
    monkeypatch.setattr(attention, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(attention, "is_forward_context_available", lambda: True)
    gather = Mock(wraps=reader.gather_dsa_topk_workspace_out)
    monkeypatch.setattr(reader, "gather_dsa_topk_workspace_out", gather)
    obj.kv_source_layer_id = obj.index_source_layer_id = 1
    obj.is_kv_source = False
    if rows <= 32:
        obj._cq_deferred_query = obj._prefill_q_source

    for layer, gathers in ((1, 1), (2, 1), (3, 2), (5, 3)):
        obj.layer_id = layer
        obj.is_index_source = layer in (1, 3)
        swa.decode_swa_lens = lens.clone()
        swa.token_to_req_indices = req.clone()
        swa.is_valid_token = valid.clone()
        obj.swa_cache_layer.kv_cache = torch.full_like(window.float(), layer).to(f8)
        if layer == 3:
            local[:, 1] = -1
        result = obj._forward_decode(
            q, extra, positions, swa, main, quantize_output=True
        )
        assert gather.call_count == gathers
        count = 2 if layer < 3 else 1
        contributions = table[req.long(), :count].sum(-1).float()
        expected = (layer + valid.float() * contributions) / (2 + count * valid.float())
        actual = result.values.float() * result.scales[:, :, None]
        torch.testing.assert_close(
            actual, expected[None, :, None].expand_as(actual), rtol=0.015, atol=1e-6
        )


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("prequantized", [False, True])
def test_query_projection_contract(monkeypatch, fused, prequantized):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import attention

    obj = CQAttention.__new__(CQAttention)
    torch.nn.Module.__init__(obj)
    obj.q_norm, obj.kv_norm = (
        SimpleNamespace(weight=object()),
        SimpleNamespace(weight=object()),
    )
    obj.eps = 1e-20
    hidden = torch.zeros(2, 4, dtype=torch.bfloat16)
    ready = ("i8", "scale", hidden.dtype) if prequantized else None
    weights = (object(), object())
    obj._query_projection_weights = lambda x: weights if fused else None
    calls = []

    def aux(x):
        assert x is hidden
        calls.append("aux")
        return "compressor score", "indexer weights"

    obj._aux_input_projections = aux

    def linear(x):
        assert x is (ready if prequantized else hidden)
        calls.append("linear")
        return "raw", None

    obj.fused_wqa_wkv = linear

    def base_norm(raw):
        assert raw == "raw"
        calls.append("norm")
        return "query", "kv"

    obj._split_qkv_and_norm = base_norm

    def int8(x, static, zero, symmetric):
        assert x is hidden and static is None and zero is None and symmetric
        calls.append("quant")
        return "i8", "scale", None

    def project(*args):
        assert args == (
            "i8",
            *weights[:1],
            "scale",
            weights[1],
            obj.q_norm.weight,
            obj.kv_norm.weight,
            1e-20,
        )
        calls.append("fused")
        return "query", "query scale", "kv"

    monkeypatch.setattr(attention.vllm_ops, "scaled_int8_quant", int8)
    monkeypatch.setattr(attention.attention_writer, "query_project_norm", project)
    (query, kv), score, iw = obj._normalized_input_projections(hidden, ready)
    assert (kv, score, iw) == ("kv", "compressor score", "indexer weights")
    if fused:
        assert query == ("query", "query scale", hidden.dtype)
        assert calls == (
            ["aux", "fused"] if prequantized else ["aux", "quant", "fused"]
        )
    else:
        assert query == "query"
        assert calls == ["aux", "linear", "norm"]


def test_deferred_query_reuses_only_contiguous_rows_from_current_projection():
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.query_insert import (
        is_deferred_query,
    )

    backing = torch.empty((6, 64, 512), dtype=torch.bfloat16)
    source = backing[1:5]
    obj = SimpleNamespace(
        _cq_deferred_query=(source.data_ptr(), 4, source.stride(0) * 2)
    )
    assert is_deferred_query(obj, source)
    assert is_deferred_query(obj, source[1:3])
    for other in (source[:0], backing[:1], backing[4:], source.clone(), source[::2]):
        assert not is_deferred_query(obj, other)
    obj._cq_deferred_query = None
    assert not is_deferred_query(obj, source)
