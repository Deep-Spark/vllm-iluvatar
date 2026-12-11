"""CQ small-row insertion selects the archived layouts and preserves the main fallback."""

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import attention


@pytest.mark.parametrize(
    "rows,heads,kind,expected",
    [
        (1, 8, "dense", "cq"),
        (6, 16, "dense", "cq"),
        (100, 32, "dense", "cq"),
        (120, 64, "strided_cache", "cq"),
        (128, 64, "dense", "cq"),
        (256, 64, "dense", "cq"),
        (257, 64, "dense", "main"),
        (120, 48, "dense", "main"),
        (120, 64, "no_quant", "main"),
        (120, 64, "slots32", "main"),
        (120, 64, "unaligned", "main"),
        (120, 64, "cpu", "main"),
    ],
)
def test_insert_selection(monkeypatch, rows, heads, kind, expected):
    class Query:
        def __init__(self, host):
            self.host = host
            self.is_cuda = kind != "cpu"

        def data_ptr(self):
            return self.host.data_ptr() + (2 if kind == "unaligned" else 0)

        def __getattr__(self, name):
            return getattr(self.host, name)

    host = torch.empty(rows, heads, 512, dtype=torch.bfloat16)
    q = Query(host)
    cache = torch.empty(2, 129, 512, dtype=torch.float8_e4m3fn)
    cache = cache[:, :128] if kind == "strided_cache" else cache
    kv = torch.empty(rows, 512, dtype=torch.bfloat16)
    pos = torch.empty(rows, dtype=torch.int64)
    slots = pos.int() if kind == "slots32" else pos
    cs = torch.empty(8, 64)
    out = (
        None
        if kind == "no_quant"
        else torch.empty_like(host, dtype=torch.float8_e4m3fn)
    )
    scales = torch.empty(rows)
    calls = []
    monkeypatch.setattr(
        attention.attention_writer,
        "qkv_decode_insert",
        lambda *a: calls.append(("cq", a)),
    )
    monkeypatch.setattr(
        attention.ixfops,
        "qkv_rope_fp8_pt_insert",
        lambda *a, **kw: calls.append(("main", a)),
    )
    attention._cq_qkv_insert(
        q,
        cache,
        kv,
        slots,
        pos,
        cs,
        kv_scale=1.0,
        q_fp8=out,
        q_scale=scales,
        backend="ixformer_native",
    )
    assert len(calls) == 1 and calls[0][0] == expected
    assert calls[0][1][:6] == (q, cache, kv, slots, pos, cs)
