"""Check opt-in WKV backend selection and fallback without requiring a GPU."""

from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.models.deepseek_v41 import engram


@pytest.mark.parametrize(
    "enabled,m,dtype,use_ixinfer",
    [
        (None, 16, torch.bfloat16, False),
        ("0", 16, torch.bfloat16, False),
        ("1", 0, torch.bfloat16, False),
        ("1", 1, torch.bfloat16, True),
        ("1", 16, torch.bfloat16, True),
        ("1", 32, torch.bfloat16, True),
        ("1", 33, torch.bfloat16, False),
        ("1", 16, torch.float32, False),
    ],
)
def test_wkv_backend(monkeypatch, enabled, m, dtype, use_ixinfer):
    if enabled is None:
        monkeypatch.delenv("VLLM_ILU_ENGRAM_LINEAR", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_ENGRAM_LINEAR", enabled)
    rows = torch.arange(m * 8, dtype=torch.float32).reshape(m, 2, 4).to(dtype)
    weight = torch.arange(24, dtype=torch.float32).reshape(3, 8).to(dtype)
    calls = []

    def linear(x, w, *, backend):
        calls.append(backend)
        assert w is weight
        return x @ w.t()

    monkeypatch.setattr(engram.ixfshared, "linear", linear)
    layer = SimpleNamespace(
        wkv_scale=None, wkv_weight=weight, _gate=lambda hidden, kv: kv
    )
    result = engram.IluEngram.apply(layer, torch.empty(m, 3), rows)
    assert calls == (["ixinfer"] if use_ixinfer else [])
    torch.testing.assert_close(result, rows.flatten(-2) @ weight.t())


@pytest.mark.parametrize(
    "fp8,masked_quant", [(False, False), (True, False), (True, True)]
)
def test_wkv_mask_reaches_projection(monkeypatch, fp8, masked_quant):
    rows = torch.arange(48, dtype=torch.bfloat16).reshape(6, 2, 4)
    keep = torch.tensor([True, False, True, False, True, False])
    weight = torch.ones(3, 8, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        wkv_scale=torch.ones(3) if fp8 else None,
        wkv_weight=weight,
        _kv=torch.empty(6, 3, dtype=torch.bfloat16),
        _gate=lambda hidden, kv: kv,
    )
    monkeypatch.delenv("VLLM_ILU_ENGRAM_LINEAR", raising=False)

    def quant(x, *, row_mask):
        assert x.data_ptr() == rows.data_ptr()
        assert torch.equal(row_mask, keep)
        return x.masked_fill(~row_mask[:, None], 0), torch.ones(6)

    def mm(x, w, sx, sw, out, bias, *, backend):
        out.copy_(x @ w.t())

    def legacy_quant(x):
        torch.testing.assert_close(x, rows.flatten(1).masked_fill(~keep[:, None], 0))
        return x, torch.ones(6)

    monkeypatch.setattr(
        engram.ixfshared,
        "fp8_per_token_dynamic_scaled",
        quant if masked_quant else legacy_quant,
    )
    monkeypatch.setattr(engram.ixfshared, "fp8_per_channel_mm", mm)
    out = engram.IluEngram.apply(layer, None, rows, keep)
    expected = rows.flatten(1).masked_fill(~keep[:, None], 0) @ weight.t()
    torch.testing.assert_close(out, expected)
