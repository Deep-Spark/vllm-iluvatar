from inspect import signature

import pytest
import torch
from torch import nn

from vllm_iluvatar.models.deepseek_v41 import engram as engram_mod
from vllm_iluvatar.models.deepseek_v41 import mhc
from vllm_iluvatar.models.deepseek_v41.model import IluDeepseekV41DecoderLayer


@pytest.mark.parametrize("abi", ["keyword", "legacy", "opaque"])
def test_mhc_pre_resolves_fuse_reductions_once(abi, monkeypatch):
    inspected = []

    def legacy(x):
        return x, None

    def modern(x, *, fuse_reductions):
        return x, fuse_reductions

    def op_signature(op):
        inspected.append(op)
        if abi == "opaque":
            raise ValueError("signature unavailable")
        return signature(op)

    monkeypatch.setattr(mhc, "signature", op_signature)
    op = modern if abi == "keyword" else legacy
    call = mhc._bind_mhc_pre(op)
    assert (call is op) == (abi == "keyword")
    for enabled in (True, False):
        expected = enabled if abi == "keyword" else None
        assert call("input", fuse_reductions=enabled) == ("input", expected)
    assert inspected == [op]


@pytest.mark.parametrize("layer_id", [1, 14])
def test_engram_apply_sqrsum_restarts_streaming_pre(layer_id, monkeypatch):
    layer = object.__new__(IluDeepseekV41DecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_id = layer_id
    layer.hc_mult = 4
    layer.rms_norm_eps = layer.hc_eps = 1e-6
    layer.hc_sinkhorn_iters = 20
    layer.hc_post_alpha = 1.0
    layer._hc_fn_io_cache = {}
    layer._fuse_attn_allreduce_post = False
    for stage in ("attn", "ffn"):
        for suffix in ("fn", "scale", "base"):
            setattr(layer, f"hc_{stage}_{suffix}", torch.ones(1))

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(8))
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return x

    layer.attn_norm = Norm()
    layer.ffn_norm = Norm()

    class Engram(nn.Module):
        def __init__(self):
            super().__init__()
            self._rows = torch.ones(2, 24, 256)
            self._hash_ids = torch.zeros(2, 24, dtype=torch.int32)
            self._token_mask = torch.ones(2, dtype=torch.bool)

        def forward(self, residual, hashes, mask):
            residual = residual + 3
            return residual, residual.float().square().sum((-1, -2), keepdim=False)[
                :, None
            ]

    layer.engram = Engram()
    layer.attn = lambda positions, h, unused: h
    layer.attn.fused_wqa_wkv = nn.Linear(8, 8, bias=False)
    layer.ffn = lambda h, input_ids: h
    calls = []

    def post(x, residual, post_mix, res_mix):
        updated = residual + x[:, None, :]
        return updated, updated.float().square().sum((-1, -2))

    def pre(x, *args, **kwargs):
        calls.append((x.clone(), kwargs["sqrsum"], kwargs["layer_norm_weight"]))
        return None, None, x.mean(1), torch.ones(2, 4), None, None

    monkeypatch.setattr(mhc, "hc_post_sqrsum", post)
    monkeypatch.setattr(mhc, "hc_pre_mixes", pre)
    layer(
        torch.ones(2, 8),
        torch.arange(2),
        None,
        torch.ones(2, 4),
        None,
        None,
        torch.ones(2, 4, 8),
    )
    assert torch.equal(calls[0][0], torch.full((2, 4, 8), 5.0))
    torch.testing.assert_close(calls[0][1], torch.full((2, 1), 800.0))
    assert calls[0][2] is layer.attn_norm.weight
    assert layer.attn_norm.calls == 0
    assert calls[1][1] is not None and calls[1][2] is layer.ffn_norm.weight
    assert layer.ffn_norm.calls == 0


@pytest.mark.parametrize(("tokens", "expect_sqrsum"), [(128, True), (512, False)])
def test_engram_sqrsum_apply_dispatch(tokens, expect_sqrsum, monkeypatch):
    embedding = object.__new__(engram_mod.IluEngram)
    nn.Module.__init__(embedding)
    embedding._qk_weight = torch.ones(4, 8)
    embedding._shard_keys = True
    embedding.key_offset = 0
    embedding.eps = 1e-6
    embedding.clamp_value = 1e-8

    x = torch.zeros(tokens, 4, 8)
    kv = torch.zeros(tokens, 4 * 4 + 8)
    partials = torch.ones(tokens, 4, 2)
    calls = []
    monkeypatch.setattr(engram_mod.ixfops, "engram_gate_reduce", lambda *args: partials)
    monkeypatch.setattr(
        engram_mod, "tensor_model_parallel_all_reduce", lambda value: value
    )
    monkeypatch.setattr(
        engram_mod.ixfops,
        "engram_gate_apply_with_sqrsum",
        lambda *args: (x + 1, torch.ones(tokens, 1)),
    )
    monkeypatch.setattr(
        engram_mod.ixfops,
        "engram_gate_apply",
        lambda *args: calls.append("fallback") or x + 2,
    )

    out, sqrsum = embedding._gate(x, kv)
    assert (sqrsum is not None) is expect_sqrsum
    assert ("fallback" not in calls) is expect_sqrsum
    assert torch.all(out == (1 if expect_sqrsum else 2))


def test_missing_p2p_symbol_preserves_tp_reduce(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_iluvatar.distributed import dsv41_p2p
    from vllm_iluvatar.models.deepseek_v41 import model

    x = torch.ones(1, 5120, dtype=torch.bfloat16)
    layer = Mock()
    layer.engram = None
    layer.producer_kv_only = False
    layer.ffn.reuse_norm_quant = False
    layer._fuse_attn_allreduce_post = True
    layer._can_use_mega_mhc.return_value = True
    layer.rms_norm_eps = 1e-6
    layer.attn.fused_wqa_wkv.weight = x
    layer.attn.return_value = x
    layer._hc_pre_mixes.return_value = (x, x, x, x, None, None)
    layer._try_mega_mhc = model.IluDeepseekV41DecoderLayer._try_mega_mhc.__get__(layer)
    layer._hc_weights.return_value = x
    layer.hc_ffn_scale = layer.hc_ffn_base = layer.ffn_norm.weight = x

    ops = SimpleNamespace(mega_mhc=Mock())
    tp = SimpleNamespace(world_size=2, all_reduce=Mock(return_value=x + 1))
    monkeypatch.setattr(model, "get_tp_group", lambda: tp)
    monkeypatch.setattr(
        model, "get_forward_context", lambda: SimpleNamespace(additional_kwargs={})
    )
    monkeypatch.setattr(model, "_get_dsv41_mhc_mod", lambda: ops)
    monkeypatch.setattr(model, "_get_mega_mhc_workspace", lambda *args: (x, x))
    monkeypatch.setattr(dsv41_p2p, "get_dsv41_p2p_table", lambda **kwargs: object())
    monkeypatch.setenv("ILU_DSV41_P2P_TP2_AR_MHC", "1")
    model.IluDeepseekV41DecoderLayer.forward(layer, x, torch.tensor([0]), None, x)
    tp.all_reduce.assert_called_once_with(x)
    ops.mega_mhc.assert_called_once()
    assert ops.mega_mhc.call_args.args[0] is tp.all_reduce.return_value


def test_mhc_wrapper_missing_native_operator(monkeypatch):
    import builtins

    from vllm_iluvatar.models.deepseek_v41 import model

    import_module = builtins.__import__

    def missing_op(name, *args, **kwargs):
        if name == "dsv41_kernels.ivcore30":
            raise AttributeError("operator p2p_tp2_ar_mega_mhc is unavailable")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(model, "_DSV41_MHC_PROBED", False)
    monkeypatch.setattr(model, "_DSV41_MHC_MOD", None)
    monkeypatch.setattr(model, "is_ivcore30", lambda: True)
    monkeypatch.setenv("ILU_DSV41_MEGA_MHC", "1")
    monkeypatch.setattr(builtins, "__import__", missing_op)
    assert model._get_dsv41_mhc_mod() is None
