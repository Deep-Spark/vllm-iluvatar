"""CPU dispatch tests for the CQ target and draft shared experts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import shared_expert as shared


def mlp():
    layer = shared.CQSharedMLP.__new__(shared.CQSharedMLP)
    torch.nn.Module.__init__(layer)
    layer.act_fn = SimpleNamespace(
        fuse_quant=True, swiglu_limit=10.0, fuse_quant_output_padding=0
    )
    layer.gate_up_proj = Mock()
    layer.down_proj = Mock(reduce_results=False)
    return layer


@pytest.mark.parametrize(
    "rows,half_chip",
    [
        (1, False),
        (16, False),
        (17, True),
        (32, True),
        (33, False),
        (80, True),
        (96, True),
        (300, False),
    ],
)
def test_shared_w2_dispatch(monkeypatch, rows, half_chip):
    layer = mlp()
    q = Mock(
        is_cuda=True,
        ndim=2,
        shape=(rows, 2304),
        dtype=torch.int8,
        device=torch.device("cpu"),
    )
    q.is_contiguous.return_value = True
    q.data_ptr.return_value = 64
    scale = torch.ones(rows)
    weight, channels = object(), object()
    monkeypatch.setattr(shared, "_nn_params", lambda *args: (weight, channels))
    monkeypatch.setattr(shared, "has_n32_weights", lambda *args: True)
    nn_op = Mock()
    monkeypatch.setattr(shared.shared_expert, "shared_w2_nn", nn_op)
    layer.down_proj.return_value = (object(), None)
    out = layer._shared_w2(q, scale, half_chip=half_chip)
    nn_op.assert_called_once_with(q, weight, scale, channels, True, half_chip)
    assert out is nn_op.return_value
    layer.down_proj.assert_not_called()


@pytest.mark.parametrize(
    "rows,accepted",
    [
        (0, False),
        (1, True),
        (96, True),
        (97, True),
        (192, True),
        (256, True),
        (257, False),
    ],
)
def test_w13_reuses_prequantized_input(monkeypatch, rows, accepted):
    layer = mlp()
    q = Mock(
        is_cuda=True,
        ndim=2,
        shape=(rows, 5120),
        dtype=torch.int8,
        device=torch.device("cpu"),
    )
    q.is_contiguous.return_value = True
    q.data_ptr.return_value = 64
    scale = torch.empty(rows, 1)
    params = Mock(return_value=(object(), object()))
    monkeypatch.setattr(shared, "_nn_params", params)
    quant = Mock()
    monkeypatch.setattr(shared.ops, "scaled_int8_quant", quant)
    inputs = layer._shared_w13_inputs((q, scale, torch.bfloat16))
    if accepted:
        assert inputs == (q, scale, *params.return_value)
    else:
        assert inputs is None
        params.assert_not_called()
    quant.assert_not_called()


def test_unsupported_input_uses_parent_forward(monkeypatch):
    layer = mlp()
    orig = Mock()
    monkeypatch.setattr(shared.IluDeepseekV4Fp8MLP, "forward", orig)
    x = torch.empty(2, 5120, dtype=torch.bfloat16)
    assert layer(x) is orig.return_value
    orig.assert_called_once_with(x)


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
@pytest.mark.parametrize("rows", [6, 24, 96, 300])
def test_n32_swizzled_shared_w2_exact_on_gpu(monkeypatch, rows):
    rng = torch.Generator().manual_seed(8800 + rows)
    q = torch.randint(-8, 8, (rows, 2304), generator=rng, dtype=torch.int8).cuda()
    w = torch.randint(-8, 8, (2304, 5120), generator=rng, dtype=torch.int8).cuda()
    s = torch.full((rows, 1), 0.125, device="cuda", dtype=torch.float32)
    c = ((torch.arange(5120, device="cuda", dtype=torch.float32) % 16) + 1.0) * 0.0625
    gold = ((q.float() @ w.float()) * s * c.unsqueeze(0)).to(torch.bfloat16)

    layer = mlp()
    layer.down_proj = torch.nn.Module()
    layer.down_proj.reduce_results = False
    layer.down_proj.weight, layer.down_proj.weight_scale = w.clone(), c.clone()
    layer.down_proj.quant_method = SimpleNamespace(
        process_weights_after_loading=lambda _: None
    )
    w_live, c_live = layer.down_proj.weight, layer.down_proj.weight_scale
    monkeypatch.setattr(shared, "_nn_params", lambda *args: (w_live, c_live))
    layer.prepare_cq_weights()
    out1 = layer._shared_w2(q, s)
    out2 = layer._shared_w2(q, s, half_chip=(17 <= rows <= 96))
    assert torch.equal(out1, gold)
    assert torch.equal(out2, gold)
