"""CPU dispatch tests for the CQ target and draft shared experts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("dsv41_kernels")
from vllm_iluvatar.models.deepseek_v41.perf import shared_expert as shared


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
    "limit,rows,path",
    [
        (16, 1, "draft"),
        (16, 16, "draft"),
        (16, 17, "tile"),
        (16, 32, "tile"),
        (16, 33, "linear"),
        (80, 17, "draft"),
        (80, 80, "draft"),
        (80, 81, "linear"),
        (80, 96, "linear"),
    ],
)
def test_shared_w2_dispatch(monkeypatch, limit, rows, path):
    layer = mlp()
    layer.small_w2_rows = limit
    q = torch.empty(rows, 2304, dtype=torch.int8)
    scale = torch.ones(rows)
    weight, channels = object(), torch.empty(5120)
    monkeypatch.setattr(shared, "_nn_params", lambda *args: (weight, channels))
    draft = Mock()
    tile = Mock()
    monkeypatch.setattr(shared, "draft_ops", lambda: draft)
    monkeypatch.setattr(shared.kernels, "try_shared_w2_nn", tile)
    layer.down_proj.return_value = (object(), None)
    out = layer._shared_w2(q, scale)
    if path == "draft":
        x, w, xs, ws, dest = draft.shared_w2_nn.call_args.args
        assert x is q and w is weight and dest is out
        assert (
            xs.data_ptr() == scale.data_ptr() and ws.data_ptr() == channels.data_ptr()
        )
        assert dest.shape == (rows, 5120) and dest.dtype == torch.bfloat16
    elif path == "tile":
        tile.assert_called_once_with(q, weight, scale, channels)
        assert out is tile.return_value
    else:
        (prequantized,) = layer.down_proj.call_args.args
        assert prequantized[0] is q and prequantized[2] == torch.bfloat16
        assert prequantized[1].shape == (rows, 1)
        assert prequantized[1].data_ptr() == scale.data_ptr()
        assert out is layer.down_proj.return_value[0]
    assert (
        draft.shared_w2_nn.call_count + tile.call_count + layer.down_proj.call_count
        == 1
    )


@pytest.mark.parametrize(
    "rows,accepted", [(0, False), (1, True), (96, True), (97, False), (120, False)]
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
