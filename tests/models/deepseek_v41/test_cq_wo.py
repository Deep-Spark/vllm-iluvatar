"""CPU checks for the C160 WO-B and small grouped WO-A dispatch boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("dsv41_kernels")
from vllm_iluvatar.models.deepseek_v41.perf import attention as cq


def operand(shape, dtype):
    t = Mock(
        shape=shape,
        ndim=len(shape),
        dtype=dtype,
        is_cuda=True,
        device=torch.device("cpu"),
    )
    t.data_ptr.return_value = 64
    t.is_contiguous.return_value = True
    t.contiguous.return_value = t
    return t


@pytest.mark.parametrize(
    "rows,expected",
    [
        (6, "native"),
        (96, "native"),
        (97, "quant"),
        (100, "quant"),
        (120, "quant"),
        (128, "quant"),
        (129, "base"),
        (0, "base"),
    ],
)
def test_grouped_wo_b_dispatch(monkeypatch, rows, expected):
    layer = Mock(tp_size=1, return_bias=False, input_is_parallel=True)
    # Use an actual attention instance so the main forward is exercised on fallback.
    attn = cq.CQAttention.__new__(cq.CQAttention)
    torch.nn.Module.__init__(attn)
    attn.wo_b = layer
    x = operand((rows, 8192), torch.bfloat16)
    q, s = object(), torch.zeros(rows, 1)
    native = Mock()
    quant = Mock(return_value=(q, s))
    monkeypatch.setattr(cq.kernels, "wo_b", native)
    monkeypatch.setattr(cq.kernels, "wo_quant_8192", quant)
    params = Mock(return_value=(object(), object()))
    monkeypatch.setattr(cq, "_nn_params", params)
    result = attn._project_grouped_wo_b(x)
    if expected == "base":
        layer.assert_called_once_with(x)
        params.assert_not_called()
        quant.assert_not_called()
    elif expected == "quant":
        quant.assert_called_once_with(x)
        (prequant,) = layer.call_args.args
        assert prequant[0] is q and prequant[1].data_ptr() == s.data_ptr()
        assert prequant[2] == torch.bfloat16 and result is layer.return_value
        native.assert_not_called()
    else:
        quant.assert_called_once_with(x)
        native.assert_called_once_with(
            q, params.return_value[0], s, params.return_value[1], result
        )
        layer.assert_not_called()


@pytest.mark.parametrize(
    "rows,fmt,fast",
    [
        (1, "NN", True),
        (96, "NN", True),
        (97, "NN", False),
        (120, "NN", False),
        (6, "TN", False),
    ],
)
def test_grouped_wo_a_dispatch(monkeypatch, rows, fmt, fast):
    attn = cq.CQAttention.__new__(cq.CQAttention)
    torch.nn.Module.__init__(attn)
    method = Mock(gemm_format=fmt)
    w = operand((8, 4096, 1024), torch.int8)
    c = operand((8, 1024), torch.float32)
    layer = attn.wo_a = SimpleNamespace(
        quant_method=method, W_int8_grouped=w, W_int8_scales=c
    )
    q = operand((8, rows, 4096), torch.int8)
    s = operand((8, rows), torch.float32)
    native = Mock()
    monkeypatch.setattr(cq.kernels, "wo_a", native)
    result = attn._project_quantized_wo_a(q, s, torch.bfloat16)
    if fast:
        native.assert_called_once_with(q, w, s, c, result)
        method.apply_quantized.assert_not_called()
    else:
        method.apply_quantized.assert_called_once_with(
            layer, q, s, output_dtype=torch.bfloat16
        )
        native.assert_not_called()
