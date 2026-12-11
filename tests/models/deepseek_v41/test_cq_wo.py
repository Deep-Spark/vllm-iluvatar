"""CPU checks for the C160 WO-B and small grouped WO-A dispatch boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.conftest import COREX30_AVAILABLE

if not COREX30_AVAILABLE:
    pytest.skip("requires a CoreX30 device", allow_module_level=True)
pytest.importorskip("dsv41_kernels.ivcore30")
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import attention as cq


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
        (6, "fast_quant"),
        (96, "fast_quant"),
        (97, "fast_quant"),
        (100, "fast_quant"),
        (120, "fast_quant"),
        (128, "fast_quant"),
        (256, "fast_quant"),
        (257, "prefill_quant"),
        (4096, "prefill_quant"),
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
    q = operand((rows, 8192), torch.int8)
    s = torch.zeros(rows, 1)
    native = Mock()
    quant = Mock(return_value=(q, s))
    prefill_quant = Mock(return_value=(q, s, None))
    monkeypatch.setattr(cq.attention_reader, "wo_b", native)
    monkeypatch.setattr(cq.attention_reader, "wo_quant_8192", quant)
    monkeypatch.setattr(cq.vllm_ops, "scaled_int8_quant", prefill_quant)
    params = Mock(return_value=(object(), object()))
    monkeypatch.setattr(cq, "_nn_params", params)
    monkeypatch.setattr(cq, "has_n32_weights", lambda *args: True)
    result = attn._project_grouped_wo_b(x)
    if expected == "base":
        layer.assert_called_once_with(x)
        params.assert_not_called()
        quant.assert_not_called()
        prefill_quant.assert_not_called()
    elif expected == "fast_quant":
        quant.assert_called_once_with(x)
        prefill_quant.assert_not_called()
        native.assert_called_once_with(
            q, params.return_value[0], s, params.return_value[1], result
        )
        layer.assert_not_called()
    else:
        prefill_quant.assert_called_once_with(x, None, None, symmetric=True)
        quant.assert_not_called()
        native.assert_called_once_with(
            q, params.return_value[0], s, params.return_value[1], result
        )
        layer.assert_not_called()


@pytest.mark.parametrize(
    "rows,fmt,fast",
    [
        (1, "NN", True),
        (96, "NN", True),
        (97, "NN", True),
        (256, "NN", True),
        (257, "NN", True),
        (4096, "NN", True),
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
    monkeypatch.setattr(cq.attention_reader, "wo_a", native)
    monkeypatch.setattr(cq, "has_n32_weights", lambda *args: fast)
    result = attn._project_quantized_wo_a(q, s, torch.bfloat16)
    if fast:
        native.assert_called_once_with(q, w, s, c, result)
        method.apply_quantized.assert_not_called()
    else:
        method.apply_quantized.assert_called_once_with(
            layer, q, s, output_dtype=torch.bfloat16
        )
        native.assert_not_called()


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
@pytest.mark.parametrize("rows", [6, 96, 300])
def test_n32_swizzled_wo_a_exact_on_gpu(rows):
    rng = torch.Generator().manual_seed(7700 + rows)
    q = torch.randint(-8, 8, (8, rows, 4096), generator=rng, dtype=torch.int8).cuda()
    w = torch.randint(-8, 8, (8, 4096, 1024), generator=rng, dtype=torch.int8).cuda()
    s = torch.full((8, rows), 0.125, device="cuda", dtype=torch.float32)
    c = (
        (torch.arange(8 * 1024, device="cuda", dtype=torch.float32).view(8, 1024) % 16)
        + 1.0
    ) * 0.0625
    gold = (
        (
            torch.einsum("gtk,gkn->gtn", q.float(), w.float())
            * s[:, :, None]
            * c[:, None, :]
        )
        .transpose(0, 1)
        .contiguous()
        .to(torch.bfloat16)
    )

    attn = cq.CQAttention.__new__(cq.CQAttention)
    torch.nn.Module.__init__(attn)
    attn.wq_b = attn.wo_b = SimpleNamespace()
    attn.wo_a = torch.nn.Module()
    attn.wo_a.quant_method = SimpleNamespace(
        gemm_format="NN", process_weights_after_loading=lambda _: None
    )
    attn.wo_a.W_int8_grouped = w.clone()
    attn.wo_a.W_int8_scales = c.clone()
    attn.prepare_cq_weights()
    out1 = attn._project_quantized_wo_a(q, s, torch.bfloat16)
    out2 = attn._project_quantized_wo_a(q, s, torch.bfloat16)
    assert torch.equal(out1, gold)
    assert torch.equal(out2, gold)


@pytest.mark.skipif(torch.cuda.device_count() == 0, reason="requires a visible CQ GPU")
@pytest.mark.parametrize("rows", [6, 96, 300])
def test_n32_swizzled_wqb_proj_exact_on_gpu(monkeypatch, rows):
    rng = torch.Generator().manual_seed(7900 + rows)
    x = torch.randint(-8, 8, (rows, 1280), generator=rng, dtype=torch.int8).cuda()
    w = torch.randint(-8, 8, (1280, 32768), generator=rng, dtype=torch.int8).cuda()
    sx = torch.full((rows, 1), 0.125, device="cuda", dtype=torch.float32)
    sw = ((torch.arange(32768, device="cuda", dtype=torch.float32) % 16) + 1.0) * 0.0625
    gold = (
        ((x.float() @ w.float()) * sx * sw.unsqueeze(0))
        .to(torch.bfloat16)
        .view(rows, 64, 512)
    )

    attn = cq.CQAttention.__new__(cq.CQAttention)
    torch.nn.Module.__init__(attn)
    attn.n_local_heads, attn.head_dim = 64, 512
    attn.wo_a = SimpleNamespace(quant_method=SimpleNamespace(gemm_format=None))
    attn.wo_b = SimpleNamespace()
    attn.wq_b = torch.nn.Module()
    attn.wq_b.quant_method = SimpleNamespace(
        process_weights_after_loading=lambda _: None
    )
    attn.wq_b.weight, attn.wq_b.weight_scale = w.clone(), sw.clone()
    w_live, sw_live = attn.wq_b.weight, attn.wq_b.weight_scale
    monkeypatch.setattr(cq, "_nn_params", lambda *args: (w_live, sw_live))
    attn.prepare_cq_weights()
    out1 = attn._wq_b_proj((x, sx, torch.bfloat16))
    out2 = attn._wq_b_proj((x, sx, torch.bfloat16))
    assert torch.equal(out1, gold)
    assert torch.equal(out2, gold)
