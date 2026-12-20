# SPDX-License-Identifier: Apache-2.0
"""CQ WO dispatch boundaries and the DeepSeek V4.1 prefill FP8 fast path."""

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


@pytest.mark.parametrize("num_tokens", [1, 17, 256])
def test_prefill_fp8_o_proj_fast_path_matches_einsum_and_wo_b(num_tokens, monkeypatch):
    from dsv41_kernels.prefill_300 import PrefillKernels
    from ixformer.inference import functions as ixfshared

    from vllm_iluvatar.models.deepseek_v41 import attention as attn_mod
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.producer.wo import bind_wo

    ops = PrefillKernels.for_features(mhc=True)
    inverse = getattr(ops, "maybe_prefill_inv_rope_grouped_fp8_quant", None)
    if inverse is None:
        pytest.skip("prefill_wo_fp8 kernels not staged")

    torch.manual_seed(42 + num_tokens)
    device = torch.device("cuda:0")
    hidden_size = 5120
    attn_out = (
        torch.randn((num_tokens, 64, 512), device=device, dtype=torch.bfloat16) * 0.25
    )
    positions = torch.randint(0, 1024, (num_tokens,), device=device, dtype=torch.int64)
    cos_sin = torch.randn((2048, 64), device=device, dtype=torch.float32) * 0.5

    wo_a_b_fp8 = (
        torch.randn((8, 1024, 4096), device=device, dtype=torch.bfloat16) * 0.25
    ).to(torch.float8_e4m3fn)
    wo_a_bs = torch.full((8, 1024), 0.0625, device=device, dtype=torch.float32)

    wo_b_w = (
        torch.randn((hidden_size, 8192), device=device, dtype=torch.bfloat16) * 0.25
    ).to(torch.float8_e4m3fn)
    wo_b_s = torch.full((hidden_size,), 0.0625, device=device, dtype=torch.float32)

    def _ref_wo_b(x_bf16):
        q, s = ixfshared.scaled_fp8_quant(x_bf16)
        return ixfshared.fp8_per_channel_mm(q, wo_b_w, s.view(-1), wo_b_s)

    attn = object.__new__(attn_mod.IluDeepseekV41Attention)
    torch.nn.Module.__init__(attn)
    attn.n_local_groups = 8
    attn.hidden_size = hidden_size
    attn.wo_a = SimpleNamespace(prefill_bmm_b_fp8=wo_a_b_fp8, prefill_bmm_bs=wo_a_bs)
    attn.wo_b = Mock(side_effect=_ref_wo_b)
    attn.wo_b.weight = wo_b_w
    attn.wo_b.weight_scale_inv = wo_b_s
    attn.wo_b.bias = None
    attn.wo_b.reduce_results = False

    attn.rotary_emb = SimpleNamespace(cos_sin_cache=cos_sin)
    attn._num_decode_tokens = Mock(return_value=0)
    attn._uses_fused_inverse_rope = Mock(return_value=False)
    # Cover small kernel tails directly and the production eligibility gate at 256.
    monkeypatch.setitem(vars(attn_mod.envs), "VLLM_ILU_V41_PREFILL_FP8_O_PROJ", True)
    if num_tokens <= 128:
        attn._uses_prefill_fp8_o_proj = Mock(return_value=True)
    grouped_ref, scales_ref = ixfshared.fused_inv_rope_fp8_quant(
        attn_out, positions, cos_sin, 8
    )
    out_ref = attn._project_grouped_fp8(grouped_ref, scales_ref)
    packed = inverse(attn_out, positions, cos_sin, 8)
    if packed is None:
        pytest.skip("optional prefill WO symbols unavailable")
    grouped_fast, scales_fast = packed
    bind_wo(attn, ops)
    attn.wo_b.reset_mock()
    out_fast = attn._project_attention_output(attn_out, positions)
    attn.wo_b.assert_not_called()

    torch.testing.assert_close(scales_fast, scales_ref, rtol=1e-5, atol=1e-7)
    mismatch_rate = (
        (grouped_fast.view(torch.uint8) != grouped_ref.view(torch.uint8))
        .float()
        .mean()
        .item()
    )
    assert mismatch_rate < 1e-4, f"unexpected FP8 mismatch rate: {mismatch_rate}"
    deq_diff = (
        grouped_fast.float() * scales_fast.unsqueeze(-1)
        - grouped_ref.float() * scales_ref.unsqueeze(-1)
    ).abs()
    assert deq_diff.mean().item() < 1e-4
    torch.testing.assert_close(out_fast, out_ref, rtol=1e-2, atol=2e-2)

    # A declined transpose should reuse the completed projection once.
    ops.maybe_prefill_woa_transpose_fp8_quant = Mock(return_value=None)
    with monkeypatch.context() as decline:
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.producer import wo

        projected = Mock(wraps=ixfshared.fp8_per_channel_mm)
        decline.setattr(wo, "ixfshared", SimpleNamespace(fp8_per_channel_mm=projected))
        declined = wo._project(
            attn,
            inverse,
            ops.maybe_prefill_woa_transpose_fp8_quant,
            Mock(side_effect=AssertionError("unexpected retry")),
            attn_out,
            positions,
        )
        projected.assert_called_once()
        torch.testing.assert_close(declined, out_ref, rtol=1e-2, atol=2e-2)
    attn.wo_b.reset_mock()

    # Fallback when wo_b is not FP8
    attn.wo_b.weight = wo_b_w.to(torch.bfloat16)
    out_fb = attn._project_attention_output(attn_out, positions)
    attn.wo_b.assert_called_once()
    torch.testing.assert_close(out_fb, out_ref)
