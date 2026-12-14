# SPDX-License-Identifier: Apache-2.0
"""Tests for native 128x128 block-FP8 linear/MoE selection, UE8M0, and FP32 reduce."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.conftest import requires_corex30
from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.model_executor.kernels.linear.scaled_mm import (
    ilu_fp8_block_scaled_mm as fp8_mm,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.block_scaled_moe import (
    IluFp8BlockScaledMoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import IluFp8Config


def test_fp8_native_env_vars_registered_with_defaults(monkeypatch):
    expected_defaults = {
        "VLLM_ILU_FP8_BLOCK_SCALED_NATIVE": False,
        "VLLM_ILU_FP8_E8M0": False,
        "VLLM_ILU_FP8_ACT_UE8M0": False,
        "VLLM_ILU_FP8_MOE_NATIVE": False,
        "VLLM_ILU_TP16_FP32_REDUCE": False,
    }
    for key, default in expected_defaults.items():
        monkeypatch.delenv(key, raising=False)
        assert key in ilu_envs._ILU_CANONICAL_ONLY_ENV_VARS
        assert getattr(ilu_envs, key) is default
        monkeypatch.setenv(key, "1")
        assert getattr(ilu_envs, key) is True


def test_fp8_config_selects_native_block_scaled_moe(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        IluFp8MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs import (
        fp8 as fp8_cfg_mod,
    )

    class _StubFp8MoE(IluFp8MoEMethod):
        def __init__(self, quant_config, layer):
            self.quant_config = quant_config
            self.layer = layer

    monkeypatch.setattr(fp8_cfg_mod, "IluFp8MoEMethod", _StubFp8MoE)
    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)

    cfg = IluFp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[128, 128],
    )
    layer = object.__new__(RoutedExperts)
    layer.moe_config = SimpleNamespace(
        has_bias=False, is_act_and_mul=True, activation="silu"
    )
    layer.apply_router_weight_on_input = False

    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "0")
    method_default, kind_default = cfg._get_original_method_and_disposition(
        layer, "model.layers.3.mlp.experts"
    )
    assert kind_default == "quantized"
    assert isinstance(method_default, _StubFp8MoE)

    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "1")
    method_native, kind_native = cfg._get_original_method_and_disposition(
        layer, "model.layers.3.mlp.experts"
    )
    assert kind_native == "quantized"
    assert isinstance(method_native, IluFp8BlockScaledMoEMethod)

    # Non-ivcore30 must fail fast when VLLM_ILU_FP8_MOE_NATIVE=1.
    monkeypatch.setattr(arch, "is_ivcore30", lambda: False)
    with pytest.raises(RuntimeError, match="ivcore30"):
        cfg._get_original_method_and_disposition(layer, "model.layers.3.mlp.experts")

    # Explicit ilu_quant + non-auto ilu_compute.moe override must still fail with conflict.
    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(
        fp8_cfg_mod, "resolve_ilu_runtime_method", lambda **kw: object()
    )
    from vllm_iluvatar.config import ilu_compute

    monkeypatch.setattr(
        ilu_compute, "compute_options", lambda domain: {"mode": "ixmm_w4a8_nn"}
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        cfg.get_quant_method(layer, "model.layers.3.mlp.experts")


@pytest.mark.parametrize("shape", [(192, 256), (2, 256, 256)])
def test_requant_weight_ue8m0_inplace_fast_power_of_two(shape):
    torch.manual_seed(0)
    w_ref = torch.randn(*shape, dtype=torch.float32) * 0.2
    w_fp8 = w_ref.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    nb = (shape[-2] + 127) // 128
    kb = (shape[-1] + 127) // 128
    scale_shape = (*shape[:-2], nb, kb)
    scales = torch.full(scale_shape, 0.37, dtype=torch.float32)

    fp8_mm.requant_weight_ue8m0_inplace_fast(w_fp8, scales, (128, 128))
    log2_s = torch.log2(scales)
    assert torch.allclose(log2_s, torch.round(log2_s))
    assert torch.isfinite(w_fp8.float()).all()


def test_quant_act_1x128_fp8_ue8m0_cpu():
    torch.manual_seed(1)
    x = torch.randn(5, 256, dtype=torch.bfloat16) * 0.5
    q, s = fp8_mm.quant_act_1x128_fp8(x, use_ue8m0=True)
    assert q.shape == (5, 256)
    assert q.dtype == torch.float8_e4m3fn
    assert s.shape == (2, 5)
    assert s.dtype == torch.float32
    log2_s = torch.log2(s)
    assert torch.allclose(log2_s, torch.round(log2_s))
    x_dq = (q.view(5, 2, 128).float() * s.t().unsqueeze(-1)).view(5, 256)
    assert float((x_dq - x.float()).abs().max()) < 0.08

    with pytest.raises(ValueError, match="K % 128"):
        fp8_mm.quant_act_1x128_fp8(
            torch.randn(2, 64, dtype=torch.bfloat16), use_ue8m0=True
        )


def test_fp8_block_scaled_linear_fp32_parity_and_empty():
    torch.manual_seed(2)
    m, k, n = 4, 256, 192
    a = torch.randn(m, k, dtype=torch.bfloat16) * 0.25
    b = (torch.randn(n, k) * 0.5).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    # Non-constant asymmetric 2D block scales catch transpose errors.
    bs_kn = torch.tensor([[0.125, 0.5], [0.25, 1.0]], dtype=torch.float32)

    out = fp8_mm.fp8_block_scaled_linear_fp32(a, b, bs_kn, use_ue8m0=True)
    assert out.shape == (m, n)
    assert out.dtype == torch.float32

    a_q, a_s = fp8_mm.quant_act_1x128_fp8(a, use_ue8m0=True)
    a_dq = (a_q.view(m, 2, 128).float() * a_s.t().unsqueeze(-1)).view(m, k)
    row_blk = torch.arange(n) // 128
    col_blk = torch.arange(k) // 128
    w_dq = b.float() * bs_kn.t()[row_blk[:, None], col_blk[None, :]]
    ref = a_dq @ w_dq.t()
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    empty = fp8_mm.fp8_block_scaled_linear_fp32(a[:0], b, bs_kn, use_ue8m0=True)
    assert empty.shape == (0, n)
    assert empty.dtype == torch.float32


def test_row_parallel_fp8_block_scaled_fp32_helper(monkeypatch):
    proj_2d = SimpleNamespace(
        weight=torch.ones(128, 128, dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones(1, 1, dtype=torch.float32),
        _ilu_block_scale_kn_transposed=True,
        bias=None,
        skip_bias_add=False,
        input_is_parallel=True,
        reduce_results=True,
        tp_size=2,
    )
    proj_1d = SimpleNamespace(
        weight=torch.ones(128, 128, dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones(128, dtype=torch.float32),
        reduce_results=True,
        tp_size=1,
    )
    x_cpu = torch.ones(2, 128, dtype=torch.bfloat16)

    # Disabled env or CPU tensor -> None
    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", "0")
    assert (
        fp8_mm.row_parallel_fp8_block_scaled_fp32(
            proj_2d, x_cpu, out_dtype=torch.bfloat16
        )
        is None
    )
    monkeypatch.setenv("VLLM_ILU_TP16_FP32_REDUCE", "1")
    assert (
        fp8_mm.row_parallel_fp8_block_scaled_fp32(
            proj_2d, x_cpu, out_dtype=torch.bfloat16
        )
        is None
    )

    # Fake CUDA tensor to test TP all-reduce & reduce_results=False contract on CPU.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    fake_x = x_cpu.as_subclass(_FakeCudaTensor)
    assert (
        fp8_mm.row_parallel_fp8_block_scaled_fp32(
            proj_1d, fake_x, out_dtype=torch.bfloat16
        )
        is None
    )

    reduced_calls = []
    monkeypatch.setattr(
        fp8_mm,
        "fp8_block_scaled_linear_fp32",
        lambda x, w, s: torch.full((x.shape[0], w.shape[0]), 3.0, dtype=torch.float32),
    )
    import vllm.distributed as dist_mod

    monkeypatch.setattr(
        dist_mod,
        "tensor_model_parallel_all_reduce",
        lambda t: (reduced_calls.append(t.dtype), t * 2.0)[1],
    )
    out = fp8_mm.row_parallel_fp8_block_scaled_fp32(
        proj_2d, fake_x, out_dtype=torch.bfloat16
    )
    assert reduced_calls == [torch.float32]
    assert out is not None and out.dtype == torch.bfloat16
    assert torch.equal(out, torch.full((2, 128), 6.0, dtype=torch.bfloat16))

    # reduce_results=False returns unreduced FP32 directly.
    proj_2d.reduce_results = False
    out_unreduced = fp8_mm.row_parallel_fp8_block_scaled_fp32(
        proj_2d, fake_x, out_dtype=torch.bfloat16
    )
    assert len(reduced_calls) == 1
    assert out_unreduced is not None and out_unreduced.dtype == torch.float32
    assert torch.equal(out_unreduced, torch.full((2, 128), 3.0, dtype=torch.float32))

    # Guard rejections: untransposed 2D scale, non-None bias, non-2D input -> None.
    proj_2d._ilu_block_scale_kn_transposed = False
    assert (
        fp8_mm.row_parallel_fp8_block_scaled_fp32(
            proj_2d, fake_x, out_dtype=torch.bfloat16
        )
        is None
    )
    proj_2d._ilu_block_scale_kn_transposed = True
    proj_2d.bias = torch.zeros(128, dtype=torch.bfloat16)
    assert (
        fp8_mm.row_parallel_fp8_block_scaled_fp32(
            proj_2d, fake_x, out_dtype=torch.bfloat16
        )
        is None
    )
    proj_2d.bias = None
    assert (
        fp8_mm.row_parallel_fp8_block_scaled_fp32(
            proj_2d, fake_x.view(1, 2, 128), out_dtype=torch.bfloat16
        )
        is None
    )


@requires_corex30
def test_quant_act_1x128_fp8_triton_matches_torch_ue8m0():
    torch.manual_seed(7)
    x = torch.randn(17, 512, device="cuda", dtype=torch.bfloat16) * 0.7
    q_triton, s_triton = fp8_mm.quant_act_1x128_fp8(x, use_ue8m0=True)
    q_ref, s_ref = fp8_mm.quant_act_1x128_fp8(x.cpu(), use_ue8m0=True)
    assert torch.equal(s_triton.cpu(), s_ref)
    assert torch.equal(q_triton.cpu().view(torch.uint8), q_ref.view(torch.uint8))


def test_fp8_config_explicit_ilu_compute_moe_mode_precedes_native_env(monkeypatch):
    """Explicit additional_config.ilu_compute.moe.mode overrides VLLM_ILU_FP8_MOE_NATIVE=1."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts

    from vllm_iluvatar.config import ilu_compute
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        IluFp8MoEMethod,
    )
    from vllm_iluvatar.model_executor.layers.quantization.configs import (
        fp8 as fp8_cfg_mod,
    )

    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "1")
    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    monkeypatch.setattr(fp8_cfg_mod, "resolve_ilu_runtime_method", lambda **kw: None)

    cfg = IluFp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[128, 128],
    )
    layer = object.__new__(RoutedExperts)
    layer.moe_config = SimpleNamespace(
        has_bias=False,
        is_act_and_mul=True,
        activation="silu",
        is_block_quantized=True,
        use_fp8_w8a8=True,
        hidden_dim=256,
        intermediate_size_per_partition=256,
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        use_ep=False,
        moe_backend="auto",
    )
    layer.apply_router_weight_on_input = False

    def _set_additional(additional):
        monkeypatch.setattr(
            ilu_compute,
            "get_current_vllm_config",
            lambda: SimpleNamespace(additional_config=additional),
        )

    # Default / explicit auto -> native 128x128 block-FP8 method.
    for additional in ({}, {"ilu_compute": {"moe": {"mode": "auto"}}}):
        _set_additional(additional)
        method = cfg.get_quant_method(layer, "model.layers.3.mlp.experts")
        assert isinstance(method, IluFp8BlockScaledMoEMethod)

    # Explicit valid modes must bypass native shortcut and resolve via _select_compute().
    for mode, expected in (
        ("ixmm_w4a8_nn", ("ixmm_w4a8", "NN")),
        ("ixmm_fp4fp8", ("ixmm_fp4fp8", "fp4fp8")),
    ):
        _set_additional({"ilu_compute": {"moe": {"mode": mode}}})
        method = cfg.get_quant_method(layer, "model.layers.3.mlp.experts")
        assert isinstance(method, IluFp8MoEMethod)
        assert not isinstance(method, IluFp8BlockScaledMoEMethod)
        sel = method._select_compute()
        assert (sel.name, sel.layout) == expected

    # Invalid explicit mode must NOT silently fall into IluFp8BlockScaledMoEMethod.
    _set_additional({"ilu_compute": {"moe": {"mode": "not_a_real_mode"}}})
    method_bad = cfg.get_quant_method(layer, "model.layers.3.mlp.experts")
    assert isinstance(method_bad, IluFp8MoEMethod)
    assert not isinstance(method_bad, IluFp8BlockScaledMoEMethod)
    with pytest.raises(ValueError, match="Unsupported block-FP8 mode"):
        method_bad._select_compute()

    # Malformed ilu_compute schema fails immediately during config dispatch.
    _set_additional({"ilu_compute": {"moe": {"unknown_field": "x"}}})
    with pytest.raises(ValueError, match="Invalid ilu_compute.moe"):
        cfg.get_quant_method(layer, "model.layers.3.mlp.experts")
