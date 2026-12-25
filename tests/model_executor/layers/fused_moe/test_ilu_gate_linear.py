# SPDX-License-Identifier: Apache-2.0
"""Iluvatar GateLinear registration, architecture dispatch and dtype contracts."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from conftest import requires_cuda
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_iluvatar.model_executor.layers.fused_moe.router.ilu_gate_linear import (
    IluGateLinear,
)


class _CudaLikePlatform:
    def is_device_capability(self, capability: tuple[int, int]) -> bool:
        return capability == (9, 0)

    def is_device_capability_family(self, family: int) -> bool:
        return family == 100

    def is_cuda(self) -> bool:
        return True


def test_gate_linear_oot_registration_uses_upstream_class_name():
    assert issubclass(IluGateLinear, GateLinear)
    assert op_registry_oot["GateLinear"] is IluGateLinear


def test_gate_linear_router_package_is_auto_discovered():
    from vllm_iluvatar.ilu_register import _OOT_OP_PACKAGES

    assert "vllm_iluvatar.model_executor.layers.fused_moe.router" in _OOT_OP_PACKAGES


def _fake_community_gate_init(self, *args, **kwargs) -> None:
    torch.nn.Module.__init__(self)
    self.out_dtype = kwargs.get("out_dtype")
    self.weight = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float32))
    self._dsv3_max_batch = 16
    self.allow_specialized_router_gemm = True
    self.allow_dsv3_router_gemm = True
    self.allow_fp32_router_gemm = True
    self.allow_cublas_router_gemm = True


def test_gate_linear_keeps_community_dispatch_flags_after_init():
    with (
        patch(
            "vllm.model_executor.layers.fused_moe.router.gate_linear.current_platform",
            _CudaLikePlatform(),
        ),
        patch.object(GateLinear, "__init__", _fake_community_gate_init),
    ):
        gate = GateLinear(
            input_size=3072,
            output_size=256,
            bias=False,
            out_dtype=torch.float32,
            params_dtype=torch.float32,
        )

    assert isinstance(gate, IluGateLinear)
    assert gate.allow_specialized_router_gemm is True
    assert gate.allow_dsv3_router_gemm is True
    assert gate.allow_fp32_router_gemm is True
    assert gate.allow_cublas_router_gemm is True


def test_gate_linear_set_out_dtype_keeps_community_flag_behavior():
    with (
        patch(
            "vllm.model_executor.layers.fused_moe.router.gate_linear.current_platform",
            _CudaLikePlatform(),
        ),
        patch.object(GateLinear, "__init__", _fake_community_gate_init),
    ):
        gate = GateLinear(
            input_size=3072,
            output_size=256,
            bias=False,
            params_dtype=torch.bfloat16,
        )

    gate.set_out_dtype(torch.float32)

    assert isinstance(gate, IluGateLinear)
    assert gate.allow_specialized_router_gemm is True
    assert gate.allow_cublas_router_gemm is True


def test_gate_linear_fallback_calls_replicated_linear_directly():
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(torch.eye(2, dtype=torch.float32))
    gate.input_size = 2
    gate.output_size = 2
    gate.return_bias = True
    gate.out_dtype = None
    gate.allow_dsv3_router_gemm = False
    gate.allow_fp32_router_gemm = False
    gate.allow_cublas_router_gemm = False

    x = torch.tensor([[1.0, 2.0]])
    calls = []

    def fake_replicated_forward(self, input_):
        calls.append((self, input_))
        return "fallback-output", "fallback-bias"

    with (
        patch.object(
            GateLinear,
            "forward",
            side_effect=AssertionError("GateLinear.forward should not be re-entered"),
        ),
        patch.object(ReplicatedLinear, "forward", fake_replicated_forward),
    ):
        assert gate.forward(x) == ("fallback-output", "fallback-bias")

    assert calls == [(gate, x)]


@pytest.mark.parametrize("out_dtype", [None, torch.bfloat16])
def test_gate_linear_fallback_preserves_tensor_only_output(out_dtype):
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(torch.eye(2))
    gate.return_bias = False
    gate.out_dtype = out_dtype
    x = torch.arange(6, dtype=torch.float32).reshape(3, 2)

    with patch.object(ReplicatedLinear, "forward", lambda self, value: value):
        output = gate.forward(x)

    assert isinstance(output, torch.Tensor)
    torch.testing.assert_close(output, x.to(out_dtype or x.dtype))


def test_gate_linear_forward_casts_input_and_output_dtype_for_fallback():
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(torch.eye(2, dtype=torch.float32))
    gate.input_size = 2
    gate.output_size = 2
    gate.return_bias = True
    gate.out_dtype = torch.bfloat16
    x = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)

    def fake_replicated_forward(self, input_):
        assert self is gate
        assert input_.dtype == torch.float32
        return input_, None

    with patch.object(ReplicatedLinear, "forward", fake_replicated_forward):
        output, output_bias = gate.forward(x)

    assert output_bias is None
    assert output.dtype == torch.bfloat16


def test_glm_bf16_gate_keeps_small_batch_fast_path():
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(torch.ones(256, 6144, dtype=torch.bfloat16))
    gate.bias = None
    gate.skip_bias_add = False
    gate.return_bias = True
    gate.out_dtype = None
    gate.use_bf16_small_batch_gate = True
    x = torch.ones(2, 6144, dtype=torch.bfloat16)

    with patch.object(
        ReplicatedLinear,
        "forward",
        side_effect=AssertionError("GLM gate should use the BF16 fast path"),
    ):
        output, output_bias = gate.forward(x)

    assert output_bias is None
    assert output.shape == (2, 256)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, torch.full_like(output, 6144))


def test_bf16_gate_shape_does_not_opt_other_models_into_glm_fast_path():
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(torch.ones(256, 6144, dtype=torch.bfloat16))
    gate.bias = None
    gate.skip_bias_add = False
    gate.return_bias = True
    gate.out_dtype = None
    x = torch.ones(2, 6144, dtype=torch.bfloat16)
    expected = torch.full((2, 256), 7, dtype=torch.bfloat16)

    def fallback(self, input_):
        assert self is gate and input_ is x
        return expected, None

    with patch.object(ReplicatedLinear, "forward", fallback):
        output, output_bias = gate.forward(x)

    assert output is expected
    assert output_bias is None


@requires_cuda
@pytest.mark.parametrize(
    "m,arch,n,dtype,expected",
    [
        (1, "ivcore30", 128, torch.bfloat16, "native"),
        (8, "ivcore30", 128, torch.bfloat16, "native"),
        (32, "ivcore30", 128, torch.bfloat16, "native"),
        (33, "ivcore30", 128, torch.bfloat16, "fallback"),
        (96, "ivcore30", 128, torch.bfloat16, "fallback"),
        (127, "ivcore30", 128, torch.bfloat16, "fallback"),
        (128, "ivcore30", 128, torch.bfloat16, "mixed"),
        (2048, "ivcore30", 128, torch.bfloat16, "mixed"),
        (4096, "ivcore30", 128, torch.bfloat16, "mixed"),
        (4097, "ivcore30", 128, torch.bfloat16, "fallback"),
        (0, "ivcore11", 128, torch.bfloat16, "native"),
        (1, "ivcore11", 128, torch.bfloat16, "native"),
        (6, "ivcore11", 128, torch.bfloat16, "native"),
        (7, "ivcore11", 128, torch.bfloat16, "torch"),
        (8, "ivcore11", 128, torch.bfloat16, "torch"),
        (32, "ivcore11", 128, torch.bfloat16, "torch"),
        (33, "ivcore11", 128, torch.bfloat16, "fallback"),
        (128, "ivcore11", 128, torch.bfloat16, "fallback"),
        (2048, "ivcore11", 128, torch.bfloat16, "fallback"),
        (4096, "ivcore11", 128, torch.bfloat16, "fallback"),
        (8, "ivcore20", 128, torch.bfloat16, "fallback"),
        (2048, "ivcore20", 128, torch.bfloat16, "fallback"),
        (8, None, 128, torch.bfloat16, "fallback"),
        (8, "ivcore30", 64, torch.bfloat16, "fallback"),
        (8, "ivcore30", 128, torch.float32, "fallback"),
        (6, "ivcore11", 64, torch.bfloat16, "fallback"),
        (8, "ivcore11", 128, torch.float32, "fallback"),
    ],
)
def test_fp32_router_dispatch_preserves_weight_and_arch_contract(
    monkeypatch, m, arch, n, dtype, expected
):
    import ixformer.inference.functions as ops

    import vllm_iluvatar.model_executor.layers.fused_moe.router.ilu_gate_linear as mod

    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(
        torch.ones(n, 6144, device="cuda", dtype=torch.float32)
    )
    gate.bias = None
    gate.return_bias = True
    gate.out_dtype = torch.float32
    x = torch.zeros(m, 6144, device="cuda", dtype=dtype)
    calls = []
    monkeypatch.setattr(mod, "cuda_arch", lambda: arch)

    def router(input, weight, *, backend):
        assert input is x and weight is gate.weight
        assert backend in ("ixformer_native", "torch")
        calls.append("native" if backend == "ixformer_native" else "torch")
        return torch.zeros(m, n, device="cuda", dtype=torch.float32)

    def mixed(input, weight):
        assert input is x and weight is gate.weight
        calls.append("mixed")
        return torch.zeros(m, n, device="cuda", dtype=torch.float32)

    def fallback(self, input):
        assert input.dtype == torch.float32
        calls.append("fallback")
        return torch.zeros(m, n, device="cuda", dtype=torch.float32), None

    monkeypatch.setattr(ops, "router_gemm_bf16_fp32_fp32", router)
    monkeypatch.setattr(ops, "mixed_type_linear", mixed)
    monkeypatch.setattr(ReplicatedLinear, "forward", fallback)
    ptr = gate.weight.data_ptr()
    output, bias = gate.forward(x)
    assert calls == [expected] and bias is None
    assert output.shape == (m, n) and output.dtype == torch.float32
    assert gate.weight.data_ptr() == ptr and gate.weight.dtype == torch.float32


@pytest.mark.parametrize("arch", ["ivcore11", "ivcore30"])
def test_fp32_router_gate_default_isolated_across_arches(monkeypatch, arch):
    import vllm_iluvatar.model_executor.layers.fused_moe.router.ilu_gate_linear as mod

    monkeypatch.setenv("VLLM_ILU_FP32_ROUTER_GATE", "1")
    monkeypatch.setattr(mod, "cuda_arch", lambda: arch)
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(torch.ones(256, 2048, dtype=torch.bfloat16))
    gate.bias = None
    gate.skip_bias_add = False
    gate.return_bias = True
    gate.out_dtype = None
    x = torch.ones(2, 2048, dtype=torch.bfloat16)
    expected = torch.full((2, 256), 3.0, dtype=torch.bfloat16)

    with (
        patch(
            "torch.nn.functional.linear",
            side_effect=AssertionError("non-opted-in gate must not take FP32 path"),
        ),
        patch.object(ReplicatedLinear, "forward", return_value=(expected, None)) as fb,
    ):
        output, bias = gate.forward(x)

    fb.assert_called_once()
    assert output is expected and bias is None


@requires_cuda
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("out_dtype", [None, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("skip_bias_add", [False, True])
@pytest.mark.parametrize("return_bias", [False, True])
def test_fp32_router_gate_contract_matches_fp32_linear(
    in_dtype, weight_dtype, out_dtype, has_bias, skip_bias_add, return_bias
):
    torch.manual_seed(0)
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.use_fp32_router_gate = True
    gate.weight = torch.nn.Parameter(
        torch.randn(16, 32, device="cuda", dtype=weight_dtype)
    )
    gate.bias = (
        torch.nn.Parameter(torch.randn(16, device="cuda", dtype=weight_dtype))
        if has_bias
        else None
    )
    gate.skip_bias_add = skip_bias_add
    gate.return_bias = return_bias
    gate.out_dtype = out_dtype
    x = torch.randn(4, 32, device="cuda", dtype=in_dtype)

    ref_bias = None if (skip_bias_add or not has_bias) else gate.bias.float()
    ref_out = torch.nn.functional.linear(x.float(), gate.weight.float(), ref_bias)
    if out_dtype is not None and out_dtype != torch.float32:
        ref_out = ref_out.to(out_dtype)

    result = gate.forward(x)
    if return_bias:
        output, output_bias = result
        if skip_bias_add:
            assert output_bias is gate.bias
        else:
            assert output_bias is None
    else:
        output = result
    assert output.dtype == ref_out.dtype
    assert torch.equal(output, ref_out)


@requires_cuda
def test_fp32_router_gate_preserves_glm_priority():
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.use_bf16_small_batch_gate = True
    gate.use_fp32_router_gate = True
    gate.weight = torch.nn.Parameter(
        torch.ones(256, 6144, device="cuda", dtype=torch.bfloat16)
    )
    gate.bias = None
    gate.skip_bias_add = False
    gate.return_bias = True
    gate.out_dtype = None
    x = torch.ones(2, 6144, device="cuda", dtype=torch.bfloat16)

    output, output_bias = gate.forward(x)
    assert output.dtype == torch.bfloat16 and output_bias is None


def test_fp32_router_gate_cpu_falls_back_to_replicated_linear():
    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)
    gate.use_fp32_router_gate = True
    gate.weight = torch.nn.Parameter(torch.ones(4, 8, dtype=torch.bfloat16))
    gate.bias = None
    gate.skip_bias_add = False
    gate.return_bias = True
    gate.out_dtype = None
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    sentinel = torch.zeros(2, 4, dtype=torch.bfloat16)

    with patch.object(ReplicatedLinear, "forward", return_value=(sentinel, None)) as fb:
        output, bias = gate.forward(x)

    fb.assert_called_once()
    assert output is sentinel and bias is None


def test_moe_runner_fused_router_skip_is_scoped_to_opt_in_gate(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner import (
        IluMoERunner,
    )

    monkeypatch.setenv("VLLM_ILU_FUSED_ROUTER_GATE_TOPK", "1")
    monkeypatch.setenv("VLLM_ILU_FP32_ROUTER_GATE", "1")
    x = torch.ones(2, 32, dtype=torch.bfloat16)

    class _ProbeGate(torch.nn.Module):
        def __init__(self, opt_in: bool | None):
            super().__init__()
            if opt_in is not None:
                self.use_fp32_router_gate = opt_in
            self.bias_checked = False

        @property
        def bias(self):
            self.bias_checked = True
            return object()

    runner = object.__new__(IluMoERunner)
    torch.nn.Module.__init__(runner)
    runner._fse_fuse_gate = False
    runner.routed_experts = type("R", (), {"custom_routing_function": None})()

    q4_gate = _ProbeGate(opt_in=True)
    runner.gate = q4_gate
    assert runner._try_fused_router_gate_topk(x) is None
    assert q4_gate.bias_checked is False

    for opt_in in (None, False):
        default_gate = _ProbeGate(opt_in=opt_in)
        runner.gate = default_gate
        assert runner._try_fused_router_gate_topk(x) is None
        assert default_gate.bias_checked is True


@pytest.mark.parametrize(
    "arch,capturing,expect_ixfops",
    [
        ("ivcore30", True, True),
        ("ivcore30", False, False),
        ("ivcore11", True, False),
    ],
)
def test_bf16_small_batch_uses_ixfops_linear_during_cudagraph_capture(
    monkeypatch, arch, capturing, expect_ixfops
):
    import sys
    import types

    from vllm_iluvatar.model_executor.layers.fused_moe.router import (
        ilu_gate_linear as gate_mod,
    )

    gate = IluGateLinear.__new__(IluGateLinear)
    torch.nn.Module.__init__(gate)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    gate.use_bf16_small_batch_gate = True
    gate.weight = torch.nn.Parameter(
        torch.ones(256, 6144, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    )
    gate.bias = None
    gate.skip_bias_add = False
    gate.return_bias = True
    gate.out_dtype = torch.bfloat16

    x = torch.ones(4, 6144, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    calls = []

    fake_ixfops = types.SimpleNamespace(
        linear=lambda inp, w, b: (
            calls.append("ixfops"),
            torch.full((inp.shape[0], w.shape[0]), 7.0, dtype=torch.bfloat16),
        )[1]
    )
    fake_inf = types.ModuleType("ixformer.inference")
    fake_inf.functions = fake_ixfops
    fake_pkg = types.ModuleType("ixformer")
    fake_pkg.inference = fake_inf
    monkeypatch.setitem(sys.modules, "ixformer", fake_pkg)
    monkeypatch.setitem(sys.modules, "ixformer.inference", fake_inf)
    monkeypatch.setitem(sys.modules, "ixformer.inference.functions", fake_ixfops)
    monkeypatch.setattr(gate_mod, "cuda_arch", lambda: arch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(
        torch.nn.functional,
        "linear",
        lambda inp, w, b=None: (
            calls.append("torch"),
            torch.full((inp.shape[0], w.shape[0]), 3.0, dtype=torch.bfloat16),
        )[1],
    )

    out, bias = gate.forward(x)
    assert bias is None
    if expect_ixfops:
        assert calls == ["ixfops"]
        assert torch.all(out == 7.0)
    else:
        assert calls == ["torch"]
        assert torch.all(out == 3.0)


def test_ixmm_ll_try_fused_router_gate_topk_skips_fp32_router_gate(monkeypatch):
    import types

    from vllm_iluvatar.model_executor.layers.fused_moe import ilu_ixmm_ll_decode

    monkeypatch.setenv("VLLM_ILU_FUSED_ROUTER_GATE_TOPK", "1")
    called = []

    def _fail_router(*_args, **_kwargs):
        called.append(True)
        raise AssertionError(
            "fused router_gate_topk must not run when fp32 gate is set"
        )

    state = types.SimpleNamespace(
        runtime=types.SimpleNamespace(
            ops=types.SimpleNamespace(router_gate_topk=_fail_router),
            router_workspace=torch.empty(1),
            router_weights=torch.empty(1),
            router_ids=torch.empty(1, dtype=torch.int32),
        )
    )
    gate_mod = types.SimpleNamespace(use_fp32_router_gate=True)
    router = types.SimpleNamespace()
    hidden = torch.zeros((2, 4), dtype=torch.bfloat16)

    assert (
        ilu_ixmm_ll_decode.try_fused_router_gate_topk(
            state, hidden, gate_mod, router, None, None
        )
        is None
    )
    assert called == []
