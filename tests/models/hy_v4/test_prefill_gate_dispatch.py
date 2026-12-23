# SPDX-License-Identifier: Apache-2.0
"""Only dynamic symmetric W8A8 may consume fused gate/quant activations."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)

from tests.conftest import requires_cuda
from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.model_executor.layers.quantization.backends.native.linear import (
    IluNativeW8A8Int8LinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.common.w8a8_linear import (
    IluW8A8OnlineLinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes.ilu_compressed_tensors_w8a8_int8 import (
    IluCompressedTensorsW8A8Int8,
)
from vllm_iluvatar.models.hy_v4.attention import (
    HYV4MLAAttention,
    _configure_prefill_projection,
)


def _projection(*, static=False, symmetric=True):
    scheme = object.__new__(IluCompressedTensorsW8A8Int8)
    scheme.is_static_input_scheme = static
    scheme.input_symmetric = symmetric
    layer = torch.nn.Module()
    layer.quant_method = object.__new__(CompressedTensorsLinearMethod)
    layer.scheme = scheme
    layer.input_is_parallel = True
    layer.tp_size = 1
    return layer


@pytest.mark.parametrize(
    "enabled,static,symmetric,expected",
    [
        (True, False, True, True),
        (False, False, True, False),
        (True, True, True, False),
        (True, False, False, False),
    ],
)
@requires_cuda
def test_quantization_contract(monkeypatch, enabled, static, symmetric, expected):
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSED_GATE_INT8", str(int(enabled)))
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    attention = SimpleNamespace(o_proj=_projection(static=static, symmetric=symmetric))
    x = torch.empty(65, 16384, dtype=torch.bfloat16, device="cuda")
    choose = HYV4MLAAttention._can_fuse_output_quant
    assert choose(attention, x, x) is expected
    assert not choose(attention, x[:64], x[:64])
    assert not choose(attention, x[:, ::2], x[:, ::2])
    assert not choose(attention, x.float(), x.float())
    with monkeypatch.context() as cq:
        cq.setattr(arch, "cuda_arch", lambda: "ivcore30")
        assert not choose(attention, x, x)
    attention.o_proj.quant_method = None
    assert not choose(attention, x, x)


@requires_cuda
def test_lora_keeps_unquantized_gate_input(monkeypatch):
    from vllm.lora.layers.row_parallel_linear import RowParallelLinearWithLoRA

    monkeypatch.setenv("VLLM_ILU_HYV4_FUSED_GATE_INT8", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    layer = RowParallelLinearWithLoRA.__new__(RowParallelLinearWithLoRA)
    torch.nn.Module.__init__(layer)
    layer.base_layer = _projection()
    x = torch.empty(65, 16384, dtype=torch.bfloat16, device="cuda")
    choose = HYV4MLAAttention._can_fuse_output_quant
    assert choose(SimpleNamespace(o_proj=layer.base_layer), x, x)
    assert not choose(SimpleNamespace(o_proj=layer), x, x)


@requires_cuda
def test_missing_or_unsupported_layer_scheme(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_HYV4_FUSED_GATE_INT8", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    method = object.__new__(CompressedTensorsLinearMethod)
    attention = SimpleNamespace(
        o_proj=SimpleNamespace(quant_method=method, input_is_parallel=True, tp_size=1)
    )
    x = torch.empty(65, 16384, dtype=torch.bfloat16, device="cuda")
    choose = HYV4MLAAttention._can_fuse_output_quant
    assert not choose(attention, x, x)
    attention.o_proj.scheme = object()
    assert not choose(attention, x, x)


@pytest.mark.parametrize("shape", [(16384, 2048), (6144, 16384)])
@pytest.mark.parametrize("method_kind", ["native", "online", "mixed"])
def test_online_projection_layout_and_gate(monkeypatch, shape, method_kind):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setenv("VLLM_ILU_HYV4_FUSED_GATE_INT8", "1")
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    n, k = shape
    layer = torch.nn.Module()
    layer.input_is_parallel = True
    layer.tp_size = 1
    if method_kind == "native":
        method = IluNativeW8A8Int8LinearMethod()
    else:
        method = IluW8A8OnlineLinearMethod(
            UnquantizedLinearMethod(),
            quantized_rows=n // 2 if method_kind == "mixed" else None,
        )
    layer.quant_method = method
    with torch.device("meta"):
        method.create_weights(layer, k, [n], k, n, torch.bfloat16, weight_loader=None)

    _configure_prefill_projection(layer, shape)
    assert method.scheme.format_override == (None if method_kind == "mixed" else "TN")
    if k == 16384:
        # Method-only W8A8 reshapes a BF16 input before dispatching to its backend.
        with FakeTensorMode():
            x = torch.empty(65, k, dtype=torch.bfloat16, device="cuda")
            attn = SimpleNamespace(o_proj=layer)
            choose = HYV4MLAAttention._can_fuse_output_quant
            assert choose(attn, x, x) is (method_kind == "native")
            if method_kind == "online":
                # Exposing the backend cannot make a tensor-only wrapper accept tuples.
                layer.scheme = method.scheme
                assert not choose(attn, x, x)
            layer.input_is_parallel = False
            assert not choose(attn, x, x)


@pytest.mark.parametrize("shape", [(16384, 2048), (6144, 16384)])
def test_projection_layout_is_local(monkeypatch, shape):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")

    def scheme():
        return IluCompressedTensorsW8A8Int8(
            "channel",
            False,
            True,
            {"mixed_strategy": "CHANNEL", "gemm_format": "TN", "gemm_mode": "PERF"},
        )

    layer = _projection()
    layer.weight = torch.empty(shape, device="meta", dtype=torch.int8)
    original = scheme()
    for attr, value in [
        ("arch", "ivcore30"),
        ("perf_mode", "NORMAL"),
        ("format_override", "NN"),
        ("is_static_input_scheme", True),
        ("input_symmetric", False),
    ]:
        layer.scheme = scheme()
        setattr(layer.scheme, attr, value)
        previous = layer.scheme.format_override
        _configure_prefill_projection(layer, shape)
        assert layer.scheme.format_override == previous
    layer.scheme = scheme()
    layer.tp_size = 2
    _configure_prefill_projection(layer, shape)
    assert layer.scheme.format_override is None
    layer.tp_size = 1
    _configure_prefill_projection(layer, (4096, 8192))
    assert layer.scheme.format_override is None
    _configure_prefill_projection(layer, shape)
    assert layer.scheme._choose_format(*shape) == "TN"
    assert original._choose_format(*shape) == "NN"
