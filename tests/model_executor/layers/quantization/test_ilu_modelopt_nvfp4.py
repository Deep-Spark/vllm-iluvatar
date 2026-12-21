# SPDX-License-Identifier: Apache-2.0
"""NVFP4 dispatch, host staging, local-expert coverage and activation contracts."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

import vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe as impl
import vllm_iluvatar.model_executor.layers.quantization.configs.mxfp8 as mixed
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeSelection,
)

# The conversion tests pin the ix30 target, which is selected on ivcore30; the
# method reaches it from any host because selection is an explicit field.
IX30 = MoEComputeSelection("ixmm_fp4fp8", "fp4fp8", "ivcore30")
_REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="dummy contract weights are allocated on the compute device",
)


def method(selection=IX30, **kwargs):
    m = impl.IluModelOptNvFp4MoEMethod(
        ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16),
        MagicMock(),
        **kwargs,
    )
    m.selection = selection
    return m


def weights():
    layer = torch.nn.Module()
    layer.num_experts = 2
    # What ``_compute_config`` reads: hidden 256, intermediate 256, 2 experts.
    layer.moe_config = SimpleNamespace(
        hidden_dim=256, intermediate_size_per_partition=256, ep_rank=0
    )
    layer.local_num_experts = layer.global_num_experts = 2
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    for name, shape, dtype in (
        ("w13_weight", (2, 512, 128), torch.uint8),
        ("w2_weight", (2, 256, 128), torch.uint8),
        ("w13_weight_scale", (2, 512, 16), torch.float8_e4m3fn),
        ("w2_weight_scale", (2, 256, 16), torch.float8_e4m3fn),
        ("w13_weight_scale_2", (2, 2), torch.float32),
        ("w2_weight_scale_2", (2,), torch.float32),
        ("w13_input_scale", (2, 2), torch.float32),
        ("w2_input_scale", (2,), torch.float32),
    ):
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.ones(shape).to(dtype),
                requires_grad=False,
            ),
        )
    return layer


@pytest.mark.parametrize("stage_on_cpu", [False, True])
def test_conversion_is_bounded_and_idempotent(monkeypatch, stage_on_cpu):
    calls = []

    def convert(w, s, g):
        calls.append(w.shape[0])
        e, n, k = w.shape
        return torch.full((e, k, n), 7, dtype=torch.uint8), torch.ones(
            e, k * 2 // 256, n
        )

    monkeypatch.setattr(impl, "preprocess_nvfp4_weight_for_ixmm", convert)
    layer = weights()
    m = method(stage_on_cpu=stage_on_cpu, expert_chunk_size=1)
    m.process_weights_after_loading(layer)
    assert calls == [1, 1, 1, 1]
    assert layer.w13_weight.shape == (2, 128, 512)
    assert layer.w2_weight_scale.shape == (2, 1, 256)
    assert torch.all(layer.w13_weight == 7)
    assert not hasattr(layer, "w13_weight_scale_2")
    assert ("w13_weight" in layer._buffers) is stage_on_cpu
    m.process_weights_after_loading(layer)
    assert len(calls) == 4


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_global_scales_fail_before_conversion(bad):
    layer = weights()
    layer.w13_weight_scale_2.data.fill_(bad)
    with pytest.raises(ValueError, match="global scales"):
        method().process_weights_after_loading(layer)


def test_gate_up_scales_must_match():
    layer = weights()
    layer.w13_weight_scale_2.data[:, 1] = 2
    with pytest.raises(ValueError, match="gate/up"):
        method().process_weights_after_loading(layer)


def test_an_activation_the_backend_cannot_run_fails_before_conversion():
    """The conversion target also decides which activations are runnable."""
    layer = weights()
    layer.activation = "gelu"
    with pytest.raises(ValueError, match="activation gelu"):
        method().process_weights_after_loading(layer)


def test_loader_tracks_only_successful_local_experts(monkeypatch):
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    m = method(stage_on_cpu=True, validate_checkpoint=True)
    m.moe.is_act_and_mul = True
    layer = torch.nn.Module()
    seen = []

    def loader(param, weight, name, *, shard_id, expert_id, return_success):
        seen.append((shard_id, expert_id, return_success))
        return expert_id in (5, 9)

    m.create_weights(layer, 2, 256, 256, torch.bfloat16, weight_loader=loader)
    assert layer.w13_weight.device.type == "cpu"
    checked = layer.w13_weight.weight_loader
    for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
        for shard in ("w1", "w2", "w3"):
            for expert in (5, 9, 10):
                assert checked(
                    layer.w13_weight,
                    None,
                    f"experts.{'w2' if shard == 'w2' else 'w13'}_{kind}",
                    shard,
                    expert,
                    return_success=True,
                ) is (expert != 10)
    m._validate_loaded_experts(layer)
    assert all(row[2] for row in seen)
    # A correct total count is insufficient if the wrong expert was loaded.
    layer._ilu_nvfp4_loaded[("w13_input_scale", "w3")] = {5, 10}
    with pytest.raises(ValueError, match="Incomplete"):
        m._validate_loaded_experts(layer)
    del layer._ilu_nvfp4_loaded[("w13_input_scale", "w3")]
    with pytest.raises(ValueError, match="Incomplete"):
        m._validate_loaded_experts(layer)


@_REQUIRES_CUDA
def test_dummy_load_skips_coverage_and_sanitizes_scales(monkeypatch):
    """``--load-format dummy`` allocates contract shapes in create_weights."""
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    calls = []

    def convert(w, s, g):
        calls.append(w.shape[0])
        e, n, k = w.shape
        return torch.full((e, k, n), 3, dtype=torch.uint8), torch.ones(
            e, k * 2 // 256, n
        )

    monkeypatch.setattr(impl, "preprocess_nvfp4_weight_for_ixmm", convert)
    layer = torch.nn.Module()
    layer.num_experts = 2
    layer.moe_config = SimpleNamespace(
        hidden_dim=256,
        intermediate_size_per_partition=256,
        intermediate_size_per_partition_unpadded=256,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = 2
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(stage_on_cpu=True, validate_checkpoint=True, expert_chunk_size=2)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=2,
            hidden_size=256,
            intermediate_size_per_partition=256,
            params_dtype=torch.bfloat16,
        )
    assert getattr(layer, "_ilu_dummy_contract", False)
    assert not hasattr(layer, "w13_weight_scale_2")
    # DummyModelLoader fills random bytes; plant non-finite scales to prove sanitize.
    layer.w13_weight_scale.data.fill_(float("nan"))
    layer.w2_weight_scale.data.fill_(-1.0)
    m._validate_loaded_experts(layer)  # must not raise
    m.process_weights_after_loading(layer)
    assert calls == []  # no unpack/convert under dummy
    assert layer.w13_weight.shape == (2, 128, 512)
    assert layer.w2_weight_scale.shape == (2, 1, 256)
    assert torch.isfinite(layer.w13_weight_scale.float()).all()
    assert layer.w13_weight.device.type == "cuda"
    assert m._compute is not None


@_REQUIRES_CUDA
def test_dummy_stage_on_cpu_stays_on_cuda_after_device_loading_context(monkeypatch):
    """``stage_on_cpu`` dummy must survive ``device_loading_context`` exit."""
    from vllm.model_executor.model_loader.utils import device_loading_context

    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    layer = torch.nn.Module()
    layer.num_experts = 2
    layer.moe_config = SimpleNamespace(
        hidden_dim=256,
        intermediate_size_per_partition=256,
        intermediate_size_per_partition_unpadded=256,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = 2
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(stage_on_cpu=True, validate_checkpoint=True, expert_chunk_size=2)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=2,
            hidden_size=256,
            intermediate_size_per_partition=256,
            params_dtype=torch.bfloat16,
        )
    assert layer.w13_weight.device.type == "cuda"
    with device_loading_context(
        layer, torch.device("cuda", torch.cuda.current_device())
    ):
        m.process_weights_after_loading(layer)
    assert layer.w13_weight.device.type == "cuda"
    assert layer.w13_weight_scale.device.type == "cuda"
    assert m._compute is not None


@_REQUIRES_CUDA
def test_dummy_ixinfer_w4a8_allocates_padded_contract_and_binds(monkeypatch):
    """ivcore11 dummy create must match the same pad ``_bind_compute`` validates."""
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    hidden, intermediate, experts = 256, 160, 2
    selection = select_moe_backend("ivcore11", name="ixinfer_w4a8", layout="NN")
    layer = torch.nn.Module()
    layer.num_experts = experts
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(selection=selection, stage_on_cpu=True)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
        )
    compute = m._compute_config(layer)
    spec = m._target_spec()
    for group, n, k in (
        ("w13", 2 * compute.intermediate, compute.w13_k),
        ("w2", compute.w2_n, compute.w2_k),
    ):
        weight_shape, scale_shape = spec.shapes(experts, n, k)
        assert tuple(getattr(layer, f"{group}_weight").shape) == weight_shape
        assert tuple(getattr(layer, f"{group}_weight_scale").shape) == scale_shape
    # Unpadded intermediate 160 pads to 256 on NN (K align 64, min 256).
    assert compute.intermediate == 256
    assert compute.w13_k == 256
    m.process_weights_after_loading(layer)
    assert m._compute is not None
    assert (
        tuple(layer.w13_weight.shape)
        == spec.shapes(experts, 2 * compute.intermediate, compute.w13_k)[0]
    )


@_REQUIRES_CUDA
def test_dummy_ixmm_w4a8_allocates_padded_contract(monkeypatch):
    """ivcore30 NVFP4 dummy create must allocate the W4A8 padded rectangle."""
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    hidden, intermediate, experts = 256, 160, 2
    selection = select_moe_backend("ivcore30", name="ixmm_w4a8", layout="NN")
    layer = torch.nn.Module()
    layer.num_experts = experts
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
        ep_size=1,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(selection=selection, stage_on_cpu=True)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
        )
    compute = m._compute_config(layer)
    spec = m._target_spec()
    assert compute.intermediate == 192
    for group, n, k in (
        ("w13", 2 * compute.intermediate, compute.w13_k),
        ("w2", compute.w2_n, compute.w2_k),
    ):
        weight_shape, scale_shape = spec.shapes(experts, n, k)
        assert tuple(getattr(layer, f"{group}_weight").shape) == weight_shape
        assert tuple(getattr(layer, f"{group}_weight_scale").shape) == scale_shape


@_REQUIRES_CUDA
def test_dummy_ixmm_fp4fp8_keeps_minimax_w13_n(monkeypatch):
    """Dummy MiniMax TP8 must allocate w13 N=768 and w2 K=512, not N=1024."""
    from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils

    monkeypatch.setattr(weight_utils, "is_dummy_load", lambda: True)
    hidden, intermediate, experts = 6144, 384, 2
    layer = torch.nn.Module()
    layer.num_experts = experts
    layer.moe_config = SimpleNamespace(
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        intermediate_size_per_partition_unpadded=intermediate,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = experts
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    m = method(stage_on_cpu=True)
    with torch.device("cuda"):
        m.create_weights(
            layer,
            num_experts=experts,
            hidden_size=hidden,
            intermediate_size_per_partition=intermediate,
            params_dtype=torch.bfloat16,
        )
    compute = m._compute_config(layer)
    spec = m._target_spec()
    assert compute.intermediate == 384
    assert compute.w2_k == 512
    assert tuple(layer.w13_weight.shape) == spec.shapes(experts, 768, hidden)[0]
    assert tuple(layer.w2_weight.shape) == spec.shapes(experts, hidden, 512)[0]
    m.process_weights_after_loading(layer)
    assert m._compute is not None
    assert m._compute.intermediate == 384


def test_nvfp4_ix30_rejects_runtime_projections_not_aligned_to_256(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_fp4fp8 import (
        IxMMFP4FP8Backend,
    )

    monkeypatch.setattr(
        IxMMFP4FP8Backend, "padded_config", classmethod(lambda cls, config: config)
    )
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(
        hidden_dim=256,
        intermediate_size_per_partition=224,
        intermediate_size_per_partition_unpadded=224,
        ep_rank=0,
    )
    layer.local_num_experts = layer.global_num_experts = 2
    layer.activation = "silu"
    layer.apply_router_weight_on_input = False
    with pytest.raises(ValueError, match="256-aligned runtime projections"):
        method()._compute_config(layer)


def test_swigluoai_needs_an_explicit_clamp():
    """It has no unclamped form, and ``requires_activation_limit`` is off."""
    layer = weights()
    layer.activation = "swigluoai_uninterleave"
    layer.swiglu_alpha, layer.swiglu_beta = 1.702, 1.0
    with pytest.raises(ValueError, match="clamp limit"):
        method().process_weights_after_loading(layer)


def test_mixed_config_dispatch_and_exclusions(monkeypatch):
    class Experts(torch.nn.Module):
        moe_config = MagicMock()

    monkeypatch.setattr(mixed, "RoutedExperts", Experts)
    fallback = object()
    monkeypatch.setattr(
        mixed.ModelOptMxFp8Config, "get_quant_method", lambda *args: fallback
    )
    cfg = mixed.IluMxFp8Config.from_config(
        dict(
            quant_method="mxfp8",
            moe_quant_algo="NVFP4",
            moe_quant_format="nvfp4-pack-quantized",
            group_size=16,
            ignored_layers=["ignored"],
        )
    )
    # One method on both architectures; the conversion target is its own
    # decision, so the config does not branch on the arch any more.
    selected = cfg.get_quant_method(Experts(), "experts")
    assert type(selected) is impl.IluModelOptNvFp4MoEMethod
    assert selected.stage_on_cpu and selected.validate_checkpoint
    assert cfg.get_quant_method(Experts(), "ignored") is fallback
    assert cfg.get_quant_method(torch.nn.Linear(2, 2), "dense") is fallback
    normal = mixed.IluMxFp8Config.from_config({"quant_method": "mxfp8"})
    assert normal.get_quant_method(Experts(), "experts") is fallback


@pytest.mark.parametrize(
    "field,value",
    [
        ("group_size", 32),
        ("moe_quant_format", "unknown"),
        ("moe_quant_algo", "NVFP4_typo"),
        ("moe_quant_algo", ""),
        ("moe_quant_algo", None),
    ],
)
def test_mixed_format_is_validated(field, value):
    cfg = dict(
        quant_method="mxfp8",
        moe_quant_algo="NVFP4",
        moe_quant_format="nvfp4-pack-quantized",
        group_size=16,
    )
    cfg[field] = value
    with pytest.raises(ValueError, match="checkpoint format|moe_quant_algo"):
        mixed.IluMxFp8Config.from_config(cfg)
