# SPDX-License-Identifier: Apache-2.0
"""CPU-only OOT-interface tests for the Iluvatar block-FP8 MoE config.

Pins the registration / routing contract of ``fp8.py`` without a GPU or the
ixmm backend:

* ``@register_quantization_config("fp8")`` shadows the community name and the
  class stays a ``Fp8Config`` subclass (so checkpoint detection / linear /
  attention branches are inherited).
* ``get_quant_method`` narrows to the *block-wise* routed-expert branch only:
  block-FP8 routed experts get ``IluFp8MoEMethod``; per-tensor FP8, skipped
  layers and everything non-MoE delegate to ``super()`` (plan §7 R1 -- do not
  shadow other fp8 models).
* ``IluFp8MoEMethod.__init__`` skips community ``select_fp8_moe_backend`` (the
  NVIDIA-only selection that lands off-NVIDIA on an unusable backend).

The ix30 numeric path (``preprocess_fp8_block_weight_for_ixmm`` +
``process_weights_after_loading`` + ``apply``) needs ixformer/ixmm and is
exercised on the remote GPU env, not here.
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest
import torch


def _install_fake_ixformer(monkeypatch) -> None:
    ixformer = types.ModuleType("ixformer")
    core = types.ModuleType("ixformer.core")
    config = types.SimpleNamespace(IXFORMER_USE_TORCH_OPS=False)
    inference = types.ModuleType("ixformer.inference")
    functions = types.ModuleType("ixformer.inference.functions")
    core.config = config
    ixformer.core = core
    ixformer.inference = inference
    inference.functions = functions
    functions.fp8_per_token_dynamic_scaled = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "ixformer", ixformer)
    monkeypatch.setitem(sys.modules, "ixformer.core", core)
    monkeypatch.setitem(sys.modules, "ixformer.core.config", config)
    monkeypatch.setitem(sys.modules, "ixformer.inference", inference)
    monkeypatch.setitem(sys.modules, "ixformer.inference.functions", functions)


def _load_ilu_fp8(monkeypatch):
    _install_fake_ixformer(monkeypatch)
    return importlib.import_module(
        "vllm_iluvatar.model_executor.layers.quantization.configs.fp8"
    )


def _load_linear_backend(monkeypatch):
    """The module the linear method resolves its community symbols in."""
    _install_fake_ixformer(monkeypatch)
    return importlib.import_module(
        "vllm_iluvatar.model_executor.layers.quantization.backends.fp8.linear"
    )


def _load_moe_backend(monkeypatch):
    """The module the MoE method resolves its community symbols in."""
    _install_fake_ixformer(monkeypatch)
    return importlib.import_module(
        "vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe"
    )


_BLOCK_CONFIG = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
}
_PER_TENSOR_CONFIG = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
}


class _DummyRoutedExperts:
    pass


def test_ilu_fp8_shadows_community_fp8_name(monkeypatch):
    mod = _load_ilu_fp8(monkeypatch)
    moe_mod = _load_moe_backend(monkeypatch)

    from vllm.model_executor.layers.quantization import (
        _CUSTOMIZED_METHOD_TO_QUANT_CONFIG,
    )
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    assert issubclass(mod.IluFp8Config, Fp8Config)
    assert issubclass(mod.IluFp8MoEMethod, moe_mod.Fp8MoEMethod)
    assert _CUSTOMIZED_METHOD_TO_QUANT_CONFIG["fp8"] is mod.IluFp8Config


def test_ilu_fp8_inherits_checkpoint_detection(monkeypatch):
    mod = _load_ilu_fp8(monkeypatch)

    config = mod.IluFp8Config.from_config(_BLOCK_CONFIG)

    assert isinstance(config, mod.IluFp8Config)
    assert config.is_checkpoint_fp8_serialized is True
    assert config.weight_block_size == [128, 128]
    assert config.get_name() == "fp8"


def test_get_quant_method_routes_block_routed_experts(monkeypatch, default_vllm_config):
    mod = _load_ilu_fp8(monkeypatch)

    sentinel = object()
    monkeypatch.setattr(mod, "RoutedExperts", _DummyRoutedExperts)
    monkeypatch.setattr(mod, "is_layer_skipped", lambda **kwargs: False)
    monkeypatch.setattr(mod, "IluFp8MoEMethod", lambda config, layer: sentinel)

    config = mod.IluFp8Config.from_config(_BLOCK_CONFIG)
    method = config.get_quant_method(
        _DummyRoutedExperts(), "model.layers.3.mlp.experts"
    )

    assert method is sentinel


def test_get_quant_method_delegates_per_tensor_fp8(monkeypatch, default_vllm_config):
    """Per-tensor FP8 (no ``weight_block_size``) must not hit our branch."""
    mod = _load_ilu_fp8(monkeypatch)

    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    sentinel = object()
    monkeypatch.setattr(mod, "RoutedExperts", _DummyRoutedExperts)
    monkeypatch.setattr(
        Fp8Config, "get_quant_method", lambda self, layer, prefix: sentinel
    )
    monkeypatch.setattr(
        mod,
        "IluFp8MoEMethod",
        lambda *a, **k: pytest.fail("per-tensor FP8 must delegate to super()"),
    )

    config = mod.IluFp8Config.from_config(_PER_TENSOR_CONFIG)
    method = config.get_quant_method(
        _DummyRoutedExperts(), "model.layers.3.mlp.experts"
    )

    assert method is sentinel


def test_get_quant_method_delegates_skipped_layer(monkeypatch):
    """A skipped (``modules_to_not_convert``) expert must delegate to super()."""
    mod = _load_ilu_fp8(monkeypatch)

    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    sentinel = object()
    monkeypatch.setattr(mod, "RoutedExperts", _DummyRoutedExperts)
    monkeypatch.setattr(mod, "is_layer_skipped", lambda **kwargs: True)
    monkeypatch.setattr(
        Fp8Config, "get_quant_method", lambda self, layer, prefix: sentinel
    )
    monkeypatch.setattr(
        mod,
        "IluFp8MoEMethod",
        lambda *a, **k: pytest.fail("skipped layer must delegate to super()"),
    )

    config = mod.IluFp8Config.from_config(_BLOCK_CONFIG)
    method = config.get_quant_method(
        _DummyRoutedExperts(), "model.layers.3.mlp.experts"
    )

    assert method is sentinel


def test_method_init_skips_backend_selection(monkeypatch):
    """``IluFp8MoEMethod.__init__`` must not call ``select_fp8_moe_backend``."""
    mod = _load_ilu_fp8(monkeypatch)
    moe_mod = _load_moe_backend(monkeypatch)

    import vllm.model_executor.layers.quantization.fp8 as community_fp8

    def _boom(*args, **kwargs):
        raise RuntimeError("select_fp8_moe_backend must not be called on Iluvatar")

    # If the parent __init__ ran, this raises; a clean construct proves the skip.
    monkeypatch.setattr(community_fp8, "select_fp8_moe_backend", _boom)
    # Decouple from the heavy base initialiser (env / distributed state).
    monkeypatch.setattr(
        moe_mod.FusedMoEMethodBase,
        "__init__",
        lambda self, moe_config: setattr(self, "moe", moe_config),
    )

    config = mod.IluFp8Config.from_config(_BLOCK_CONFIG)
    layer = types.SimpleNamespace(
        moe_config=types.SimpleNamespace(
            intermediate_size_per_partition=256,
            hidden_dim=256,
            tp_size=1,
            moe_backend="auto",
        )
    )
    method = mod.IluFp8MoEMethod(config, layer)

    assert method.fp8_backend is None
    assert method.moe_kernel is None
    assert method.block_quant is True
    assert method.weight_scale_name == "weight_scale_inv"
    assert method.is_monolithic is False
    assert method.supports_eplb is False
    assert not hasattr(method, "experts_cls")


def _linear_method(mod, *, block: bool) -> object:
    method = object.__new__(mod.IluFp8LinearMethod)
    method.block_quant = block
    method.int8_scheme = None  # Exercise the retained FP8 execution path.
    method.gemm_format = "TN"
    return method


def test_block_linear_create_weights_keeps_scale_inv(monkeypatch):
    """Official block-FP8 must not overlay a channel ``weight_scale``."""
    mod = _load_linear_backend(monkeypatch)
    method = _linear_method(mod, block=True)

    def _super_create(self, layer, *args, **kwargs):
        layer.register_parameter(
            "weight",
            torch.nn.Parameter(torch.empty(128, 128), requires_grad=False),
        )
        layer.register_parameter(
            "weight_scale_inv",
            torch.nn.Parameter(torch.empty(1, 1), requires_grad=False),
        )

    monkeypatch.setattr(mod.Fp8LinearMethod, "create_weights", _super_create)
    layer = torch.nn.Module()
    method.create_weights(layer, 128, [128], 128, 128, torch.bfloat16)

    names = dict(layer.named_parameters())
    assert "weight_scale_inv" in names
    assert "weight_scale" not in names
    assert not hasattr(layer, "_can_use_gemm")


def test_block_linear_process_and_apply_delegate_to_parent(monkeypatch):
    mod = _load_linear_backend(monkeypatch)
    method = _linear_method(mod, block=True)
    called = {}
    monkeypatch.setattr(
        mod.Fp8LinearMethod,
        "process_weights_after_loading",
        lambda self, layer: called.setdefault("proc", True),
    )
    monkeypatch.setattr(
        mod.Fp8LinearMethod,
        "apply",
        lambda self, layer, x, bias=None: called.setdefault("apply", x),
    )
    layer = torch.nn.Module()
    x = torch.ones(2, 4)

    method.process_weights_after_loading(layer)
    out = method.apply(layer, x)

    assert called["proc"] is True
    assert called["apply"] is x
    assert out is x


def test_per_tensor_linear_create_weights_still_overlays_channel_scale(monkeypatch):
    mod = _load_linear_backend(monkeypatch)
    method = _linear_method(mod, block=False)
    dummy = torch.nn.Parameter(torch.ones(64, 1), requires_grad=False)
    monkeypatch.setattr(mod, "create_fp8_scale_parameter", lambda *a, **k: dummy)

    def _super_create(self, layer, *args, **kwargs):
        layer.register_parameter(
            "weight",
            torch.nn.Parameter(torch.empty(64, 128), requires_grad=False),
        )
        layer.register_parameter(
            "weight_scale",
            torch.nn.Parameter(torch.ones(1), requires_grad=False),
        )

    monkeypatch.setattr(mod.Fp8LinearMethod, "create_weights", _super_create)
    layer = torch.nn.Module()
    method.create_weights(layer, 128, [64], 128, 64, torch.bfloat16)

    names = dict(layer.named_parameters())
    assert names["weight_scale"] is dummy
    assert "weight_scale_inv" not in names
    assert layer._can_use_gemm is True


def test_preprocess_pads_k_to_ixmm_group_boundary(monkeypatch):
    mod = _load_moe_backend(monkeypatch)

    captured = {}

    def _quantize_fp4(x):
        captured["normalized"] = x
        return torch.zeros_like(x, dtype=torch.uint8)

    fake_gemm = types.SimpleNamespace(
        _quantize_fp4=_quantize_fp4,
        _pack_nibbles_ix30=lambda x: x[:, ::2, :],
        preprocess_group_scale_for_running_acc=lambda x: x,
    )
    # ixformer 3817cf75: fp4 gemm 从 functions.fp4.gemm 移到
    # functions.ops.gemm.fp4.gemm（fp8_moe.py 按新路径懒加载）。
    fp4_module = types.ModuleType("ixformer.inference.functions.ops.gemm.fp4")
    gemm_module = types.ModuleType("ixformer.inference.functions.ops.gemm.fp4.gemm")
    gemm_module.gemm = fake_gemm
    monkeypatch.setitem(
        sys.modules, "ixformer.inference.functions.ops.gemm.fp4", fp4_module
    )
    monkeypatch.setitem(
        sys.modules, "ixformer.inference.functions.ops.gemm.fp4.gemm", gemm_module
    )

    weight = torch.ones((1, 2, 640), dtype=torch.float32)
    scale_inv = torch.ones((1, 1, 5), dtype=torch.float32)
    ixmm_weight, ixmm_scale = mod.preprocess_fp8_block_weight_for_ixmm(
        weight, scale_inv, (128, 128), allow_k_padding=True
    )

    assert ixmm_weight.shape == (1, 384, 2)
    assert ixmm_scale.shape == (1, 3, 2)
    assert captured["normalized"].shape == (1, 768, 2)
    assert torch.count_nonzero(captured["normalized"][:, 640:, :]) == 0


@pytest.mark.parametrize("limit", [3.0, 10.0])
def test_layer_limit_reaches_compute_contract(monkeypatch, limit):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeSelection,
    )

    mod = _load_moe_backend(monkeypatch)
    method = object.__new__(mod.IluFp8MoEMethod)
    method.selection = MoEComputeSelection("ixinfer_w4a8", "TN", "ivcore11")
    layer = types.SimpleNamespace(
        moe_config=types.SimpleNamespace(
            hidden_dim=256,
            intermediate_size_per_partition=128,
            intermediate_size_per_partition_unpadded=None,
            ep_rank=0,
        ),
        local_num_experts=2,
        global_num_experts=2,
        activation="swiglustep",
        swiglu_limit=limit,
        apply_router_weight_on_input=False,
    )
    config = method._compute_config(layer)
    assert config.activation == "swiglustep"
    assert config.limit == limit
    assert config.intermediate == 128
    assert config.w2_k == 128


def test_silu_limit_reaches_compute_contract(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeSelection,
    )

    mod = _load_moe_backend(monkeypatch)
    method = object.__new__(mod.IluFp8MoEMethod)
    method.selection = MoEComputeSelection("ixinfer_w4a8", "TN", "ivcore11")
    layer = types.SimpleNamespace(
        moe_config=types.SimpleNamespace(
            hidden_dim=256,
            intermediate_size_per_partition=128,
            intermediate_size_per_partition_unpadded=None,
            ep_rank=0,
        ),
        local_num_experts=2,
        global_num_experts=2,
        activation="silu",
        swiglu_limit=10.0,
        apply_router_weight_on_input=False,
    )
    config = method._compute_config(layer)
    assert config.activation == "silu"
    assert config.limit == 10.0


def test_activation_prequant_thread_local_and_contiguous_bf16_guards():
    import threading

    from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
        _lookup_activation_prequant,
        clear_activation_prequant,
        register_activation_prequant,
    )

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    qx = torch.zeros(4, 64, dtype=torch.float8_e4m3fn)
    sx = torch.ones(4, dtype=torch.float32)

    try:
        register_activation_prequant(x, qx, sx)
        assert _lookup_activation_prequant(x) == (qx, sx)
        # Non-contiguous or non-bf16 views sharing data_ptr must miss.
        assert _lookup_activation_prequant(torch.as_strided(x, (4, 64), (1, 4))) is None
        assert _lookup_activation_prequant(x.view(torch.float16)[:, :64]) is None

        other_thread_hit = []
        t = threading.Thread(
            target=lambda: other_thread_hit.append(_lookup_activation_prequant(x))
        )
        t.start()
        t.join()
        assert other_thread_hit == [None]
    finally:
        clear_activation_prequant()


@pytest.mark.parametrize(
    "capacity, expert_tokens, logical_experts, hidden_size, topk, mode",
    [
        (1, 1, 16, 512, 2, 1),
        (32, 16, 256, 3072, 6, 1),
        (64, 64, 160, 2048, 4, 1),
        (64, 64, 288, 4096, 8, 1),
        (65, 65, 160, 2048, 4, 0),
        (256, 32, 160, 2048, 4, 0),
    ],
)
def test_batched_f4f8_gemv_requires_bounded_expert_rows(
    monkeypatch,
    capacity,
    expert_tokens,
    logical_experts,
    hidden_size,
    topk,
    mode,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import (
        batch_experts,
    )

    moe_config = SimpleNamespace(
        num_experts=logical_experts,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )
    quant_config = SimpleNamespace(
        w1_scale=None,
        w2_scale=None,
        gemm1_clamp_limit=None,
        gemm1_alpha=None,
        gemm1_beta=None,
    )
    experts = batch_experts.IluMoEBatchedExpertsFp8(
        moe_config, quant_config, max_num_tokens=capacity, num_dispatchers=4
    )
    experts._scratch_cache = {}
    ops = Mock()
    ops.moe_group_gemv_swiglu_quant_fp8.return_value = (
        torch.empty(capacity, 256, dtype=torch.float8_e4m3fn),
        torch.ones(capacity),
    )
    monkeypatch.setattr(batch_experts, "ixff", ops)

    output = torch.empty(1, capacity, hidden_size, dtype=torch.bfloat16)
    experts.apply(
        output=output,
        hidden_states=torch.empty_like(output, dtype=torch.float8_e4m3fn),
        w1=torch.empty(1, hidden_size // 2, 512, dtype=torch.uint8),
        w2=torch.empty(1, 128, hidden_size, dtype=torch.uint8),
        topk_weights=torch.ones(32, topk),
        topk_ids=torch.arange(topk, dtype=torch.int32).expand(32, topk),
        activation=MoEActivation.SILU,
        global_num_experts=logical_experts,
        expert_map=None,
        a1q_scale=torch.ones(1, capacity),
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=torch.empty(0),
        expert_tokens_meta=mk.ExpertTokensMetadata(
            expert_num_tokens=torch.tensor([expert_tokens], dtype=torch.int32),
            expert_num_tokens_cpu=None,
        ),
    )

    assert [call.kwargs["mode"] for call in ops.group_gemm_fp4.call_args_list] == [
        mode,
        mode,
    ]


def test_supports_prequantized_input_rejects_w4a8_nn_v1_before_weight_load(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEComputeSelection,
    )
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import (
        fp8_moe as fp8_moe_mod,
    )

    method = object.__new__(fp8_moe_mod.IluFp8MoEMethod)
    method._compute = None

    # v1 NN backend has pack_version == 1 -> must return False before load too.
    monkeypatch.setattr(
        method,
        "_select_compute",
        lambda: MoEComputeSelection(
            name="ixinfer_w4a8_nn_v1", layout="NN", arch="ivcore11"
        ),
    )
    assert method.supports_prequantized_input is False

    # v2 TN backend has pack_version == 2 -> returns True before load.
    monkeypatch.setattr(
        method,
        "_select_compute",
        lambda: MoEComputeSelection(name="ixinfer_w4a8", layout="TN", arch="ivcore11"),
    )
    assert method.supports_prequantized_input is True
