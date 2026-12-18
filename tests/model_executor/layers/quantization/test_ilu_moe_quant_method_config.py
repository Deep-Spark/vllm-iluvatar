# SPDX-License-Identifier: Apache-2.0
"""Exercise quant_method through the public Config entry, including fallbacks."""

import importlib
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

from vllm_iluvatar.ilu_util import arch
from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
    IluMxfp4MoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.configs.deepseek.v4_fp8 import (
    IluDeepseekV4FP8Config,
)
from vllm_iluvatar.model_executor.layers.quantization.configs.deepseek.v41_fp8 import (
    IluDeepseekV41FP8Config,
)
from vllm_iluvatar.model_executor.layers.quantization.configs.fp8 import IluFp8Config

CONFIGS = [IluFp8Config, IluDeepseekV4FP8Config, IluDeepseekV41FP8Config]
PREFIX = "model.layers.1.ffn.experts"
FALLBACKS = [
    (IluFp8Config, "FP8"),
    (IluDeepseekV4FP8Config, "block-FP8"),
    (IluDeepseekV4FP8Config, "NVFP4"),
    (IluDeepseekV41FP8Config, "block-FP8"),
    (IluDeepseekV41FP8Config, "NVFP4"),
]


@contextmanager
def config_entry(config_cls, source, method, *, skipped=False, mode=None):
    """Use real checkpoint parsing and the active VllmConfig, without weights."""
    config = VllmConfig()
    hf = SimpleNamespace(
        expert_dtype="fp4" if source in ("MXFP4", "NVFP4") else "fp8",
        quantization_config={"moe_quant_algo": "NVFP4" if source == "NVFP4" else ""},
    )
    config.model_config = SimpleNamespace(hf_config=hf, hf_text_config=hf)
    options = {} if method is None else {"quant_method": method}
    if mode is not None:
        options["mode"] = mode
    config.additional_config = {"ilu_compute": {"moe": options}}
    checkpoint = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": (
            None
            if source == "FP8"
            else [32, 32]
            if config_cls is IluDeepseekV41FP8Config
            else [128, 128]
        ),
        "ignored_layers": [PREFIX] if skipped else [],
    }
    if config_cls is IluFp8Config and source == "MXFP4":
        checkpoint["store_dtype"] = "mxfp4"
    quant = config_cls.from_config(checkpoint)
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = SimpleNamespace(
        max_capture_size=1,
        intermediate_size_per_partition=256,
        hidden_dim=256,
        tp_size=1,
        is_lora_enabled=False,
        moe_backend="auto",
    )
    with set_current_vllm_config(config):
        yield quant, layer


def fallback_factory(monkeypatch, config_cls, source):
    # Mock only the final constructor: Config parsing, source dispatch and
    # validation must all run, including the community parent's branches.
    if source == "NVFP4":
        target = (
            "vllm.model_executor.layers.quantization.modelopt.ModelOptNvFp4FusedMoE"
        )
    elif config_cls is IluFp8Config and source == "block-FP8":
        target = "vllm_iluvatar.model_executor.layers.quantization.configs.fp8.IluFp8MoEMethod"
    else:
        # Ensure subclasses of Fp8MoEMethod are imported before monkeypatching
        # the base class; otherwise lazy import inside IluFp8Config binds a Mock.
        importlib.import_module(
            "vllm_iluvatar.model_executor.layers.quantization.backends.fp8.block_scaled_moe"
        )
        target = "vllm.model_executor.layers.quantization.fp8.Fp8MoEMethod"
    factory = Mock(return_value=object())
    monkeypatch.setattr(target, factory)
    return factory


@pytest.mark.parametrize("config_cls,source", FALLBACKS)
@pytest.mark.parametrize("method", ["humming", "mse", "mse_rescaled"])
def test_config_rejects_quant_method_before_fallback(
    monkeypatch, config_cls, source, method
):
    factory = fallback_factory(monkeypatch, config_cls, source)
    with (
        config_entry(config_cls, source, method) as (config, layer),
        pytest.raises(
            ValueError,
            match=f"quant_method={method!r} is not supported for {source}",
        ),
    ):
        config.get_quant_method(layer, PREFIX)
    factory.assert_not_called()


@pytest.mark.parametrize("config_cls,source", FALLBACKS)
@pytest.mark.parametrize("method", [None, "legacy"])
def test_config_preserves_legacy_fallback(monkeypatch, config_cls, source, method):
    factory = fallback_factory(monkeypatch, config_cls, source)
    with config_entry(config_cls, source, method) as (config, layer):
        assert config.get_quant_method(layer, PREFIX) is factory.return_value
    factory.assert_called_once()


@pytest.mark.parametrize("config_cls", CONFIGS)
@pytest.mark.parametrize("method", [None, "legacy", "humming", "mse", "mse_rescaled"])
@pytest.mark.parametrize(
    "mode,legacy_layout",
    [
        (None, None),
        ("ixinfer_w4a8_nn_v2", None),
        ("ixinfer_w4a8_tn_v2", None),
        ("ixmm_w4a8_nn", None),
        (None, "TN"),
    ],
)
def test_config_passes_quant_method_to_mxfp4(
    monkeypatch, config_cls, method, mode, legacy_layout
):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore11")
    monkeypatch.delenv("VLLM_ILU_MXFP4_MOE_BACKEND", raising=False)
    if legacy_layout is None:
        monkeypatch.delenv("VLLM_ILU_MOE_RUNTIME_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_MOE_RUNTIME_LAYOUT", legacy_layout)
    with config_entry(config_cls, "MXFP4", method, mode=mode) as (config, layer):
        selected = config.get_quant_method(layer, PREFIX)
    assert isinstance(selected, IluMxfp4MoEMethod)
    assert selected.quant_method == (method or "legacy")


@pytest.mark.parametrize("config_cls", CONFIGS)
@pytest.mark.parametrize("method", ["humming", "mse", "mse_rescaled"])
@pytest.mark.parametrize(
    "device_arch,mode",
    [
        ("ivcore30", None),
        ("ivcore11", "ixinfer_w4a8_nn_v1"),
    ],
)
def test_config_rejects_incompatible_format_before_method(
    monkeypatch, config_cls, method, device_arch, mode
):
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4 import mxfp4_moe

    monkeypatch.setattr(arch, "cuda_arch", lambda: device_arch)
    monkeypatch.delenv("VLLM_ILU_MXFP4_MOE_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_ILU_MOE_RUNTIME_LAYOUT", raising=False)
    factory = Mock()
    monkeypatch.setattr(mxfp4_moe, "IluMxfp4MoEMethod", factory)
    with (
        config_entry(config_cls, "MXFP4", method, mode=mode) as (config, layer),
        pytest.raises(
            ValueError,
            match="requires one of \\(ixinfer_w4a8_nn_v2, ixinfer_w4a8_tn_v2, ixmm_w4a8_nn\\)",
        ),
    ):
        config.get_quant_method(layer, PREFIX)
    factory.assert_not_called()


def test_fp8_config_rejects_nonserialized_checkpoint():
    # The pinned community FP8 Config rejects this at construction, before
    # the plugin can dispatch experts. Native online FP8 has a separate Config.
    with pytest.raises(ValueError, match="no longer supports online"):
        IluFp8Config(is_checkpoint_fp8_serialized=False)


@pytest.mark.parametrize("config_cls", CONFIGS)
@pytest.mark.parametrize("source", ["MXFP4", "block-FP8"])
def test_config_preserves_excluded_experts(monkeypatch, config_cls, source):
    module = (
        "vllm.model_executor.layers.quantization.fp8"
        if config_cls is IluFp8Config
        else "vllm.models.deepseek_v4.quant_config"
    )
    factory = Mock(return_value=object())
    monkeypatch.setattr(f"{module}.UnquantizedFusedMoEMethod", factory)
    with config_entry(config_cls, source, "mse", skipped=True) as (config, layer):
        assert config.get_quant_method(layer, PREFIX) is factory.return_value
    factory.assert_called_once_with(layer.moe_config)


@pytest.mark.parametrize("config_cls", CONFIGS)
def test_moe_quant_method_does_not_validate_linear_source(monkeypatch, config_cls):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    with config_entry(config_cls, "block-FP8", "mse", skipped=True) as (config, _):
        method = config.get_quant_method(object.__new__(LinearBase), PREFIX)
    assert isinstance(method, UnquantizedLinearMethod)


@pytest.mark.parametrize(
    "device_arch,mode,method",
    [
        ("ivcore30", "ixmm_w4a8_nn", "humming"),
        ("ivcore30", "ixmm_w4a8_nn", "mse"),
        ("ivcore11", None, "humming"),
        ("ivcore11", None, "mse"),
        ("ivcore11", "ixinfer_w4a8_tn_v2", "mse"),
        ("ivcore11", "ixmm_w4a8_nn", "mse"),
    ],
)
def test_fp8_config_accepts_block_fp8_w4a8_quant_methods(
    monkeypatch, device_arch, mode, method
):
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        IluFp8MoEMethod,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: device_arch)
    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "0")
    with config_entry(IluFp8Config, "block-FP8", method, mode=mode) as (config, layer):
        selected = config.get_quant_method(layer, PREFIX)
        assert isinstance(selected, IluFp8MoEMethod)
        selected._select_compute()
        assert selected.quant_method == method


@pytest.mark.parametrize(
    "device_arch,mode,method,native_fp8",
    [
        ("ivcore30", None, "mse", False),
        ("ivcore30", "ixmm_fp4fp8", "humming", False),
        ("ivcore30", "ixmm_w4a8_nn", "mse_rescaled", False),
        ("ivcore11", None, "mse_rescaled", False),
        ("ivcore30", None, "mse", True),
    ],
)
def test_fp8_config_rejects_incompatible_block_fp8_quant_method(
    monkeypatch, device_arch, mode, method, native_fp8
):
    monkeypatch.setattr(arch, "cuda_arch", lambda: device_arch)
    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "1" if native_fp8 else "0")
    factory = fallback_factory(monkeypatch, IluFp8Config, "block-FP8")
    with (
        config_entry(IluFp8Config, "block-FP8", method, mode=mode) as (config, layer),
        pytest.raises(ValueError, match="quant_method"),
    ):
        config.get_quant_method(layer, PREFIX)
    factory.assert_not_called()


def test_fp8_config_explicit_w4a8_mode_with_mse_overrides_native_fp8_env(monkeypatch):
    from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
        IluFp8MoEMethod,
    )

    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "1")
    with config_entry(IluFp8Config, "block-FP8", "mse", mode="ixmm_w4a8_nn") as (
        config,
        layer,
    ):
        selected = config.get_quant_method(layer, PREFIX)
        assert isinstance(selected, IluFp8MoEMethod)
        selected._select_compute()
        assert selected.selection.name == "ixmm_w4a8"
        assert selected.quant_method == "mse"


def test_fp8_config_rejects_removed_store_dtype_w4a8_nn():
    with pytest.raises(ValueError, match="w4a8_nn"):
        IluFp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "store_dtype": "w4a8_nn",
            }
        )


def test_fp8_config_ivcore30_mse_error_only_recommends_ixmm_w4a8_nn(monkeypatch):
    monkeypatch.setattr(arch, "cuda_arch", lambda: "ivcore30")
    monkeypatch.setenv("VLLM_ILU_FP8_MOE_NATIVE", "0")
    with (
        config_entry(IluFp8Config, "block-FP8", "mse") as (config, layer),
        pytest.raises(ValueError, match="requires ixmm_w4a8_nn") as exc_info,
    ):
        config.get_quant_method(layer, PREFIX)
    assert "ixinfer_w4a8_" not in str(exc_info.value)


def test_deepseek_v4_fp8_config_outside_vllm_config_does_not_crash():
    cfg = IluDeepseekV4FP8Config.from_config(
        {
            "quant_method": "deepseek_v4_fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    )
    layer = object.__new__(RoutedExperts)
    layer.moe_config = SimpleNamespace(max_capture_size=0, use_deepep_ht_kernels=False)
    method = cfg.get_quant_method(layer, "model.layers.3.mlp.experts")
    assert isinstance(method, IluMxfp4MoEMethod)
