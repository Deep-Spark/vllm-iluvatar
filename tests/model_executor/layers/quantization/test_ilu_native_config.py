# SPDX-License-Identifier: Apache-2.0
"""Dispatch policy for native BF16/FP16 checkpoints on ivcore11."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_iluvatar.config import ilu_compute
from vllm_iluvatar.model_executor.layers.quantization.backends.native.linear import (
    IluNativeW8A8Int8LinearMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
    IluNativeToW4A8MoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.configs import native as mod


def _vllm_config(**overrides):
    config = {
        "model_config": SimpleNamespace(quantization=None, dtype=torch.bfloat16),
        "quant_config": None,
        "additional_config": {},
        "load_config": SimpleNamespace(load_format="auto"),
    }
    config.update(overrides)
    return SimpleNamespace(**config)


@pytest.mark.parametrize(
    "claimed,overrides",
    [
        (True, {}),
        (
            True,
            {"model_config": SimpleNamespace(quantization=None, dtype=torch.float16)},
        ),
        # A checkpoint that declares its own quantization already has a Config.
        (
            False,
            {"model_config": SimpleNamespace(quantization="fp8", dtype=torch.bfloat16)},
        ),
        (False, {"quant_config": object()}),
        (
            False,
            {"model_config": SimpleNamespace(quantization=None, dtype=torch.float32)},
        ),
        # An explicit ilu_quant group owns the dispatch it selected.
        (False, {"additional_config": {"ilu_quant": {"enabled": True}}}),
        # Sharded state is written post-conversion; there is nothing to convert.
        (False, {"load_config": SimpleNamespace(load_format="sharded_state")}),
        (False, {"load_config": SimpleNamespace(load_format="runai_streamer_sharded")}),
        (False, {"model_config": None}),
    ],
)
def test_only_unquantized_half_precision_is_claimed(monkeypatch, claimed, overrides):
    monkeypatch.setattr(
        "vllm_iluvatar.ilu_util.arch.is_ivcore11", lambda: True, raising=False
    )
    config = mod.native_quant_config(_vllm_config(**overrides))
    assert isinstance(config, mod.IluNativeQuantConfig) is claimed


def test_other_architectures_keep_their_own_dispatch(monkeypatch):
    monkeypatch.setattr(
        "vllm_iluvatar.ilu_util.arch.is_ivcore11", lambda: False, raising=False
    )
    assert mod.native_quant_config(_vllm_config()) is None


def _with_compute(monkeypatch, linear=None, moe=None):
    monkeypatch.setattr(
        ilu_compute,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            additional_config={
                "ilu_compute": {"linear": linear or {}, "moe": moe or {}}
            }
        ),
    )


@pytest.mark.parametrize(
    "linear,prefix,dtype,expected",
    [
        (
            {},
            "model.layers.0.mlp.gate_proj",
            torch.bfloat16,
            IluNativeW8A8Int8LinearMethod,
        ),
        (
            {"native_backend": "original"},
            "model.layers.0.mlp.gate_proj",
            torch.bfloat16,
            UnquantizedLinearMethod,
        ),
        # Attention reads these two for grouped BMM instead of calling apply().
        (
            {},
            "model.layers.0.self_attn.kv_b_proj",
            torch.bfloat16,
            UnquantizedLinearMethod,
        ),
        ({}, "model.layers.0.self_attn.wo_a", torch.bfloat16, UnquantizedLinearMethod),
        ({}, "model.layers.0.mlp.gate_proj", torch.float32, UnquantizedLinearMethod),
    ],
)
def test_linear_dispatch(monkeypatch, linear, prefix, dtype, expected):
    _with_compute(monkeypatch, linear=linear)
    method = mod.IluNativeQuantConfig().get_quant_method(
        _layer(mod.LinearBase, dtype), prefix
    )
    assert type(method) is expected


def test_expert_dispatch_converts_by_default_and_opts_out(monkeypatch):
    _with_compute(monkeypatch)
    layer = _layer(mod.RoutedExperts, torch.bfloat16, moe_config=object())
    method = mod.IluNativeQuantConfig().get_quant_method(layer, "experts")
    assert isinstance(method, IluNativeToW4A8MoEMethod)
    assert (method.selection.name, method.selection.layout) == ("ixinfer_w4a8", "NN")

    _with_compute(monkeypatch, moe={"mode": "original"})
    layer = _layer(mod.RoutedExperts, torch.bfloat16, moe_config=object())
    # Returning None hands the layer back to the W16A16 OOT method, which then
    # has to reject a checkpoint that is not actually native.
    assert mod.IluNativeQuantConfig().get_quant_method(layer, "experts") is None
    assert layer._ilu_require_native_expert_weights is True


def test_expert_dispatch_rejects_non_native_weights(monkeypatch):
    _with_compute(monkeypatch)
    layer = _layer(mod.RoutedExperts, torch.float32, moe_config=object())
    with pytest.raises(ValueError, match="requires BF16/FP16"):
        mod.IluNativeQuantConfig().get_quant_method(layer, "experts")


def test_unrelated_layers_stay_unquantized(monkeypatch):
    _with_compute(monkeypatch)
    assert (
        mod.IluNativeQuantConfig().get_quant_method(SimpleNamespace(), "norm") is None
    )


def test_checkpoint_config_is_rejected():
    with pytest.raises(ValueError, match="no checkpoint quantization config"):
        mod.IluNativeQuantConfig.from_config({"quant_method": "fp8"})
    assert isinstance(
        mod.IluNativeQuantConfig.from_config({}), mod.IluNativeQuantConfig
    )


def _layer(cls, params_dtype, **attrs):
    """A bare layer of the right type; dispatch only reads these attributes."""
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.params_dtype = params_dtype
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


@pytest.fixture
def tower(monkeypatch):
    from vllm.model_executor.models.interfaces import SupportsMultiModal

    from vllm_iluvatar.ilu_patch.general_patches.quantization import patch_native_tower

    patch_native_tower.register()
    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        SimpleNamespace(rank_in_group=0, world_size=1),
    )
    installed = SupportsMultiModal._mark_tower_model
    patch_native_tower.register()
    assert SupportsMultiModal._mark_tower_model is installed
    _with_compute(monkeypatch, moe={"mode": "ixinfer_w4a8_nn_v2"})

    class Model(torch.nn.Module, SupportsMultiModal):
        pass

    cfg = _vllm_config(quant_config=mod.IluNativeQuantConfig())
    mm = SimpleNamespace(mm_encoder_only=False, get_limit_per_prompt=lambda _: 1)
    cfg.model_config.get_multimodal_config = lambda: mm
    return Model(), cfg


def _linear(config, dtype=torch.bfloat16):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    return ReplicatedLinear(
        128,
        128,
        params_dtype=dtype,
        quant_config=config,
        prefix="arbitrary.fc",
        disable_tp=True,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("modalities", ["image", "audio", "video", {"image", "video"}])
def test_native_tower_dispatch(tower, dtype, modalities):
    obj, cfg = tower
    quant = cfg.quant_config
    with obj._mark_tower_model(cfg, modalities):
        obj.encoder = _linear(quant, dtype)
        obj.projector = _linear(quant, dtype)
        assert isinstance(obj.encoder.quant_method, UnquantizedLinearMethod)
        assert isinstance(obj.projector.quant_method, UnquantizedLinearMethod)
        other = mod.IluNativeQuantConfig()
        assert isinstance(_linear(other).quant_method, IluNativeW8A8Int8LinearMethod)
    assert obj._tower_model_names == ["encoder", "projector"]
    assert isinstance(_linear(quant, dtype).quant_method, IluNativeW8A8Int8LinearMethod)


def test_native_composite_tower(tower):
    obj, cfg = tower

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = _linear(cfg.quant_config)

    class Encoder(Block):
        pass

    class Decoder(Block):
        pass

    class Projector(Block):
        pass

    with obj._mark_composite_model(
        cfg, language_targets=Decoder, tower_targets={"audio": (Encoder, Projector)}
    ):
        obj.encoder = Encoder()
        obj.decoder = Decoder()
        obj.projector = Projector()
    assert isinstance(obj.encoder.fc.quant_method, UnquantizedLinearMethod)
    assert isinstance(obj.projector.fc.quant_method, UnquantizedLinearMethod)
    assert isinstance(obj.decoder.fc.quant_method, IluNativeW8A8Int8LinearMethod)
    assert obj._language_model_names == ["decoder"]


def test_native_tower_scope_cleanup(tower):
    obj, cfg = tower
    quant = cfg.quant_config
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        obj._mark_tower_model(cfg, "audio"),
    ):
        with obj._mark_tower_model(cfg, "image"):
            assert isinstance(_linear(quant).quant_method, UnquantizedLinearMethod)
        visual = _layer(mod.RoutedExperts, torch.bfloat16, moe_config=object())
        assert quant.get_quant_method(visual, "experts") is None
        assert visual._ilu_require_native_expert_weights
        raise RuntimeError("interrupted")
    text = _layer(mod.RoutedExperts, torch.bfloat16, moe_config=object())
    assert isinstance(quant.get_quant_method(text, "experts"), IluNativeToW4A8MoEMethod)
    assert isinstance(_linear(quant).quant_method, IluNativeW8A8Int8LinearMethod)


def test_native_tower_disabled(tower):
    from vllm.model_executor.models.utils import StageMissingLayer

    obj, cfg = tower
    cfg.model_config.get_multimodal_config().get_limit_per_prompt = lambda _: 0
    with obj._mark_tower_model(cfg, "image"):
        obj.encoder = _linear(cfg.quant_config)
    assert isinstance(obj.encoder, StageMissingLayer)


def test_real_tower_projectors(tower, monkeypatch, default_vllm_config):
    from vllm.model_executor.models.glmasr import GlmAsrMultiModalProjector
    from vllm.models.minimax_m3.common import vision_tower
    from vllm.utils.torch_utils import set_default_torch_dtype

    obj, cfg = tower
    quant = cfg.quant_config
    monkeypatch.setattr(vision_tower, "is_vit_use_data_parallel", lambda: False)
    audio = SimpleNamespace(
        audio_config=SimpleNamespace(intermediate_size=128),
        text_config=SimpleNamespace(hidden_size=128),
        projector_hidden_act="gelu",
    )
    with set_default_torch_dtype(torch.bfloat16):
        with obj._mark_tower_model(cfg, "audio"):
            obj.audio = GlmAsrMultiModalProjector(audio, quant_config=quant)
        with obj._mark_tower_model(cfg, {"image", "video"}):
            obj.video = vision_tower.MiniMaxVLMultiModalProjector(
                128, 128, None, False, quant_config=quant
            )
    for projector in (obj.audio, obj.video):
        for linear in (projector.linear_1, projector.linear_2):
            assert isinstance(linear.quant_method, UnquantizedLinearMethod)
            assert linear.weight.dtype == torch.bfloat16


def test_unmarked_and_other_configs_keep_dispatch(tower):
    obj, cfg = tower
    config = cfg.quant_config
    cfg.quant_config = None
    with obj._mark_tower_model(cfg, "image"):
        obj.block = _linear(config)
        assert isinstance(obj.block.quant_method, IluNativeW8A8Int8LinearMethod)
    layer = _layer(mod.LinearBase, torch.bfloat16)
    method = config.get_quant_method(layer, "vision_tower.fc")
    assert isinstance(method, IluNativeW8A8Int8LinearMethod)
