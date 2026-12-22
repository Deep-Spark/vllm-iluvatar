# SPDX-License-Identifier: Apache-2.0
"""``load_mode`` bind / ``dummy_guard`` contracts."""

from __future__ import annotations

import pytest
import torch
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

from vllm_iluvatar.model_executor.layers.quantization.common import (
    load_mode,
    weight_utils,
)


@pytest.fixture
def unbound_load_mode():
    load_mode.reset_load_mode()
    yield
    load_mode.reset_load_mode()


def test_unbound_is_dummy_raises_without_config(unbound_load_mode, monkeypatch):
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: None)
    with pytest.raises(RuntimeError, match="load mode not bound"):
        load_mode.is_dummy()
    with pytest.raises(RuntimeError, match="load mode not bound"):
        weight_utils.is_dummy_load()


@pytest.mark.parametrize(
    "load_format,expected",
    [("dummy", True), ("auto", False)],
)
def test_unbound_falls_back_to_load_format(
    unbound_load_mode, monkeypatch, load_format, expected
):
    _bind_load_config(monkeypatch, load_format)
    warned = []
    monkeypatch.setattr(
        load_mode.logger,
        "warning_once",
        lambda msg, *a: warned.append(msg % a if a else msg),
    )
    assert load_mode.is_dummy() is expected
    assert warned and "falling back to load_config" in warned[0]


def test_bind_dummy_loader_is_dummy(unbound_load_mode):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    assert load_mode.is_dummy() is True
    assert weight_utils.is_dummy_load() is True


def test_sanitize_dummy_scale_fp16_stays_nonzero():
    scale = torch.tensor([0.0, -1.0], dtype=torch.float16)
    weight_utils.sanitize_dummy_scale(scale)
    assert torch.isfinite(scale).all()
    assert torch.all(scale > 0)


def test_bind_non_dummy_loader_is_real(unbound_load_mode):
    load_mode.bind_load_mode(object())
    assert load_mode.is_dummy() is False


def test_bind_rejects_conflicting_rebind(unbound_load_mode):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    with pytest.raises(RuntimeError, match="already bound"):
        load_mode.bind_load_mode(object())
    with pytest.raises(RuntimeError, match="restart to switch"):
        load_mode.bind_load_mode(object())


def test_bind_allows_same_format_second_loader(unbound_load_mode):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    assert load_mode.is_dummy() is True
    load_mode.reset_load_mode()
    load_mode.bind_load_mode(object())
    load_mode.bind_load_mode(object())
    assert load_mode.is_dummy() is False


def test_bound_mode_wins_over_reset(unbound_load_mode, monkeypatch):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    assert load_mode.is_dummy() is True
    load_mode.reset_load_mode()
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: None)
    with pytest.raises(RuntimeError, match="load mode not bound"):
        load_mode.is_dummy()


def test_dummy_guard_skips_check_and_sanitizes_scales(unbound_load_mode):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    scale = torch.tensor([float("nan"), -1.0, 0.5])
    called = []

    skipped = weight_utils.dummy_guard(lambda: called.append("check"), scale)

    assert skipped is True
    assert called == []
    assert torch.isfinite(scale).all()
    assert (scale > 0).all()


def test_alloc_for_load_dummy_is_zeros_and_neutral_scale(unbound_load_mode):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    weight = weight_utils.alloc_for_load((2, 4), torch.int8)
    scale_f = weight_utils.alloc_for_load((2, 1, 4), torch.float32, scale=True)
    scale_u8 = weight_utils.alloc_for_load((2, 4), torch.uint8, scale=True)
    assert torch.equal(weight, torch.zeros(2, 4, dtype=torch.int8))
    assert torch.equal(scale_f, torch.ones(2, 1, 4))
    assert torch.equal(scale_u8, torch.full((2, 4), 127, dtype=torch.uint8))


def test_neutralize_dummy_params_zeros_ints_and_neutral_scales(unbound_load_mode):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    layer = torch.nn.Module()
    layer.register_parameter(
        "qweight",
        torch.nn.Parameter(torch.empty(2, 3, dtype=torch.int32), requires_grad=False),
    )
    layer.register_parameter(
        "i8_weight_scale",
        torch.nn.Parameter(torch.empty(2, 3, dtype=torch.int32), requires_grad=False),
    )
    layer.register_parameter("scales", torch.nn.Parameter(torch.empty(2, 3)))
    layer.register_parameter(
        "weight_scale_u8",
        torch.nn.Parameter(torch.empty(2, 3, dtype=torch.uint8), requires_grad=False),
    )
    layer.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 3)))

    weight_utils.neutralize_dummy_params(layer)

    assert torch.equal(layer.qweight, torch.zeros(2, 3, dtype=torch.int32))
    assert torch.equal(layer.i8_weight_scale, torch.zeros(2, 3, dtype=torch.int32))
    assert torch.equal(layer.scales, torch.ones(2, 3))
    assert torch.equal(
        layer.weight_scale_u8, torch.full((2, 3), 127, dtype=torch.uint8)
    )
    assert torch.equal(layer.weight, torch.ones(2, 3))


def test_moe_scale_data_logs_when_dummy_scales_missing(unbound_load_mode, monkeypatch):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    logged = []
    monkeypatch.setattr(
        weight_utils.logger,
        "debug",
        lambda msg, *a: logged.append(msg % a if a else msg),
    )
    scales = weight_utils.moe_scale_data(torch.nn.Module())
    assert scales == (None, None)
    assert logged and "neither w13_weight_scale nor w2_weight_scale" in logged[0]


def test_require_reloadable_rejects_dummy(unbound_load_mode):
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    with pytest.raises(RuntimeError, match="one-shot"):
        load_mode.require_reloadable(where="update_weights")


def test_require_reloadable_allows_real_load(unbound_load_mode):
    load_mode.bind_load_mode(object())
    load_mode.require_reloadable(where="reload_weights")


def test_require_reloadable_unbound_without_config_raises(
    unbound_load_mode, monkeypatch
):
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: None)
    with pytest.raises(RuntimeError, match="load mode not bound"):
        load_mode.require_reloadable(where="reload_weights")


def test_dummy_guard_runs_check_on_real_load(unbound_load_mode):
    load_mode.bind_load_mode(object())
    scale = torch.tensor([float("nan")])
    called = []

    skipped = weight_utils.dummy_guard(lambda: called.append("check"), scale)

    assert skipped is False
    assert called == ["check"]
    assert torch.isnan(scale).all()


def _bind_load_config(monkeypatch, load_format, extra=None):
    import vllm.config

    cfg = type("Cfg", (), {})()
    cfg.load_config = type("Load", (), {})()
    cfg.load_config.load_format = load_format
    cfg.load_config.model_loader_extra_config = extra or {}
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)


@pytest.mark.parametrize(
    "load_format",
    ["auto", "safetensors", "pt", "npcache", "hf", "mistral", "dummy"],
)
def test_require_non_streaming_allows_whitelist(monkeypatch, load_format):
    _bind_load_config(monkeypatch, load_format)
    assert weight_utils.require_non_streaming_load(where="test") == load_format


@pytest.mark.parametrize(
    "load_format",
    [
        "runai_streamer",
        "sharded_state",
        "ipc_cache",
        "instanttensor",
        "tensorizer",
        "fastsafetensors",
    ],
)
def test_require_non_streaming_rejects_other_loaders(monkeypatch, load_format):
    _bind_load_config(monkeypatch, load_format)
    match = "fastsafetensors" if load_format == "fastsafetensors" else "non-streaming"
    with pytest.raises(ValueError, match=match):
        weight_utils.require_non_streaming_load(where="test")


@pytest.mark.parametrize(
    "load_format",
    ["auto", "safetensors", "pt", "hf", "mistral"],
)
def test_require_non_streaming_rejects_multithread(monkeypatch, load_format):
    _bind_load_config(monkeypatch, load_format, extra={"enable_multithread_load": True})
    with pytest.raises(ValueError, match="enable_multithread_load"):
        weight_utils.require_non_streaming_load(where="load-time FP4")


@pytest.mark.parametrize("load_format", ["npcache", "dummy"])
def test_require_non_streaming_allows_flag_when_iterator_stays_sequential(
    monkeypatch, load_format
):
    _bind_load_config(monkeypatch, load_format, extra={"enable_multithread_load": True})
    assert weight_utils.require_non_streaming_load(where="test") == load_format


def test_mark_dummy_scale_values_survives_dummy_fill(unbound_load_mode):
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight,
    )

    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(torch.zeros(2, 3), requires_grad=False)
    )
    weight_utils.mark_dummy_scale_values(layer)
    initialize_single_dummy_weight(layer.weight_scale)
    assert torch.equal(layer.weight_scale, torch.ones(2, 3))

    layer.register_buffer("weight_scale_buf", torch.zeros(2, 3))
    weight_utils.mark_dummy_scale_values(layer)
    initialize_single_dummy_weight(layer.weight_scale_buf)
    assert torch.equal(layer.weight_scale_buf, torch.ones(2, 3))
