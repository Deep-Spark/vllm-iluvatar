# SPDX-License-Identifier: Apache-2.0
"""``DummySideTablesMixin`` dummy / real / missing-layout contracts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

from vllm_iluvatar.model_executor.layers.quantization.common import load_mode
from vllm_iluvatar.models.common.dummy_side_tables import DummySideTablesMixin


class _Engram:
    def __init__(self) -> None:
        self.installed = False

    def ensure_dummy_storage(self) -> None:
        self.installed = True


class _DeepSeekLike(DummySideTablesMixin):
    def __init__(self, engram: _Engram) -> None:
        self.model = SimpleNamespace(
            engram_layer_ids=[0],
            _engram_layers=lambda: [engram],
        )


class _Bare(DummySideTablesMixin):
    pass


def test_dummy_installs_side_tables():
    load_mode.reset_load_mode()
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    engram = _Engram()
    _DeepSeekLike(engram).process_weights_after_loading()
    assert engram.installed is True


def test_real_load_skips_dummy_install():
    load_mode.bind_load_mode(object())
    engram = _Engram()
    _DeepSeekLike(engram).process_weights_after_loading()
    assert engram.installed is False


def test_default_install_requires_model_layout():
    load_mode.reset_load_mode()
    load_mode.bind_load_mode(DummyModelLoader(LoadConfig(load_format="dummy")))
    with pytest.raises(NotImplementedError, match="install_dummy_side_tables"):
        _Bare().process_weights_after_loading()


def test_mixin_chains_parent_process_weights():
    class _Parent:
        def __init__(self) -> None:
            self.parent_called = False

        def process_weights_after_loading(self) -> None:
            self.parent_called = True

    class _Child(DummySideTablesMixin, _Parent):
        def install_dummy_side_tables(self) -> None:
            self.installed = True

    load_mode.bind_load_mode(object())
    child = _Child()
    child.installed = False
    child.process_weights_after_loading()
    assert child.parent_called is True
    assert child.installed is False
