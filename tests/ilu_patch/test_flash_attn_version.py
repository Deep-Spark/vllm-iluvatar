# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import vllm.config

from vllm_iluvatar.ilu_patch.patch_platform_import_hooks import (
    _patch_flash_attn_version,
)


@pytest.mark.parametrize(
    "config",
    [None, SimpleNamespace(attention_config=SimpleNamespace(flash_attn_version=None))],
)
def test_ixformer_auto_skips_upstream_probe(monkeypatch, config):
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    probe = Mock()
    module = SimpleNamespace(get_flash_attn_version=probe)
    _patch_flash_attn_version(module)

    assert module.get_flash_attn_version(head_size=64) is None
    probe.assert_not_called()


def test_explicit_version_delegates_to_upstream(monkeypatch):
    config = SimpleNamespace(attention_config=SimpleNamespace(flash_attn_version=2))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    probe = Mock(return_value=2)
    module = SimpleNamespace(get_flash_attn_version=probe)
    _patch_flash_attn_version(module)

    assert module.get_flash_attn_version(False, head_size=64) == 2
    probe.assert_called_once_with(False, head_size=64)
