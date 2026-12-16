# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the KV cache utility patch wiring."""

from __future__ import annotations

import pytest

from tests.kv_cache_patch_utils import setup_kv_cache_modules
from vllm_iluvatar.ilu_patch.general_patches.kv_cache import patch_kv_cache_utils


def test_patch_wraps_community_planners_when_quantization_is_disabled(monkeypatch):
    modules = setup_kv_cache_modules(
        monkeypatch, flash_quant_type="", mla_quant_type=""
    )

    patch_kv_cache_utils._apply()

    assert (
        modules.community.get_kv_cache_config_from_groups.base
        is modules.original_from_groups
    )
    assert (
        modules.community._pool_bytes_per_block is modules.original_pool_bytes_per_block
    )
    assert modules.community.get_kv_cache_configs.base is modules.original_configs
    assert (
        modules.community.generate_scheduler_kv_cache_config.base
        is modules.original_scheduler
    )


@pytest.mark.parametrize(
    ("flash_quant_type", "mla_quant_type"),
    [
        ("KVINT8", ""),
        ("KINT8", ""),
        ("", "INT8"),
        ("KVINT8", "INT8"),
        ("KINT8", "INT8"),
    ],
)
def test_patch_replaces_functions_when_quantization_is_enabled(
    monkeypatch, flash_quant_type, mla_quant_type
):
    modules = setup_kv_cache_modules(
        monkeypatch,
        flash_quant_type=flash_quant_type,
        mla_quant_type=mla_quant_type,
    )

    patch_kv_cache_utils._apply()

    assert (
        modules.community.get_kv_cache_config_from_groups.base
        is modules.replacement_from_groups
    )
    assert (
        modules.community._pool_bytes_per_block
        is modules.replacement_pool_bytes_per_block
    )
    assert modules.community.get_kv_cache_configs.base is modules.original_configs
    assert (
        modules.community.generate_scheduler_kv_cache_config.base
        is modules.original_scheduler
    )
