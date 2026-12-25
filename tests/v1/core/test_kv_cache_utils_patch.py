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


def test_patch_wraps_annotate_eagle_groups_and_checks_signature(monkeypatch):
    modules = setup_kv_cache_modules(
        monkeypatch, flash_quant_type="", mla_quant_type=""
    )
    patch_kv_cache_utils._apply()
    assert modules.community._annotate_eagle_groups.base is modules.original_annotate

    def bad_signature(vllm_config, kv_cache_spec):
        return None

    bad_modules = setup_kv_cache_modules(
        monkeypatch, flash_quant_type="", mla_quant_type=""
    )
    bad_modules.community._annotate_eagle_groups = bad_signature
    with pytest.raises(RuntimeError, match="_annotate_eagle_groups signature"):
        patch_kv_cache_utils._apply()

    missing_modules = setup_kv_cache_modules(
        monkeypatch, flash_quant_type="", mla_quant_type=""
    )
    del missing_modules.community._annotate_eagle_groups
    with pytest.raises(AttributeError, match="_annotate_eagle_groups"):
        patch_kv_cache_utils._apply()


@pytest.mark.parametrize(
    "key", ["VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "VLLM_ILU_MLA_ATTN_QUANT_TYPE"]
)
def test_quantization_override_restores_dynamic_reader(monkeypatch, key):
    from vllm import envs

    monkeypatch.delitem(vars(envs), key, raising=False)
    with monkeypatch.context() as scoped:
        setup_kv_cache_modules(scoped, flash_quant_type="KVINT8", mla_quant_type="INT8")
        assert key in vars(envs)
    assert key not in vars(envs)


def test_no_model_policy_uses_generic_planner(monkeypatch):
    from vllm_iluvatar import ilu_patch
    from vllm_iluvatar.ilu_patch import general_patch

    modules = setup_kv_cache_modules(
        monkeypatch, flash_quant_type="", mla_quant_type=""
    )
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(
        ilu_patch, "_iter_patch_modules", lambda: [("base", patch_kv_cache_utils)]
    )
    ilu_patch._discover_and_apply()
    installed = modules.community.get_kv_cache_configs
    assert installed.base is modules.original_configs
    assert installed(None, [], [100]) == (None, [], [100])


@pytest.mark.parametrize(
    "slot,register",
    [("_budget", "register_budget"), ("_after_plan", "register_finalizer")],
)
def test_conflicting_callbacks(monkeypatch, slot, register):
    from vllm_iluvatar.ilu_patch.general_patches.kv_cache import (
        patch_kv_cache_utils as patch,
    )

    monkeypatch.setattr(patch, slot, None)
    bind = getattr(patch, register)
    bind(len)
    bind(len)
    with pytest.raises(RuntimeError, match="Conflicting"):
        bind(sum)
    assert getattr(patch, slot) is len
