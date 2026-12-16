# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 KV planner registration and model dispatch."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tests.kv_cache_patch_utils import setup_kv_cache_modules
from vllm_iluvatar import envs
from vllm_iluvatar.ilu_patch.general_patches.kv_cache import patch_kv_cache_utils


@pytest.fixture
def planner_modules(monkeypatch):
    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_kv_cache_utils as model,
    )

    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", False)
    modules = setup_kv_cache_modules(
        monkeypatch, flash_quant_type="", mla_quant_type=""
    )
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(model, "_installed_planner", None)
    engine = ModuleType("vllm.v1.engine.core")
    engine.get_kv_cache_configs = modules.original_configs
    monkeypatch.setitem(sys.modules, engine.__name__, engine)
    return modules, model, engine


@pytest.mark.parametrize("model_first", [True, False])
def test_planner_order_and_repeated_registration(planner_modules, model_first):
    modules, model, engine = planner_modules
    base = patch_kv_cache_utils
    if not model_first:
        base.register()
        assert engine.get_kv_cache_configs is base._installed_planner
    model.register()
    installed = modules.community.get_kv_cache_configs
    assert installed is model._installed_planner
    assert base._original_planner is modules.original_configs
    assert installed is not base._installed_planner
    for patch in (base, model, model, base):
        patch.register()
        assert modules.community.get_kv_cache_configs is installed
        assert engine.get_kv_cache_configs is installed
    cfg = SimpleNamespace(model_config=None)
    assert installed(cfg, [], [100]) == (cfg, [], [100])


def test_model_planner_rejects_intervening_replacement(planner_modules):
    modules, model, _ = planner_modules
    patch_kv_cache_utils.register()
    replacement = object()
    modules.community.get_kv_cache_configs = replacement
    with pytest.raises(RuntimeError, match="another patch replaced"):
        model.register()
    assert modules.community.get_kv_cache_configs is replacement
    assert model._installed_planner is None
    modules.community.get_kv_cache_configs = patch_kv_cache_utils._installed_planner
    model.register()
    assert modules.community.get_kv_cache_configs is model._installed_planner


def test_dsv41_planner_dispatch(monkeypatch, planner_modules):
    from vllm_iluvatar.models.deepseek_v41 import indexer_kv, offloading

    modules, model, _ = planner_modules
    events = []

    def reserve(original, *args):
        assert original is modules.original_configs
        events.append("scales")
        return original(*args)

    monkeypatch.setattr(indexer_kv, "reserve_indexer_scale_memory", reserve)
    monkeypatch.setattr(
        offloading,
        "attach_offload_geometry_if_needed",
        lambda *_: events.append("geometry"),
    )
    model.register()
    installed = modules.community.get_kv_cache_configs
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["IluDeepseekV41ForCausalLM"]),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, tensor_parallel_size=1, world_size=1
        ),
        kv_transfer_config=None,
    )
    installed(SimpleNamespace(model_config=None), [], [100])
    assert not events
    installed(cfg, [], [100])
    assert events == ["scales", "geometry"]
