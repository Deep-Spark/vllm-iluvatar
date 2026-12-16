# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 KV planner registration and model dispatch."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tests.kv_cache_patch_utils import setup_kv_cache_modules
from vllm_iluvatar import envs, ilu_patch
from vllm_iluvatar.ilu_patch.general_patches.kv_cache import patch_kv_cache_utils


@pytest.fixture
def planner_modules(monkeypatch):
    from vllm_iluvatar.ilu_patch import general_patch

    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", False)
    modules = setup_kv_cache_modules(
        monkeypatch, flash_quant_type="", mla_quant_type=""
    )
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    engine = ModuleType("vllm.v1.engine.core")
    engine.get_kv_cache_configs = modules.original_configs
    monkeypatch.setitem(sys.modules, engine.__name__, engine)
    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_kv_cache_utils as model,
    )

    monkeypatch.setattr(
        ilu_patch,
        "_iter_patch_modules",
        lambda: [("model", model), ("base", patch_kv_cache_utils)],
    )
    return modules, patch_kv_cache_utils, engine


@pytest.mark.parametrize("reverse", [False, True])
def test_single_planner_installation(monkeypatch, planner_modules, reverse):
    from vllm_iluvatar.ilu_patch import general_patch

    modules, _, engine = planner_modules
    discovered = list(ilu_patch._iter_patch_modules())
    if reverse:
        discovered.reverse()
    monkeypatch.setattr(ilu_patch, "_iter_patch_modules", lambda: discovered * 2)
    assignments = []
    rebind = general_patch.rebind_module_func

    def record(module, name, value):
        if module is modules.community and name == "get_kv_cache_configs":
            assignments.append(value)
        rebind(module, name, value)

    monkeypatch.setattr(general_patch, "rebind_module_func", record)
    ilu_patch._discover_and_apply()
    ilu_patch._discover_and_apply()
    installed = modules.community.get_kv_cache_configs
    assert assignments == [installed]
    assert installed is engine.get_kv_cache_configs


@pytest.mark.parametrize("base_first", [False, True])
@pytest.mark.parametrize("model_first", [False, True])
def test_dsv41_planner_dispatch(monkeypatch, planner_modules, model_first, base_first):
    from vllm_iluvatar.models.deepseek_v41 import indexer_kv, offloading

    modules, _, _ = planner_modules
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
    discovered = list(ilu_patch._iter_patch_modules())
    if base_first:
        discovered.reverse()
    monkeypatch.setattr(ilu_patch, "_iter_patch_modules", lambda: discovered)
    ilu_patch._discover_and_apply()
    installed = modules.community.get_kv_cache_configs
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["IluDeepseekV41ForCausalLM"]),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, tensor_parallel_size=1, world_size=1
        ),
        kv_transfer_config=None,
    )
    other = SimpleNamespace(model_config=None)
    for config in (cfg, other) if model_first else (other, cfg):
        events.clear()
        assert installed(config, [], [100]) == (config, [], [100])
        assert events == (["scales"] if config is cfg else [])
