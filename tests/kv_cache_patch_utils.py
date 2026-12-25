# SPDX-License-Identifier: Apache-2.0
"""Isolated KV cache modules shared by generic and model patch tests."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from vllm_iluvatar.ilu_patch.general_patches.kv_cache import patch_kv_cache_utils


def setup_kv_cache_modules(monkeypatch, *, flash_quant_type: str, mla_quant_type: str):
    monkeypatch.setattr(patch_kv_cache_utils, "_installed_planner", None)
    monkeypatch.setattr(patch_kv_cache_utils, "_budget", None)
    monkeypatch.setattr(patch_kv_cache_utils, "_after_plan", None)
    import vllm.envs as envs
    from vllm.v1 import core

    from vllm_iluvatar.v1 import core as ilu_core

    # __getattr__ resolves env values dynamically. Restore key absence on teardown.
    monkeypatch.setitem(vars(envs), "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", flash_quant_type)
    monkeypatch.setitem(vars(envs), "VLLM_ILU_MLA_ATTN_QUANT_TYPE", mla_quant_type)

    def original_from_groups(vllm_config, kv_cache_groups, available_memory):
        return vllm_config, kv_cache_groups, available_memory

    def original_configs(vllm_config, kv_cache_specs, available_memory):
        return vllm_config, kv_cache_specs, available_memory

    def original_scheduler(kv_cache_configs):
        return kv_cache_configs

    def original_annotate(
        vllm_config, kv_cache_spec, kv_cache_groups, use_trailing_layer_fallback=False
    ):
        return None

    def original_pool_bytes_per_block(kv_cache_groups):
        return kv_cache_groups

    community = ModuleType("vllm.v1.core.kv_cache_utils")
    community.get_kv_cache_config_from_groups = original_from_groups
    community._pool_bytes_per_block = original_pool_bytes_per_block
    community.get_kv_cache_configs = original_configs
    community.generate_scheduler_kv_cache_config = original_scheduler
    community._annotate_eagle_groups = original_annotate

    def replacement_from_groups(vllm_config, kv_cache_groups, available_memory):
        return vllm_config, kv_cache_groups, available_memory

    def replacement_pool_bytes_per_block(kv_cache_groups):
        return kv_cache_groups

    def wrap(base, *, plan=None, finalize=None):
        # Intentionally opaque to catch any dependency on decorator metadata.
        def wrapped(*args, **kwargs):
            result = (
                base(*args, **kwargs) if plan is None else plan(base, *args, **kwargs)
            )
            if finalize is not None:
                finalize(args[0], result)
            return result

        wrapped.base = base
        return wrapped

    implementation = ModuleType("vllm_iluvatar.v1.core.kv_cache_utils")
    implementation.get_kv_cache_config_from_groups = replacement_from_groups
    implementation._ilu_pool_bytes_per_block = replacement_pool_bytes_per_block
    implementation.make_get_kv_cache_config_from_groups = wrap
    implementation.make_get_kv_cache_configs = wrap
    implementation.make_generate_scheduler_kv_cache_config = wrap
    implementation.make_annotate_eagle_groups = wrap

    monkeypatch.setattr(core, "kv_cache_utils", community, raising=False)
    monkeypatch.setattr(ilu_core, "kv_cache_utils", implementation, raising=False)
    monkeypatch.setitem(sys.modules, community.__name__, community)
    monkeypatch.setitem(sys.modules, implementation.__name__, implementation)

    return SimpleNamespace(
        community=community,
        original_from_groups=original_from_groups,
        original_pool_bytes_per_block=original_pool_bytes_per_block,
        original_configs=original_configs,
        original_scheduler=original_scheduler,
        original_annotate=original_annotate,
        replacement_from_groups=replacement_from_groups,
        replacement_pool_bytes_per_block=replacement_pool_bytes_per_block,
    )


def isolated_cpu_worker(monkeypatch):
    """Exercise the private worker without rebinding other offloading components."""
    from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker

    from vllm_iluvatar.v1.kv_offload.cpu import gpu_worker as impl

    if CPUOffloadingWorker.__init__ is not impl._ilu_cpu_offloading_worker_init:
        monkeypatch.setattr(impl, "_ORIGINAL_WORKER_INIT", CPUOffloadingWorker.__init__)
    if CPUOffloadingWorker.shutdown is not impl._ilu_cpu_offloading_worker_shutdown:
        monkeypatch.setattr(
            impl, "_ORIGINAL_WORKER_SHUTDOWN", CPUOffloadingWorker.shutdown
        )

    class PrivateWorker(CPUOffloadingWorker):
        __init__ = impl._ilu_cpu_offloading_worker_init
        shutdown = impl._ilu_cpu_offloading_worker_shutdown

    return PrivateWorker
