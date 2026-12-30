# SPDX-License-Identifier: Apache-2.0
"""Wiring for Ilu quantized and FP8 wire-cache planning.

Corresponds to: vllm/v1/core/kv_cache_utils.py

Target   : _pool_bytes_per_block, _annotate_eagle_groups,
           get_kv_cache_config_from_groups, get_kv_cache_configs,
           generate_scheduler_kv_cache_config
Baseline : v0.31.0 (341bf7d4d1)
How      : wrap upstream planning for wire staging, PP ownership, and
           multi-group trailing-MTP EAGLE annotation.
Remove   : retire each adapter when upstream supports its layout.
Why      : preserve the v0.31 Ilu INT8 shared-buffer planner, reserve and
           describe a producer-only packed FP8 transfer cache, flag every KV
           group touched by a trailing multi-cache drafter (e.g. Qwen4Exp MTP
           QSA compressed-K + full-attention groups), and preserve PP-projected
           is_eagle_group flags on the scheduler config.
Scope    : quantized planning is gated by the attention quantization
           environment; FP8 wire planning is gated to enabled IluNixl
           producer connectors.
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable

from vllm_iluvatar.ilu_patch import general_patch as p

_EXPECTED_PARAMETERS = {
    "get_kv_cache_config_from_groups": (
        "vllm_config",
        "kv_cache_groups",
        "available_memory",
    ),
    "get_kv_cache_configs": (
        "vllm_config",
        "kv_cache_specs",
        "available_memory",
    ),
    "generate_scheduler_kv_cache_config": ("kv_cache_configs",),
    "_annotate_eagle_groups": (
        "vllm_config",
        "kv_cache_spec",
        "kv_cache_groups",
        "use_trailing_layer_fallback",
    ),
}


# Resolve each stage at call time so discovery order cannot change the planner.
_installed_planner: Callable | None = None
_budget: Callable | None = None
_after_plan: Callable | None = None


def register_budget(callback: Callable) -> None:
    global _budget
    if _budget is not None and _budget is not callback:
        raise RuntimeError("Conflicting KV budget callbacks")
    _budget = callback


def register_finalizer(callback: Callable) -> None:
    global _after_plan
    if _after_plan is not None and _after_plan is not callback:
        raise RuntimeError("Conflicting KV finalizers")
    _after_plan = callback


def check_planner_bindings(*, finalizer: Callable) -> dict[str, bool]:
    """Check the installed planner, any loaded engine alias and the requested hook."""
    from vllm.v1.core import kv_cache_utils

    def matches(module) -> bool:
        return (
            _installed_planner is not None
            and getattr(module, "get_kv_cache_configs", None) is _installed_planner
        )

    bindings = {
        "planner": matches(kv_cache_utils),
        "planner_finalizer": _after_plan is finalizer,
    }
    # Workers need not import EngineCore just to verify a process-local alias.
    engine = sys.modules.get("vllm.v1.engine.core")
    if engine is not None:
        bindings["engine_planner"] = matches(engine)
    return bindings


def _plan(original, config, specs, available):
    if _budget is None:
        return original(config, specs, available)
    return _budget(original, config, specs, available)


def _finalize(config, configs):
    if _after_plan is not None:
        _after_plan(config, configs)


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="Ilu quantized cache and FP8 wire-cache planning",
    )


def _check_parameters(name: str, function: Callable[..., object]) -> None:
    actual = tuple(inspect.signature(function).parameters)
    expected = _EXPECTED_PARAMETERS[name]
    if actual != expected:
        raise RuntimeError(
            f"ILU patch: vllm.v1.core.kv_cache_utils.{name} signature "
            f"changed from {expected} to {actual}; re-sync the KV cache "
            "planning wrapper before using this vLLM version"
        )


def _apply() -> None:
    global _installed_planner

    import vllm.envs as envs
    import vllm.v1.core.kv_cache_utils as community

    import vllm_iluvatar.v1.core.kv_cache_utils as impl

    originals = {name: getattr(community, name) for name in _EXPECTED_PARAMETERS}
    for name, function in originals.items():
        _check_parameters(name, function)

    quantized_cache = (
        envs.VLLM_ILU_FLASH_ATTN_QUANT_TYPE != ""
        or envs.VLLM_ILU_MLA_ATTN_QUANT_TYPE != ""
    )
    base_from_groups = (
        impl.get_kv_cache_config_from_groups
        if quantized_cache
        else originals["get_kv_cache_config_from_groups"]
    )

    # Only this installer publishes the upstream binding and its aliases.
    planner = impl.make_get_kv_cache_configs(
        originals["get_kv_cache_configs"], plan=_plan, finalize=_finalize
    )
    replacements = {
        "get_kv_cache_config_from_groups": (
            impl.make_get_kv_cache_config_from_groups(base_from_groups)
        ),
        "get_kv_cache_configs": planner,
        # Clear worker-only FP8 wire state. Keep the community scheduler
        # planner; per-layer HMA specs stay on the worker config.
        "generate_scheduler_kv_cache_config": (
            impl.make_generate_scheduler_kv_cache_config(
                originals["generate_scheduler_kv_cache_config"]
            )
        ),
        "_annotate_eagle_groups": (
            impl.make_annotate_eagle_groups(originals["_annotate_eagle_groups"])
        ),
    }
    for name, replacement in replacements.items():
        p.rebind_module_func(community, name, replacement)
    _installed_planner = planner
    project_fn = getattr(community, "_project_kv_cache_groups_to_worker", None)
    wrap_project = getattr(impl, "make_project_kv_cache_groups_to_worker", None)
    if project_fn is not None and wrap_project is not None:
        p.rebind_module_func(
            community,
            "_project_kv_cache_groups_to_worker",
            wrap_project(project_fn),
        )
    if quantized_cache:
        p.rebind_module_func(
            community, "_pool_bytes_per_block", impl._ilu_pool_bytes_per_block
        )
