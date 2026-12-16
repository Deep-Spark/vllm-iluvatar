# SPDX-License-Identifier: Apache-2.0
"""Install DeepSeek V4.1 indexer budgeting and PP geometry after generic planning."""

from __future__ import annotations

from collections.abc import Callable

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.ilu_patch.general_patches.kv_cache import (
    patch_kv_cache_utils as base,
)

_installed_planner: Callable[..., object] | None = None


def register() -> None:
    p.register_once(__name__, _apply, detail="DeepSeek V4.1 KV cache planning")


def _apply() -> None:
    global _installed_planner

    base.register()
    from vllm.v1.core import kv_cache_utils

    from vllm_iluvatar.models.deepseek_v41.kv_cache_planner import make_dsv41_planner

    generic = kv_cache_utils.get_kv_cache_configs
    if generic is not base._installed_planner:
        raise RuntimeError(
            "DeepSeek V4.1 expected the generic get_kv_cache_configs binding "
            "but another patch replaced it"
        )
    if base._original_planner is None:
        raise RuntimeError(
            "Generic KV cache planner did not capture its upstream function"
        )
    planner = make_dsv41_planner(base._original_planner, generic)
    p.rebind_module_func(kv_cache_utils, "get_kv_cache_configs", planner)
    _installed_planner = planner
