# SPDX-License-Identifier: Apache-2.0
"""Compose DeepSeek V4.1 planning without rebinding upstream functions."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING

from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec


def make_dsv41_planner(
    original: Callable[..., list[KVCacheConfig]],
    generic: Callable[..., list[KVCacheConfig]],
) -> Callable[..., list[KVCacheConfig]]:
    from vllm_iluvatar.v1.core.kv_cache_utils import make_get_kv_cache_configs

    from .indexer_kv import reserve_indexer_scale_memory
    from .offloading import attach_offload_geometry_if_needed, validate_offload_target

    specialized = make_get_kv_cache_configs(
        original,
        plan=reserve_indexer_scale_memory,
        finalize=attach_offload_geometry_if_needed,
    )

    @wraps(generic)
    def dispatch(
        vllm_config: VllmConfig,
        kv_cache_specs: list[dict[str, KVCacheSpec]],
        available_memory: list[int],
    ) -> list[KVCacheConfig]:
        if not is_ilu_dsv41_config(vllm_config):
            return generic(vllm_config, kv_cache_specs, available_memory)

        validate_offload_target(vllm_config)
        return specialized(vllm_config, kv_cache_specs, available_memory)

    return dispatch
