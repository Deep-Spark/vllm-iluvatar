# SPDX-License-Identifier: Apache-2.0
"""Reserve split indexer scale memory independently of CPU offloading."""

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config

from ...kv_cache.patch_kv_cache_utils import register_budget


def register() -> None:
    p.register_once(
        __name__,
        lambda: register_budget(_reserve),
        detail="DSV4.1 indexer scale budget",
    )


def _reserve(original, config, specs, available):
    if is_ilu_dsv41_config(config):
        from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
            reserve_indexer_scale_memory,
        )

        return reserve_indexer_scale_memory(original, config, specs, available)

    from vllm_iluvatar.v1.worker.gpu.compressed_kv_policy import (
        resolve_compressed_kv_policy,
    )

    policy = resolve_compressed_kv_policy(config)
    if policy is not None and policy.compact_scales:
        from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
            is_quantized_main_spec,
            reserve_compact_scale_memory,
        )

        if any(
            is_quantized_main_spec(spec) for worker in specs for spec in worker.values()
        ):
            return reserve_compact_scale_memory(original, config, specs, available)
    return original(config, specs, available)
