"""Wire paired indexer scale budgeting without changing upstream allocation.

Corresponds to: vllm/v1/core/kv_cache_utils.py and vllm/v1/engine/core.py
Target: get_kv_cache_configs
Baseline: vLLM 0.31.0, 341bf7d4d1244424c94296ce4fc5626ad14b827a
Why: indexer scales share the physical KV memory budget.
How: install cache policy hooks before wrapping the native planner.
Scope: compact-indexer memory planning through the plugin registration layer.
Remove: when upstream accounts for paired indexer scales.
"""

from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    from . import patch_kv_cache_policy

    # Specialize the native planner before capturing it in the scale wrapper.
    patch_kv_cache_policy.register()

    p.register_once(__name__, _apply, detail="paired indexer scale budgeting")


def _apply() -> None:
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.engine import core

    from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
        reserve_indexer_scale_memory,
    )

    original = kv_cache_utils.get_kv_cache_configs
    if getattr(original, "_ilu_indexer_scales", False):
        return

    @wraps(original)
    def paired(vllm_config, kv_cache_specs, available_memory):
        return reserve_indexer_scale_memory(
            original, vllm_config, kv_cache_specs, available_memory
        )

    paired._ilu_indexer_scales = True
    kv_cache_utils.get_kv_cache_configs = paired
    core.get_kv_cache_configs = paired
