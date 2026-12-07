# SPDX-License-Identifier: Apache-2.0
"""Register instance-local cache policy extension points.

Corresponds to: vllm/v1/core/{kv_cache_manager,kv_cache_coordinator,
               kv_cache_utils}.py and vllm/v1/core/sched/scheduler.py
Target: Scheduler.__init__, KVCacheManager.__init__/get_computed_blocks,
        KVCacheCoordinator.get_replay_boundaries, get_kv_cache_configs
Baseline: vLLM 0.31.0, 341bf7d4d1244424c94296ce4fc5626ad14b827a
Why: model policies need native cache construction and SWA retention hooks.
How: specialize four guarded expressions before constructor wrappers register;
     rebind the planner and wrap replay boundaries through general_patch.
Scope: default policies preserve native allocation and lookup accounting;
       no model, deployment or benchmark-case selection belongs here.
Remove: when upstream exposes equivalent cache-policy extension points.
"""

import inspect
import linecache
import textwrap

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="instance-local KV cache policies")


def _specialize(original, old: str, new: str):
    """Replace one known expression before any constructor/planner wrappers."""
    if original.__closure__ or inspect.unwrap(original) is not original:
        raise RuntimeError(
            f"{original.__qualname__}: cache policy must register before wrappers"
        )
    source = textwrap.dedent(inspect.getsource(original))
    if source.count(old) != 1:
        raise RuntimeError(
            f"{original.__qualname__}: vLLM cache-policy expression changed; "
            "re-sync the plugin with its vLLM dependency"
        )
    source = source.replace(old, new, 1)
    filename = f"<iluvatar.cache_policy.{original.__qualname__}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    namespace = {}
    exec(compile(source, filename, "exec"), original.__globals__, namespace)  # noqa: S102
    result = namespace[original.__name__]
    result.__qualname__ = original.__qualname__
    result.__defaults__ = original.__defaults__
    result.__kwdefaults__ = original.__kwdefaults__
    return result


def _get_max_cache_hit_length(self, request) -> int:
    return request.num_tokens - 1


def _apply() -> None:
    from vllm.v1.core import kv_cache_coordinator as coordinators
    from vllm.v1.core import kv_cache_manager as managers
    from vllm.v1.core import kv_cache_utils as planning
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_iluvatar.v1.core.ilu_swa_prefix_replay import wrap_replay_boundaries

    manager = managers.KVCacheManager
    # Validate/compile every expression before publishing any replacements.
    scheduler_init = _specialize(
        Scheduler.__init__,
        "self.kv_cache_manager = KVCacheManager(",
        "self.kv_cache_manager = self.kv_cache_manager_cls(",
    )
    manager_init = _specialize(
        manager.__init__,
        "self.coordinator = get_kv_cache_coordinator(",
        "self.coordinator = self.coordinator_factory(",
    )
    lookup = _specialize(
        manager.get_computed_blocks,
        "max_cache_hit_length = request.num_tokens - 1",
        "max_cache_hit_length = self.get_max_cache_hit_length(request)",
    )
    planner = _specialize(
        planning.get_kv_cache_configs,
        "extra_retained_tokens=extra_retained_tokens",
        "extra_retained_tokens=max("
        "layer_spec.extra_retained_tokens, extra_retained_tokens)",
    )
    replay = wrap_replay_boundaries(
        coordinators.KVCacheCoordinator.get_replay_boundaries
    )
    Scheduler.kv_cache_manager_cls = manager
    manager.coordinator_factory = staticmethod(managers.get_kv_cache_coordinator)
    manager.get_max_cache_hit_length = _get_max_cache_hit_length
    Scheduler.__init__ = scheduler_init
    manager.__init__ = manager_init
    manager.get_computed_blocks = lookup
    coordinators.KVCacheCoordinator.get_replay_boundaries = replay
    p.rebind_module_func(planning, "get_kv_cache_configs", planner)
