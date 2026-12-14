# SPDX-License-Identifier: Apache-2.0
"""Opt-in local-LRU experiment for GLM5Next Push producer + Mooncake Store."""

from __future__ import annotations

import inspect
from contextvars import ContextVar
from functools import wraps

FINDER_SHA = "29ceb771039f01ea4d79ac992d8c7c75792fed32d64f14e41a9ee9c624013367"


def eligible(config, connectors):
    spec = config.speculative_config
    roles = [(name, role) for name, _, role in connectors]
    return (
        getattr(config.model_config.hf_text_config, "model_type", "")
        == "glm5_next_text"
        and config.use_v2_model_runner
        and getattr(spec, "method", None) == "mtp"
        and not spec.use_multi_module_mtp()
        and spec.use_eagle_block_drop()
        and config.parallel_config.decode_context_parallel_size == 1
        and config.parallel_config.prefill_context_parallel_size == 1
        and len(roles) == 2
        and set(roles)
        == {
            ("IluMooncakeStoreConnector", "kv_both"),
            ("IluNixlPushConnector", "kv_producer"),
        }
    )


def install_on_scheduler(scheduler, full_manager, on_refresh=None):
    """Record only verified drops in this scheduler's native, reconciled lookup."""
    coord = scheduler.kv_cache_manager.coordinator
    if not getattr(coord, "enable_partial_hash_hits", False):
        return False
    if scheduler.connector.supports_divergent_local_hybrid_hits:
        return False
    qualifying = [
        i
        for i, group in enumerate(coord.attention_groups)
        if group.manager_cls is full_manager
        and group.use_eagle
        and group.spec.block_size == 2 * coord.hash_block_size
    ]
    if not qualifying:
        return False
    observations = ContextVar("verified_glm_eagle_proofs", default=None)

    class LocalFinder(full_manager):
        @classmethod
        def find_longest_cache_hit(cls, *args, **kwargs):
            result = full_manager.find_longest_cache_hit(*args, **kwargs)
            records = observations.get()
            if records is None or args or not kwargs["drop_eagle_block"]:
                return result
            size = kwargs["kv_cache_spec"].block_size
            unit = kwargs["alignment_tokens"]
            _, hit = result
            if (
                hit > 0
                and size == 2 * unit
                and hit % size == 0
                and kwargs["dcp_world_size"] == kwargs["pcp_world_size"] == 1
            ):
                # In the fingerprinted finder, the fine-grained successful lookup
                # ended at hit + unit. Returning a whole page means it discarded
                # that separate partial page. The hash is the request's real key.
                key = kwargs["block_hashes"][hit // unit]
                groups = tuple(kwargs["kv_cache_group_ids"])
                records[hit, groups, key] = kwargs["block_pool"]
            return result

    for i in qualifying:
        group = coord.attention_groups[i]
        coord.attention_groups[i] = group._replace(manager_cls=LocalFinder)

    original = scheduler._get_local_prefix_cache_hit

    @wraps(original)
    def lookup(request):
        records = {}
        token = observations.set(records)
        try:
            result = original(request)
        finally:
            observations.reset(token)
        _, local, _, _ = result
        for (hit, groups, key), pool in records.items():
            if hit != local:
                continue  # A different group shortened the reconciled hit.
            blocks = pool.get_cached_block(key, groups)
            if blocks is None:
                continue
            queue = pool.free_block_queue
            for gid, block in zip(groups, blocks):
                if (
                    block.ref_cnt == 0
                    and not block.is_null
                    and block.next_free_block is not queue.fake_free_list_tail
                ):
                    # Only reorder a free cached page. References, pool capacity,
                    # eviction watchers and request block tables stay as-is.
                    queue.remove(block)
                    queue.append(block)
                    if on_refresh is not None:
                        on_refresh(request.request_id, local, gid, key, block.block_id)
        return result

    scheduler._get_local_prefix_cache_hit = lookup
    return True


def register():
    from vllm_iluvatar import envs as ilu_envs

    if not ilu_envs.VLLM_ILU_GLM5NEXT_REFRESH_EAGLE_PROOF:
        return
    from vllm.logger import init_logger
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    from vllm_iluvatar.distributed.kv_transfer import iter_configured_kv_connectors
    from vllm_iluvatar.ilu_patch import general_patch

    log = init_logger(__name__)

    def apply():
        try:
            source = inspect.getsource(FullAttentionManager.find_longest_cache_hit)
        except (OSError, TypeError) as exc:
            log.warning(
                "GLM EAGLE proof refresh inactive: finder unavailable (%s)", exc
            )
            return
        actual_sha = general_patch.source_sha(source)
        if actual_sha != FINDER_SHA:
            log.warning(
                "GLM EAGLE proof refresh inactive: unexpected finder %s", actual_sha
            )
            return
        original_init = Scheduler.__init__

        @wraps(original_init)
        def init(scheduler, *args, **kwargs):
            original_init(scheduler, *args, **kwargs)
            cfg = scheduler.vllm_config
            if not eligible(cfg, iter_configured_kv_connectors(cfg.kv_transfer_config)):
                return
            remaining = min(128, ilu_envs.VLLM_ILU_GLM5NEXT_REFRESH_EAGLE_PROOF_TRACE)

            def report(request_id, hit, gid, key, block_id):
                nonlocal remaining
                if remaining:
                    remaining -= 1
                    log.info(
                        "GLM_EAGLE_PROOF_REFRESH request=%s local=%d group=%d key=%s block=%d",
                        request_id,
                        hit,
                        gid,
                        bytes(key).hex(),
                        block_id,
                    )

            enabled = install_on_scheduler(
                scheduler, FullAttentionManager, report if remaining else None
            )
            log.info("GLM EAGLE proof refresh enabled=%s", enabled)

        Scheduler.__init__ = init

    general_patch.register_once(__name__, apply, detail="GLM EAGLE proof LRU")
