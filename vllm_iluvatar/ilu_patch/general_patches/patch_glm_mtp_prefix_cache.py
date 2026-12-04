# SPDX-License-Identifier: Apache-2.0
"""Install successor-aware GLM MTP cache publication and recovery.

Corresponds to: vllm/v1/engine/core.py, vllm/v1/core/kv_cache_coordinator.py,
    vllm/v1/core/sched/scheduler.py and the native offloading scheduler.
Target: EngineCore.preprocess_add_request, KVCacheCoordinator cache/admission,
    Scheduler admission/output/session lifecycle and OffloadingConnectorScheduler.
Baseline: vLLM 0.31.0 at db9527a468, with SWAPP/vllm offloading at 341bf7d4.
Why: The last draft KV row also depends on its successor token, and V1 may
    complete target work without writing the draft rows.
How: Key and publish verified pages, replay changed or missing draft rows,
    retain valid owned pages and fence external stores and source reuse.
Scope: GLM DSA with MTP on V1/V2, including backend streaming readmission.
Remove: When upstream models shifted KV dependencies and draft-write completion.
"""

from functools import partial, wraps

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="GLM MTP successor-aware prefix caching")


def _apply() -> None:
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core import block_pool
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.engine.core import EngineCore

    from vllm_iluvatar.models.glm_moe_dsa.mtp_prefix_cache import (
        hash_glm_mtp_blocks,
        make_event_extra_keys,
        uses_glm_mtp,
    )
    from vllm_iluvatar.v1.core.kv_cache_coordinator import (
        dense_stream_groups,
        make_cache_blocks,
    )
    from vllm_iluvatar.v1.core.sched.scheduler import (
        DraftKVRecovery,
        StreamLifecycle,
        make_add_request,
        make_adopt_computed_blocks,
        make_update_from_output,
        make_update_request_with_output,
        make_update_session,
    )

    # [ILU override] BlockPool event key construction — include the same successor as the published block.
    block_pool.generate_block_hash_extra_keys = make_event_extra_keys(
        block_pool.generate_block_hash_extra_keys
    )

    def configure(engine):
        config = engine.vllm_config
        if not uses_glm_mtp(config):
            return
        scheduler = engine.scheduler
        coordinator = scheduler.kv_cache_manager.coordinator
        size = scheduler.hash_block_size
        groups = dense_stream_groups(coordinator, size)
        lifecycle = StreamLifecycle(scheduler)
        recovery = None
        offload_turn_hooks = ()
        if not config.use_v2_model_runner:
            recovery = DraftKVRecovery(scheduler, config.speculative_config)
        if scheduler.connector is not None:
            from vllm_iluvatar.distributed.kv_transfer.glm_mtp_offload import (
                install_offload_fence,
            )

            # Both runners use successor keys. Only legacy V1 can skip the
            # whole draft batch and needs a worker-confirmed store frontier.
            offload_turn_hooks = install_offload_fence(
                scheduler.connector,
                size,
                require_draft_confirmation=recovery is not None,
            )
        publish = None
        if engine.request_block_hasher is not None:
            engine._ilu_mtp_event_keys = coordinator.block_pool.enable_kv_cache_events
            engine.request_block_hasher = partial(
                hash_glm_mtp_blocks,
                block_size=size,
                hash_fn=get_hash_fn_by_name(
                    config.cache_config.prefix_caching_hash_algo
                ),
            )
            publish = make_cache_blocks(coordinator, size, groups)
            # [ILU override] KVCacheCoordinator.cache_blocks — delta: publish confirmed pages once.
            coordinator.cache_blocks = publish
        # [ILU override] Scheduler.add_request/schedule — carry each input grammar and finish full contexts.
        scheduler.add_request = make_add_request(scheduler, lifecycle)
        scheduler.schedule = lifecycle.wrap_schedule(scheduler.schedule, recovery)
        # [ILU override] Scheduler.has_requests/finish_requests — flush CPU-only length outputs and retire closed streams.
        has_requests = scheduler.has_requests
        scheduler.has_requests = lambda: bool(lifecycle.outbox) or has_requests()
        scheduler.finish_requests = lifecycle.wrap_finish_requests(
            scheduler.finish_requests
        )
        # [ILU override] Scheduler._free_request — discard pending turns on a fatal error.
        scheduler._free_request = lifecycle.wrap_free_request(scheduler._free_request)
        # [ILU override] KVCacheCoordinator.allocate_new_computed_blocks — account for actual adopted KV.
        coordinator.allocate_new_computed_blocks = make_adopt_computed_blocks(
            scheduler, coordinator.allocate_new_computed_blocks
        )
        # [ILU override] Scheduler.update_from_output — publish empty chunks and finish continued turns.
        scheduler.update_from_output = make_update_from_output(
            scheduler,
            publish,
            lifecycle,
            recovery,
        )
        # AsyncScheduler already publishes verified tokens in its output callback.
        # [ILU override] Scheduler._update_request_with_output — restore preempted streams after native cleanup.
        scheduler._update_request_with_output = make_update_request_with_output(
            scheduler,
            None if isinstance(scheduler, AsyncScheduler) else publish,
            lifecycle,
        )
        # [ILU override] Scheduler._update_request_as_session — delta: replay only invalid KV.
        scheduler._update_request_as_session = make_update_session(
            scheduler, groups, lifecycle, offload_turn_hooks
        )

    original = EngineCore.preprocess_add_request

    @wraps(original)
    def preprocess(self, request):
        if not getattr(self, "_ilu_glm_mtp_hasher_checked", False):
            configure(self)
            self._ilu_glm_mtp_hasher_checked = True
        result = original(self, request)
        if getattr(self, "_ilu_mtp_event_keys", False):
            result[0]._ilu_mtp_event_keys = True
        return result

    # [ILU override] EngineCore.preprocess_add_request — delta: configure the GLM scheduler once.
    EngineCore.preprocess_add_request = preprocess
