# SPDX-License-Identifier: Apache-2.0
"""Install successor-aware MTP caching after the engine creates its scheduler.

Corresponds to: vllm/v1/engine/core.py, vllm/v1/core/kv_cache_coordinator.py
    vllm/v1/core/sched/scheduler.py, vllm/v1/engine/{async_llm,output_processor}.py,
    and vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py.
Target: EngineCore.preprocess_add_request, KVCacheCoordinator.cache_blocks,
    Scheduler.update_from_output, _update_request_with_output, _update_request_as_session
    AsyncLLM._add_streaming_input_request, OutputProcessor._update_streaming_request_state,
    OutputProcessor._update_stats_from_output/process_outputs, RequestState.apply_streaming_update,
    Scheduler.add_request/schedule/_free_request, KVCacheCoordinator.allocate_new_computed_blocks,
    and RequestOutputCollector.put/get/get_nowait for streaming output.
Baseline: vLLM 0.31.0 at db9527a468, with SWAPP/vllm OffloadingConnector at 341bf7d4.
Why: The last draft KV row of a block also depends on the next token. Streaming
    can replace that token or request scores over an already computed prefix.
How: Look up complete successor-keyed pages on both runners. V2 retains native
    store timing. V1 waits for draft writes and replays a skipped range
    before the owner uses its KV again. Re-admit a
    continued session with its turn settings and release a failed stream after
    its frontend has stopped the input producer.
Scope: GLM DSA with MTP. Publication needs prefix caching. Streaming also covers
    uncached KV. Partial retention is limited to dense whole-page cache groups.
Remove: When upstream models this shifted dependency in publication and resume.
"""

from functools import partial, wraps

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="GLM MTP successor-aware prefix caching")


def _apply() -> None:
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core import block_pool
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.engine.output_processor import RequestOutputCollector, RequestState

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
    from vllm_iluvatar.v1.engine.output_processor import (
        GlmStreamingOutputCollector,
        make_apply_streaming_update,
        make_process_outputs,
        make_update_stats_from_output,
        make_update_streaming_request_state,
        stream_chunks,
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

    original_add_stream = AsyncLLM._add_streaming_input_request

    @wraps(original_add_stream)
    async def add_streaming_input(
        engine, request_id, input_stream, sampling_params, *args, **kwargs
    ):
        if not uses_glm_mtp(engine.vllm_config):
            return await original_add_stream(
                engine, request_id, input_stream, sampling_params, *args, **kwargs
            )
        processor = engine.output_processor
        if not getattr(processor, "_ilu_glm_stream_scores", False):
            # [ILU override] OutputProcessor._update_streaming_request_state — delta: bind settings to the turn.
            processor._update_streaming_request_state = (
                make_update_streaming_request_state(
                    processor._update_streaming_request_state
                )
            )
            failed_streams = []
            # [ILU override] OutputProcessor.process_outputs — acknowledge failed streams to the owning core.
            processor.process_outputs = make_process_outputs(
                processor.process_outputs, failed_streams
            )
            # [ILU override] OutputProcessor._update_stats_from_output — finalize failed streams and align the prompt.
            processor._update_stats_from_output = make_update_stats_from_output(
                processor._update_stats_from_output, failed_streams
            )
            processor._ilu_glm_stream_scores = True
        queue = await original_add_stream(
            engine,
            request_id,
            stream_chunks(input_stream, sampling_params),
            sampling_params,
            *args,
            **kwargs,
        )
        if type(queue) is RequestOutputCollector:
            # [ILU override] RequestOutputCollector.put/get/get_nowait — delta: preserve streaming turn boundaries.
            # The input task closes over this exact queue. Keep its event, any
            # pending output and cancellation ownership when selecting the reader.
            queue.__class__ = GlmStreamingOutputCollector
        return queue

    # [ILU override] AsyncLLM._add_streaming_input_request — delta: configure only the active GLM stream.
    AsyncLLM._add_streaming_input_request = add_streaming_input
    # [ILU override] RequestState.apply_streaming_update — delta: apply this turn's queued scores.
    RequestState.apply_streaming_update = make_apply_streaming_update(
        RequestState.apply_streaming_update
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
