# SPDX-License-Identifier: Apache-2.0
"""GLM MTP hooks for streaming admission and completed scheduler work."""

from collections import defaultdict
from functools import wraps
from time import monotonic

from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.metrics.stats import PrefillStats
from vllm.v1.request import RequestStatus, StreamingUpdate

from vllm_iluvatar.models.glm_moe_dsa.mtp_prefix_cache import same_stream_successor
from vllm_iluvatar.v1.core.kv_cache_coordinator import (
    contiguous_draft_kv,
    retain_stream_pages,
)


class DraftKVRecovery:
    """Re-admit live V1 requests before a proposer can read a hole."""

    def __init__(self, scheduler, spec):
        self.scheduler = scheduler
        draft = getattr(spec, "draft_model_config", None)
        max_len = getattr(draft, "max_model_len", None) or scheduler.max_model_len
        self.limit = max_len - spec.num_speculative_tokens
        self.pending = set()

    def record_skip(self, step):
        # Native completion is about to release this batch's in-flight rows.
        for req_id in step.num_scheduled_tokens:
            req = self.scheduler.requests.get(req_id)
            if (
                req is None
                or req.status != RequestStatus.RUNNING
                or req.num_stale_output_tokens
            ):
                continue
            start = max(0, req.num_computed_tokens - req.num_in_flight_tokens)
            req._ilu_draft_kv_gap = (
                req.num_preemptions,
                contiguous_draft_kv(req, start),
            )
            if req.num_tokens <= self.limit:
                self.pending.add(req_id)

    def replay_ready(self):
        sched = self.scheduler
        ready = []
        for req in sched.running:
            if req.request_id not in self.pending:
                continue
            gap = getattr(req, "_ilu_draft_kv_gap", None)
            if (
                gap is not None
                and gap[0] == req.num_preemptions
                and req.num_tokens <= self.limit
            ):
                ready.append(req)
        self.pending = {req.request_id for req in ready}
        # Let a length-limited batch make target-only progress. Repeatedly
        # preempting its short members would recompute the same prompt.
        if not ready or any(r.num_computed_tokens >= self.limit for r in sched.running):
            return
        now = monotonic()
        sched.running[:] = [
            r for r in sched.running if r.request_id not in self.pending
        ]
        # Same-step replay evicts the V1 worker's persistent batch entry.
        # Send all known token IDs even when this owner also ran last step.
        sched.prev_step_scheduled_req_ids.difference_update(self.pending)
        self.pending.clear()
        # Native preemption prepends to the queue. Preserve the running order
        # when several short requests from one batch need the same replay.
        for req in reversed(ready):
            # Native preemption fences outstanding writes, drains deliverable
            # tokens and restarts from a verified local or external prefix.
            sched._preempt_request(req, now)


class StreamLifecycle:
    """Pending CPU-only completions and preempted turns removed by native cleanup."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.exhausted = {}
        # Inputs can arrive after the last model slot has been released.
        # A full stream keeps the cumulative length and optional metrics.
        # A failed stream only needs the client index until acknowledged.
        self.closed = {}
        self.preempted = []
        self.outbox = defaultdict(EngineCoreOutputs)

    def length_output(self, client, req_id, length, metrics):
        self.outbox[client].outputs.append(
            EngineCoreOutput(
                req_id,
                [],
                finish_reason=FinishReason.LENGTH,
                stop_reason="max_model_len",
                prefill_stats=PrefillStats(num_prompt_tokens=length),
                spec_decode_metrics=metrics,
            )
        )

    def close_input(self, req_id):
        client, _, _ = self.closed.pop(req_id)
        if self.scheduler.finished_req_ids_dict is not None:
            packet = self.outbox[client]
            if packet.finished_requests is None:
                packet.finished_requests = set()
            packet.finished_requests.add(req_id)

    def hold_input(self, req, length, metrics):
        # Physical KV and worker slots are already free. Keep DP affinity until
        # the input closes or the frontend acknowledges a terminal error.
        self.closed[req.request_id] = (req.client_index, length, metrics)
        finished = self.scheduler.finished_req_ids_dict
        if finished is not None:
            finished[req.client_index].discard(req.request_id)

    def wrap_free_request(self, original):
        @wraps(original)
        def free(request, *args, **kwargs):
            result = original(request, *args, **kwargs)
            if request.status == RequestStatus.FINISHED_ERROR:
                inputs = request.streaming_queue
                if inputs is not None:
                    if not inputs or inputs[-1] is not None:
                        # Inputs already in transit must not recreate a dead session.
                        self.hold_input(request, None, None)
                    inputs.clear()
            return result

        return free

    def wrap_schedule(self, original, recovery):
        @wraps(original)
        def schedule(*args, **kwargs):
            if recovery is not None and recovery.pending:
                recovery.replay_ready()
            while self.exhausted:
                req_id, req = self.exhausted.popitem()
                if self.scheduler.requests.get(req_id) is not req or req.is_finished():
                    continue
                length = req.num_prompt_tokens
                metrics = req.spec_decode_metrics
                self.length_output(req.client_index, req_id, length, metrics)
                # Native finish releases scheduler, encoder, and worker slots,
                # even when the caller keeps the input generator open.
                self.scheduler.finish_requests(
                    req_id, RequestStatus.FINISHED_LENGTH_CAPPED
                )
                for update in req.streaming_queue:
                    if update is None:
                        break
                    length += len(update.prompt_token_ids or ())
                    self.length_output(req.client_index, req_id, length, metrics)
                else:
                    self.hold_input(req, length, metrics)
            return original(*args, **kwargs)

        return schedule

    def wrap_finish_requests(self, original):
        @wraps(original)
        def finish(request_ids, finished_status):
            if self.closed:
                if request_ids is None:
                    for req_id in tuple(self.closed):
                        self.close_input(req_id)
                elif isinstance(request_ids, str):
                    if request_ids in self.closed:
                        self.close_input(request_ids)
                else:
                    request_ids = tuple(request_ids)
                    for req_id in request_ids:
                        if req_id in self.closed:
                            self.close_input(req_id)
            return original(request_ids, finished_status)

        return finish

    def after_output(self, outputs):
        for req in self.preempted:
            if (
                self.scheduler.requests.get(req.request_id) is req
                and not req.is_finished()
            ):
                # update_from_output removed the old PREEMPTED entry *after*
                # _handle_stopped_request enqueued the continued session.
                self.scheduler._enqueue_waiting_request(req)
        self.preempted.clear()
        for client, packet in self.outbox.items():
            if client not in outputs:
                outputs[client] = packet
                continue
            batch = outputs[client]
            batch.outputs.extend(packet.outputs)
            if packet.finished_requests:
                batch.finished_requests = (
                    batch.finished_requests or set()
                ) | packet.finished_requests
        self.outbox.clear()
        return outputs


def make_add_request(scheduler, lifecycle):
    original = scheduler.add_request

    @wraps(original)
    def add(request):
        if (
            lifecycle.closed
            and (closed := lifecycle.closed.get(request.request_id)) is not None
        ):
            if request.resumable:
                client, length, metrics = closed
                if length is not None:
                    length += request.num_prompt_tokens
                    lifecycle.length_output(client, request.request_id, length, metrics)
                    lifecycle.closed[request.request_id] = (client, length, metrics)
            else:
                lifecycle.close_input(request.request_id)
            return
        if not request.resumable:
            return original(request)
        session = scheduler.requests.get(request.request_id)
        if session is None:
            result = original(request)
            if request.num_prompt_tokens >= scheduler.max_model_len:
                lifecycle.exhausted[request.request_id] = request
            return result
        update = StreamingUpdate.from_request(request)
        # Preprocessing has already started this grammar's compilation. Keep
        # that exact future with its input, including a switch back to plain text.
        update._ilu_grammar = request.structured_output_request
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            return scheduler._update_request_as_session(session, update)
        assert session.streaming_queue is not None
        session.streaming_queue.append(update)

    return add


def make_update_session(scheduler, groups, lifecycle, offload_turn_hooks):
    original = scheduler._update_request_as_session
    page_size = scheduler.hash_block_size

    @wraps(original)
    def update_session(session, update):
        # Sync verification can materialize more rows than _update_request_with_output
        # delivered when a stop token or max_tokens trims an accepted draft step.
        # The native splice retains only emitted tokens before the computed frontier.
        frontier = min(session.num_computed_tokens, session.num_tokens)
        # A preemption discards physical rows, not the logical prompt and the
        # generated tokens delivered before the final sampled token.
        logical = max(frontier, session.num_prompt_tokens)
        if session.num_preemptions:
            logical = max(logical, session.num_tokens - 1)
        session.num_computed_tokens = logical
        full_context = (
            logical + len(update.prompt_token_ids or ()) >= scheduler.max_model_len
        )
        if full_context:
            # No later append can shorten this session. Skip hashing an
            # exhausted prefix on every rejected turn.
            session._block_hasher = None
        same = same_stream_successor(session, update, frontier)
        valid = frontier if same else max(0, frontier - 1) // page_size * page_size
        valid = contiguous_draft_kv(session, valid)
        for release_turn in offload_turn_hooks:
            release_turn(session.request_id, valid)
        del session.block_hashes[valid // page_size :]
        result = original(session, update)
        session.structured_output_request = getattr(update, "_ilu_grammar", None)
        if full_context:
            # The splice used logical history, but terminal offload still
            # needs the physical prefix and the new successor's validity.
            session.num_computed_tokens = valid
            lifecycle.exhausted[session.request_id] = session
            return result
        if session.use_structured_output:
            session.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        session.skip_reading_prefix_cache = session.get_skip_reading_prefix_cache()
        params = session.sampling_params
        # When prompt scores are requested the worker needs the hidden state of
        # the first scored row. Honor an explicit fresh read for plain text too.
        first_score = None
        if params is not None and params.prompt_logprobs is not None:
            first_score = 0
        elif params is not None and params.prompt_logprob_token_ids is not None:
            first_score = params.prompt_logprob_start or 0
        if first_score is not None:
            valid = min(valid, first_score)
        elif session.skip_reading_prefix_cache:
            valid = 0
        if valid and (
            session.num_in_flight_tokens
            or not scheduler._request_blocks_can_be_freed(session)
            or scheduler.connector is not None
        ):
            valid = 0
        retained = retain_stream_pages(groups, session.request_id, valid, page_size)
        if not retained:
            # Use native deferred frees for outstanding writes and let the next
            # admission adopt valid pages of complex layouts through its lookup.
            scheduler._free_request_blocks(session)
            if first_score is not None:
                # A fresh lookup may jump over the first row even when the
                # caller explicitly permits cache reads for scoring.
                session.skip_reading_prefix_cache = True
        session.num_computed_tokens = retained
        # The resumed turn now starts at/before the gap, or adopts another
        # owner's verified pages on admission. It can rebuild the suffix.
        if getattr(session, "_ilu_draft_kv_gap", None) is not None:
            del session._ilu_draft_kv_gap
        # Send the authoritative length on this turn's first output, including
        # when readmission reuses owned pages and skips the prefix lookup.
        session.prefill_stats = PrefillStats()
        session.prefill_stats.set(session.num_prompt_tokens, retained, 0)
        return result

    return update_session


def make_update_request_with_output(scheduler, publish, lifecycle):
    original = scheduler._update_request_with_output

    @wraps(original)
    def update_and_publish(request, new_token_ids, is_stale=False):
        status = request.status
        if request.resumable and not request.num_output_tokens:
            # The previous turn's stop reason is still needed when its queued
            # successor is applied inside the native output callback.
            request.stop_reason = None
        result = original(request, new_token_ids, is_stale)
        if (
            is_stale
            and status == RequestStatus.PREEMPTED
            and request.resumable
            and result[1]
        ):
            lifecycle.preempted.append(request)
        if publish is not None and status == RequestStatus.RUNNING and not is_stale:
            publish(request, request.num_computed_tokens)
        return result

    return update_and_publish


def make_update_from_output(scheduler, publish, lifecycle, recovery):
    original = scheduler.update_from_output

    @wraps(original)
    def update_from_output(scheduler_output, model_runner_output):
        if recovery is not None and not getattr(
            model_runner_output, "_ilu_draft_kv_written", False
        ):
            recovery.record_skip(scheduler_output)
        samples = model_runner_output.sampled_token_ids
        if publish is None or (samples and all(samples)):
            result = original(scheduler_output, model_runner_output)
            return (
                lifecycle.after_output(result)
                if lifecycle.preempted or lifecycle.outbox
                else result
            )
        # Partial prefill chunks have no sampled token and bypass both the
        # sync and the async output-token callback. Snapshot stale state before
        # the native completion consumes it and publish after verified rollback.
        pending = []
        for req_id, idx in model_runner_output.req_id_to_index.items():
            if (
                samples and samples[idx]
            ) or req_id not in scheduler_output.num_scheduled_tokens:
                continue
            request = scheduler.requests.get(req_id)
            if (
                request is not None
                and request.status == RequestStatus.RUNNING
                and not request.num_stale_output_tokens
            ):
                pending.append(
                    (request, request.num_preemptions, request.num_computed_tokens)
                )
        result = original(scheduler_output, model_runner_output)
        for request, epoch, scheduled_frontier in pending:
            if (
                scheduler.requests.get(request.request_id) is request
                and request.status == RequestStatus.RUNNING
                and request.num_preemptions == epoch
                # Native KV-load recovery rolls affected requests back before
                # it consumes worker outputs. Healthy requests keep their frontier.
                and request.num_computed_tokens == scheduled_frontier
            ):
                publish(
                    request,
                    request.num_computed_tokens - request.num_output_placeholders,
                )
        return (
            lifecycle.after_output(result)
            if lifecycle.preempted or lifecycle.outbox
            else result
        )

    return update_from_output


def make_adopt_computed_blocks(scheduler, original):
    @wraps(original)
    def adopt(
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
    ):
        result = original(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        req = scheduler.requests.get(request_id)
        if (
            req is not None
            and req.resumable
            and req.num_preemptions
            and req.status == RequestStatus.WAITING
            and req.prefill_stats is not None
        ):
            # Native first-prefill accounting skips every turn after a preemption.
            req.prefill_stats.set(
                req.num_prompt_tokens,
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
        return result

    return adopt
