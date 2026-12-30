# SPDX-License-Identifier: Apache-2.0
"""Iluvatar wrappers for ``vllm.v1.engine.core``.

DP prefill synchronization, replacement-request handling and PP initial fill.

Target   : vllm.v1.engine.core.EngineCore.step_with_batch_queue;
           vllm.v1.engine.core.DPEngineCoreProc.{
           _should_throttle_prefills,_process_engine_step,_handle_client_request}
Baseline : v0.31.0 (db9527a468)
Why      : Closed-loop traffic can deliver replacement prefills to DP ranks at
           different decode steps. Letting the first ready rank immediately
           prefill splits a global EP step into real-prefill and dummy/decode
           work, adding a second prefill-sized step to TTFT.
           - VLLM_ILU_DP_ENABLE_SYNC_PREFILLS enables rank-synchronized
           prefills.
           - VLLM_ILU_DP_SYNC_READY_REPLAY includes completed remote-KV SWA
             replays in the pre-scheduling readiness vote.
           - VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS bounds how many model steps a
           partial prefill may wait before fail-open.
           - VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS bounds the post-completion wait
           for a replacement request before the rank enters a dummy batch.
How      : Before scheduling, all DP EngineCore ranks synchronize two CPU
           counters (prefill-ready and decode-busy) over a cloned c10d group,
           isolated from vLLM's DP lifecycle collectives. New and chunked
           prefills are deferred for a bounded number of steps, then fail open
           to prevent starvation. After a rank becomes empty, a bounded queue
           wait covers the short output/input replacement round trip.
           This module does not copy either community method. It wraps the live
           methods with two deltas: a pre-scheduling prefill-sync decision and a
           post-execution replacement wait. All other behavior delegates to the
           captured community implementation.
Scope    : Hybrid DP serving and opt-in PP initial fill with DP=1.
Remove   : When upstream offers equivalent DP synchronization and bounded
           admission during PP initial fill.
"""

from __future__ import annotations

import queue
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING

import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    import torch
    from torch.distributed import Store


def _make_pp_prefill_coalesce(orig, max_wait_s: float):
    """Admit arrivals before short initial PP batches within one wait budget.

    Opt-in for PP with DP=1 (sync or async V2). The upstream scheduler and
    executor still own every batch, including empty batches. Waiting stops on
    the first completed batch or when enough prompt tokens are buffered, and is
    never applied to decode or KV-consumer paths.

    Target: EngineCore.step_with_batch_queue at vLLM 341bf7d4.
    Why: early short batches can fill the PP queue before arrivals are admitted.
    How: share one bounded arrival wait across the initial pipeline fill.
    Scope: opt-in PP, DP=1, non-resumable generation only.
    Remove when upstream supports bounded admission during initial PP fill.
    """

    def _uncomputed_prompt_tokens(scheduler) -> int:
        total = 0
        for req in scheduler.running:
            if not req.resumable:
                total += max(0, req.num_prompt_tokens - req.num_computed_tokens)
        for req in getattr(scheduler, "waiting", ()):
            if not getattr(req, "resumable", False):
                total += max(0, req.num_prompt_tokens - req.num_computed_tokens)
        return total

    @wraps(orig)
    def step_with_batch_queue(self):
        config = self.vllm_config
        kv_cfg = config.kv_transfer_config
        if (
            max_wait_s <= 0
            or config.parallel_config.data_parallel_size != 1
            or config.speculative_config is not None
            or (kv_cfg is not None and not getattr(kv_cfg, "is_kv_producer", False))
            or self.is_pooling_model
            or not hasattr(self, "input_queue")
        ):
            return orig(self)

        batches = self.batch_queue
        if not batches:
            self._ilu_pp_initial_fill = True
            self._ilu_pp_coalesce_remaining_s = max_wait_s
            self._ilu_pp_coalesce_last = None

        running = self.scheduler.running
        budget = self.scheduler.max_num_scheduled_tokens
        if (
            getattr(self, "_ilu_pp_initial_fill", False)
            and self._ilu_pp_coalesce_remaining_s > 0
            and 1 <= len(batches) < self.batch_queue_size
            and running
            and not self.scheduler.waiting
            and all(
                request.num_tokens == request.num_prompt_tokens
                and getattr(request, "num_output_placeholders", 0) == 0
                and not request.resumable
                for request in running
            )
        ):
            remaining = sum(
                max(0, request.num_tokens - request.num_computed_tokens)
                for request in running
            )
            state = tuple(
                (request.request_id, request.num_computed_tokens) for request in running
            )
            if (
                remaining < budget
                and getattr(self, "_ilu_pp_coalesce_last", None) != state
            ):
                self._ilu_pp_coalesce_last = state
                while self._ilu_pp_coalesce_remaining_s > 0 and self.is_running():
                    if batches[-1][2].done():
                        break
                    if _uncomputed_prompt_tokens(self.scheduler) >= budget:
                        break
                    slice_s = min(self._ilu_pp_coalesce_remaining_s, 0.002)
                    started = time.monotonic()
                    try:
                        item = self.input_queue.get(timeout=slice_s)
                    except queue.Empty:
                        pass
                    else:
                        self._handle_client_request(*item)
                        self._process_input_queue()
                    finally:
                        self._ilu_pp_coalesce_remaining_s = max(
                            0.0,
                            self._ilu_pp_coalesce_remaining_s
                            - (time.monotonic() - started),
                        )

        result = orig(self)
        if result[0] is not None:
            self._ilu_pp_initial_fill = False
        return result

    return step_with_batch_queue


@dataclass(slots=True)
class DPPrefillSyncState:
    enabled: bool
    max_replacement_wait_s: float
    max_defer_steps: int
    sync_group: dist.ProcessGroup | None
    sync_ready_replay: bool = False
    rearm_after_admission: bool = False
    coalesce_steps: int = 2
    initial_coalesce_s: float = 0.0
    partial_steps: int = 0
    force_throttle: bool = False
    coalesce_exhausted_while_waiting: bool = False
    last_coalesce_wave: int | None = None
    sync_tensor: torch.Tensor | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.enabled:
            import torch

            counters = (
                3 if (self.rearm_after_admission or self.initial_coalesce_s > 0) else 2
            )
            self.sync_tensor = torch.empty(counters, dtype=torch.int32, device="cpu")
        else:
            self.sync_tensor = None

    def update(
        self,
        ready_ranks: int,
        decode_ranks: int,
        dp_size: int,
        *,
        continuing_ranks: int = 0,
        admission_allowed: bool = True,
    ) -> bool:
        # An already-running chunked prefill must keep advancing. This vote is
        # global: otherwise ranks could enter different model/EP schedules.
        if self.rearm_after_admission and continuing_ranks:
            self.partial_steps = 0
            self.force_throttle = False
            return False
        partial_prefill = 0 < ready_ranks < dp_size
        if not partial_prefill:
            self.partial_steps = 0
            self.force_throttle = False
            return False

        self.partial_steps += 1
        defer_limit = self.max_defer_steps
        if decode_ranks == 0:
            defer_limit = min(defer_limit, self.coalesce_steps)
        self.force_throttle = self.partial_steps <= defer_limit
        if self.rearm_after_admission and not self.force_throttle and admission_allowed:
            # Start a new bounded coalescing window after this admission slot.
            # A community cadence veto must not consume the slot: otherwise
            # the two periods can unnecessarily multiply admission latency.
            self.partial_steps = 0
        return self.force_throttle


def _clone_dp_process_group(
    group: dist.ProcessGroup,
    store: Store,
) -> dist.ProcessGroup:
    import torch
    from vllm.distributed.utils import init_gloo_process_group

    timeout = group._get_backend(torch.device("cpu")).options._timeout
    return init_gloo_process_group(
        c10d.PrefixStore("ilu_dp_prefill_sync", store),
        group.rank(),
        group.size(),
        timeout,
    )


def _iter_pre_schedule_waiting(scheduler):
    """Walk the queues that still hold a remote-KV / replay request.

    Community 0.31 Scheduler has no ``skipped_waiting``. Skipped and
    WAITING_FOR_REMOTE_KVS holders go back to ``waiting`` /
    ``kv_holding_waiting``. A leftover ``skipped_waiting`` attribute is
    walked only when a scheduler still exposes it.
    """
    skipped = getattr(scheduler, "skipped_waiting", None)
    if skipped is not None:
        yield from skipped
        return
    yield from getattr(scheduler, "waiting", ())
    yield from getattr(scheduler, "kv_holding_waiting", ())


def _local_prefill_state(
    scheduler,
    sync_ready_replay: bool = False,
) -> tuple[bool, bool]:
    running_decode = any(not request.is_prefill_chunk for request in scheduler.running)
    running_prefill = any(request.is_prefill_chunk for request in scheduler.running)
    if not sync_ready_replay:
        return bool(scheduler.waiting) or running_prefill, running_decode

    # Transport admission is not replay readiness. In particular a fresh PD
    # request can sit in WAITING while allocate_slots fails, before its receive
    # has even started. Do not let that request keep the global gate ready.
    finished_recvs = getattr(scheduler, "finished_recving_kv_req_ids", ())

    def compute_ready(request) -> bool:
        status = getattr(request, "status", None)
        if status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            return getattr(request, "request_id", None) in finished_recvs
        if status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            return False
        if getattr(request, "num_stale_output_tokens", 0) > 0 and not getattr(
            request, "drop_stale_output", False
        ):
            return False
        params = getattr(request, "kv_transfer_params", None) or {}
        # Scheduler.schedule still runs on this rank and can allocate/start
        # the receive during a coalescing window (load_kv_async bypass).
        return not (
            params.get("do_remote_prefill")
            and getattr(request, "num_computed_tokens", 0) == 0
        )

    active = len(scheduler.running) + getattr(
        scheduler, "num_waiting_for_streaming_input", 0
    )
    max_num_active_reqs = getattr(scheduler, "max_num_active_reqs", None)
    has_slot = max_num_active_reqs is None or active < max_num_active_reqs
    queued_ready = has_slot and any(
        compute_ready(r) for r in _iter_pre_schedule_waiting(scheduler)
    )
    return running_prefill or queued_ready, running_decode


def _make_should_throttle_prefills(orig):
    # [ILU override] Wrapper, not a full-method copy. Delta: OR the
    # rank-synchronized force-defer decision with the community policy.
    def _should_throttle_prefills(self) -> bool:
        return self._ilu_dp_prefill_sync_state.force_throttle or orig(self)

    return _should_throttle_prefills


def _make_handle_client_request(orig):
    # [ILU override] A synchronized prefill wave must activate every DP rank.
    # Ignore the community target-engine exclusion because ADD and START_DP_WAVE
    # arrive over independent queues and can otherwise leave the target idle.
    def _handle_client_request(self, request_type, request) -> None:
        from vllm.v1.engine import EngineCoreRequestType

        if request_type == EngineCoreRequestType.START_DP_WAVE:
            prefill_sync_state = getattr(
                self,
                "_ilu_dp_prefill_sync_state",
                None,
            )
            if prefill_sync_state is None:
                import vllm.envs as envs

                sync_prefills = envs.VLLM_ILU_DP_ENABLE_SYNC_PREFILLS
            else:
                sync_prefills = prefill_sync_state.enabled

            if sync_prefills:
                new_wave, _exclude_engine = request
                request = (new_wave, None)

        return orig(self, request_type, request)

    return _handle_client_request


def _make_process_engine_step(orig, *, community_should_throttle=None):
    # [ILU override] Wrapper, not a full-method copy. Deltas:
    # 1) synchronize prefills before delegating to community scheduling;
    # 2) bounded-wait for a replacement after community execution empties
    #    the local scheduler.
    @wraps(orig)
    def _process_engine_step(self) -> bool:
        if not hasattr(self, "_ilu_dp_prefill_sync_state"):
            import vllm.envs as envs

            self._ilu_dp_prefill_sync_state = DPPrefillSyncState(
                enabled=envs.VLLM_ILU_DP_ENABLE_SYNC_PREFILLS,
                max_replacement_wait_s=(
                    envs.VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS / 1000
                ),
                max_defer_steps=envs.VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS,
                sync_group=_clone_dp_process_group(self.dp_group, self.dp_store),
                sync_ready_replay=envs.VLLM_ILU_DP_SYNC_READY_REPLAY,
                rearm_after_admission=envs.VLLM_ILU_DP_PREFILL_REARM,
                initial_coalesce_s=envs.VLLM_ILU_DP_PREFILL_COALESCE_MS / 1000,
            )
        prefill_sync_state = self._ilu_dp_prefill_sync_state
        waiting = False
        running_decode = False
        sync_active = prefill_sync_state.enabled and (
            self.engines_running or self.scheduler.has_unfinished_requests()
        )
        self.scheduler._ilu_ready_replay_throttle = False
        if sync_active:
            state = prefill_sync_state.sync_tensor
            assert state is not None
            track_continuing = state.numel() >= 3

            def _sync_votes() -> tuple[bool, bool, int, int, int]:
                w, rd = _local_prefill_state(
                    self.scheduler,
                    prefill_sync_state.sync_ready_replay,
                )
                state[0] = int(w)
                state[1] = int(rd)
                if track_continuing:
                    state[2] = int(
                        any(
                            request.is_prefill_chunk
                            for request in self.scheduler.running
                        )
                    )
                dist.all_reduce(
                    state,
                    op=dist.ReduceOp.SUM,
                    group=prefill_sync_state.sync_group,
                )
                vals = state.tolist()
                return (
                    w,
                    rd,
                    vals[0],
                    vals[1],
                    (int(vals[2]) if track_continuing else 0),
                )

            (
                waiting,
                running_decode,
                ready_ranks,
                decode_ranks,
                continuing_ranks,
            ) = _sync_votes()

            cur_wave = getattr(self, "current_wave", None)
            if (
                ready_ranks == 0
                or decode_ranks > 0
                or continuing_ranks > 0
                or (
                    cur_wave is not None
                    and prefill_sync_state.last_coalesce_wave is not None
                    and cur_wave != prefill_sync_state.last_coalesce_wave
                )
            ):
                prefill_sync_state.coalesce_exhausted_while_waiting = False

            upstream_throttled = (
                community_should_throttle(self)
                if community_should_throttle is not None
                and (
                    prefill_sync_state.rearm_after_admission
                    or prefill_sync_state.initial_coalesce_s > 0
                )
                else False
            )
            coalesce_allowed = not upstream_throttled
            admission_allowed = (
                not upstream_throttled
                if prefill_sync_state.rearm_after_admission
                else True
            )

            # Opt-in bounded idle-to-prefill burst coalescing: when waking from
            # idle and admission is allowed with only a subset of DP ranks
            # populated, poll in fixed-count synchronized CPU slices (avoiding
            # GPU dummy passes) until all DP ranks receive a request or the
            # budget elapses.
            coalesced_initial_burst = False
            if (
                prefill_sync_state.initial_coalesce_s > 0
                and coalesce_allowed
                and not prefill_sync_state.coalesce_exhausted_while_waiting
                and decode_ranks == 0
                and continuing_ranks == 0
                and 0 < ready_ranks < self.dp_size
                and hasattr(self, "input_queue")
            ):
                coalesced_initial_burst = True
                budget_us = max(
                    1, int(round(prefill_sync_state.initial_coalesce_s * 1_000_000))
                )
                full_rounds, rem_us = divmod(budget_us, 10_000)
                round_slices = [0.010] * full_rounds
                if rem_us > 0 or not round_slices:
                    round_slices.append(rem_us / 1_000_000.0)
                for slice_s in round_slices:
                    if not waiting:
                        try:
                            req = self.input_queue.get(timeout=slice_s)
                        except queue.Empty:
                            pass
                        else:
                            self._handle_client_request(*req)
                    else:
                        time.sleep(slice_s)
                    while True:
                        try:
                            req = self.input_queue.get_nowait()
                        except queue.Empty:
                            break
                        self._handle_client_request(*req)
                    (
                        waiting,
                        running_decode,
                        ready_ranks,
                        decode_ranks,
                        continuing_ranks,
                    ) = _sync_votes()
                    if (
                        ready_ranks >= self.dp_size
                        or ready_ranks == 0
                        or decode_ranks > 0
                        or continuing_ranks > 0
                    ):
                        break
                if decode_ranks == 0 and continuing_ranks == 0 and ready_ranks > 0:
                    prefill_sync_state.coalesce_exhausted_while_waiting = True
                    prefill_sync_state.last_coalesce_wave = cur_wave

            if (
                coalesced_initial_burst
                and decode_ranks == 0
                and continuing_ranks == 0
                and 0 < ready_ranks < self.dp_size
            ):
                # Already spent the full initial_coalesce_s budget waiting for
                # peers; admit immediately without burning extra dummy steps.
                prefill_sync_state.partial_steps = 0
                prefill_sync_state.force_throttle = False
            else:
                prefill_sync_state.update(
                    ready_ranks,
                    decode_ranks,
                    self.dp_size,
                    continuing_ranks=continuing_ranks,
                    admission_allowed=admission_allowed,
                )
            # Preserve the globally agreed replay gate despite local capacity heuristics.
            self.scheduler._ilu_ready_replay_throttle = (
                prefill_sync_state.sync_ready_replay
                and prefill_sync_state.force_throttle
            )
            # Every rank that participates in prefill synchronization must
            # execute exactly one real or dummy worker step. Otherwise worker
            # and EngineCore collectives can advance in different orders.
            self.engines_running = True
            if prefill_sync_state.force_throttle and waiting and not running_decode:
                return False

        executed = orig(self)
        if (
            executed
            and prefill_sync_state.max_replacement_wait_s > 0
            and not self.scheduler.has_unfinished_requests()
        ):
            deadline = time.monotonic() + prefill_sync_state.max_replacement_wait_s
            while not self.scheduler.has_unfinished_requests():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    request = self.input_queue.get(timeout=remaining)
                except queue.Empty:
                    break
                self._handle_client_request(*request)
            self._process_input_queue()

        return executed

    return _process_engine_step


def _kv_connector_output_needs_batch_drain(kv_out) -> bool:
    if kv_out is None:
        return False
    return bool(
        kv_out.finished_sending
        or kv_out.finished_recving
        or kv_out.failed_recving
        or kv_out.invalid_block_ids
        or kv_out.kv_cache_events is not None
        or kv_out.kv_connector_worker_meta is not None
    )


def _has_nonempty_kv_connector_output(kv_out) -> bool:
    if kv_out is None:
        return False
    return _kv_connector_output_needs_batch_drain(kv_out) or (
        kv_out.kv_connector_stats is not None
        and not kv_out.kv_connector_stats.is_empty()
    )


def _make_multiproc_execute_dummy_batch(orig):
    @wraps(orig)
    def execute_dummy_batch(self):
        import vllm.envs as envs

        return self.collective_rpc(
            "execute_dummy_batch",
            unique_reply_rank=self.output_rank,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
        )

    return execute_dummy_batch


def _make_base_executor_execute_dummy_batch(orig):
    @wraps(orig)
    def execute_dummy_batch(self):
        outputs = self.collective_rpc("execute_dummy_batch")
        if not outputs:
            return None
        kv_agg = getattr(self, "kv_output_aggregator", None)
        if kv_agg is not None:
            return kv_agg.aggregate(outputs, output_rank=0)
        return outputs[0]

    return execute_dummy_batch


def _drain_batch_queue_before_dummy_kv(engine_core) -> None:
    batch_queue = getattr(engine_core, "batch_queue", None)
    if not batch_queue:
        return
    out_q = getattr(engine_core, "output_queue", None)
    log_err = getattr(engine_core, "log_error_detail", None)
    while batch_queue:
        future, scheduler_output, exec_model_fut = batch_queue.pop()
        with log_err(scheduler_output) if log_err else nullcontext():
            prev_output = future.result()
            if prev_output is None:
                exec_model_fut.result()
                raise RuntimeError("unexpected error")
        engine_core._process_aborts_queue()
        eco = engine_core.scheduler.update_from_output(scheduler_output, prev_output)
        if out_q is not None and eco:
            for item in eco.items():
                out_q.put_nowait(item)


def _make_engine_core_execute_dummy_batch(orig):
    @wraps(orig)
    def execute_dummy_batch(self):
        from vllm.v1.core.sched.output import SchedulerOutput

        model_output = self.model_executor.execute_dummy_batch()
        kv_out = getattr(model_output, "kv_connector_output", None)
        if not _has_nonempty_kv_connector_output(kv_out):
            return model_output
        if _kv_connector_output_needs_batch_drain(kv_out):
            _drain_batch_queue_before_dummy_kv(self)
        self._process_aborts_queue()
        eco = self.scheduler.update_from_output(
            SchedulerOutput.make_empty(), model_output
        )
        out_q = getattr(self, "output_queue", None)
        if out_q is not None and eco:
            for item in eco.items():
                out_q.put_nowait(item)
        return model_output

    return execute_dummy_batch
