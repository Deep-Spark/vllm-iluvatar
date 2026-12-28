# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the Iluvatar DP EngineCore wrappers."""

from __future__ import annotations

import inspect
import queue
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch.distributed as dist
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import DPEngineCoreProc, EngineCore
from vllm.v1.request import RequestStatus

from vllm_iluvatar.ilu_patch import general_patch
from vllm_iluvatar.ilu_patch.general_patches.engine import patch_core
from vllm_iluvatar.v1.engine import core


def _request(*, is_prefill_chunk: bool):
    return SimpleNamespace(is_prefill_chunk=is_prefill_chunk)


def test_community_method_fingerprints_match():
    assert general_patch.source_sha(
        inspect.getsource(DPEngineCoreProc._should_throttle_prefills)
    ) == general_patch.source_sha(patch_core.SHOULD_THROTTLE_PREFILLS)
    assert general_patch.source_sha(
        inspect.getsource(DPEngineCoreProc._process_engine_step)
    ) == general_patch.source_sha(patch_core.PROCESS_ENGINE_STEP)
    assert general_patch.source_sha(
        inspect.getsource(DPEngineCoreProc._handle_client_request)
    ) == general_patch.source_sha(patch_core.HANDLE_CLIENT_REQUEST)


def _engine(
    *,
    waiting=(),
    running=(),
    sync=True,
    grace_s=0.0,
    max_defer_steps=8,
    initialized=True,
    engines_running=True,
):
    scheduler = SimpleNamespace(
        waiting=list(waiting),
        skipped_waiting=[],
        running=list(running),
        has_unfinished_requests=lambda: bool(scheduler.waiting or scheduler.running),
    )
    engine = SimpleNamespace(
        scheduler=scheduler,
        engines_running=engines_running,
        dp_group=object(),
        dp_store=object(),
        dp_size=4,
        input_queue=queue.Queue(),
        _process_input_queue=lambda: None,
        _handle_client_request=lambda *_: None,
    )
    if initialized:
        engine._ilu_dp_prefill_sync_state = core.DPPrefillSyncState(
            enabled=sync,
            max_replacement_wait_s=grace_s,
            max_defer_steps=max_defer_steps,
            sync_group=engine.dp_group if sync else None,
        )
    return engine


def test_local_prefill_state_distinguishes_decode():
    scheduler = SimpleNamespace(
        waiting=[object()],
        skipped_waiting=[],
        running=[_request(is_prefill_chunk=False)],
    )
    assert core._local_prefill_state(scheduler) == (True, True)


def test_local_prefill_state_includes_running_chunks_but_not_blocked_waiting():
    scheduler = SimpleNamespace(
        waiting=[],
        skipped_waiting=[object()],
        running=[_request(is_prefill_chunk=True)],
    )
    assert core._local_prefill_state(scheduler) == (True, False)

    scheduler.running.clear()
    assert core._local_prefill_state(scheduler) == (False, False)


def test_local_prefill_state_includes_ready_remote_replay():
    request = SimpleNamespace(
        request_id="replay",
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
        replay_start=0,
    )
    scheduler = SimpleNamespace(
        waiting=[],
        skipped_waiting=[request],
        running=[],
        finished_recving_kv_req_ids={"replay"},
    )
    assert core._local_prefill_state(scheduler, sync_ready_replay=True) == (
        True,
        False,
    )

    scheduler.finished_recving_kv_req_ids.clear()
    assert core._local_prefill_state(scheduler, sync_ready_replay=True) == (
        False,
        False,
    )

    request.status = RequestStatus.WAITING
    request.replay_start = 13_372
    assert core._local_prefill_state(scheduler, sync_ready_replay=True) == (
        True,
        False,
    )


def test_local_prefill_state_uses_community_waiting_queues():
    request = SimpleNamespace(
        request_id="replay",
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
        replay_start=0,
    )
    scheduler = SimpleNamespace(
        waiting=[],
        kv_holding_waiting=[request],
        running=[],
        finished_recving_kv_req_ids={"replay"},
    )
    assert core._local_prefill_state(scheduler, sync_ready_replay=True) == (
        True,
        False,
    )
    scheduler.finished_recving_kv_req_ids.clear()
    assert core._local_prefill_state(scheduler, sync_ready_replay=True) == (
        False,
        False,
    )


def test_prefill_sync_state_is_initialized_once_from_env(monkeypatch):
    import vllm.envs as envs

    engine = _engine(initialized=False)
    cloned_group = object()
    seen_tensors = []

    monkeypatch.setattr(envs, "VLLM_ILU_DP_ENABLE_SYNC_PREFILLS", True)
    monkeypatch.setattr(envs, "VLLM_ILU_DP_SYNC_READY_REPLAY", True)
    monkeypatch.setattr(
        envs,
        "VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS",
        3,
    )
    monkeypatch.setattr(envs, "VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS", 7.0)
    monkeypatch.setattr(
        core,
        "_clone_dp_process_group",
        lambda group, store: cloned_group,
    )

    def all_reduce(state, op, group):
        assert group is cloned_group
        seen_tensors.append(state)
        state.zero_()

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    wrapped = core._make_process_engine_step(lambda _self: False)

    assert wrapped(engine) is False
    assert wrapped(engine) is False
    prefill_sync_state = engine._ilu_dp_prefill_sync_state
    assert prefill_sync_state.max_defer_steps == 3
    assert prefill_sync_state.max_replacement_wait_s == 0.007
    assert prefill_sync_state.sync_ready_replay is True
    assert prefill_sync_state.sync_group is cloned_group
    assert seen_tensors[0] is seen_tensors[1]


def test_partial_prefill_is_deferred_while_peers_decode(monkeypatch):
    engine = _engine(waiting=[object()], engines_running=False)
    called = False

    def orig(_self):
        nonlocal called
        called = True
        return True

    def all_reduce(state, op, group):
        state[0] = 1
        state[1] = 3

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    wrapped = core._make_process_engine_step(orig)

    assert wrapped(engine) is False
    assert called is False
    assert engine.engines_running is True
    assert engine._ilu_dp_prefill_sync_state.force_throttle is True


def test_running_prefill_chunk_is_deferred_while_peers_decode(monkeypatch):
    engine = _engine(running=[_request(is_prefill_chunk=True)])

    def all_reduce(state, op, group):
        state[0] = 1
        state[1] = 3

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    wrapped = core._make_process_engine_step(lambda _self: True)

    assert wrapped(engine) is False
    assert engine._ilu_dp_prefill_sync_state.force_throttle is True


def test_all_ready_ranks_release_prefill_together(monkeypatch):
    engine = _engine(waiting=[object()])

    def all_reduce(state, op, group):
        state[0] = 4
        state[1] = 0

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    wrapped = core._make_process_engine_step(lambda _self: True)

    assert wrapped(engine) is True
    assert engine._ilu_dp_prefill_sync_state.force_throttle is False


def test_partial_prefill_is_released_after_bounded_decode_wait(monkeypatch):
    engine = _engine(waiting=[object()], max_defer_steps=2)
    calls = 0

    def orig(_self):
        nonlocal calls
        calls += 1
        return True

    def all_reduce(state, op, group):
        state[0] = 1
        state[1] = 3

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    wrapped = core._make_process_engine_step(orig)

    assert wrapped(engine) is False
    assert wrapped(engine) is False
    assert wrapped(engine) is True
    assert calls == 1
    assert engine._ilu_dp_prefill_sync_state.force_throttle is False


def test_throttle_wrapper_preserves_upstream_decision():
    wrapped = core._make_should_throttle_prefills(lambda _self: True)
    engine = _engine(initialized=True)
    assert wrapped(engine) is True

    engine._ilu_dp_prefill_sync_state.force_throttle = True
    assert wrapped(engine) is True


def test_idle_engine_skips_prefill_collective(monkeypatch):
    engine = _engine(engines_running=False)

    def unexpected_all_reduce(*args, **kwargs):
        raise AssertionError("idle rank entered prefill collective")

    monkeypatch.setattr(dist, "all_reduce", unexpected_all_reduce)
    wrapped = core._make_process_engine_step(lambda _self: False)

    assert wrapped(engine) is False
    assert engine.engines_running is False


def test_sync_prefill_start_wave_does_not_exclude_target():
    captured = []

    def orig(_self, request_type, request):
        captured.append((request_type, request))

    engine = _engine()
    wrapped = core._make_handle_client_request(orig)
    wrapped(
        engine,
        EngineCoreRequestType.START_DP_WAVE,
        (7, 2),
    )

    assert captured == [(EngineCoreRequestType.START_DP_WAVE, (7, None))]


def test_disabled_sync_preserves_start_wave_exclusion():
    captured = []

    def orig(_self, request_type, request):
        captured.append((request_type, request))

    engine = _engine(sync=False)
    wrapped = core._make_handle_client_request(orig)
    wrapped(
        engine,
        EngineCoreRequestType.START_DP_WAVE,
        (7, 2),
    )

    assert captured == [(EngineCoreRequestType.START_DP_WAVE, (7, 2))]


class _PPArrivals:
    def __init__(self, *items):
        self.items = deque(items)
        self.timeouts = []

    def get(self, timeout):
        self.timeouts.append(timeout)
        if not self.items:
            raise queue.Empty
        return self.items.popleft()


def _pp_request(name):
    return SimpleNamespace(
        request_id=name,
        num_tokens=85909,
        num_prompt_tokens=85909,
        num_computed_tokens=79040,
        resumable=False,
    )


def _pp_batch():
    # Match EngineCore.batch_queue: (output future, scheduler output, exec future).
    return Future(), None, Future()


def _pp_engine():
    engine = SimpleNamespace(
        batch_queue=deque(),
        batch_queue_size=8,
        is_running=lambda: True,
        is_pooling_model=False,
        scheduler=SimpleNamespace(
            running=[_pp_request("a")],
            waiting=[],
            max_num_scheduled_tokens=2048,
        ),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=1),
            scheduler_config=SimpleNamespace(async_scheduling=False),
            speculative_config=None,
            kv_transfer_config=None,
        ),
        input_queue=_PPArrivals(
            ("add", _pp_request("b")),
            ("add", _pp_request("c")),
        ),
        scheduled=[],
        _ilu_pp_initial_fill=True,
        _ilu_pp_coalesce_remaining_s=0.2,
    )
    engine._handle_client_request = lambda kind, request: (
        engine.scheduler.running.append(request)
    )
    engine._process_input_queue = lambda: None
    return engine


def _pp_original_step(engine):
    left = 2048
    for request in engine.scheduler.running:
        take = min(left, max(0, request.num_tokens - request.num_computed_tokens))
        request.num_computed_tokens += take
        left -= take
    engine.scheduled.append(2048 - left)
    engine.batch_queue.appendleft(_pp_batch())
    if len(engine.batch_queue) == 8:
        engine.batch_queue.pop()
        return {}, True
    return None, left < 2048


def test_pp_community_method_fingerprint_matches():
    assert (
        general_patch.source_sha(
            inspect.getsource(inspect.unwrap(EngineCore.step_with_batch_queue))
        )
        == patch_core.PP_BATCH_STEP_SOURCE_SHA
    )


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_pp_arrivals_fill_partial_batches_before_first_result(async_scheduling):
    engine = _pp_engine()
    engine.vllm_config.scheduler_config.async_scheduling = async_scheduling
    wrapped = core._make_pp_prefill_coalesce(_pp_original_step, 0.2)
    for _ in range(8):
        wrapped(engine)
    assert engine.scheduled == [2048] * 8
    assert len(engine.input_queue.timeouts) == 2
    assert engine._ilu_pp_initial_fill is False


def test_pp_disabled_preserves_short_and_empty_batches():
    engine = _pp_engine()
    wrapped = core._make_pp_prefill_coalesce(_pp_original_step, 0)
    for _ in range(8):
        wrapped(engine)
    assert engine.scheduled == [2048, 2048, 2048, 725, 0, 0, 0, 0]
    assert engine.input_queue.timeouts == []


def test_pp_new_idle_wave_resets_budget_and_prior_state():
    engine = _pp_engine()
    engine._ilu_pp_initial_fill = False
    engine._ilu_pp_coalesce_remaining_s = 0
    engine._ilu_pp_coalesce_last = (("a", 85184),)
    wrapped = core._make_pp_prefill_coalesce(_pp_original_step, 0.2)
    for _ in range(8):
        wrapped(engine)
    assert engine.scheduled == [2048] * 8
    assert len(engine.input_queue.timeouts) == 2


def test_pp_wait_budget_is_shared_across_gaps(monkeypatch):
    engine = _pp_engine()
    engine.batch_queue.extend([_pp_batch(), _pp_batch()])
    engine.scheduler.running[0].num_computed_tokens = 85909
    wrapped = core._make_pp_prefill_coalesce(lambda _: (None, False), 0.2)
    times = iter([0, 0.15, 0.16, 0.22])
    monkeypatch.setattr(core.time, "monotonic", lambda: next(times))
    wrapped(engine)
    engine.scheduler.running[-1].num_computed_tokens = 85909
    wrapped(engine)
    assert engine.input_queue.timeouts == pytest.approx([0.002, 0.002])
    assert engine._ilu_pp_coalesce_remaining_s == 0
    engine.scheduler.running[-1].num_computed_tokens = 85909
    wrapped(engine)
    assert len(engine.input_queue.timeouts) == 2


def test_pp_unchanged_state_waits_only_once(monkeypatch):
    engine = _pp_engine()
    engine.input_queue = _PPArrivals()
    engine.batch_queue.extend([_pp_batch(), _pp_batch()])
    engine.scheduler.running[0].num_computed_tokens = 85909
    wrapped = core._make_pp_prefill_coalesce(lambda _: (None, False), 0.2)

    # Complete the oldest batch during the first empty wait. There is still
    # budget left, but an unchanged prompt state must not start another wait.
    def empty_then_complete(timeout):
        engine.input_queue.timeouts.append(timeout)
        engine.batch_queue[-1][2].set_result(None)
        raise queue.Empty

    engine.input_queue.get = empty_then_complete
    times = iter([0, 0.001])
    monkeypatch.setattr(core.time, "monotonic", lambda: next(times))
    wrapped(engine)
    assert engine._ilu_pp_coalesce_remaining_s == pytest.approx(0.199)
    engine.batch_queue[-1] = _pp_batch()
    wrapped(engine)
    assert engine.input_queue.timeouts == [0.002]


@pytest.mark.parametrize(
    "skip",
    [
        "decode",
        "after_result",
        "dp",
        "output_placeholders",
        "kv",
        "spec",
        "pool",
        "resumable",
        "in_process",
    ],
)
def test_pp_other_execution_paths_delegate_without_wait(skip):
    engine = _pp_engine()
    engine.batch_queue.extend([_pp_batch(), _pp_batch()])
    engine.scheduler.running[0].num_computed_tokens = 85909
    if skip == "decode":
        engine.scheduler.running[0].num_tokens += 1
    elif skip == "after_result":
        engine._ilu_pp_initial_fill = False
    elif skip == "dp":
        engine.vllm_config.parallel_config.data_parallel_size = 2
    elif skip == "output_placeholders":
        engine.scheduler.running[0].num_output_placeholders = 1
    elif skip == "kv":
        engine.vllm_config.kv_transfer_config = object()
    elif skip == "spec":
        engine.vllm_config.speculative_config = object()
    elif skip == "pool":
        engine.is_pooling_model = True
    elif skip == "resumable":
        engine.scheduler.running[0].resumable = True
    else:
        del engine.input_queue
    expected = (None, False)
    assert core._make_pp_prefill_coalesce(lambda _: expected, 0.2)(engine) is expected
    if hasattr(engine, "input_queue"):
        assert engine.input_queue.timeouts == []


@pytest.mark.parametrize("stop", ["completed_batch", "stopped_engine"])
def test_pp_wait_stops_before_reading_arrivals(stop):
    engine = _pp_engine()
    engine.batch_queue.append(_pp_batch())
    engine.scheduler.running[0].num_computed_tokens = 85909
    if stop == "completed_batch":
        engine.batch_queue[-1][2].set_result(None)
    else:
        engine.is_running = lambda: False
    expected = (None, False)
    assert core._make_pp_prefill_coalesce(lambda _: expected, 0.2)(engine) is expected
    assert engine.input_queue.timeouts == []


def test_pp_empty_slice_retries_until_wait_budget_expires(monkeypatch):
    engine = _pp_engine()
    engine.input_queue = _PPArrivals()
    engine.batch_queue.append(_pp_batch())
    engine.scheduler.running[0].num_computed_tokens = 85909
    engine._ilu_pp_coalesce_remaining_s = 0.005
    # Use a deterministic clock: no wall-clock busy waiting in the test.
    times = iter([0, 0.002, 0.002, 0.004, 0.004, 0.005])
    monkeypatch.setattr(core.time, "monotonic", lambda: next(times))
    expected = (None, False)
    assert core._make_pp_prefill_coalesce(lambda _: expected, 0.005)(engine) is expected
    assert engine.input_queue.timeouts == pytest.approx([0.002, 0.002, 0.001])
    assert engine._ilu_pp_coalesce_remaining_s == 0


@pytest.mark.parametrize(
    "pp_ms,sync,wait_ms",
    [(0, False, 0), (2, False, 5), (0, True, 0), (0, True, 5), (2, True, 5)],
)
def test_scheduling_registration_gates_and_retry(monkeypatch, pp_ms, sync, wait_ms):
    import vllm.envs as envs
    from vllm.v1.engine import core as upstream

    class Engine(EngineCore):
        pass

    class DP(DPEngineCoreProc):
        pass

    monkeypatch.setattr(upstream, "EngineCore", Engine)
    monkeypatch.setattr(upstream, "DPEngineCoreProc", DP)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    for flag, value in (
        ("VLLM_ILU_PP_PREFILL_COALESCE_MS", pp_ms),
        ("VLLM_ILU_DP_ENABLE_SYNC_PREFILLS", sync),
        ("VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS", wait_ms),
        ("VLLM_ILU_PATCH_CHECK_FINGERPRINT", True),
    ):
        monkeypatch.setitem(vars(envs), flag, value)

    def bindings():
        return (
            Engine.step_with_batch_queue,
            DP._should_throttle_prefills,
            DP._process_engine_step,
            DP._handle_client_request,
        )

    original = bindings()
    if pp_ms and sync and wait_ms:
        with monkeypatch.context() as ctx:
            ctx.setattr(patch_core, "HANDLE_CLIENT_REQUEST", "upstream changed")
            with pytest.raises(RuntimeError, match="_handle_client_request"):
                patch_core.register()
        assert bindings() == original
        assert patch_core.__name__ not in general_patch._APPLIED

    if sync and wait_ms:
        from vllm_iluvatar import envs as ilu_envs

        # Exercise the real reader even when vLLM has cached a valid value.
        key = "VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS"
        read_env = envs.__getattr__
        with monkeypatch.context() as ctx:
            ctx.delitem(vars(envs), key, raising=False)
            ctx.setattr(
                envs,
                "__getattr__",
                lambda name: ilu_envs._lookup_local(key)
                if name == key
                else read_env(name),
            )
            ctx.setenv(key, "invalid")
            with pytest.raises(ValueError, match=key):
                patch_core.register()
        assert bindings() == original
        assert patch_core.__name__ not in general_patch._APPLIED
        monkeypatch.setitem(vars(envs), key, 8)

    patch_core.register()
    installed = bindings()
    assert (installed[0] is not original[0]) == (pp_ms > 0)
    for new, old in zip(installed[1:], original[1:]):
        assert (new is not old) == (sync and wait_ms > 0)
    assert Engine.get_kv_cache_group_metadata is EngineCore.get_kv_cache_group_metadata
    patch_core.register()
    assert bindings() == installed


def test_execute_dummy_batch_drains_batch_queue_before_kv_harvest():
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )

    events_seen = []
    out_q = queue.SimpleQueue()

    def make_output(safe):
        return ModelRunnerOutput.with_kv_conn_output_only(
            KVConnectorOutput(
                kv_connector_worker_meta=RegistrationSafety(
                    {("req-1", "epoch-1", 0, safe)}
                )
            )
        )

    prev_fut_1 = Future()
    prev_fut_1.set_result(make_output(False))
    prev_fut_2 = Future()
    prev_fut_2.set_result(make_output(False))
    dummy_out = make_output(True)

    # EngineCore appends new entries on the left and drains from the right (FIFO).
    queue_entries = deque()
    queue_entries.appendleft((prev_fut_1, SimpleNamespace(step=1), prev_fut_1))
    queue_entries.appendleft((prev_fut_2, SimpleNamespace(step=2), prev_fut_2))

    engine = SimpleNamespace(
        batch_queue=queue_entries,
        output_queue=out_q,
        capture_iteration_details=lambda *a: pytest.fail(
            "drain must not re-enter capture_iteration_details"
        ),
        _attach_iteration_details=lambda *a: pytest.fail(
            "drain must not attach nested iteration details"
        ),
        model_executor=SimpleNamespace(execute_dummy_batch=lambda: dummy_out),
        _process_aborts_queue=lambda: None,
        scheduler=SimpleNamespace(
            update_from_output=lambda sched_out, model_out: (
                events_seen.extend(
                    sorted(
                        model_out.kv_connector_output.kv_connector_worker_meta.events
                    )
                )
                or {0: ("step", getattr(sched_out, "step", 0))}
            )
        ),
    )

    wrapper = core._make_engine_core_execute_dummy_batch(lambda _: None)
    assert wrapper(engine) is dummy_out
    assert not engine.batch_queue
    assert events_seen == [
        ("req-1", "epoch-1", 0, False),
        ("req-1", "epoch-1", 0, False),
        ("req-1", "epoch-1", 0, True),
    ]
    assert out_q.get_nowait() == (0, ("step", 1))
    assert out_q.get_nowait() == (0, ("step", 2))
    assert out_q.get_nowait() == (0, ("step", 0))

    # prev_output is None must invoke exec_model_fut.result() and raise RuntimeError.
    none_fut = Future()
    none_fut.set_result(None)
    exec_fut = Future()
    exec_fut.set_result(None)
    exec_calls = []

    class _TrackedExecFut:
        def result(self):
            exec_calls.append("called")
            return exec_fut.result()

    none_engine = SimpleNamespace(
        batch_queue=deque([(none_fut, SimpleNamespace(step=3), _TrackedExecFut())]),
        output_queue=queue.SimpleQueue(),
        model_executor=SimpleNamespace(execute_dummy_batch=lambda: dummy_out),
        _process_aborts_queue=lambda: pytest.fail("unexpected abort processing"),
        scheduler=SimpleNamespace(
            update_from_output=lambda *a: pytest.fail("unexpected scheduler update")
        ),
    )
    with pytest.raises(RuntimeError, match="unexpected error"):
        wrapper(none_engine)
    assert exec_calls == ["called"]

    # Empty dummy KV output must leave batch_queue untouched.
    class _FailIfDrainedFut:
        def result(self):
            pytest.fail("unexpected batch_queue drain")

    pending_fut = _FailIfDrainedFut()
    empty_engine = SimpleNamespace(
        batch_queue=deque([(pending_fut, SimpleNamespace(step=2), pending_fut)]),
        output_queue=queue.SimpleQueue(),
        model_executor=SimpleNamespace(
            execute_dummy_batch=lambda: ModelRunnerOutput.with_kv_conn_output_only(
                KVConnectorOutput()
            )
        ),
        _process_aborts_queue=lambda: pytest.fail("unexpected abort processing"),
        scheduler=SimpleNamespace(
            update_from_output=lambda *a: pytest.fail("unexpected scheduler update")
        ),
    )
    wrapper(empty_engine)
    assert len(empty_engine.batch_queue) == 1


def test_execute_dummy_batch_stats_only_skips_batch_queue_drain():
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

    class _NonEmptyStats:
        def is_empty(self):
            return False

    stats_out = ModelRunnerOutput.with_kv_conn_output_only(
        KVConnectorOutput(kv_connector_stats=_NonEmptyStats())
    )

    class _FailIfDrainedFut:
        def result(self):
            pytest.fail("unexpected batch_queue drain")

    pending_fut = _FailIfDrainedFut()
    seen_outputs = []
    out_q = queue.SimpleQueue()
    engine = SimpleNamespace(
        batch_queue=deque([(pending_fut, SimpleNamespace(step=1), pending_fut)]),
        output_queue=out_q,
        model_executor=SimpleNamespace(execute_dummy_batch=lambda: stats_out),
        _process_aborts_queue=lambda: None,
        scheduler=SimpleNamespace(
            update_from_output=lambda sched_out, model_out: (
                seen_outputs.append(model_out) or {0: ("stats", 0)}
            )
        ),
    )
    wrapper = core._make_engine_core_execute_dummy_batch(lambda _: None)
    assert wrapper(engine) is stats_out
    assert len(engine.batch_queue) == 1
    assert seen_outputs == [stats_out]
    assert out_q.get_nowait() == (0, ("stats", 0))


def test_execute_dummy_batch_delayed_future_and_exception():
    import threading

    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )

    def make_output(safe):
        return ModelRunnerOutput.with_kv_conn_output_only(
            KVConnectorOutput(
                kv_connector_worker_meta=RegistrationSafety(
                    {("req-1", "epoch-1", 0, safe)}
                )
            )
        )

    wrapper = core._make_engine_core_execute_dummy_batch(lambda _: None)

    # Delayed head Future resolves on background thread; output delivered exactly once.
    delayed_fut = Future()
    dummy_out = make_output(True)
    events_seen = []
    out_q = queue.SimpleQueue()
    delayed_engine = SimpleNamespace(
        batch_queue=deque([(delayed_fut, SimpleNamespace(step=1), delayed_fut)]),
        output_queue=out_q,
        model_executor=SimpleNamespace(execute_dummy_batch=lambda: dummy_out),
        _process_aborts_queue=lambda: None,
        scheduler=SimpleNamespace(
            update_from_output=lambda sched_out, model_out: (
                events_seen.extend(
                    sorted(
                        model_out.kv_connector_output.kv_connector_worker_meta.events
                    )
                )
                or {0: ("step", getattr(sched_out, "step", 0))}
            )
        ),
    )

    def _resolve():
        import time

        time.sleep(0.02)
        delayed_fut.set_result(make_output(False))

    t = threading.Thread(target=_resolve)
    t.start()
    try:
        assert wrapper(delayed_engine) is dummy_out
    finally:
        t.join(timeout=2.0)
    assert not delayed_engine.batch_queue
    assert events_seen == [
        ("req-1", "epoch-1", 0, False),
        ("req-1", "epoch-1", 0, True),
    ]
    assert out_q.get_nowait() == (0, ("step", 1))
    assert out_q.get_nowait() == (0, ("step", 0))
    assert out_q.empty()

    # Head Future raising an exception propagates, logs error detail, and skips dummy update.
    err_sched = SimpleNamespace(step=2)
    logged_err_scheds = []

    def _log_err(sched_out):
        from contextlib import nullcontext

        logged_err_scheds.append(sched_out)
        return nullcontext()

    sample_fut = Future()
    sample_fut.set_exception(RuntimeError("worker step boom"))
    exec_fut = Future()
    exec_engine = SimpleNamespace(
        batch_queue=deque([(sample_fut, err_sched, exec_fut)]),
        output_queue=queue.SimpleQueue(),
        log_error_detail=_log_err,
        model_executor=SimpleNamespace(execute_dummy_batch=lambda: dummy_out),
        _process_aborts_queue=lambda: pytest.fail("unexpected abort processing"),
        scheduler=SimpleNamespace(
            update_from_output=lambda *a: pytest.fail("unexpected scheduler update")
        ),
    )
    with pytest.raises(RuntimeError, match="worker step boom"):
        wrapper(exec_engine)
    assert logged_err_scheds == [err_sched]
    assert not exec_fut.done()


def test_initial_coalesce_registration_gate_without_replacement_wait(monkeypatch):
    import vllm.envs as envs
    from vllm.v1.engine import core as upstream

    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.engine import patch_core

    class Engine(EngineCore):
        pass

    class DP(DPEngineCoreProc):
        pass

    monkeypatch.setattr(upstream, "EngineCore", Engine)
    monkeypatch.setattr(upstream, "DPEngineCoreProc", DP)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    for flag, value in (
        ("VLLM_ILU_PP_PREFILL_COALESCE_MS", 0.0),
        ("VLLM_ILU_DP_ENABLE_SYNC_PREFILLS", True),
        ("VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS", 0.0),
        ("VLLM_ILU_DP_PREFILL_COALESCE_MS", 300.0),
        ("VLLM_ILU_PATCH_CHECK_FINGERPRINT", True),
    ):
        monkeypatch.setitem(vars(envs), flag, value)

    orig_step = DP._process_engine_step
    patch_core.register()
    assert DP._process_engine_step is not orig_step
    assert Engine.step_with_batch_queue is EngineCore.step_with_batch_queue


def test_initial_coalesce_waits_in_cpu_loop_until_all_dp_ranks_ready(monkeypatch):
    engine = _engine(waiting=[], engines_running=True)
    engine._ilu_dp_prefill_sync_state = core.DPPrefillSyncState(
        enabled=True,
        max_replacement_wait_s=0.0,
        max_defer_steps=8,
        sync_group=engine.dp_group,
        rearm_after_admission=True,
        initial_coalesce_s=0.050,
    )
    votes = [(1, 0, 0), (2, 0, 0), (4, 0, 0)]
    vote_idx = 0
    queued = []

    def handle_req(*item):
        queued.append(item)
        engine.scheduler.waiting.append(object())

    engine._handle_client_request = handle_req

    def all_reduce(state, op, group):
        nonlocal vote_idx
        r, d, c = votes[min(vote_idx, len(votes) - 1)]
        vote_idx += 1
        state[0], state[1], state[2] = r, d, c
        if vote_idx == 2:
            engine.input_queue.put(("ADD", "req"))

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(core.time, "sleep", lambda _: None)

    orig_calls = 0

    def orig(_self):
        nonlocal orig_calls
        orig_calls += 1
        return True

    wrapped = core._make_process_engine_step(orig)
    assert wrapped(engine) is True
    assert vote_idx == 3
    assert orig_calls == 1
    assert len(queued) == 1
    assert engine._ilu_dp_prefill_sync_state.force_throttle is False


def test_initial_coalesce_admits_partial_burst_after_budget_without_dummy_steps(
    monkeypatch,
):
    engine = _engine(waiting=[object()], engines_running=True)
    engine._ilu_dp_prefill_sync_state = core.DPPrefillSyncState(
        enabled=True,
        max_replacement_wait_s=0.0,
        max_defer_steps=8,
        sync_group=engine.dp_group,
        rearm_after_admission=True,
        initial_coalesce_s=0.030,
    )
    sleeps = []
    votes = 0

    def all_reduce(state, op, group):
        nonlocal votes
        votes += 1
        state[0], state[1], state[2] = 2, 0, 0

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(core.time, "sleep", lambda s: sleeps.append(s))

    orig_calls = 0

    def orig(_self):
        nonlocal orig_calls
        orig_calls += 1
        return True

    wrapped = core._make_process_engine_step(orig)
    assert wrapped(engine) is True
    assert len(sleeps) == 3
    assert votes == 4
    assert orig_calls == 1
    assert engine._ilu_dp_prefill_sync_state.force_throttle is False
    assert engine._ilu_dp_prefill_sync_state.partial_steps == 0


def test_initial_coalesce_skips_when_community_throttles_and_no_repeat_sleep(
    monkeypatch,
):
    engine = _engine(waiting=[object()], engines_running=True)
    engine._ilu_dp_prefill_sync_state = core.DPPrefillSyncState(
        enabled=True,
        max_replacement_wait_s=0.0,
        max_defer_steps=8,
        sync_group=engine.dp_group,
        rearm_after_admission=True,
        initial_coalesce_s=0.030,
    )
    sleeps = []
    votes = 0

    def all_reduce(state, op, group):
        nonlocal votes
        votes += 1
        state[0], state[1], state[2] = 2, 0, 0

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(core.time, "sleep", lambda s: sleeps.append(s))

    wrapped_throttled = core._make_process_engine_step(
        lambda _self: True, community_should_throttle=lambda _self: True
    )
    assert wrapped_throttled(engine) is False
    assert sleeps == []
    assert votes == 1
    assert engine._ilu_dp_prefill_sync_state.force_throttle is True

    engine._ilu_dp_prefill_sync_state.force_throttle = False
    wrapped_blocked = core._make_process_engine_step(
        lambda _self: False, community_should_throttle=lambda _self: False
    )
    assert wrapped_blocked(engine) is False
    assert len(sleeps) == 3
    assert wrapped_blocked(engine) is False
    assert len(sleeps) == 3


def test_initial_coalesce_sub_10ms_budget_clamps_slice(monkeypatch):
    engine = _engine(waiting=[object()], engines_running=True)
    engine._ilu_dp_prefill_sync_state = core.DPPrefillSyncState(
        enabled=True,
        max_replacement_wait_s=0.0,
        max_defer_steps=8,
        sync_group=engine.dp_group,
        rearm_after_admission=True,
        initial_coalesce_s=0.002,
    )
    sleeps = []

    def all_reduce(state, op, group):
        state[0], state[1], state[2] = 2, 0, 0

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(core.time, "sleep", lambda s: sleeps.append(s))
    wrapped = core._make_process_engine_step(lambda _self: True)
    assert wrapped(engine) is True
    assert sleeps == pytest.approx([0.002])


@pytest.mark.parametrize(
    ("budget_s", "expected_slices"),
    [
        (0.014, [0.010, 0.004]),
        (0.016, [0.010, 0.006]),
    ],
)
def test_initial_coalesce_non_multiple_10ms_budget_exact_remainder(
    monkeypatch, budget_s, expected_slices
):
    engine = _engine(waiting=[object()], engines_running=True)
    engine._ilu_dp_prefill_sync_state = core.DPPrefillSyncState(
        enabled=True,
        max_replacement_wait_s=0.0,
        max_defer_steps=8,
        sync_group=engine.dp_group,
        rearm_after_admission=True,
        initial_coalesce_s=budget_s,
    )
    sleeps = []

    def all_reduce(state, op, group):
        state[0], state[1], state[2] = 2, 0, 0

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(core.time, "sleep", lambda s: sleeps.append(s))
    wrapped = core._make_process_engine_step(lambda _self: True)
    assert wrapped(engine) is True
    assert sleeps == pytest.approx(expected_slices)
    assert sum(sleeps) == pytest.approx(budget_s)


@pytest.mark.parametrize("rearm", [True, False])
def test_initial_coalesce_skips_when_upstream_throttles_regardless_of_rearm(
    monkeypatch, rearm
):
    engine = _engine(waiting=[object()], engines_running=True)
    engine._ilu_dp_prefill_sync_state = core.DPPrefillSyncState(
        enabled=True,
        max_replacement_wait_s=0.0,
        max_defer_steps=8,
        sync_group=engine.dp_group,
        rearm_after_admission=rearm,
        initial_coalesce_s=0.030,
    )
    sleeps = []

    def all_reduce(state, op, group):
        state[0], state[1], state[2] = 1, 0, 0

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(core.time, "sleep", lambda s: sleeps.append(s))
    wrapped = core._make_process_engine_step(
        lambda _self: True,
        community_should_throttle=lambda _self: True,
    )
    assert wrapped(engine) is False
    assert sleeps == []


def test_initial_coalesce_resets_across_dp_waves(monkeypatch):
    """Completing wave 1 in one step and bumping current_wave re-enables coalesce on wave 2."""
    engine = _engine(waiting=[object()], engines_running=True)
    engine.current_wave = 1
    engine._ilu_dp_prefill_sync_state = core.DPPrefillSyncState(
        enabled=True,
        max_replacement_wait_s=0.0,
        max_defer_steps=8,
        sync_group=engine.dp_group,
        rearm_after_admission=True,
        initial_coalesce_s=0.020,
    )
    sleeps = []

    def all_reduce(state, op, group):
        state[0], state[1], state[2] = 1, 0, 0

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(core.time, "sleep", lambda s: sleeps.append(s))
    wrapped = core._make_process_engine_step(lambda _self: True)

    # Wave 1: spends 20ms budget and admits immediately.
    assert wrapped(engine) is True
    assert sleeps == pytest.approx([0.010, 0.010])

    # Same wave still waiting: does NOT re-sleep (falls back to normal throttle).
    sleeps.clear()
    assert wrapped(engine) is False
    assert sleeps == []

    # Wave 2 begins (no intervening ready_ranks=0 vote): resets, coalesces, and admits.
    engine.current_wave = 2
    sleeps.clear()
    assert wrapped(engine) is True
    assert sleeps == pytest.approx([0.010, 0.010])
