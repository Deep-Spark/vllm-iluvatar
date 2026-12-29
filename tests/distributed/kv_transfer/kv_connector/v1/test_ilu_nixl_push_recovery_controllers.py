# SPDX-License-Identifier: Apache-2.0
"""Direct Controller unit tests and regression coverage for PR #484 review fixes."""

from __future__ import annotations

import io
import math
import queue
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import Future
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock

import pytest

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
    resolve_kv_load_failure_policy,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.worker import (
    IluMooncakeStoreWorker,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
    HostWireStager,
    StageTask,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    IluNixlPushConnectorMetadata,
    RegistrationSafety,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    DecodeCancellation,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.recovery import (
    RegistrationRecovery,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.store_recovery_gate_controller import (
    StoreRecoveryGateController,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
    RecoveryScope,
    RouterRecoveryAuthorizer,
    WriteFailure,
    WriteFailureReason,
    _http_error_code_detail,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery_scheduler_controller import (
    WriteRecoverySchedulerController,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery_worker_controller import (
    WriteRecoveryWorkerController,
)
from vllm_iluvatar.v1.core.sched import kv_load_recovery


def _fake_scheduler(*, role: str = "kv_producer", tp: int = 2, pp: int = 1):
    sched = NS(
        vllm_config=NS(
            parallel_config=NS(
                tensor_parallel_size=tp,
                pipeline_parallel_size=pp,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            kv_transfer_config=NS(kv_role=role),
        ),
        _write_recovery_enabled=True,
        _host_staging_producer=True,
        _kv_lease_duration=30,
        _push_registration_timeout=480.0,
        _reg_retries=2,
        _reg_seq=1,
        _reg_allocations={},
        _reg_isolated={},
        _reg_block_pool=Mock(),
        _push_registration_deadlines={},
        _push_pending_registrations={},
        _pending_reg_staged_at={},
        _chunk_candidates={},
        _chunk_blocks={},
        _chunk_block_sizes=[16],
        _chunk_committed=set(),
        _reqs_need_send={},
        _reqs_need_recv={},
        _finished_request_blocks={},
        _newly_finished_push_blocks={},
        _aborted_chunk_send_reqs=set(),
        _aborted_chunk_send_inflight=set(),
        _reqs_not_processed=set(),
        _producer_admitted_at={},
        _hit_prefix={},
        _requantize_pending={},
        _pool_recorded_blocks={},
        _invalidate_pool_claims=lambda rid: None,
        has_active_request_state=lambda rid: False,
    )
    sched._store_recovery_gate = StoreRecoveryGateController(sched)
    sched._write_recovery = WriteRecoverySchedulerController(sched, enabled=True)
    return sched


def _fake_worker(*, role: str = "kv_producer", enabled: bool = True):
    w = NS(
        engine_id="eng-p0" if role == "kv_producer" else "eng-d0",
        _is_consumer_role=(role == "kv_consumer"),
        _worker_global_rank=0,
        world_size=2,
        pp_world_size=1,
        kv_transfer_config=NS(kv_role=role, kv_connector_extra_config={}),
        _kv_lease_duration_cfg=30,
        _max_lease_duration=510.0,
        _push_registration_timeout=480.0,
        _chunk_lock=threading.Lock(),
        _sending_transfers_lock=threading.Lock(),
        _staging_counts_lock=threading.Lock(),
        _stage_active={},
        _chunk_queued={},
        _sending_transfers={},
        _send_failures=set(),
        _failed_send_epochs={},
        _chunk_open=set(),
        _chunk_pending={},
        _chunk_plans={},
        _chunk_expected_layers={},
        _chunk_current=set(),
        _chunk_deferred=[],
        _chunk_draining_reqs=set(),
        _chunk_meta={},
        _chunk_registrations={},
        _pending_d_registrations={},
        _producer_regs={},
        _producer_ids={},
        _producer_peers={},
        _stopped_producers={},
        _retired_regs={},
        _source_draining={},
        _source_retirement_requested=set(),
        _draining_d_cancels={},
        _cancel_ack_inflight_sends=set(),
        _remote_agents={"eng-d0": {0: "agent-d0"}},
        _push_writer_wake=threading.Event(),
        _pending_reg_index=NS(discard=lambda k: None),
        _stopped_producer_index=NS(discard=lambda k: None),
        _producer_peer_index=NS(match_all=lambda k: set()),
        _chunk_live_index=NS(match_all=lambda k: set()),
        _finished_blocks_index=NS(match_all=lambda k: set()),
        _stop_producer_locked=lambda rid: w._stopped_producers.__setitem__(rid, 1.0),
        _forget_pending_reg_received_at=lambda *a: None,
        _forget_chunk_reg_received_at=lambda *a: None,
        _chunk_dec_pending_locked=lambda rid: None,
        _chunk_inc_pending_locked=lambda rid: None,
        _chunk_dec_live_locked=lambda rid: None,
        _unmark_chunk_open_locked=lambda rid: w._chunk_open.discard(rid),
        _mark_chunk_open_locked=lambda rid: w._chunk_open.add(rid),
        _drop_pending_registration_locked=lambda reg: None,
        _is_aborted_req_tombstone=lambda rid: False,
        _staging_counts_for=lambda rid: (
            w._stage_active.get(rid, 0),
            w._chunk_queued.get(rid, 0),
        ),
        _clear_staging_counts=lambda rid, **kw: (
            w._stage_active.pop(rid, None),
            w._chunk_queued.pop(rid, None),
        ),
        _known_no_write_rank=lambda: False,
        _as_grouped_block_ids=lambda ids: tuple(tuple(g) for g in ids),
        _normalize_immutable_remote_groups=lambda ids: tuple(tuple(g) for g in ids),
        _bind_producer_locked=lambda rid, reg: True,
        _retain_d_cancellation=Mock(),
        _emit_cancel_ack_on_writer=Mock(),
        _emit_registration_error=Mock(),
        _report_source_write=Mock(),
        _clear_aborted_chunk_pending_state=Mock(),
        _do_start_push_kv=Mock(),
        _recovery=NS(
            peer_supports_write_recovery=lambda engine: True,
            staging_states=queue.SimpleQueue(),
            limit=2,
        ),
    )
    w._wr = WriteRecoveryWorkerController(w, enabled=enabled)
    return w


# ---------------------------------------------------------------------------
# Blocking #1: stager.py waits for all submitted futures & drains on stop()
# ---------------------------------------------------------------------------


def test_stager_waits_for_remaining_futures_before_on_finished_and_drains_on_stop(
    monkeypatch,
):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )

    monkeypatch.setattr(stager_mod, "current_platform", NS(set_device=lambda _: None))

    f0: Future[None] = Future()
    f1: Future[None] = Future()
    f0.set_exception(RuntimeError("group-0 boom"))

    pipeline = NS(
        plan=NS(layer_to_group={"l0": 0, "l1": 1}),
        submit=lambda layers, *a, **kw: [f0] if layers == ("l0",) else [f1],
    )
    stage_inbox: queue.Queue[StageTask | None] = queue.Queue()
    writer_inbox: queue.Queue[object] = queue.Queue()
    writer_wake = threading.Event()
    stager = HostWireStager(
        pipeline, None, stage_inbox, writer_inbox, writer_wake, device_id=0
    )

    finished_events: list[str] = []
    task1_done = threading.Event()
    task2_done = threading.Event()

    def _on_t1_finished() -> None:
        assert f1.done(), "on_finished called while future[1] was still running (UAF!)"
        finished_events.append("t1")
        task1_done.set()

    def _on_t2_finished() -> None:
        finished_events.append("t2")
        task2_done.set()

    t1 = StageTask(
        request_id="req-uaf",
        chunk_index=0,
        layer_names=("l0", "l1"),
        ready_event=None,
        quant_block_ids=((1,), (2,)),
        quant_first_pages=(0, 0),
        num_valid_tokens=16,
        on_finished=_on_t1_finished,
    )
    t2 = StageTask(
        request_id="req-queued-on-stop",
        chunk_index=0,
        layer_names=("l0",),
        ready_event=None,
        quant_block_ids=((3,),),
        quant_first_pages=(0,),
        num_valid_tokens=16,
        on_finished=_on_t2_finished,
    )
    stager.start()
    try:
        stage_inbox.put(t1)
        # While f1 is still running, t1 must NOT have invoked on_finished().
        time.sleep(0.05)
        assert not task1_done.is_set()
        # Queue a second task and trigger stop before f1 finishes.
        stage_inbox.put(t2)
        stager.stop()
        assert not task1_done.is_set()
        # Completing f1 lets _stage finish, invokes t1.on_finished, and exit
        # drains t2.on_finished.
        f1.set_result(None)
        assert task1_done.wait(timeout=2.0)
        assert task2_done.wait(timeout=2.0)
        stager.join(timeout=2.0)
        assert not stager.is_alive()
        assert finished_events == ["t1", "t2"]
        assert writer_inbox.empty()
    finally:
        if not f1.done():
            f1.set_result(None)
        stager.stop()
        stager.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Blocking #2: StoreRecoveryGateController decouples recompute-blocked vs cancel-drain
# ---------------------------------------------------------------------------


def test_store_recovery_gate_cancel_drain_does_not_leak_after_budget_expiry():
    sched = _fake_scheduler(tp=2)
    gate = sched._store_recovery_gate
    rid = "req-cancel-expired"
    sched._chunk_committed.add(rid)
    sched._producer_admitted_at[rid] = time.perf_counter() - 1000.0  # budget expired

    # Normal recompute gate blocks on budget expiry.
    assert gate.gate(rid, for_cancel_drain=False) == "blocked"
    assert rid in gate.recompute_blocked

    # Cancel-drain ignores recompute budget expiry and keeps probing until both
    # ranks confirm blocked_drained (D2H/WRITE stopped reading source blocks).
    assert gate.gate(rid, for_cancel_drain=True) == "pending"
    assert rid in gate.probe_reqs
    fence = gate.probe_fences[rid]

    # Rank 0 still reading D2H ("blocked"): cancel_drain must NOT drop probe.
    meta_busy = RegistrationSafety(
        staging_state_entries={(rid, 0, fence, "blocked"), (rid, 1, fence, "safe")}
    )
    gate.apply_staging_states(meta_busy, {0, 1})
    assert gate.gate_states[rid] == "blocked"
    assert rid in gate.probe_reqs
    assert gate.gate(rid, for_cancel_drain=True) == "pending"

    # Both ranks drained (rank 0 reports blocked_drained): recompute stays
    # blocked, while cancel-drain returns "drained" so blocks are safely freed.
    fence2 = gate.probe_fences[rid]
    meta_drained = RegistrationSafety(
        staging_state_entries={
            (rid, 0, fence2, "blocked_drained"),
            (rid, 1, fence2, "safe"),
        }
    )
    gate.apply_staging_states(meta_drained, {0, 1})
    assert gate.gate(rid, for_cancel_drain=False) == "blocked"
    assert gate.gate(rid, for_cancel_drain=True) == "drained"
    assert rid not in gate.probe_reqs
    assert rid not in gate.cancel_drain_reqs

    # Subsequent on_blocked + populate_meta clears all gate tables with zero leak.
    gate.on_blocked(rid)
    meta_out = IluNixlPushConnectorMetadata()
    gate.populate_meta(meta_out)
    assert rid not in gate.cancel_drain_reqs
    assert rid not in gate.fenced
    assert rid not in gate.gate_states
    assert rid not in gate.had_chunks_reqs
    assert rid not in gate.probe_fences
    assert gate.is_gate_active(rid) is False


# ---------------------------------------------------------------------------
# Blocking #3: _handle_aborted_send_on_writer waits for _stage_active == 0
# ---------------------------------------------------------------------------


def test_aborted_send_waits_for_active_host_staging_and_wakes_on_zero():
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )

    w = _make_p_worker(enable_recovery=True)
    try:
        rid = "req-stage-abort"
        sent_cancels: list[str] = []
        w._emit_cancel_ack_on_writer = lambda r, **kw: (sent_cancels.append(r) or True)
        w._inc_stage_active(rid)
        w._push_writer_wake.clear()

        # Aborted while D2H Host-Staging is still active (and zero RDMA handles).
        w._handle_aborted_send_on_writer(rid, is_chunk_aborted=True)
        assert rid in w._aborted_inflight_sends
        assert rid in w._wr.fenced_stage_reqs
        assert sent_cancels == []
        assert w._writer_done_sending.empty()

        # Calling drain while stage_active > 0 still holds blocks.
        w._drain_aborted_stage_inflight_sends()
        assert rid in w._aborted_inflight_sends
        assert w._writer_done_sending.empty()

        # D2H finishes -> _dec_stage_active hits 0 and wakes writer thread.
        w._dec_stage_active(rid)
        assert w._push_writer_wake.is_set()

        w._drain_aborted_stage_inflight_sends()
        assert rid not in w._aborted_inflight_sends
        assert sent_cancels == [rid]
        assert w._writer_done_sending.get_nowait() == (rid, False)
    finally:
        w._recovery.shutdown()


# ---------------------------------------------------------------------------
# Blocking #4 + Mooncake high-priority items (#109354)
# ---------------------------------------------------------------------------


def test_mooncake_worker_sync_hma_filters_failed_recving_and_fallback_join():
    w = object.__new__(IluMooncakeStoreWorker)
    w._capacity_only = False
    w.can_put = False
    w.kv_send_thread = None
    w.load_async = False
    w._preload_gate_reqs = {"req-gated"}
    w.kv_recv_threads = [
        NS(
            get_and_clear_finished_and_failed_requests=lambda: (
                {"req-gated", "req-nongated"},
                {"req-gated", "req-nongated"},
            )
        )
    ]

    res = w.get_transfer_results(set(), meta=NS())
    assert res.finished_recving == {"req-gated"}
    assert res.failed_recving == {"req-gated"}

    # Non-gated failure alone must produce empty failed_recving as well.
    w._preload_gate_reqs = set()
    w.kv_recv_threads = [
        NS(
            get_and_clear_finished_and_failed_requests=lambda: (
                {"req-nongated"},
                {"req-nongated"},
            )
        )
    ]
    res2 = w.get_transfer_results(set(), meta=NS())
    assert res2.finished_recving == set()
    assert res2.failed_recving == set()

    # Fallback join when _recv_wait_lock is None must not deadlock.
    q: queue.Queue[object] = queue.Queue()
    w.recv_request_queue = q
    w.gated_recv_request_queue = None
    w._recv_wait_lock = None
    w._recv_wait_events = None
    done_flag = threading.Event()

    def _consumer():
        item = q.get(timeout=2.0)
        assert item.req_id == "req-sync-fallback"
        q.task_done()
        done_flag.set()

    t = threading.Thread(target=_consumer, daemon=True)
    t.start()
    req_meta = NS(
        req_id="req-sync-fallback",
        load_spec=NS(can_load=True, kvpool_cached_tokens=16, preload_gate=False),
    )
    w.start_load_kv(NS(requests=[req_meta]))
    assert done_flag.is_set()
    t.join(timeout=2.0)

    # MultiConnector parent kv_load_failure_policy inheritance.
    child_vllm_cfg = NS(
        kv_transfer_config=NS(kv_load_failure_policy="fail"),
        _ilu_parent_kv_transfer_config=NS(kv_load_failure_policy="recompute"),
    )
    assert resolve_kv_load_failure_policy(child_vllm_cfg) == "recompute"


# ---------------------------------------------------------------------------
# Blocking #5: request_finished(delay_free_blocks=True) preserves gen results
# ---------------------------------------------------------------------------


def test_request_finished_with_delay_free_blocks_preserves_generation_results():
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_push_scheduler,
    )

    sched = _make_push_scheduler(role="kv_producer", enable_recovery=True)
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    wr = sched._write_recovery
    rid = "req-multi-rank-p"
    epoch = "e" * 32

    # Step 1: Rank 0 completes and reports write_generation_results.
    meta_r0 = RegistrationSafety(write_generation_results={(rid, epoch, 1, 0, True)})
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta_r0)
    )
    assert rid in wr.generation_results

    # Same step: prefill finishes with delay_free_blocks=True (chunk committed).
    sched._chunk_committed.add(rid)
    req = NS(
        request_id=rid,
        status=None,
        kv_transfer_params={"do_remote_decode": True},
    )
    delay, _ = sched.request_finished(req, [[1, 2]])
    assert delay is True
    assert rid in wr.generation_results

    # Step 2: Rank 1 completes -> quorum {0, 1} reached -> release emitted!
    meta_r1 = RegistrationSafety(write_generation_results={(rid, epoch, 1, 1, True)})
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta_r1)
    )
    assert rid in wr.release_pending
    assert rid in wr.generation_released

    # Worker reports finished_sending -> generation_released is cleaned up.
    sched.update_connector_output(
        NS(finished_sending={rid}, finished_recving=set(), failed_recving=set())
    )
    assert rid not in wr.generation_released
    assert rid not in wr.generation_results


# ---------------------------------------------------------------------------
# Blocking #6: _pop_done_transfers never swallows intermediate/partial failures
# ---------------------------------------------------------------------------


def test_pop_done_transfers_preserves_intermediate_and_partial_handle_failures():
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )

    w = _make_p_worker(enable_recovery=True)
    try:
        # 1. Intermediate chunk failure (still in _chunk_open) is NOT suppressed.
        rid_mid = "req-mid-chunk-fail"
        h_mid = object()
        w._chunk_open.add(rid_mid)
        w._sending_transfers[rid_mid] = [h_mid]
        w.nixl_wrapper = NS(
            check_xfer_state=lambda h: "ERR",
            release_xfer_handle=lambda h: None,
        )
        w._log_failure = Mock()
        done, failed = w._pop_done_transfers(w._sending_transfers)
        assert rid_mid in done
        assert rid_mid in failed
        assert rid_mid in w._send_failures

        # 2. Multi-handle partial failure across two polls is preserved on Poll 2.
        rid_multi = "req-multi-handle"
        h1, h2 = object(), object()
        states = {h1: "ERR", h2: "PROC"}
        w._sending_transfers[rid_multi] = [h1, h2]
        w.nixl_wrapper = NS(
            check_xfer_state=lambda h: states[h],
            get_xfer_telemetry=lambda h: None,
            release_xfer_handle=lambda h: None,
        )
        done1, failed1 = w._pop_done_transfers(w._sending_transfers)
        assert rid_multi not in done1
        assert rid_multi in failed1
        assert rid_multi in w._send_failures

        states[h2] = "DONE"
        done2, failed2 = w._pop_done_transfers(w._sending_transfers)
        assert rid_multi in done2
        assert rid_multi in failed2
    finally:
        w._recovery.shutdown()


# ---------------------------------------------------------------------------
# Blocking #7 & #8: recovery.py unpublished proof & Gen0->Gen1 half-switch
# ---------------------------------------------------------------------------


def test_recovery_unpublished_requires_explicit_fence_and_handles_gen0_gen1_window():
    w = _fake_worker(role="kv_consumer")
    w.kv_transfer_config.kv_connector_extra_config = {
        "enable_preoutput_recovery": True,
        "push_registration_max_retries": 2,
    }
    w._failed_recv_reqs = queue.Queue()
    w._push_obs_stats = lambda: NS(
        registration_cancels=0,
        registration_retries=0,
        registration_acks=0,
        registration_relays=0,
        duplicate_notifs_ignored=0,
        skipped_redundant_push_regs=0,
    )
    w._remote_sessions = {}
    w._session_accepts_work = lambda eid: True
    w._push_reg_retried_reqs = set()
    w.nixl_wrapper = NS(send_notif=Mock())
    rec = RegistrationRecovery(w)
    try:
        rid = "req-d-halfswitch"
        e0, e1 = "0" * 32, "1" * 32
        deadline = time.perf_counter() + 60.0

        # Blocking #7: active unpublished E1 must NOT report "terminated".
        rec.activate(rid, e1, deadline, shared=False)
        assert rec.write_drain_state(rid, e1) == "unproven"
        assert rec.registration_current({"request_id": rid, "allocation_epoch": e1})

        # Explicit fence_unpublished invalidates deadline and proves terminated.
        assert rec.fence_unpublished(rid, e1) is True
        assert not rec.registration_current({"request_id": rid, "allocation_epoch": e1})
        assert rec.write_drain_state(rid, e1) == "terminated"

        # Blocking #8a: Gen 0 settled in pending[rid], active switched to E1;
        # cancel_active_recv(E1) must poison deadline=-inf so late _start(E1) drops.
        rid2 = "req-window-cancel"
        rec.peers["eng-p0"] = {0: True}
        rec.activate(rid2, e0, deadline, shared=False)
        base_data = {
            "request_id": rid2,
            "remote_engine_id": "eng-p0",
            "allocation_epoch": e0,
            "reg_epoch": e0,
            "reg_seq": 1,
            "remote_tp_size": 1,
        }
        assert rec.start(base_data, {0: b"agent-p0"}) is True
        rec.pending[rid2].settled = True
        rec.pending[rid2].retry_requested = True
        rec.pending[rid2].retry_dispatched = True

        rec.activate(rid2, e1, deadline, shared=True, retry_generation=True)
        cancel_e1 = dict(
            base_data,
            allocation_epoch=e1,
            reg_epoch=e1,
            cancel_active_recv=True,
        )
        assert rec.start(cancel_e1, {0: b"agent-p0"}) is True
        assert rec._deadlines[rid2] == -math.inf
        assert not rec.registration_current(
            {"request_id": rid2, "allocation_epoch": e1}
        )

        # Blocking #8b: finished(rid2, failed=True) during Gen0->Gen1 window
        # pops stale pending[rid2] AND records E1 in _isolated_epochs.
        rec.finished(rid2, failed=True)
        assert rid2 not in rec.pending
        assert (rid2, e1) in rec._isolated_epochs
        assert rec.write_drain_state(rid2, e1) == "isolated"

        # sync_write_retry pre-start (state is None) joins retry immediately
        # without poisoning _deadlines[rid] so Gen 1 activation succeeds.
        rid3 = "req-prestart-sync"
        rec.activate(rid3, e0, deadline, shared=False)
        assert rec.sync_write_retry(rid3, e0) is True
        assert rid3 not in rec.active
        assert rec._deadlines[rid3] == deadline
        assert not rec.registration_current(
            {"request_id": rid3, "allocation_epoch": e0}
        )
        assert rec.retry_requests.get_nowait() == (rid3, e0, 0)
    finally:
        rec.shutdown()


# ---------------------------------------------------------------------------
# Blocking #9: fence_failed_request clears active/pending/replay; _wr.scopes locked
# ---------------------------------------------------------------------------


def test_worker_controller_fence_clears_holding_state_and_scopes_thread_safe():
    w = _fake_worker(role="kv_producer", enabled=True)
    wr = w._wr
    rid = "req-sibling-p"
    epoch = "a" * 32

    wr.active.add(rid)
    wr.pending[rid] = {"info": {"epoch": epoch}}
    wr.replay[rid] = [NS()]
    wr.replay_active.add(rid)
    assert wr.holds_request(rid) is True

    wr.fence_failed_request(rid, epoch)
    assert wr.holds_request(rid) is False
    assert wr.failed_epoch_state(rid, epoch) == "terminated"

    # Concurrent remember_scopes + clear_request across 4096 eviction cap.
    errors: list[BaseException] = []

    def _writer():
        try:
            for i in range(4200):
                wr.remember_scopes(
                    {
                        f"r-{i}": {
                            "logical_request_id": f"l-{i}",
                            "route_attempt_id": "a1",
                        }
                    }
                )
        except BaseException as exc:
            errors.append(exc)

    def _cleaner():
        try:
            for i in range(4200):
                wr.scope(f"r-{i}")
                wr.clear_request(f"r-{i}")
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_writer)
    t2 = threading.Thread(target=_cleaner)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert errors == []


# ---------------------------------------------------------------------------
# Blocking #10: VLLM_ILU_RECOVERY_ROUTER_URL registered & HTTP client hardening
# ---------------------------------------------------------------------------


def test_recovery_router_url_env_validates_and_http_client_hardened(monkeypatch):
    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.platforms.ilu_platform import IluPlatform

    assert "VLLM_ILU_RECOVERY_ROUTER_URL" in ilu_envs._ILU_CANONICAL_ONLY_ENV_VARS
    monkeypatch.setenv("VLLM_ILU_RECOVERY_ROUTER_URL", "http://127.0.0.1:18080")
    # validate_environ(hard_fail=True) must accept VLLM_ILU_RECOVERY_ROUTER_URL.
    IluPlatform.validate_environ(hard_fail=True)

    # RouterRecoveryAuthorizer disables http_proxy via ProxyHandler({}) so no
    # ProxyHandler intercepts outbound requests even when http_proxy is set.
    monkeypatch.setenv("http_proxy", "http://198.51.100.1:8080")
    monkeypatch.setenv("https_proxy", "http://198.51.100.1:8080")
    auth = RouterRecoveryAuthorizer(timeout_s=1.0)
    proxy_handlers = [
        h for h in auth._opener.handlers if isinstance(h, urllib.request.ProxyHandler)
    ]
    assert not proxy_handlers or all(h.proxies == {} for h in proxy_handlers)
    assert "http" not in auth._opener.handle_open or not any(
        isinstance(h, urllib.request.ProxyHandler)
        for h in auth._opener.handle_open.get("http", [])
    )

    # _http_error_code_detail closes HTTPError FD.
    closed = {"flag": False}

    class _ClosingHTTPError(urllib.error.HTTPError):
        def close(self):
            closed["flag"] = True
            super().close()

    err = _ClosingHTTPError(
        "http://127.0.0.1/fail", 500, "err", {}, io.BytesIO(b'{"code":"boom"}')
    )
    code, _ = _http_error_code_detail(err)
    assert code == "boom"
    assert closed["flag"] is True

    # HTTP 200 non-JSON body returns "retryable", never "delivered".
    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b"<html>proxy error</html>"

    auth._opener = NS(open=lambda req, timeout=None: _FakeResp())
    scope = RecoveryScope(
        logical_request_id="l1",
        route_attempt_id="a1",
        authorizer_url="http://127.0.0.1:18080",
        credential="tok",
    )
    failure = WriteFailure(
        reason=WriteFailureReason.WRITE_FAILED, request_id="r1", epoch="e" * 32
    )
    assert auth.report_failure(scope, failure) == "retryable"


# ---------------------------------------------------------------------------
# Part III: aggregate atomic merge, attempt_gen, unproven_terminal, D-side
# scoped_reqs, presliced Gen1 replay, _chunk_queued, _draining_d_cancels
# ---------------------------------------------------------------------------


def test_part3_high_priority_fixes():
    # 1. RegistrationSafety.aggregate merges (reason, epoch) atomically.
    s0 = RegistrationSafety(
        write_failure_reasons={"r1": "write_failed"},
        write_failure_epochs={"r1": "ep1"},
    )
    s1 = RegistrationSafety(
        write_failure_reasons={"r1": ""},
        write_failure_epochs={"r1": "ep2"},
    )
    merged = s0.aggregate(s1)
    assert merged.write_failure_reasons["r1"] == "write_failed"
    assert merged.write_failure_epochs["r1"] == "ep1"

    # 2. Scheduler controller: attempt_gen rejects stale async callback &
    #    unproven_terminal retires after delivery so idle engine stops spinning.
    sched = _fake_scheduler(role="kv_producer", tp=1, pp=1)
    wr_s = sched._write_recovery
    scope1 = RecoveryScope(
        "l1", "att-1", authorizer_url="http://127.0.0.1:9000", credential="s1"
    )
    scope2 = RecoveryScope(
        "l1", "att-2", authorizer_url="http://127.0.0.1:9000", credential="s2"
    )
    wr_s.remember_scope("r-att", scope1)
    gen1 = wr_s.attempt_gens.get("r-att", 0)
    wr_s.remember_scope("r-att", scope2)
    assert wr_s.attempt_gens["r-att"] == gen1 + 1
    wr_s._complete_report_delivery(
        ("r-att", "prefill"),
        ("ep-old", "terminated", ("0",)),
        "delivered",
        attempt_gen=gen1,
    )
    assert ("r-att", "prefill") not in wr_s.evidence_reported

    # unproven_terminal stops idle spinning once delivered.
    delivered = []
    wr_s.authorizer = NS(
        authorize=lambda *a, **kw: "deny",
        report_failure=lambda *a, **kw: (
            delivered.append(kw.get("evidence")) or "delivered"
        ),
    )
    wr_s.executor = None
    wr_s.record_failure_context(
        RegistrationSafety(
            write_failure_reasons={"r-att": "drain_unproven"},
            write_failure_epochs={"r-att": "ep-u"},
        )
    )
    wr_s.record_drain_evidence(
        RegistrationSafety(
            write_drain_evidence={("r-att", "ep-u", 0, "unproven_terminal")}
        )
    )
    wr_s.maybe_report_evidence()
    assert len(delivered) == 1
    assert delivered[0].state.value == "unproven"
    assert wr_s.pending_evidence_probes() == ()
    assert wr_s.has_pending_work() is False

    # 3. D-side populate_meta emits only boolean write_recovery_scoped_reqs (no credential).
    d_sched = _fake_scheduler(role="kv_consumer", tp=1, pp=1)
    d_sched._write_recovery.remember_scope("r-d", scope1)
    d_meta = IluNixlPushConnectorMetadata()
    d_sched._write_recovery.populate_meta(d_meta)
    assert d_meta.write_recovery_scopes == {}
    assert d_meta.write_recovery_scoped_reqs == ("r-d",)

    # 4. Worker controller: reset_store_recovery preserves _chunk_queued &
    #    unproven retry drain cleans _draining_d_cancels and retains fence.
    w = _fake_worker(role="kv_producer", enabled=True)
    w._chunk_queued["r-q"] = 2
    w._wr.reset_store_recovery("r-q")
    assert w._chunk_queued["r-q"] == 2
    assert w._wr.stage_gen("r-q") == 1
    w._wr.clear_request("r-q")
    assert "r-q" not in w._wr.stage_generation

    w._wr.mark_unproven("r-unp", "ep-u")
    rec = DecodeCancellation(
        {"request_id": "r-unp", "reg_epoch": "ep-u", "reg_seq": 1}, time.perf_counter()
    )
    w._wr.begin_retry_drain("r-unp", rec.registration, rec)
    assert rec.draining is False
    assert "r-unp" not in w._draining_d_cancels
    assert "r-unp" not in w._wr.retry_drain
    w._retain_d_cancellation.assert_called_once_with(rec)

    # 5. Presliced multi-chunk Gen 1 replay preserves per-group block offsets.
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
        _CHUNK_PROGRESS_PREFIX,
    )

    w2 = _fake_worker(role="kv_producer", enabled=True)
    ep0, ep1 = "0" * 32, "1" * 32
    reg_c0 = {
        "request_id": f"{_CHUNK_PROGRESS_PREFIX}0:r-slice",
        "decode_engine_id": "eng-d0",
        "reg_epoch": ep0,
        "reg_seq": 1,
        "write_generation": 0,
        "local_block_ids": ((10, 11),),
        "_wr_chunk_block_offsets": (0,),
        "_wr_prefill_chunk_index": 0,
    }
    reg_c1 = {
        "request_id": "r-slice",
        "decode_engine_id": "eng-d0",
        "reg_epoch": ep0,
        "reg_seq": 1,
        "write_generation": 0,
        "local_block_ids": ((12, 13),),
        "_wr_chunk_block_offsets": (2,),
        "_wr_prefill_chunk_index": 1,
    }
    w2._wr.record_plan("r-slice", [[0, 1]], reg_c0)
    w2._wr.record_plan("r-slice", [[2, 3]], reg_c1)
    w2._wr.retry_drained.add(("r-slice", ep0))
    new_reg = {
        "request_id": "r-slice",
        "decode_engine_id": "eng-d0",
        "reg_epoch": ep1,
        "reg_seq": 2,
        "write_generation": 1,
        "local_block_ids": ((100, 101, 102, 103),),
    }
    sent_calls = []
    w2._do_start_push_kv = lambda rid, lblocks, reg: sent_calls.append(
        (rid, lblocks, reg["local_block_ids"])
    )
    assert w2._wr.handle_new_generation("r-slice", new_reg, w2._recovery) is True
    assert sent_calls == [
        ("r-slice", [[0, 1]], ((100, 101),)),
        ("r-slice", [[2, 3]], ((102, 103),)),
    ]


def test_patch_kv_load_failure_recovery_fast_path_when_disabled():
    sched_disabled = NS(
        recompute_kv_load_failures=False,
        connector=NS(
            sub_connectors=[
                NS(connector_scheduler=NS(preoutput_recovery=False)),
            ]
        ),
    )
    assert kv_load_recovery.has_store_recovery_enabled(sched_disabled) is False

    sched_enabled = NS(
        recompute_kv_load_failures=False,
        connector=NS(
            sub_connectors=[
                NS(connector_scheduler=NS(preoutput_recovery=True)),
            ]
        ),
    )
    assert kv_load_recovery.has_store_recovery_enabled(sched_enabled) is True


# ---------------------------------------------------------------------------
# gaiqin.bai #109421-#109425 verification contracts
# ---------------------------------------------------------------------------


def test_gaiqin_109421_stager_waits_all_futures_before_on_finished_both_error_paths(
    monkeypatch,
):
    """#109421: second submit() raise and first Future.result() raise both wait
    for all already-submitted incomplete futures before invoking on_finished once
    and preserving the first exception."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
        HostWireStager,
        StageTask,
    )

    monkeypatch.setattr(stager_mod, "current_platform", NS(set_device=lambda _: None))

    # Case A: 1st submit returns pending future, 2nd submit raises.
    f_pending_a: Future[None] = Future()
    submit_count_a = {"n": 0}
    done_count_a = {"n": 0}
    exc_box_a: list[BaseException] = []
    entered_a = threading.Event()
    finished_ev_a = threading.Event()

    class _PipelineA:
        plan = NS(layer_to_group={"l0": 0, "l1": 1})

        def submit(self, layers, block_ids, first_page, num_valid, ready_event):
            submit_count_a["n"] += 1
            if submit_count_a["n"] == 1:
                entered_a.set()
                return [f_pending_a]
            raise RuntimeError("second-submit-boom")

    class _RecordingStager(HostWireStager):
        def __init__(self, *args, exc_box: list[BaseException], **kwargs):
            super().__init__(*args, **kwargs)
            self._exc_box = exc_box

        def _stage(self, task: StageTask) -> None:
            try:
                super()._stage(task)
            except BaseException as exc:
                self._exc_box.append(exc)
                raise

    inbox_a: queue.Queue[StageTask | None] = queue.Queue()
    stager_a = _RecordingStager(
        _PipelineA(),
        None,
        inbox_a,
        queue.Queue(),
        threading.Event(),
        device_id=0,
        exc_box=exc_box_a,
    )
    task_a = StageTask(
        request_id="r-a",
        chunk_index=0,
        layer_names=("l0", "l1"),
        ready_event=None,
        quant_block_ids=((1,), (2,)),
        quant_first_pages=(0, 0),
        num_valid_tokens=16,
        on_finished=lambda: (
            done_count_a.__setitem__("n", done_count_a["n"] + 1),
            finished_ev_a.set(),
        ),
    )

    stager_a.start()
    try:
        inbox_a.put(task_a)
        assert entered_a.wait(timeout=2.0)
        time.sleep(0.05)
        # Incomplete future still pending: on_finished MUST NOT fire yet.
        assert done_count_a["n"] == 0
        f_pending_a.set_result(None)
        assert finished_ev_a.wait(timeout=2.0)
    finally:
        stager_a.stop()
        stager_a.join(timeout=2.0)
    assert done_count_a["n"] == 1
    assert len(exc_box_a) == 1 and str(exc_box_a[0]) == "second-submit-boom"

    # Case B: 1st Future raises, 2nd Future still pending -> wait for 2nd, keep 1st error.
    f1_b: Future[None] = Future()
    f2_b: Future[None] = Future()
    f1_b.set_exception(RuntimeError("first-future-boom"))
    done_count_b = {"n": 0}
    exc_box_b: list[BaseException] = []
    entered_b = threading.Event()
    finished_ev_b = threading.Event()

    class _PipelineB:
        plan = NS(layer_to_group={"l0": 0})

        def submit(self, layers, block_ids, first_page, num_valid, ready_event):
            entered_b.set()
            return [f1_b, f2_b]

    inbox_b: queue.Queue[StageTask | None] = queue.Queue()
    stager_b = _RecordingStager(
        _PipelineB(),
        None,
        inbox_b,
        queue.Queue(),
        threading.Event(),
        device_id=0,
        exc_box=exc_box_b,
    )
    task_b = StageTask(
        request_id="r-b",
        chunk_index=0,
        layer_names=("l0",),
        ready_event=None,
        quant_block_ids=((1,),),
        quant_first_pages=(0,),
        num_valid_tokens=16,
        on_finished=lambda: (
            done_count_b.__setitem__("n", done_count_b["n"] + 1),
            finished_ev_b.set(),
        ),
    )

    stager_b.start()
    try:
        inbox_b.put(task_b)
        assert entered_b.wait(timeout=2.0)
        time.sleep(0.05)
        assert done_count_b["n"] == 0
        f2_b.set_exception(RuntimeError("second-future-later"))
        assert finished_ev_b.wait(timeout=2.0)
    finally:
        stager_b.stop()
        stager_b.join(timeout=2.0)
    assert done_count_b["n"] == 1
    assert len(exc_box_b) == 1 and str(exc_box_b[0]) == "first-future-boom"


def test_gaiqin_109422_mooncake_sync_gated_failure_multi_rank_aggregator_clean():
    """#109422: sync preload-gate branch filters done_recving and failed_recving
    with the same gated set so multi-rank KVOutputAggregator leaves zero
    ungated IDs in either finished_recving or failed_recving."""
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.worker import (
        IluMooncakeStoreWorker,
    )

    def _make_rank_worker(gated: set[str], done: set[str], failed: set[str]):
        w = object.__new__(IluMooncakeStoreWorker)
        w._capacity_only = False
        w.can_put = False
        w.load_async = False
        w.config = NS(load_async=False)
        w._preload_gate_reqs = set(gated)
        w._preload_gate_reqs_lock = threading.Lock()
        w.kv_send_thread = None
        w.kv_recv_threads = [
            NS(
                get_and_clear_finished_and_failed_requests=lambda: (
                    set(done),
                    set(failed),
                )
            )
        ]
        return w

    w0 = _make_rank_worker(
        {"gated-ok", "gated-fail"},
        {"gated-ok", "gated-fail", "ungated-done"},
        {"gated-fail", "ungated-fail"},
    )
    w1 = _make_rank_worker(
        {"gated-ok", "gated-fail"},
        {"gated-ok", "gated-fail", "ungated-done"},
        {"gated-fail", "ungated-fail"},
    )
    r0 = w0.get_transfer_results(set(), meta=NS())
    r1 = w1.get_transfer_results(set(), meta=NS())
    assert r0.finished_recving == {"gated-ok", "gated-fail"}
    assert r0.failed_recving == {"gated-fail"}

    agg = KVOutputAggregator(expected_finished_count=2)
    merged = agg.aggregate(
        [
            NS(
                kv_connector_output=KVConnectorOutput(
                    finished_recving=r0.finished_recving,
                    failed_recving=r0.failed_recving,
                )
            ),
            NS(
                kv_connector_output=KVConnectorOutput(
                    finished_recving=r1.finished_recving,
                    failed_recving=r1.failed_recving,
                )
            ),
        ]
    )
    assert merged is not None
    out = merged.kv_connector_output
    assert out.finished_recving == {"gated-ok", "gated-fail"}
    assert out.failed_recving == {"gated-fail"}
    assert "ungated-done" not in out.finished_recving
    assert "ungated-fail" not in out.failed_recving


def test_gaiqin_109423_generation_scoped_send_failure_blocks_same_gen_and_clears_on_gen1():
    """#109423: failure is retained per (req_id, epoch), stops subsequent chunks
    of the same generation even after get_transfer_results() drains
    _send_failures, reports failure once when all handles drain, and Gen 1
    starts clean without inheriting Gen 0's failure."""
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )

    ep0, ep1 = "a" * 32, "b" * 32
    w = _make_p_worker(enable_recovery=True)
    try:
        rid = "req-gen-fail-109423"
        reg0 = {
            "request_id": rid,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 6610,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "",
            "reg_epoch": ep0,
            "reg_seq": 1,
            "write_generation": 0,
            "local_block_ids": ((10, 11),),
        }
        w._producer_regs[rid] = reg0
        w._chunk_open.add(rid)
        w._sending_transfers[rid] = [101, 102]
        states = {101: "ERR", 102: "PROC"}
        w.nixl_wrapper = NS(
            check_xfer_state=lambda h: states[h],
            get_xfer_telemetry=lambda h: NS(),
            release_xfer_handle=lambda h: None,
        )

        # Poll 1: handle 101 fails while 102 is still PROC -> failure recorded,
        # not yet reported as done.
        with w._sending_transfers_lock:
            done1, _failed1 = w._pop_done_transfers(w._sending_transfers)
        assert rid not in done1
        assert rid in w._send_failures
        assert w._failed_send_epochs[rid] == ep0

        # Simulate get_transfer_results() draining _send_failures while same
        # generation is still alive: _failed_send_epochs still blocks Gen 0!
        with w._sending_transfers_lock:
            w._send_failures.discard(rid)
            assert w._is_current_generation_send_failed_locked(rid, ep0) is True

        # Poll 2: handle 102 completes -> single completion with failure reported.
        states[102] = "DONE"
        with w._sending_transfers_lock:
            w._send_failures.add(rid)
            done2, failed2 = w._pop_done_transfers(w._sending_transfers)
        assert done2 == {rid}
        assert failed2 == {rid}

        # Gen 1 minted via handle_new_generation -> clears Gen 0 failure!
        w._wr.record_plan(rid, [[0, 1]], reg0)
        w._wr.retry_drained.add((rid, ep0))
        w._reqs_to_process.add(rid)
        reg1 = dict(reg0, reg_epoch=ep1, reg_seq=2, write_generation=1)
        replayed_epochs = []
        w._do_start_push_kv = lambda r, b, reg: replayed_epochs.append(
            (r, reg["reg_epoch"])
        )
        assert w._wr.handle_new_generation(rid, reg1, w._recovery) is True
        with w._sending_transfers_lock:
            assert rid not in w._send_failures
            assert rid not in w._failed_send_epochs
            assert w._is_current_generation_send_failed_locked(rid, ep1) is False
        assert replayed_epochs == [(rid, ep1)]
    finally:
        w._recovery.shutdown()


def test_gaiqin_109424_recovery_delayed_handshake_never_emits_push_reg_after_terminated():
    """#109424: delayed handshake after either (a) E1 activated+fenced before
    start, or (b) cancel_active_recv(E1) in Gen0->Gen1 half-switch MUST NOT
    publish PUSH_REG once terminated is proven."""
    ep0, ep1 = "1" * 32, "2" * 32
    deadline = time.perf_counter() + 60.0

    def _make_d_worker(sent_notifs: list[Any]):
        w = _fake_worker(role="kv_consumer")
        w._worker_global_rank = 1
        w.kv_transfer_config.kv_connector_extra_config = {
            "enable_preoutput_recovery": True,
            "push_registration_max_retries": 2,
        }
        w._failed_recv_reqs = queue.Queue()
        w._push_obs_stats = lambda: NS(
            registration_cancels=0,
            registration_retries=0,
            registration_acks=0,
            registration_relays=0,
            duplicate_notifs_ignored=0,
            skipped_redundant_push_regs=0,
        )
        w._remote_sessions = {}
        w._session_accepts_work = lambda eid: True
        w._push_reg_retried_reqs = set()
        w.nixl_wrapper = NS(send_notif=lambda *a, **kw: sent_notifs.append((a, kw)))
        return w

    # Path A: E1 activated (unpublished), probe calls fence_unpublished ->
    # terminated; delayed handshake arrives later and checks registration_current
    # + calls start -> zero PUSH_REG emitted.
    sent_a: list[Any] = []
    rec_a = RegistrationRecovery(_make_d_worker(sent_a))
    try:
        rid_a = "req-109424-a"
        rec_a.peers["eng-p0"] = {0: True}
        reg1_a = {
            "request_id": rid_a,
            "remote_engine_id": "eng-p0",
            "allocation_epoch": ep1,
            "reg_epoch": ep1,
            "reg_seq": 2,
            "write_generation": 1,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 6610,
            "decode_tp_size": 2,
            "decode_pp_size": 1,
            "local_block_ids": ((1,),),
        }
        rec_a.activate(rid_a, ep1, deadline, shared=False, retry_generation=True)
        # Before explicit fence, read-only query MUST return unproven!
        assert rec_a.write_drain_state(rid_a, ep1) == "unproven"
        # Explicit fence revokes publication eligibility atomically.
        assert rec_a.fence_unpublished(rid_a, ep1) is True
        assert rec_a.write_drain_state(rid_a, ep1) == "terminated"
        # Delayed handshake completes -> must NOT publish PUSH_REG!
        assert rec_a.registration_current(reg1_a) is False
        assert rec_a.start(dict(reg1_a), {0: "p-agent-0"}) is True
        assert rid_a not in rec_a.pending
        assert sent_a == []
    finally:
        rec_a.shutdown()

    # Path B: Gen 0 settled in pending, Gen 1 activated, cancel_active_recv(E1)
    # arrives before _start(E1), then delayed handshake finishes.
    sent_b: list[Any] = []
    rec_b = RegistrationRecovery(_make_d_worker(sent_b))
    try:
        rid_b = "req-109424-b"
        rec_b.peers["eng-p0"] = {0: True}
        reg0_b = {
            "request_id": rid_b,
            "remote_engine_id": "eng-p0",
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
            "write_generation": 0,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 6610,
            "decode_tp_size": 2,
            "decode_pp_size": 1,
            "local_block_ids": ((1,),),
        }
        reg1_b = dict(
            reg0_b, allocation_epoch=ep1, reg_epoch=ep1, reg_seq=2, write_generation=1
        )
        rec_b.activate(rid_b, ep0, deadline, shared=False)
        assert rec_b.start(dict(reg0_b), {0: "p-agent-0"}) is True
        sent_b.clear()
        rec_b.pending[rid_b].settled = True
        rec_b.activate(rid_b, ep1, deadline, shared=False, retry_generation=True)
        cancel_e1_b = dict(reg1_b, notify_release_only=True, cancel_active_recv=True)
        assert rec_b.start(cancel_e1_b, {0: b"p-agent-0"}) is True
        sent_b.clear()
        assert rec_b.registration_current(reg1_b) is False
        assert rec_b.start(dict(reg1_b), {0: b"p-agent-0"}) is True
        assert rec_b.pending.get(rid_b) is None or rec_b.pending[rid_b].epoch != ep1
        assert sent_b == []
    finally:
        rec_b.shutdown()


def test_gaiqin_109425_cross_step_request_finished_delay_free_preserves_generation_results():
    """#109425: rank 0 records write_generation_results on step N, request_finished
    returns delay_free_blocks=True on step N+1, rank 1 completes on step N+2 ->
    all-rank convergence releases blocks and finished_sending cleans state."""
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import RequestStatus

    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_push_scheduler,
    )

    sched = _make_push_scheduler(role="kv_producer", enable_recovery=True)
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    rid = "req-cross-step-109425"
    ep = "c" * 32
    sched._chunk_committed.add(rid)

    # Step N: rank 0 finishes WRITE and populates write_generation_results.
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_generation_results={(rid, ep, 1, 0, True)}
            )
        )
    )
    assert sched._write_recovery.generation_results[rid][(ep, 1)] == {0: True}

    # Step N+1: prefill finishes and request_finished delays block release.
    req = NS(
        request_id=rid,
        status=RequestStatus.FINISHED_STOPPED,
        num_computed_tokens=128,
        num_prompt_tokens=128,
        kv_transfer_params={"do_remote_decode": True, "remote_engine_id": "eng-d0"},
    )
    delay, _ = sched.request_finished(req, [[1, 2]])
    assert delay is True
    assert sched._write_recovery.generation_results[rid][(ep, 1)] == {0: True}

    # Step N+2: rank 1 completes -> merges with rank 0 and emits release.
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_generation_results={(rid, ep, 1, 1, True)}
            )
        )
    )
    assert rid in sched._write_recovery.release_pending
    assert rid in sched._write_recovery.generation_released

    # Step N+3: finished_sending cleans up generation_released.
    sched.update_connector_output(KVConnectorOutput(finished_sending={rid}))
    assert rid not in sched._write_recovery.generation_results
    assert rid not in sched._write_recovery.generation_released


# ---------------------------------------------------------------------------
# Independent Review Round-1 P0/P1 Regressions
# ---------------------------------------------------------------------------


def test_review_r1_p0_sync_write_retry_prestart_preserves_deadline_for_gen1():
    """R1-P0-1: pre-start sync_write_retry must fence late E0 while preserving
    _deadlines[rid] so Gen 1 activate(E1, T1, retry_generation=True) inherits
    min(T0, T1) and emits PUSH_REG(E1)."""
    sent_notifs: list[Any] = []
    w = _fake_worker(role="kv_consumer")
    w._worker_global_rank = 1
    w.kv_transfer_config.kv_connector_extra_config = {
        "enable_preoutput_recovery": True,
        "push_registration_max_retries": 2,
    }
    w._failed_recv_reqs = queue.Queue()
    w._push_obs_stats = lambda: NS(
        registration_cancels=0,
        registration_retries=0,
        registration_acks=0,
        registration_relays=0,
        duplicate_notifs_ignored=0,
        skipped_redundant_push_regs=0,
    )
    w._remote_sessions = {}
    w._session_accepts_work = lambda eid: True
    w._push_reg_retried_reqs = set()
    w.nixl_wrapper = NS(send_notif=lambda *a, **kw: sent_notifs.append((a, kw)))
    rec = RegistrationRecovery(w)
    try:
        rid = "req-r1-prestart-gen1"
        e0, e1 = "a" * 32, "b" * 32
        t0 = time.perf_counter() + 40.0
        t1 = time.perf_counter() + 80.0
        rec.peers["eng-p0"] = {0: True}

        reg0 = {
            "request_id": rid,
            "remote_engine_id": "eng-p0",
            "allocation_epoch": e0,
            "reg_epoch": e0,
            "reg_seq": 1,
            "write_generation": 0,
            "remote_tp_size": 1,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 6610,
            "decode_tp_size": 2,
            "decode_pp_size": 1,
            "local_block_ids": ((1,),),
        }
        reg1 = dict(
            reg0, allocation_epoch=e1, reg_epoch=e1, reg_seq=2, write_generation=1
        )

        rec.activate(rid, e0, t0, shared=False)
        assert rec.sync_write_retry(rid, e0) is True
        assert rec.retry_requests.get_nowait() == (rid, e0, 1)

        # (1) Late E0 must be rejected and emit 0 PUSH_REG notifications.
        assert rec.registration_current(reg0) is False
        assert rec.start(dict(reg0), {0: b"p-agent-0"}) is True
        assert sent_notifs == []
        assert rid not in rec.pending

        # (2) Gen 1 activation inherits min(T0, T1) and emits PUSH_REG(E1).
        rec.activate(rid, e1, t1, shared=False, retry_generation=True)
        assert rec.registration_current(reg1) is True
        assert rec.start(dict(reg1), {0: b"p-agent-0"}) is True
        assert len(sent_notifs) == 1
        assert rid in rec.pending
        assert rec.pending[rid].epoch == e1
        assert rec.pending[rid].deadline == min(t0, t1)

        # (3) Pre-start failure rejection still poisons deadline=-inf.
        rid_expired = "req-r1-prestart-expired"
        rec.activate(rid_expired, e0, time.perf_counter() - 1.0, shared=False)
        assert rec.sync_write_retry(rid_expired, e0) is False
        assert rec._deadlines[rid_expired] == -math.inf
        assert rid_expired not in rec.active
    finally:
        rec.shutdown()


@pytest.mark.parametrize("has_inflight", [False, True])
@pytest.mark.parametrize("proven", [True, False])
def test_review_r1_p0_host_staging_retry_drain_preserves_plans_and_handles_unproven(
    has_inflight: bool, proven: bool
):
    """R1-P0-2: Host-Staging retry_generation=True drain waits for _stage_active
    to hit 0 (whether or not RDMA handles are still inflight), then proven
    marks retry_drained + preserves generation_plans + emits CANCEL ACK without
    finished_sending, while unproven skips CANCEL ACK and cleans draining maps."""
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
        registration_key,
    )

    w = _make_p_worker(enable_recovery=True)
    try:
        rid = f"req-r1-stage-retry-{has_inflight}-{proven}"
        old_epoch = "d" * 32
        reg0 = {
            "request_id": rid,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 6610,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "",
            "reg_epoch": old_epoch,
            "reg_seq": 1,
            "write_generation": 0,
            "local_block_ids": ((10, 11),),
            "notify_release_only": True,
            "cancel_active_recv": True,
            "write_retry_drain": True,
        }
        sent_cancels: list[str] = []
        w._emit_cancel_ack_on_writer = lambda r, **kw: (sent_cancels.append(r) or True)
        w._wr.record_plan(rid, [[0, 1]], reg0)
        assert rid in w._wr.generation_plans

        # Active Host-Staging D2H holds retry drain even if has_inflight=False.
        w._inc_stage_active(rid)
        if has_inflight:
            with w._sending_transfers_lock:
                w._sending_transfers[rid] = [777]
        if not proven:
            w._wr.mark_unproven(rid, old_epoch)

        record = DecodeCancellation(reg0, time.perf_counter(), producer=rid)
        w._wr.begin_retry_drain(rid, reg0, record)
        assert rid in w._cancel_ack_inflight_sends
        assert rid in w._draining_d_cancels
        assert sent_cancels == []
        assert w._writer_done_sending.empty()

        # RDMA handle finishes first (if any); D2H still active -> stays held.
        if has_inflight:
            with w._sending_transfers_lock:
                w._sending_transfers.pop(rid, None)
        w._drain_aborted_stage_inflight_sends()
        assert rid in w._cancel_ack_inflight_sends
        assert sent_cancels == []

        # D2H reaches 0 -> wakes writer -> _drain_aborted_stage_inflight_sends runs.
        w._push_writer_wake.clear()
        w._dec_stage_active(rid)
        assert w._push_writer_wake.is_set()
        w._drain_aborted_stage_inflight_sends()

        assert rid not in w._cancel_ack_inflight_sends
        assert rid not in w._draining_d_cancels
        assert rid not in w._wr.retry_drain
        # Source KV blocks MUST NOT be freed via finished_sending on retry drain!
        assert w._writer_done_sending.empty()
        assert rid in w._wr.generation_plans

        if proven:
            assert (rid, old_epoch) in w._wr.retry_drained
            assert sent_cancels == [rid]
        else:
            assert (rid, old_epoch) not in w._wr.retry_drained
            assert sent_cancels == []
            assert registration_key(reg0) in w._cancelled_d_regs
    finally:
        w._recovery.shutdown()


def test_review_r2_p0_prestart_sync_then_reject_retry_and_gen1_isolation():
    """R2-P0: after pre-start sync_write_retry(rid, E0), a subsequent
    reject_retry(rid, E0) must still fail the rank immediately (no 480s hang),
    while activating Gen 1 (E1) clears _prestart_retry_epochs so a late
    reject_retry(rid, E0) cannot kill Gen 1."""
    sent_notifs: list[Any] = []
    w = _fake_worker(role="kv_consumer")
    w._worker_global_rank = 1
    w.kv_transfer_config.kv_connector_extra_config = {
        "enable_preoutput_recovery": True,
        "push_registration_max_retries": 2,
    }
    w._failed_recv_reqs = queue.Queue()
    w._push_obs_stats = lambda: NS(
        registration_cancels=0,
        registration_retries=0,
        registration_acks=0,
        registration_relays=0,
        duplicate_notifs_ignored=0,
        skipped_redundant_push_regs=0,
    )
    w._remote_sessions = {}
    w._session_accepts_work = lambda eid: True
    w._push_reg_retried_reqs = set()
    w.nixl_wrapper = NS(send_notif=lambda *a, **kw: sent_notifs.append((a, kw)))
    rec = RegistrationRecovery(w)
    try:
        e0, e1 = "e" * 32, "f" * 32
        t0 = time.perf_counter() + 40.0
        t1 = time.perf_counter() + 80.0
        rec.peers["eng-p0"] = {0: True}

        # Case 1: activate(E0) -> sync_write_retry(E0) -> reject_retry(E0)
        rid1 = "req-r2-prestart-reject"
        rec.activate(rid1, e0, t0, shared=False)
        assert rec.sync_write_retry(rid1, e0) is True
        assert rec._prestart_retry_epochs.get(rid1) == e0

        assert rec.reject_retry(rid1, e0, "write_failed") is True
        assert w._failed_recv_reqs.get_nowait() == rid1
        assert rec.retry_failures.get_nowait() == (rid1, e0, "write_failed")
        assert rec._deadlines[rid1] == -math.inf
        assert rid1 not in rec._prestart_retry_epochs

        # Case 2: activate(E0) -> sync_write_retry(E0) -> activate(E1) clears
        # _prestart_retry_epochs so a late reject_retry(E0) is ignored.
        rid2 = "req-r2-prestart-gen1-safe"
        rec.activate(rid2, e0, t0, shared=False)
        assert rec.sync_write_retry(rid2, e0) is True
        assert rec._prestart_retry_epochs.get(rid2) == e0

        rec.activate(rid2, e1, t1, shared=False, retry_generation=True)
        assert rid2 not in rec._prestart_retry_epochs
        assert rec.reject_retry(rid2, e0, "write_failed") is False
        assert w._failed_recv_reqs.empty()
        assert rec.retry_failures.empty()
        assert rec._deadlines[rid2] == min(t0, t1)
        assert rec.registration_current({"request_id": rid2, "allocation_epoch": e1})
    finally:
        rec.shutdown()


# ---------------------------------------------------------------------------
# gaiqin.bai #109569: StagingPipeline.submit() intra-submit chunk failure drain
# ---------------------------------------------------------------------------


def test_gaiqin_109569_staging_pipeline_submit_internal_chunk_failure_waits_before_on_finished(
    monkeypatch,
):
    """#109569: real StagingPipeline.submit() + HostWireStager._stage()/run()
    with single group, fp8_staging_blocks=1 (rows=(1,)), 2 blocks: chunk 0
    returns an incomplete Future and chunk 1 raises inside _stage_chunk.
    on_finished() / stage_active decrement MUST NOT run until chunk 0 Future
    is done, and the first exception must propagate."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
        HostWireStager,
        StageTask,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.staging import (
        StagingPipeline,
    )

    monkeypatch.setattr(stager_mod, "current_platform", NS(set_device=lambda _: None))

    f0: Future[None] = Future()
    entered_chunk1 = threading.Event()
    finished_ev = threading.Event()
    exc_box: list[BaseException] = []
    stage_active = {"req-109569": 1}
    callback_saw_f0_done: list[bool] = []

    pipeline = object.__new__(StagingPipeline)
    pipeline.plan = NS(layer_to_group={"l0": 0})
    pipeline.rows = (1,)
    pipeline.layout_for = lambda layers: NS(group_idx=0, layers=layers)

    call_idx = {"n": 0}

    def _fake_stage_chunk(layout, block_ids, first_page, num_valid_tokens, ready_event):
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:
            assert block_ids == [10]
            return f0
        assert block_ids == [11]
        entered_chunk1.set()
        raise RuntimeError("chunk1-stage-boom")

    pipeline._stage_chunk = _fake_stage_chunk

    class _RecordingStager(HostWireStager):
        def _stage(self, task: StageTask) -> None:
            try:
                super()._stage(task)
            except BaseException as exc:
                exc_box.append(exc)
                raise

    inbox: queue.Queue[StageTask | None] = queue.Queue()
    writer_inbox: queue.Queue[object] = queue.Queue()
    stager = _RecordingStager(
        pipeline, None, inbox, writer_inbox, threading.Event(), device_id=0
    )

    def _on_finished() -> None:
        callback_saw_f0_done.append(f0.done())
        stage_active["req-109569"] -= 1
        finished_ev.set()

    stager.start()
    try:
        inbox.put(
            StageTask(
                request_id="req-109569",
                chunk_index=0,
                layer_names=("l0",),
                ready_event=None,
                quant_block_ids=((10, 11),),
                quant_first_pages=(0,),
                num_valid_tokens=32,
                on_finished=_on_finished,
            )
        )
        assert entered_chunk1.wait(timeout=2.0)
        time.sleep(0.05)
        # Chunk 0 Future is still incomplete: on_finished MUST NOT fire and
        # stage_active MUST NOT be decremented yet!
        assert not finished_ev.is_set()
        assert stage_active["req-109569"] == 1
        assert callback_saw_f0_done == []
        assert f0.done() is False

        # Release chunk 0 -> submit() drains f0, propagates chunk1-stage-boom,
        # and only then run() invokes on_finished() once.
        f0.set_result(None)
        assert finished_ev.wait(timeout=2.0)
    finally:
        stager.stop()
        stager.join(timeout=2.0)

    assert f0.done() is True
    assert callback_saw_f0_done == [True]
    assert stage_active["req-109569"] == 0
    assert len(exc_box) == 1 and str(exc_box[0]) == "chunk1-stage-boom"
    assert writer_inbox.empty()


def test_gaiqin_109569_staging_pipeline_submit_3chunks_mixed_errors_and_cancelled(
    monkeypatch,
):
    """#109569 extreme case: 3 chunks inside one StagingPipeline.submit() where
    chunk 0's Future raises, chunk 1's Future is still pending, and chunk 2
    raises inside _stage_chunk (plus a cancelled-Future sub-case). All
    submitted Futures must be done() before on_finished() fires, and the
    triggering submit error must not be swallowed."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
        HostWireStager,
        StageTask,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.staging import (
        StagingPipeline,
    )

    monkeypatch.setattr(stager_mod, "current_platform", NS(set_device=lambda _: None))

    # Case A: chunk 0 Future fails, chunk 1 Future still pending, chunk 2 raises.
    f0: Future[None] = Future()
    f0.set_exception(RuntimeError("chunk0-async-err"))
    f1: Future[None] = Future()
    entered_chunk2 = threading.Event()
    finished_ev = threading.Event()
    exc_box: list[BaseException] = []
    done_snapshots: list[tuple[bool, bool]] = []

    pipeline = object.__new__(StagingPipeline)
    pipeline.plan = NS(layer_to_group={"l0": 0})
    pipeline.rows = (1,)
    pipeline.layout_for = lambda layers: NS(group_idx=0, layers=layers)
    idx_box = {"n": 0}

    def _stage_chunk_3(layout, block_ids, first_page, num_valid_tokens, ready_event):
        idx = idx_box["n"]
        idx_box["n"] += 1
        if idx == 0:
            return f0
        if idx == 1:
            return f1
        entered_chunk2.set()
        raise RuntimeError("chunk2-submit-err")

    pipeline._stage_chunk = _stage_chunk_3

    class _RecordingStager(HostWireStager):
        def _stage(self, task: StageTask) -> None:
            try:
                super()._stage(task)
            except BaseException as exc:
                exc_box.append(exc)
                raise

    inbox: queue.Queue[StageTask | None] = queue.Queue()
    stager = _RecordingStager(
        pipeline, None, inbox, queue.Queue(), threading.Event(), device_id=0
    )
    stager.start()
    try:
        inbox.put(
            StageTask(
                request_id="req-109569-3chunk",
                chunk_index=0,
                layer_names=("l0",),
                ready_event=None,
                quant_block_ids=((1, 2, 3),),
                quant_first_pages=(0,),
                num_valid_tokens=48,
                on_finished=lambda: (
                    done_snapshots.append((f0.done(), f1.done())),
                    finished_ev.set(),
                ),
            )
        )
        assert entered_chunk2.wait(timeout=2.0)
        time.sleep(0.05)
        # f0 already failed, but f1 is still pending -> MUST keep waiting!
        assert not finished_ev.is_set()
        assert done_snapshots == []
        f1.set_result(None)
        assert finished_ev.wait(timeout=2.0)
    finally:
        stager.stop()
        stager.join(timeout=2.0)

    assert done_snapshots == [(True, True)]
    assert len(exc_box) == 1 and str(exc_box[0]) == "chunk2-submit-err"

    # Case B: chunk 0 Future is cancelled (CancelledError inherits BaseException),
    # chunk 1 Future is pending, chunk 2 raises -> still waits for chunk 1.
    f_cancel: Future[None] = Future()
    assert f_cancel.cancel() is True
    f_pend: Future[None] = Future()
    entered_b = threading.Event()
    direct_exc: list[BaseException] = []
    done_b = threading.Event()

    pipeline_b = object.__new__(StagingPipeline)
    pipeline_b.plan = NS(layer_to_group={"l0": 0})
    pipeline_b.rows = (1,)
    pipeline_b.layout_for = lambda layers: NS(group_idx=0, layers=layers)
    b_idx = {"n": 0}

    def _stage_chunk_b(layout, block_ids, first_page, num_valid_tokens, ready_event):
        idx = b_idx["n"]
        b_idx["n"] += 1
        if idx == 0:
            return f_cancel
        if idx == 1:
            return f_pend
        entered_b.set()
        raise RuntimeError("chunk2-cancel-case")

    pipeline_b._stage_chunk = _stage_chunk_b

    def _call_direct() -> None:
        try:
            pipeline_b.submit(("l0",), [1, 2, 3], 0, 48, None)
        except BaseException as exc:
            direct_exc.append(exc)
        finally:
            done_b.set()

    th = threading.Thread(target=_call_direct, daemon=True)
    th.start()
    assert entered_b.wait(timeout=2.0)
    time.sleep(0.05)
    assert not done_b.is_set()
    f_pend.set_result(None)
    assert done_b.wait(timeout=2.0)
    th.join(timeout=2.0)
    assert f_cancel.done() is True and f_pend.done() is True
    assert len(direct_exc) == 1 and str(direct_exc[0]) == "chunk2-cancel-case"


def test_gaiqin_109569_stage_chunk_synchronizes_streams_when_completion_submit_raises(
    monkeypatch,
):
    """If _stage_chunk fails after enqueuing GPU work on quant_stream /
    copy_stream (e.g., _completion_pool.submit raises), both streams must be
    synchronized before unwinding so source GPU blocks are not freed mid-DMA."""
    import contextlib

    import numpy as np
    import pytest
    import torch

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        staging as staging_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.staging import (
        StageLayout,
        StagingPipeline,
    )

    sync_log: list[str] = []

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, _ev):
            pass

        def synchronize(self):
            sync_log.append(self.name)

    class _FakeEvent:
        def record(self, _stream):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(
        staging_mod.torch.cuda, "stream", lambda _s: contextlib.nullcontext()
    )
    monkeypatch.setattr(staging_mod, "quantize_layer", lambda *a, **kw: None)

    p = object.__new__(StagingPipeline)
    p.plan = NS(
        layer_to_group={"l0": 0}, page_bytes={"l0": 8}, quant_kind={"l0": "fp8"}
    )
    p.compute_caches = {"l0": torch.zeros((4, 8), dtype=torch.uint8)}
    p.compute_scales = {}
    p.rows = (2,)
    p._counters = [0]
    p.scratch = [[torch.zeros(16, dtype=torch.uint8)]]
    p.quant_stream = _FakeStream("quant")
    p.copy_stream = _FakeStream("copy")
    p.ev_quant = [[_FakeEvent()]]
    p.ev_copy = [[_FakeEvent()]]
    p.ev_ids = [[_FakeEvent()]]
    p.prof_events = None
    p.ids_host = [[torch.zeros(2, dtype=torch.int64)]]
    p.ids_np = [[np.zeros(2, dtype=np.int64)]]
    p._scatter_to_pool = lambda *a, **kw: None
    p._completion_pool = NS(
        submit=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("pool-shutdown"))
    )

    layout = StageLayout(
        layers=("l0",),
        layer_offsets=(0,),
        unit_stride=8,
        group_idx=0,
        dst_offsets=torch.tensor([0], dtype=torch.int64),
        src_offsets=torch.tensor([0], dtype=torch.int64),
        lengths=torch.tensor([8], dtype=torch.int64),
    )
    with pytest.raises(RuntimeError, match="pool-shutdown"):
        p._stage_chunk(layout, [0], 0, 16, None)
    assert sync_log == ["copy", "quant"]


# ---------------------------------------------------------------------------
# gaiqin.bai #109627: stream sync failure & completion-event wait failure
# must mark staging drain unconfirmed BEFORE on_finished / _dec_stage_active
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("copy_fail", "quant_fail", "expect_safe"),
    [
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
    ],
    ids=["copy_sync_fail", "quant_sync_fail", "both_sync_fail", "both_sync_ok"],
)
def test_gaiqin_109627_stage_chunk_stream_sync_failures_isolate_vs_success_control(
    monkeypatch, copy_fail: bool, quant_fail: bool, expect_safe: bool
):
    """#109627: real _enqueue_stage_task -> HostWireStager.run/_stage ->
    StagingPipeline.submit/_stage_chunk control flow across all 4 stream-sync
    combinations (copy fail, quant fail, both fail, both succeed control).
    Both streams are always attempted, original submit exception is preserved,
    and any sync failure marks drain-unconfirmed BEFORE _dec_stage_active so
    request_staging_safe_state and store_recovery_gate_state refuse reuse."""
    import contextlib

    import numpy as np
    import torch

    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        staging as staging_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
        HostWireStager,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.staging import (
        StageLayout,
        StagingPipeline,
    )

    monkeypatch.setattr(stager_mod, "current_platform", NS(set_device=lambda _: None))
    monkeypatch.setattr(
        staging_mod.torch.cuda, "stream", lambda _s: contextlib.nullcontext()
    )
    monkeypatch.setattr(staging_mod, "quantize_layer", lambda *a, **kw: None)

    sync_attempts: list[str] = []
    exc_box: list[BaseException] = []
    stage_active_when_marked: list[int] = []

    class _FakeStream:
        def __init__(self, name: str, should_fail: bool):
            self.name = name
            self.should_fail = should_fail

        def wait_event(self, _ev):
            pass

        def synchronize(self):
            sync_attempts.append(self.name)
            if self.should_fail:
                raise RuntimeError(f"{self.name}-sync-boom")

    class _FakeEvent:
        def record(self, _stream):
            pass

        def synchronize(self):
            pass

    w = _make_p_worker(enable_recovery=True)
    try:
        rid = f"req-109627-{copy_fail}-{quant_fail}"
        w._host_staging_producer = True
        w._chunk_meta[(rid, 0)] = NS(
            quant_block_ids=((0,),),
            quant_first_pages=(0,),
            num_valid_tokens=16,
            requantize_block_ids=(),
            is_last_chunk=True,
        )

        # Spy on mark_staging_drain_unconfirmed to prove it executes BEFORE
        # _dec_stage_active drops stage_active to 0.
        orig_mark = w._wr.mark_staging_drain_unconfirmed

        def _spy_mark(r: str, reason: str = "") -> None:
            stage_active_when_marked.append(w._staging_counts_for(r)[0])
            orig_mark(r, reason)

        w._wr.mark_staging_drain_unconfirmed = _spy_mark

        p = object.__new__(StagingPipeline)
        p.plan = NS(
            layer_to_group={"l0": 0}, page_bytes={"l0": 8}, quant_kind={"l0": "fp8"}
        )
        p.compute_caches = {"l0": torch.zeros((4, 8), dtype=torch.uint8)}
        p.compute_scales = {}
        p.rows = (2,)
        p._counters = [0]
        p.scratch = [[torch.zeros(16, dtype=torch.uint8)]]
        p.quant_stream = _FakeStream("quant", quant_fail)
        p.copy_stream = _FakeStream("copy", copy_fail)
        p.ev_quant = [[_FakeEvent()]]
        p.ev_copy = [[_FakeEvent()]]
        p.ev_ids = [[_FakeEvent()]]
        p.prof_events = None
        p.ids_host = [[torch.zeros(2, dtype=torch.int64)]]
        p.ids_np = [[np.zeros(2, dtype=np.int64)]]
        p._scatter_to_pool = lambda *a, **kw: None
        p._completion_pool = NS(
            submit=lambda *a, **kw: (_ for _ in ()).throw(
                RuntimeError("pool-submit-boom")
            )
        )
        layout = StageLayout(
            layers=("l0",),
            layer_offsets=(0,),
            unit_stride=8,
            group_idx=0,
            dst_offsets=torch.tensor([0], dtype=torch.int64),
            src_offsets=torch.tensor([0], dtype=torch.int64),
            lengths=torch.tensor([8], dtype=torch.int64),
        )
        p.layout_for = lambda _layers: layout

        class _RecordingStager(HostWireStager):
            def _stage(self, task: StageTask) -> None:
                try:
                    super()._stage(task)
                except BaseException as exc:
                    exc_box.append(exc)
                    raise

        stager = _RecordingStager(
            p, None, w._stage_inbox, w._chunk_inbox, w._push_writer_wake, device_id=0
        )
        stager.start()
        try:
            w._enqueue_stage_task(rid, 0, ("l0",), None)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and w._staging_counts_for(rid) != (0, 0):
                time.sleep(0.01)
        finally:
            stager.stop()
            stager.join(timeout=2.0)

        # All 4 cases attempted both streams, preserved original submit error,
        # and finished with staging counts (0, 0).
        assert sync_attempts == ["copy", "quant"]
        assert len(exc_box) == 1 and str(exc_box[0]) == "pool-submit-boom"
        assert w._staging_counts_for(rid) == (0, 0)

        safe_state = w.request_staging_safe_state(rid)
        gate_state = w._wr.store_recovery_gate_state(rid)

        if expect_safe:
            assert stage_active_when_marked == []
            assert w._wr.is_staging_drain_unconfirmed(rid) is False
            assert safe_state["safe"] is True
            assert safe_state["unproven"] is False
            assert gate_state == "safe"
            assert w._chunk_should_retain(rid) is False
        else:
            # Marked drain-unconfirmed STRICTLY WHILE stage_active == 1!
            assert stage_active_when_marked == [1]
            assert w._wr.is_staging_drain_unconfirmed(rid) is True
            assert safe_state["safe"] is False
            assert safe_state["unproven"] is True
            assert safe_state["drain_proven"] is False
            assert gate_state == "blocked"
            assert w._chunk_should_retain(rid) is True

            # Even after abort/eviction, source blocks stay isolated (no
            # finished_sending emitted and cancel-drain stays blocked).
            w._emit_abort_err_on_writer = lambda *a, **kw: True
            w._handle_aborted_send_on_writer(rid, is_chunk_aborted=True)
            assert w._writer_done_sending.empty()
            assert w._wr.is_staging_drain_unconfirmed(rid) is True
            assert w.request_staging_safe_state(rid)["safe"] is False
            assert w._wr.store_recovery_gate_state(rid) == "blocked"
    finally:
        w._recovery.shutdown()


def test_gaiqin_109627_completion_event_wait_failure_marks_drain_unconfirmed_both_paths(
    monkeypatch,
):
    """#109627: completion-event wait failure (ev_copy.synchronize() / Future
    exception) in BOTH (A) normal _stage() wait path and (B) submit() exception
    drain path must mark staging drain unconfirmed BEFORE _dec_stage_active and
    forbid reuse (safe=False, gate=blocked)."""
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
        HostWireStager,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.staging import (
        StagingPipeline,
    )

    monkeypatch.setattr(stager_mod, "current_platform", NS(set_device=lambda _: None))

    # --- Path A: normal _stage() waiting on Future from _finish_direct ---
    w_a = _make_p_worker(enable_recovery=True)
    try:
        rid_a = "req-109627-wait-normal"
        w_a._host_staging_producer = True
        w_a._chunk_meta[(rid_a, 0)] = NS(
            quant_block_ids=((0,),),
            quant_first_pages=(0,),
            num_valid_tokens=16,
            requantize_block_ids=(),
            is_last_chunk=True,
        )
        marked_active_a: list[int] = []
        orig_mark_a = w_a._wr.mark_staging_drain_unconfirmed

        def _spy_a(r: str, reason: str = "") -> None:
            marked_active_a.append(w_a._staging_counts_for(r)[0])
            orig_mark_a(r, reason)

        w_a._wr.mark_staging_drain_unconfirmed = _spy_a

        fut_fail: Future[None] = Future()
        fut_fail.set_exception(RuntimeError("ev_copy.synchronize failed"))
        p_a = object.__new__(StagingPipeline)
        p_a.plan = NS(layer_to_group={"l0": 0})
        p_a.rows = (1,)
        p_a.layout_for = lambda layers: NS(group_idx=0, layers=layers)
        p_a._stage_chunk = lambda *a, **kw: fut_fail

        stager_a = HostWireStager(
            p_a,
            None,
            w_a._stage_inbox,
            w_a._chunk_inbox,
            w_a._push_writer_wake,
            device_id=0,
        )
        stager_a.start()
        try:
            w_a._enqueue_stage_task(rid_a, 0, ("l0",), None)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and w_a._staging_counts_for(rid_a) != (
                0,
                0,
            ):
                time.sleep(0.01)
        finally:
            stager_a.stop()
            stager_a.join(timeout=2.0)

        assert w_a._staging_counts_for(rid_a) == (0, 0)
        assert marked_active_a == [1]
        assert w_a._wr.is_staging_drain_unconfirmed(rid_a) is True
        assert w_a.request_staging_safe_state(rid_a)["safe"] is False
        assert w_a._wr.store_recovery_gate_state(rid_a) == "blocked"
    finally:
        w_a._recovery.shutdown()

    # --- Path B: submit() drains chunk 0 Future (ev_copy fails) after chunk 1 raises ---
    w_b = _make_p_worker(enable_recovery=True)
    try:
        rid_b = "req-109627-wait-submit-drain"
        w_b._host_staging_producer = True
        w_b._chunk_meta[(rid_b, 0)] = NS(
            quant_block_ids=((0, 1),),
            quant_first_pages=(0,),
            num_valid_tokens=32,
            requantize_block_ids=(),
            is_last_chunk=True,
        )
        marked_active_b: list[int] = []
        exc_box_b: list[BaseException] = []
        orig_mark_b = w_b._wr.mark_staging_drain_unconfirmed

        def _spy_b(r: str, reason: str = "") -> None:
            marked_active_b.append(w_b._staging_counts_for(r)[0])
            orig_mark_b(r, reason)

        w_b._wr.mark_staging_drain_unconfirmed = _spy_b

        fut_c0_fail: Future[None] = Future()
        fut_c0_fail.set_exception(RuntimeError("chunk0 ev_copy sync failed"))
        p_b = object.__new__(StagingPipeline)
        p_b.plan = NS(layer_to_group={"l0": 0})
        p_b.rows = (1,)
        p_b.layout_for = lambda layers: NS(group_idx=0, layers=layers)
        c_idx = {"n": 0}

        def _stage_b(*a, **kw):
            idx = c_idx["n"]
            c_idx["n"] += 1
            if idx == 0:
                return fut_c0_fail
            raise RuntimeError("chunk1-submit-boom")

        p_b._stage_chunk = _stage_b

        class _RecordingStagerB(HostWireStager):
            def _stage(self, task: StageTask) -> None:
                try:
                    super()._stage(task)
                except BaseException as exc:
                    exc_box_b.append(exc)
                    raise

        stager_b = _RecordingStagerB(
            p_b,
            None,
            w_b._stage_inbox,
            w_b._chunk_inbox,
            w_b._push_writer_wake,
            device_id=0,
        )
        stager_b.start()
        try:
            w_b._enqueue_stage_task(rid_b, 0, ("l0",), None)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and w_b._staging_counts_for(rid_b) != (
                0,
                0,
            ):
                time.sleep(0.01)
        finally:
            stager_b.stop()
            stager_b.join(timeout=2.0)

        assert w_b._staging_counts_for(rid_b) == (0, 0)
        assert marked_active_b == [1]
        assert len(exc_box_b) == 1 and str(exc_box_b[0]) == "chunk1-submit-boom"
        assert w_b._wr.is_staging_drain_unconfirmed(rid_b) is True
        assert w_b.request_staging_safe_state(rid_b)["safe"] is False
        assert w_b._wr.store_recovery_gate_state(rid_b) == "blocked"
    finally:
        w_b._recovery.shutdown()


def test_gaiqin_109627_step5_and_report_source_write_isolate_cross_chunk_drain_unconfirmed(
    monkeypatch,
):
    """Round-5 P1 regression: multi-chunk Host-Staging where Chunk 0 RDMA
    handle is still in _sending_transfers[rid] while Chunk 1 has already
    marked staging_drain_unconfirmed(rid) and decremented stage_active to 0.
    When Chunk 0 RDMA finishes in _push_writer_loop Step 5:
    (a) cancel_ack_targets (with DecodeCancellation and target-only) must
        suppress CANCEL ACK / _send_producer_cancel and isolate source blocks;
    (b) aborted_targets must emit fast :ERR + use_cancel_quorum=False (not
        quorum CANCEL) and isolate source blocks;
    (c) normal done_send -> _report_source_write(rid, False) must NOT record
        write_generation_results(..., True) or emit finished_sending."""
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        push_worker as push_worker_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        DecodeCancellation,
    )

    monkeypatch.setattr(
        push_worker_mod, "current_platform", NS(set_device=lambda _: None)
    )

    class _OneShotStop:
        def __init__(self) -> None:
            self._calls = 0

        def is_set(self) -> bool:
            self._calls += 1
            return self._calls > 2

        def set(self) -> None:
            self._calls = 99

        def clear(self) -> None:
            self._calls = 0

    def _run_step5_once(w, done_rid: str) -> None:
        w._cuda_device_id = 0
        w.nixl_wrapper.get_new_notifs.return_value = {}
        orig_pop = w._pop_done_transfers
        pop_called: list[bool] = []
        stop = _OneShotStop()
        w._push_writer_stop = stop

        def _pop_and_stop(transfers):
            pop_called.append(True)
            res = orig_pop(transfers)
            stop.set()
            w._push_writer_wake.set()
            return res

        w._pop_done_transfers = _pop_and_stop
        w._push_writer_wake.set()
        w._push_writer_loop()
        assert pop_called == [True], "Step 5 _pop_done_transfers was not reached"

    # --- (a1) Step 5 cancel_ack_targets with DecodeCancellation ---
    w_a1 = _make_p_worker(enable_recovery=True)
    try:
        rid = "req-109627-step5-cancel-a1"
        w_a1._host_staging_producer = True
        w_a1._wr.mark_staging_drain_unconfirmed(rid, "copy_stream_sync_failed")
        assert w_a1._staging_counts_for(rid) == (0, 0)
        w_a1._sending_transfers[rid] = [("done-handle", "d-agent")]
        w_a1._inflight_send_targets[rid] = ("d-eng", rid, [0])
        w_a1._cancel_ack_inflight_sends.add(rid)
        reg = {
            "request_id": rid,
            "producer_request_id": rid,
            "decode_engine_id": "d-eng",
            "reg_seq": 1,
            "reg_epoch": "e0",
        }
        cancel_rec = DecodeCancellation(reg, time.perf_counter())
        cancel_rec.draining = True
        w_a1._draining_d_cancels[rid] = cancel_rec

        cancel_acks: list[object] = []
        producer_cancels: list[object] = []
        retained: list[object] = []
        w_a1._emit_cancel_ack_on_writer = lambda *a, **kw: cancel_acks.append((a, kw))
        w_a1._send_producer_cancel = lambda *a, **kw: producer_cancels.append((a, kw))
        w_a1._retain_d_cancellation = lambda rec: retained.append(rec)
        w_a1._pop_done_transfers = lambda transfers: (
            transfers.pop(rid, None) and None or {rid},
            set(),
        )

        _run_step5_once(w_a1, rid)

        assert cancel_acks == []
        assert producer_cancels == []
        assert retained == [cancel_rec]
        assert cancel_rec.drained is False
        assert rid not in w_a1._draining_d_cancels
        assert w_a1._writer_done_sending.empty()
        assert w_a1._wr.results.empty()
    finally:
        w_a1._recovery.shutdown()

    # --- (a2) Step 5 cancel_ack_targets with target only (no DecodeCancellation) ---
    w_a2 = _make_p_worker(enable_recovery=True)
    try:
        rid = "req-109627-step5-cancel-a2"
        w_a2._host_staging_producer = True
        w_a2._wr.mark_staging_drain_unconfirmed(rid, "quant_stream_sync_failed")
        assert w_a2._staging_counts_for(rid) == (0, 0)
        w_a2._sending_transfers[rid] = [("done-handle", "d-agent")]
        w_a2._inflight_send_targets[rid] = ("d-eng", rid, [0])
        w_a2._cancel_ack_inflight_sends.add(rid)

        cancel_acks = []
        producer_cancels = []
        w_a2._emit_cancel_ack_on_writer = lambda *a, **kw: cancel_acks.append((a, kw))
        w_a2._send_producer_cancel = lambda *a, **kw: producer_cancels.append((a, kw))
        w_a2._pop_done_transfers = lambda transfers: (
            transfers.pop(rid, None) and None or {rid},
            set(),
        )

        _run_step5_once(w_a2, rid)

        assert cancel_acks == []
        assert producer_cancels == []
        assert w_a2._writer_done_sending.empty()
        assert w_a2._wr.results.empty()
    finally:
        w_a2._recovery.shutdown()

    # --- (b) Step 5 aborted_targets -> fast :ERR + use_cancel_quorum=False ---
    w_b = _make_p_worker(enable_recovery=True)
    try:
        rid = "req-109627-step5-aborted"
        w_b._host_staging_producer = True
        w_b._wr.mark_staging_drain_unconfirmed(rid, "both_stream_sync_failed")
        assert w_b._staging_counts_for(rid) == (0, 0)
        w_b._sending_transfers[rid] = [("done-handle", "d-agent")]
        w_b._inflight_send_targets[rid] = ("d-eng", rid, [0, 1])
        w_b._aborted_inflight_sends.add(rid)

        cancel_acks = []
        producer_cancels = []
        reg_errs: list[tuple[str, str, str, int]] = []
        tombstones: list[tuple[str, bool, bool]] = []
        w_b._emit_cancel_ack_on_writer = lambda *a, **kw: cancel_acks.append((a, kw))
        w_b._send_producer_cancel = lambda *a, **kw: producer_cancels.append((a, kw))
        w_b._emit_registration_error = lambda r, rem, eid, rkey: reg_errs.append(
            (r, rem, eid, rkey)
        )
        orig_tomb = w_b._record_aborted_req_tombstone

        def _spy_tomb(r: str, *, notified: bool, use_cancel_quorum: bool):
            tombstones.append((r, notified, use_cancel_quorum))
            return orig_tomb(r, notified=notified, use_cancel_quorum=use_cancel_quorum)

        w_b._record_aborted_req_tombstone = _spy_tomb
        w_b._pop_done_transfers = lambda transfers: (
            transfers.pop(rid, None) and None or {rid},
            set(),
        )

        _run_step5_once(w_b, rid)

        assert cancel_acks == []
        assert producer_cancels == []
        assert reg_errs == [(rid, rid, "d-eng", 0), (rid, rid, "d-eng", 1)]
        assert tombstones == [(rid, True, False)]
        assert w_b._writer_done_sending.empty()
        assert w_b._wr.results.empty()
    finally:
        w_b._recovery.shutdown()

    # --- (c) Step 5 normal done_send -> _report_source_write(rid, False) ---
    w_c = _make_p_worker(enable_recovery=True)
    try:
        rid = "req-109627-step5-normal-done"
        w_c._host_staging_producer = True
        w_c._wr.generation_info[rid] = {
            "epoch": "e0",
            "generation": 0,
            "submitted": True,
            "engine": "d-eng",
            "remote_req": rid,
        }
        w_c._wr.mark_staging_drain_unconfirmed(rid, "copy_stream_sync_failed")
        assert w_c._staging_counts_for(rid) == (0, 0)
        w_c._sending_transfers[rid] = [("done-handle", "d-agent")]
        w_c._inflight_send_targets[rid] = ("d-eng", rid, [0])
        w_c._pop_done_transfers = lambda transfers: (
            transfers.pop(rid, None) and None or {rid},
            set(),
        )

        _run_step5_once(w_c, rid)

        assert w_c._writer_done_sending.empty()
        assert w_c._wr.results.empty()

        # Direct calls to _report_source_write also remain blocked.
        w_c._report_source_write(rid, False)
        w_c._report_source_write(rid, True)
        assert w_c._writer_done_sending.empty()
        assert w_c._wr.results.empty()
    finally:
        w_c._recovery.shutdown()


def test_gaiqin_109627_stager_always_clears_tls_on_exit(monkeypatch):
    """P2 hygiene: HostWireStager._stage() always drains _DRAIN_UNCONFIRMED_TLS
    on exit even when drain_unconfirmed_reason was already captured from the
    exception attribute, preventing stale TLS bleed to the next task."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
        HostWireStager,
        StageTask,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.staging import (
        _DRAIN_UNCONFIRMED_ATTR,
        record_tls_staging_drain_unconfirmed,
        take_tls_staging_drain_unconfirmed,
    )

    monkeypatch.setattr(stager_mod, "current_platform", NS(set_device=lambda _: None))

    def _submit_sets_both(*_args, **_kwargs):
        exc = RuntimeError("pool-boom")
        setattr(exc, _DRAIN_UNCONFIRMED_ATTR, "copy_stream_sync_failed")
        record_tls_staging_drain_unconfirmed("copy_stream_sync_failed")
        raise exc

    marked: list[str] = []
    stager = HostWireStager(
        NS(plan=NS(layer_to_group={"l0": 0}), submit=_submit_sets_both),
        None,
        queue.Queue(),
        queue.Queue(),
        threading.Event(),
        device_id=0,
    )
    task = StageTask(
        request_id="req-tls-clean",
        chunk_index=0,
        layer_names=("l0",),
        ready_event=None,
        quant_block_ids=((0,),),
        quant_first_pages=(0,),
        num_valid_tokens=16,
        on_drain_unconfirmed=marked.append,
    )
    with pytest.raises(RuntimeError, match="pool-boom"):
        stager._stage(task)

    assert marked == ["copy_stream_sync_failed"]
    assert take_tls_staging_drain_unconfirmed() is None


# ---------------------------------------------------------------------------
# Round-7 PR #480 x PR #484 heterogeneous fusion regressions
# ---------------------------------------------------------------------------


def _make_hetero_recovery_worker(
    *,
    pp_rank: int = 0,
    pp_split: str = "2,38",
    tp_rank: int = 0,
    world_size: int = 1,
    global_rank: int = 0,
):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
        Dsv41Layout,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        recovery as rec_mod,
    )

    layout = Dsv41Layout(
        num_hidden_layers=40,
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        compress_ratios=tuple([0, 0] + [2] * 18 + [1] * 20),
        swa_bounded_replay=True,
        producer_layer_end=20,
    )
    sent: list[tuple[object, bytes]] = []
    completed: list[str] = []
    w = NS(
        engine_id="eng-d0",
        world_size=world_size,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        pp_split=pp_split,
        pp_world_size=len(pp_split.split(",")),
        _worker_global_rank=global_rank,
        _write_recovery_enabled=True,
        dsv41_layout=layout,
        _remote_pp_split_by_engine={},
        _remote_kv_layer_end_by_engine={"eng-p0": 21},
        kv_transfer_config=NS(
            get_from_extra_config=lambda k, d=None: {
                "push_registration_max_retries": 2,
                "push_registration_retry_interval_s": 1.0,
                "enable_preoutput_recovery": True,
            }.get(k, d)
        ),
        _failed_recv_reqs=queue.Queue(),
        sent=sent,
        completed=completed,
        nixl_wrapper=NS(
            send_notif=lambda agent, notif_msg: sent.append((agent, notif_msg))
        ),
        xfer_stats=NS(record_failed_notification=lambda: None),
        _push_reg_retried_reqs=set(),
        _remote_sessions={},
        _engine_generations={},
        _recving_metadata={},
        _push_writer_wake=NS(set=lambda: None),
        _max_lease_duration=480.0,
        _push_registration_timeout=480.0,
        _session_accepts_work=lambda _eid: True,
        _push_obs_stats=lambda: NS(
            registration_acks=0,
            registration_retries=0,
            registration_relays=0,
            registration_cancels=0,
            duplicate_notifs_ignored=0,
        ),
        _complete_d_recv_notif=lambda rid: completed.append(rid),
        _aborted_tombstone_ttl=lambda: 480.0,
    )
    rec = rec_mod.RegistrationRecovery(w)
    rec._queue_relay = lambda *a, **kw: None
    rec.write_recovery_peers["eng-p0"] = True
    return w, rec


def _make_tagged_result_notif(
    rid: str,
    epoch: str,
    src_pp: int,
    src_tp: int,
    *,
    status: str,
    tp_size: int = 1,
    pp_producers: int = 1,
    engine_id: str = "eng-p0",
) -> bytes:
    import msgspec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        format_push_notif,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.recovery import (
        REG_RESULT,
    )

    inner = format_push_notif(
        rid,
        tp_size,
        pp_producers,
        src_pp=src_pp,
        src_tp=src_tp,
        status=status,
    )
    return REG_RESULT + msgspec.msgpack.encode((epoch, engine_id, inner))


def test_round7_hetero_follower_multi_d_gen0_sync_recv_settled_and_recv_failed():
    """Round-7 P0 #1: in heterogeneous D TP=2, P TP=1 (follower send_ranks=set(),
    reliable=False, tagged_results=True) with enable_preoutput_recovery=True and
    scoped Gen 0:
    - OK must emit recv_settled on BOTH leader and follower (no 480s deadlock),
      completing only after commit_recv;
    - non-retryable ERR on follower must cancel and emit recv_failed."""
    w_lead, r_lead = _make_hetero_recovery_worker(
        pp_rank=0, pp_split="40", tp_rank=0, world_size=2, global_rank=0
    )
    w_fol, r_fol = _make_hetero_recovery_worker(
        pp_rank=0, pp_split="40", tp_rank=1, world_size=2, global_rank=1
    )
    try:
        for r in (r_lead, r_fol):
            r.peers["eng-p0"] = {0: True}
            r.peer_writers["eng-p0"] = {0}

        # Case 1: healthy Gen 0 OK -> both leader & follower emit recv_settled.
        rid_ok = "req-r7-hetero-ok"
        epoch_ok = "a" * 32
        data_ok = {
            "request_id": rid_ok,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 6610,
            "decode_tp_size": 2,
            "decode_pp_size": 1,
            "decode_pp_split": "40",
            "local_block_ids": ((10,),),
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 6600,
            "remote_tp_size": 1,
            "remote_pp_size": 1,
            "remote_pp_split": "40",
            "allocation_epoch": epoch_ok,
            "reg_epoch": epoch_ok,
            "reg_seq": 1,
        }
        deadline = time.perf_counter() + 480.0
        for w in (w_lead, w_fol):
            w._recving_metadata[rid_ok] = NS(
                remote=NS(engine_id="eng-p0", request_id=rid_ok)
            )
        r_lead.activate(
            rid_ok,
            epoch_ok,
            deadline,
            shared=True,
            engine_id="eng-p0",
            has_recovery_scope=True,
        )
        r_fol.activate(
            rid_ok,
            epoch_ok,
            deadline,
            shared=True,
            engine_id="eng-p0",
            has_recovery_scope=True,
        )
        assert r_lead.start(data_ok, {0: "agent0"}, {0})
        assert r_fol.start(data_ok, {0: "agent0"}, set())
        assert r_fol.pending[rid_ok].tagged_results is True
        assert r_fol.pending[rid_ok].reliable is False

        ok_notif = _make_tagged_result_notif(
            rid_ok, epoch_ok, 0, 0, status="OK", tp_size=1, pp_producers=1
        )
        r_lead.consume(ok_notif, "agent0")
        r_fol.consume(ok_notif, "agent0")

        assert r_lead.recv_settled.get_nowait() == (rid_ok, epoch_ok, 0)
        assert r_fol.recv_settled.get_nowait() == (rid_ok, epoch_ok, 1)
        r_lead.deliver_terminals()
        r_fol.deliver_terminals()
        assert w_lead.completed == []
        assert w_fol.completed == []

        assert r_lead.commit_recv(rid_ok, epoch_ok) is True
        assert r_fol.commit_recv(rid_ok, epoch_ok) is True
        r_lead.deliver_terminals()
        r_fol.deliver_terminals()
        assert w_lead.completed == [rid_ok]
        assert w_fol.completed == [rid_ok]

        # Case 2: non-retryable ERR on follower -> cancel -> CANCEL ACK -> recv_failed.
        rid_err = "req-r7-hetero-err"
        epoch_err = "b" * 32
        data_err = dict(
            data_ok,
            request_id=rid_err,
            allocation_epoch=epoch_err,
            reg_epoch=epoch_err,
            reg_seq=2,
        )
        r_fol.activate(
            rid_err,
            epoch_err,
            deadline,
            shared=True,
            engine_id="eng-p0",
            has_recovery_scope=True,
        )
        assert r_fol.start(data_err, {0: "agent0"}, set())
        err_notif = _make_tagged_result_notif(
            rid_err,
            epoch_err,
            0,
            0,
            status="ERR_SOURCE_UNAVAILABLE",
            tp_size=1,
            pp_producers=1,
        )
        r_fol.consume(err_notif, "agent0")
        assert r_fol.pending[rid_err].cancelling is True
        assert r_fol.retry_failures.get_nowait() == (
            rid_err,
            epoch_err,
            "source_kv_unavailable",
        )
        cancel_notif = _make_tagged_result_notif(
            rid_err, epoch_err, 0, 0, status="CANCEL", tp_size=1, pp_producers=1
        )
        r_fol.consume(cancel_notif, "agent0")
        assert r_fol.recv_failed.get_nowait() == (rid_err, epoch_err, 1)
    finally:
        r_lead.shutdown()
        r_fol.shutdown()


def test_round7_hetero_source_free_stage_gen0_sync_commit_retry_and_reject():
    """Round-7 P0 #2: in heterogeneous D PP=2, a source_free stage
    (expected_writers=frozenset()) on scoped Gen 0 must emit recv_settled
    instead of bypassing multi-D sync, and must handle commit_recv,
    sync_write_retry (+ Gen 1 successor), and reject_retry cleanly."""
    p_split = "2,3,3,3,3,2,3,21"
    # pp_rank=0 with decode_pp_split="2,38" covers layers [0, 2); kv_source_layers
    # start at layer 2, so expected_writers == frozenset() (source_free=True).
    w, rec = _make_hetero_recovery_worker(
        pp_rank=0, pp_split="2,38", tp_rank=0, world_size=1, global_rank=0
    )
    try:
        rec.peers["eng-p0"] = {r: True for r in range(8)}
        rec.peer_writers["eng-p0"] = set(range(8))
        targets = {r: f"agent{r}" for r in range(8)}
        deadline = time.perf_counter() + 480.0

        def _base_data(rid: str, epoch: str, seq: int, write_gen: int = 0) -> dict:
            d = {
                "request_id": rid,
                "decode_engine_id": "eng-d0",
                "decode_host": "127.0.0.1",
                "decode_port": 6610,
                "decode_tp_size": 1,
                "decode_pp_size": 2,
                "decode_pp_split": "2,38",
                "local_block_ids": ((10,),),
                "remote_engine_id": "eng-p0",
                "remote_host": "127.0.0.1",
                "remote_port": 6600,
                "remote_tp_size": 1,
                "remote_pp_size": 8,
                "remote_pp_split": p_split,
                "allocation_epoch": epoch,
                "reg_epoch": epoch,
                "reg_seq": seq,
            }
            if write_gen:
                d["write_generation"] = write_gen
            return d

        # (a) commit_recv branch
        rid_a, ep_a = "req-r7-sf-commit", "c" * 32
        w._recving_metadata[rid_a] = NS(remote=NS(engine_id="eng-p0", request_id=rid_a))
        rec.activate(
            rid_a,
            ep_a,
            deadline,
            shared=True,
            engine_id="eng-p0",
            has_recovery_scope=True,
        )
        assert rec.start(_base_data(rid_a, ep_a, 1), targets, set())
        assert rec.pending[rid_a].expected_writers == frozenset()
        assert rec.pending[rid_a].settled is True
        assert rec.recv_settled.get_nowait() == (rid_a, ep_a, 0)
        rec.deliver_terminals()
        assert w.completed == []
        assert rec.commit_recv(rid_a, ep_a) is True
        rec.deliver_terminals()
        assert w.completed == [rid_a]

        # (b) sync_write_retry branch + Gen 1 successor completes directly
        rid_b, ep_b0, ep_b1 = "req-r7-sf-retry", "d" * 32, "e" * 32
        w._recving_metadata[rid_b] = NS(remote=NS(engine_id="eng-p0", request_id=rid_b))
        rec.activate(
            rid_b,
            ep_b0,
            deadline,
            shared=True,
            engine_id="eng-p0",
            has_recovery_scope=True,
        )
        assert rec.start(_base_data(rid_b, ep_b0, 2), targets, set())
        assert rec.recv_settled.get_nowait() == (rid_b, ep_b0, 0)
        assert rec.sync_write_retry(rid_b, ep_b0) is True
        assert rec.retry_requests.get_nowait() == (rid_b, ep_b0, 0)

        rec.activate(
            rid_b,
            ep_b1,
            deadline + 10.0,
            shared=True,
            engine_id="eng-p0",
            retry_generation=True,
            has_recovery_scope=True,
        )
        assert rec.start(_base_data(rid_b, ep_b1, 3, write_gen=1), targets, set())
        assert (rid_b, ep_b0) in rec.draining
        rec.deliver_terminals()
        assert rid_b in w.completed

        # (c) reject_retry branch fails immediately and preserves terminated proof
        rid_c, ep_c = "req-r7-sf-reject", "f" * 32
        rec.activate(
            rid_c,
            ep_c,
            deadline,
            shared=True,
            engine_id="eng-p0",
            has_recovery_scope=True,
        )
        assert rec.start(_base_data(rid_c, ep_c, 4), targets, set())
        assert rec.recv_settled.get_nowait() == (rid_c, ep_c, 0)
        assert rec.reject_retry(rid_c, ep_c, "write_failed") is True
        assert rec.retry_failures.get_nowait() == (rid_c, ep_c, "write_failed")
        assert w._failed_recv_reqs.get_nowait() == rid_c
        assert rec.write_drain_state(rid_c, ep_c) == "terminated"
    finally:
        rec.shutdown()


@pytest.mark.parametrize("window", ["pre_activation", "post_activation"])
def test_round7_hetero_follower_early_typed_statuses_not_dropped(window):
    """Round-7 P1 #3: typed statuses (RETRY, ERR_WRITE_FAILED) arriving on a
    follower in BOTH pre-activation (_quarantine_tagged) and post-activation /
    pre-start (_remember_early) windows must NOT be dropped and must win over
    competing OK in either arrival order."""
    w, rec = _make_hetero_recovery_worker(
        pp_rank=0, pp_split="40", tp_rank=1, world_size=2, global_rank=1
    )
    try:
        rec.peers["eng-p0"] = {0: True}
        rec.peer_writers["eng-p0"] = {0}
        deadline = time.perf_counter() + 480.0

        def _reg(rid: str, epoch: str, seq: int) -> dict:
            return {
                "request_id": rid,
                "decode_engine_id": "eng-d0",
                "decode_host": "127.0.0.1",
                "decode_port": 6610,
                "decode_tp_size": 2,
                "decode_pp_size": 1,
                "decode_pp_split": "40",
                "local_block_ids": ((10,),),
                "remote_engine_id": "eng-p0",
                "remote_host": "127.0.0.1",
                "remote_port": 6600,
                "remote_tp_size": 1,
                "remote_pp_size": 1,
                "remote_pp_split": "40",
                "allocation_epoch": epoch,
                "reg_epoch": epoch,
                "reg_seq": seq,
            }

        # --- Sub-case 1: RETRY beats OK (OK arrives before and after RETRY) ---
        rid1, ep1 = f"req-r7-early-retry-{window}", "1" * 32
        ok1 = _make_tagged_result_notif(rid1, ep1, 0, 0, status="OK")
        retry1 = _make_tagged_result_notif(rid1, ep1, 0, 0, status="RETRY")
        if window == "pre_activation":
            assert rec.consume(ok1, "agent0") is True
            assert rec.consume(retry1, "agent0") is True
            assert rec.consume(ok1, "agent0") is True
            rec.activate(
                rid1,
                ep1,
                deadline,
                shared=True,
                engine_id="eng-p0",
                has_recovery_scope=True,
            )
        else:
            rec.activate(
                rid1,
                ep1,
                deadline,
                shared=True,
                engine_id="eng-p0",
                has_recovery_scope=True,
            )
            assert rec.consume(ok1, "agent0") is True
            assert rec.consume(retry1, "agent0") is True
            assert rec.consume(ok1, "agent0") is True

        assert rec.start(_reg(rid1, ep1, 1), {0: "agent0"}, set())
        st1 = rec.pending[rid1]
        assert st1.retry_requested is True
        assert st1.cancelling is True
        assert st1.settled is False

        # --- Sub-case 2: ERR_WRITE_FAILED beats OK ---
        rid2, ep2 = f"req-r7-early-errwf-{window}", "2" * 32
        ok2 = _make_tagged_result_notif(rid2, ep2, 0, 0, status="OK")
        err2 = _make_tagged_result_notif(rid2, ep2, 0, 0, status="ERR_WRITE_FAILED")
        if window == "pre_activation":
            assert rec.consume(err2, "agent0") is True
            assert rec.consume(ok2, "agent0") is True
            rec.activate(
                rid2,
                ep2,
                deadline,
                shared=True,
                engine_id="eng-p0",
                has_recovery_scope=True,
            )
        else:
            rec.activate(
                rid2,
                ep2,
                deadline,
                shared=True,
                engine_id="eng-p0",
                has_recovery_scope=True,
            )
            assert rec.consume(err2, "agent0") is True
            assert rec.consume(ok2, "agent0") is True

        assert rec.start(_reg(rid2, ep2, 2), {0: "agent0"}, set())
        st2 = rec.pending[rid2]
        assert st2.cancelling is True
        assert st2.retry_requested is False
        assert rec.retry_failures.get_nowait() == (rid2, ep2, "write_failed")
    finally:
        rec.shutdown()


# ---------------------------------------------------------------------------
# gaiqin.bai #109961: preserve real prefill_chunk_index in record_plan and
# reject incomplete / gap plans on both retry authorization and Gen 1 replay
# ---------------------------------------------------------------------------


def test_gaiqin_109961_two_chunk_complete_vs_missing_chunk0_rejects_retry_and_replay():
    """#109961 Controls 1 & 2:
    - Control 1 (complete 2 chunks: chunk 0 [5->21], chunk 1 tail [6->22]):
      both recorded via real chunk activation + record_plan; terminal WRITE
      error authorizes retry and Gen 1 replays 5->21 (progress ID) then 6->22
      (formal request ID R).
    - Control 2 (chunk 0 staging failed -> never enters record_plan, remains in
      _chunk_plans/_chunk_pending; only tail chunk 1 [6->22] enters record_plan):
      record_plan MUST keep prefill_chunk_index=1 (NOT renumber to 0); BOTH
      Gate 1 (handle_write_failure -> 0 /authorize calls, SOURCE_KV_UNAVAILABLE)
      and Gate 2 (handle_new_generation -> SOURCE_KV_UNAVAILABLE, 0 Gen 1
      transfers, never emits formal request ID R for partial 6->22) MUST reject!
      Also verifies rejection even if chunk 0 was already evicted from
      _chunk_plans/_chunk_pending."""
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        StrictRouterAuthorizer,
        _make_p_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        encode_push_reg_wire,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
        _CHUNK_PROGRESS_PREFIX,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.recovery import (
        PUSH_REG_NOTIF_PREFIX,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        PermitDecision,
        WriteFailureReason,
    )

    def _setup_two_chunk_worker(rid: str, ep0: str):
        w = _make_p_worker(enable_recovery=True)
        w.kv_transfer_config.kv_connector_extra_config["recovery_router_url"] = (
            "http://127.0.0.1:9999"
        )
        auth = StrictRouterAuthorizer(PermitDecision.GRANT_RETRY)
        w._wr.authorizer = auth
        w._wr.executor = None
        w._worker_global_rank = 0
        w._remote_agents = {"eng-d0": {0: "d-agent-0"}}
        w.transfer_topo = NS(get_engine_info=lambda _eid: NS(remote_tp_size=1))
        w._effective_pp_producers_for_remote = lambda _eid, _pp: 1
        w._ordered_local_layers = lambda: ("layer0",)
        w._pp_local_layer_range = lambda: (0, 1)
        w._record_chunk_event = lambda: None
        w._event_ready = lambda _ev: True
        w._host_staging_producer = False
        w._recovery.limit = 2
        w._recovery.write_recovery_peers["eng-d0"] = True
        w.nixl_wrapper = NS(send_notif=lambda agent, notif_msg=b"": None)
        w._wr.remember_scopes(
            {
                rid: {
                    "logical_request_id": f"lreq-{rid}",
                    "route_attempt_id": f"att-{rid}",
                    "recovery_credential": "cred-109961",
                }
            }
        )
        emitted: list[tuple[tuple, dict]] = []
        w._emit_registration_error = lambda *a, **kw: emitted.append((a, kw))
        sent: list[tuple[str, int, Any, Any, str]] = []

        def _fake_do_start(req_id, local_blocks, reg_data):
            w._wr.record_plan(req_id, local_blocks, reg_data)
            handle = object()
            w._wr.note_submit(req_id, handle)
            w._wr.note_handle_terminal(handle, True)
            sent.append(
                (
                    str(reg_data.get("reg_epoch") or ""),
                    int(reg_data.get("write_generation", 0) or 0),
                    local_blocks,
                    reg_data.get("local_block_ids"),
                    str(reg_data.get("request_id") or ""),
                )
            )

        w._do_start_push_kv = _fake_do_start

        reg0 = {
            "request_id": rid,
            "producer_request_id": rid,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 5555,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "",
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5556,
            "remote_tp_size": 1,
            "remote_pp_size": 1,
            "remote_pp_split": "",
            "local_block_ids": ((10, 11),),
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
            "write_generation": 0,
        }
        chunk0 = ChunkPushReqMeta(
            local_block_ids=((5,),),
            decode_engine_id="eng-d0",
            prefill_tokens=32,
            block_offsets=(0,),
            chunk_index=0,
            is_last_chunk=False,
        )
        chunk1 = ChunkPushReqMeta(
            local_block_ids=((6,),),
            decode_engine_id="eng-d0",
            prefill_tokens=64,
            block_offsets=(1,),
            chunk_index=1,
            is_last_chunk=True,
        )
        w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
        return w, auth, emitted, sent, reg0, chunk0, chunk1

    # --- Control 1: normal 2-chunk (5->21, 6->22) authorizes & replays both ---
    rid_ok, ep0_ok, ep1_ok = "req-109961-ok", "a" * 32, "b" * 32
    w_ok, auth_ok, emitted_ok, sent_ok, reg0_ok, c0_ok, c1_ok = _setup_two_chunk_worker(
        rid_ok, ep0_ok
    )
    try:
        w_ok._arm_one_chunk_request(rid_ok, c0_ok)
        w_ok._activate_pending_chunks()
        w_ok.finish_chunked_bulk_forward()
        w_ok._drain_chunk_inbox()

        w_ok._arm_one_chunk_request(rid_ok, c1_ok)
        w_ok._activate_pending_chunks()
        w_ok.finish_chunked_bulk_forward()
        w_ok._drain_chunk_inbox()

        plans_ok = w_ok._wr.generation_plans[rid_ok]
        assert [p.prefill_chunk_index for p in plans_ok] == [0, 1]
        assert [p.is_last_chunk for p in plans_ok] == [False, True]
        assert w_ok._wr.source_available(rid_ok) is True

        assert w_ok._wr.handle_write_failure(rid_ok, ("eng-d0", rid_ok, [0])) is True
        w_ok._wr.drain_inbox()
        assert len(auth_ok.calls) == 1

        # Drain Gen 0 -> Gen 1 arrives with remote blocks (21, 22).
        w_ok._wr.retry_drained.add((rid_ok, ep0_ok))
        reg1_ok = dict(
            reg0_ok,
            local_block_ids=((21, 22),),
            allocation_epoch=ep1_ok,
            reg_epoch=ep1_ok,
            reg_seq=2,
            write_generation=1,
        )
        assert w_ok._wr.handle_new_generation(rid_ok, reg1_ok, w_ok._recovery) is True
        gen1_sends = [item for item in sent_ok if item[1] == 1]
        assert gen1_sends == [
            (ep1_ok, 1, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid_ok}"),
            (ep1_ok, 1, [[6]], ((22,),), rid_ok),
        ]
    finally:
        w_ok._recovery.shutdown()

    # --- Control 2a: chunk 0 fails staging (remains in _chunk_plans); only tail
    # chunk 1 (6->22) reaches record_plan -> BOTH Gate 1 & Gate 2 MUST reject! ---
    rid_miss, ep0_m, ep1_m = "req-109961-miss-c0", "c" * 32, "d" * 32
    w_m, auth_m, emitted_m, sent_m, reg0_m, c0_m, c1_m = _setup_two_chunk_worker(
        rid_miss, ep0_m
    )
    try:
        # Arm and activate chunk 0, but simulate staging failure so chunk 0
        # never enters _chunk_inbox / _do_start_push_kv / record_plan.
        w_m._arm_one_chunk_request(rid_miss, c0_m)
        w_m._activate_pending_chunks()
        assert (rid_miss, 0) in w_m._chunk_plans

        # Arm, activate, and submit ONLY tail chunk 1 directly to _do_start_push_kv
        # (bypassing Defense C _drain_chunk_inbox to explicitly test Defense B
        # record_plan + source_available + Gate 1 & Gate 2).
        w_m._arm_one_chunk_request(rid_miss, c1_m)
        w_m._activate_pending_chunks()
        assert (rid_miss, 1) in w_m._chunk_plans
        plan1_m = w_m._chunk_plans[(rid_miss, 1)]
        w_m._do_start_push_kv(rid_miss, plan1_m.local_block_ids, plan1_m.registration)

        plans_m = w_m._wr.generation_plans[rid_miss]
        assert len(plans_m) == 1
        assert plans_m[0].prefill_chunk_index == 1  # NOT renumbered to 0!
        assert plans_m[0].is_last_chunk is True
        assert plans_m[0].remote_request_id == rid_miss

        # Gate 1 (handle_write_failure) & Gate 2 (allow_pending_tail=True) both reject!
        assert w_m._wr.source_available(rid_miss) is False
        assert w_m._wr.source_available(rid_miss, allow_pending_tail=True) is False

        assert w_m._wr.handle_write_failure(rid_miss, ("eng-d0", rid_miss, [0])) is True
        w_m._wr.drain_inbox()
        assert auth_m.calls == []
        assert w_m._wr.failed_epochs[rid_miss]["reason"] == "source_kv_unavailable"
        assert any(
            kw.get("reason") is WriteFailureReason.SOURCE_KV_UNAVAILABLE
            for _a, kw in emitted_m
        )

        # Gate 2 (handle_new_generation) also rejects even if chunk 0 was evicted
        # from _chunk_plans/_chunk_pending and retry_drained was set!
        w_m2, auth_m2, emitted_m2, sent_m2, reg0_m2, c0_m2, c1_m2 = (
            _setup_two_chunk_worker("req-109961-miss-c0-g2", ep0_m)
        )
        try:
            rid_m2 = "req-109961-miss-c0-g2"
            w_m2._arm_one_chunk_request(rid_m2, c1_m2)
            w_m2._activate_pending_chunks()
            plan1_m2 = w_m2._chunk_plans[(rid_m2, 1)]
            w_m2._do_start_push_kv(
                rid_m2, plan1_m2.local_block_ids, plan1_m2.registration
            )
            # Chunk 0 is NOT even in _chunk_plans or _chunk_pending!
            assert (rid_m2, 0) not in w_m2._chunk_plans
            assert (rid_m2, 0) not in w_m2._chunk_pending
            assert [
                p.prefill_chunk_index for p in w_m2._wr.generation_plans[rid_m2]
            ] == [1]

            w_m2._wr.retry_drained.add((rid_m2, ep0_m))
            reg1_m2 = dict(
                reg0_m2,
                local_block_ids=((21, 22),),
                allocation_epoch=ep1_m,
                reg_epoch=ep1_m,
                reg_seq=2,
                write_generation=1,
            )
            assert (
                w_m2._wr.handle_new_generation(rid_m2, reg1_m2, w_m2._recovery) is True
            )
            gen1_sends_m2 = [item for item in sent_m2 if item[1] == 1]
            # Must NEVER replay partial 6->22 with formal request ID R!
            assert gen1_sends_m2 == []
            assert w_m2._wr.failed_epochs[rid_m2]["reason"] == "source_kv_unavailable"
            assert any(
                kw.get("reason") is WriteFailureReason.SOURCE_KV_UNAVAILABLE
                for _a, kw in emitted_m2
            )
        finally:
            w_m2._recovery.shutdown()
    finally:
        w_m._recovery.shutdown()


def test_gaiqin_109961_legal_pending_tail_and_middle_gap_boundaries():
    """#109961 Controls 3 & 4:
    - Control 3 (legal pending tail): chunk 0 (5->21, is_last_chunk=False) is
      recorded while tail chunk 1 (6->22, is_last_chunk=True) is still in
      _chunk_plans/_chunk_pending -> source_available(allow_pending_tail=True)
      is True, Gen 1 legally replays ONLY chunk 0 with _CHUNK_PROGRESS_PREFIX
      (never formal ID R prematurely) and binds Gen 1 for chunk 1.
    - Control 4 (gaps & non-zero start): {0, 2} missing chunk 1 (with or
      without tail), or {1} non-tail missing chunk 0 -> both source_available()
      and source_available(allow_pending_tail=True) MUST return False."""
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        encode_push_reg_wire,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
        _CHUNK_PROGRESS_PREFIX,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.recovery import (
        PUSH_REG_NOTIF_PREFIX,
    )

    # --- Control 3: legal pending tail (chunk 0 recorded, chunk 1 still pending) ---
    w = _make_p_worker(enable_recovery=True)
    try:
        rid, ep0, ep1 = "req-109961-pending-tail", "e" * 32, "f" * 32
        w._worker_global_rank = 0
        w._remote_agents = {"eng-d0": {0: "d-agent-0"}}
        w.transfer_topo = NS(get_engine_info=lambda _eid: NS(remote_tp_size=1))
        w._effective_pp_producers_for_remote = lambda _eid, _pp: 1
        w._ordered_local_layers = lambda: ("layer0",)
        w._pp_local_layer_range = lambda: (0, 1)
        w._record_chunk_event = lambda: None
        w._event_ready = lambda _ev: True
        w._host_staging_producer = False
        w._recovery.limit = 2
        w.nixl_wrapper = NS(send_notif=lambda agent, notif_msg=b"": None)

        sent: list[tuple[int, Any, Any, str]] = []

        def _fake_do_start(req_id, local_blocks, reg_data):
            w._wr.record_plan(req_id, local_blocks, reg_data)
            handle = object()
            w._wr.note_submit(req_id, handle)
            w._wr.note_handle_terminal(handle, True)
            sent.append(
                (
                    int(reg_data.get("write_generation", 0) or 0),
                    local_blocks,
                    reg_data.get("local_block_ids"),
                    str(reg_data.get("request_id") or ""),
                )
            )

        w._do_start_push_kv = _fake_do_start
        reg0 = {
            "request_id": rid,
            "producer_request_id": rid,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 5555,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "",
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5556,
            "remote_tp_size": 1,
            "remote_pp_size": 1,
            "remote_pp_split": "",
            "local_block_ids": ((10, 11),),
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
            "write_generation": 0,
        }
        c0 = ChunkPushReqMeta(
            local_block_ids=((5,),),
            decode_engine_id="eng-d0",
            prefill_tokens=32,
            block_offsets=(0,),
            chunk_index=0,
            is_last_chunk=False,
        )
        c1 = ChunkPushReqMeta(
            local_block_ids=((6,),),
            decode_engine_id="eng-d0",
            prefill_tokens=64,
            block_offsets=(1,),
            chunk_index=1,
            is_last_chunk=True,
        )
        w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
        w._arm_one_chunk_request(rid, c0)
        w._activate_pending_chunks()
        w.finish_chunked_bulk_forward()
        w._drain_chunk_inbox()

        # Chunk 1 is armed & waiting in _chunk_plans/_chunk_pending (not yet submitted).
        w._arm_one_chunk_request(rid, c1)
        assert (rid, 1) in w._chunk_plans or (rid, 1) in w._chunk_pending
        assert [p.prefill_chunk_index for p in w._wr.generation_plans[rid]] == [0]
        assert w._wr.source_available(rid, allow_pending_tail=False) is False
        assert w._wr.source_available(rid, allow_pending_tail=True) is True

        w._wr.retry_drained.add((rid, ep0))
        reg1 = dict(
            reg0,
            local_block_ids=((21, 22),),
            allocation_epoch=ep1,
            reg_epoch=ep1,
            reg_seq=2,
            write_generation=1,
        )
        assert w._wr.handle_new_generation(rid, reg1, w._recovery) is True
        gen1_before_c1 = [item for item in sent if item[0] == 1]
        assert gen1_before_c1 == [
            (1, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid}")
        ]

        # Chunk 1 now activates & submits on Gen 1 with formal ID R and 6->22.
        w._activate_pending_chunks()
        w.finish_chunked_bulk_forward()
        w._drain_chunk_inbox()
        gen1_all = [item for item in sent if item[0] == 1]
        assert gen1_all == [
            (1, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid}"),
            (1, [[6]], ((22,),), rid),
        ]

        # --- Control 4a: middle gap {0, 2} missing chunk 1 ---
        rid_gap = "req-109961-gap-02"
        w._wr.record_plan(
            rid_gap,
            [[5]],
            {
                "request_id": f"{_CHUNK_PROGRESS_PREFIX}0:{rid_gap}",
                "decode_engine_id": "eng-d0",
                "reg_epoch": ep0,
                "reg_seq": 1,
                "write_generation": 0,
                "_wr_prefill_chunk_index": 0,
            },
        )
        w._wr.record_plan(
            rid_gap,
            [[7]],
            {
                "request_id": rid_gap,
                "decode_engine_id": "eng-d0",
                "reg_epoch": ep0,
                "reg_seq": 1,
                "write_generation": 0,
                "_wr_prefill_chunk_index": 2,
            },
        )
        assert [p.prefill_chunk_index for p in w._wr.generation_plans[rid_gap]] == [
            0,
            2,
        ]
        assert w._wr.source_available(rid_gap, allow_pending_tail=False) is False
        assert w._wr.source_available(rid_gap, allow_pending_tail=True) is False

        # --- Control 4b: non-zero start non-tail {1} missing chunk 0 ---
        rid_nz = "req-109961-nonzero-nontail"
        w._wr.record_plan(
            rid_nz,
            [[6]],
            {
                "request_id": f"{_CHUNK_PROGRESS_PREFIX}1:{rid_nz}",
                "decode_engine_id": "eng-d0",
                "reg_epoch": ep0,
                "reg_seq": 1,
                "write_generation": 0,
                "_wr_prefill_chunk_index": 1,
            },
        )
        assert [p.prefill_chunk_index for p in w._wr.generation_plans[rid_nz]] == [1]
        assert w._wr.source_available(rid_nz, allow_pending_tail=False) is False
        assert w._wr.source_available(rid_nz, allow_pending_tail=True) is False
    finally:
        w._recovery.shutdown()


def test_round9_pending_tail_3chunk_gap_and_zombie_rejected_vs_legal_controls():
    """Round-9 P1 regression:
    1) 3-chunk request with generation_plans={0}, chunk 1 lost (both Form A:
       completely absent, and Form B: zombie leftover in _chunk_expected_layers
       after being popped from _chunk_plans), and tail chunk 2 in
       _chunk_pending/_chunk_plans -> source_available(allow_pending_tail=True)
       MUST return False, and handle_new_generation MUST reject with
       SOURCE_KV_UNAVAILABLE and 0 Gen 1 sends.
    2) Legal controls ({0} with chunk 1 not yet armed, {0} + pending {1}, and
       {0} + pending {1, 2}) MUST keep source_available(allow_pending_tail=True)
       equal to True."""
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
        _CHUNK_PROGRESS_PREFIX,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        WriteFailureReason,
    )

    ep0, ep1 = "1" * 32, "2" * 32

    def _seed_chunk0(w, rid: str):
        reg0 = {
            "request_id": f"{_CHUNK_PROGRESS_PREFIX}0:{rid}",
            "producer_request_id": rid,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 5555,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "",
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5556,
            "remote_tp_size": 1,
            "remote_pp_size": 1,
            "remote_pp_split": "",
            "local_block_ids": ((10, 11, 12),),
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
            "write_generation": 0,
            "_wr_prefill_chunk_index": 0,
            "_wr_chunk_block_offsets": (0,),
        }
        w._wr.record_plan(rid, [[5]], reg0)
        return reg0

    def _make_meta(idx: int, blk: int, is_last: bool) -> ChunkPushReqMeta:
        return ChunkPushReqMeta(
            local_block_ids=((blk,),),
            decode_engine_id="eng-d0",
            prefill_tokens=32 * (idx + 1),
            block_offsets=(idx,),
            chunk_index=idx,
            is_last_chunk=is_last,
        )

    # --- Case 1A & 1B: 3-chunk middle gap {0} + pending {2} (absent vs zombie chunk 1) ---
    for with_zombie in (False, True):
        w = _make_p_worker(enable_recovery=True)
        try:
            rid = f"req-r9-gap-zombie-{int(with_zombie)}"
            emitted: list[tuple[tuple, dict]] = []
            gen1_sends: list[tuple] = []
            w._emit_registration_error = lambda *a, _out=emitted, **kw: _out.append(
                (a, kw)
            )
            w._do_start_push_kv = lambda r, b, reg, _sends=gen1_sends: _sends.append(
                (r, b, reg)
            )

            reg0 = _seed_chunk0(w, rid)
            w._chunk_pending[(rid, 2)] = _make_meta(2, 7, is_last=True)
            if with_zombie:
                # Simulate chunk 1 dropped from _chunk_plans while zombie key
                # lingers in _chunk_expected_layers (or _chunk_current).
                w._chunk_expected_layers[(rid, 1)] = ("layer0",)

            assert w._wr.source_available(rid, allow_pending_tail=True) is False

            w._wr.retry_drained.add((rid, ep0))
            reg1 = dict(
                reg0,
                request_id=rid,
                local_block_ids=((21, 22, 23),),
                allocation_epoch=ep1,
                reg_epoch=ep1,
                reg_seq=2,
                write_generation=1,
            )
            assert w._wr.handle_new_generation(rid, reg1, w._recovery) is True
            assert gen1_sends == []
            assert w._wr.failed_epochs[rid]["reason"] == "source_kv_unavailable"
            assert any(
                kw.get("reason") is WriteFailureReason.SOURCE_KV_UNAVAILABLE
                for _a, kw in emitted
            )
        finally:
            w._recovery.shutdown()

    # Also test zombie chunk 1 with NO chunk 2 at all (only zombie expected_layers[(R, 1)]).
    w_zonly = _make_p_worker(enable_recovery=True)
    try:
        rid_z = "req-r9-zombie-only"
        _seed_chunk0(w_zonly, rid_z)
        w_zonly._chunk_expected_layers[(rid_z, 1)] = ("layer0",)
        assert w_zonly._wr.source_available(rid_z, allow_pending_tail=True) is False
    finally:
        w_zonly._recovery.shutdown()

    # --- Case 2: Legal pending-tail controls: {0}, {0}+{1}, {0}+{1,2} ---
    w_ok = _make_p_worker(enable_recovery=True)
    try:
        # 2a: {0} with chunk 1 not yet armed
        rid_2a = "req-r9-legal-0"
        _seed_chunk0(w_ok, rid_2a)
        assert w_ok._wr.source_available(rid_2a, allow_pending_tail=True) is True

        # 2b: {0} + pending {1}
        rid_2b = "req-r9-legal-01"
        _seed_chunk0(w_ok, rid_2b)
        w_ok._chunk_pending[(rid_2b, 1)] = _make_meta(1, 6, is_last=True)
        w_ok._chunk_expected_layers[(rid_2b, 1)] = ("layer0",)
        assert w_ok._wr.source_available(rid_2b, allow_pending_tail=True) is True

        # 2c: {0} + pending {1, 2}
        rid_2c = "req-r9-legal-012"
        _seed_chunk0(w_ok, rid_2c)
        w_ok._chunk_pending[(rid_2c, 1)] = _make_meta(1, 6, is_last=False)
        w_ok._chunk_pending[(rid_2c, 2)] = _make_meta(2, 7, is_last=True)
        w_ok._chunk_expected_layers[(rid_2c, 1)] = ("layer0",)
        w_ok._chunk_expected_layers[(rid_2c, 2)] = ("layer0",)
        assert w_ok._wr.source_available(rid_2c, allow_pending_tail=True) is True
    finally:
        w_ok._recovery.shutdown()


# ---------------------------------------------------------------------------
# gaiqin.bai #109987: end-to-end real HostWireStager -> ChunkTracker ->
# begin_retry_drain -> handle_new_generation -> _drain_chunk_inbox ->
# real D-side RegistrationRecovery._consume_result()
# ---------------------------------------------------------------------------


def test_gaiqin_109987_host_staging_middle_chunk_failure_and_gen1_e2e(monkeypatch):
    """#109987 full-chain verification with REAL HostWireStager.run()/_stage(),
    ChunkTracker, WriteRecoveryWorkerController, and D-side RegistrationRecovery:
    1) Positive 1 (sibling rank triggers retry, middle chunk 1 stages cleanly):
       Gen 1 submits all 3 chunks (5->21 progress, 6->22 progress, 7->23 formal R)
       and D-side RegistrationRecovery settles with OK (settled=True, failed=False).
    2) Negative 1 (#109987 exact counterexample: chunk 1 staging raises with
       streams cleanly drained, ghost plan (R, 1) stays in _chunk_plans, chunk 2
       tail staged; sibling rank triggers write_retry_drain + Gen 1):
       on_stage_failed fires STRICTLY BEFORE on_finished, drain_unconfirmed
       stays False, begin_retry_drain demotes 1 & 2, handle_new_generation(Gen 1)
       rejects with SOURCE_KV_UNAVAILABLE, 0 Gen 1 WRITEs, tail 7->23 NEVER sent
       with R, and D-side RegistrationRecovery receives ERR_SOURCE_UNAVAILABLE.
    3) Negative 2 (Gen 1 bound & chunk 0 replayed 5->21; THEN chunk 1 fails in
       real HostWireStager with streams drained; tail chunk 2 enters
       _drain_chunk_inbox): Defense C aborts tail chunk 2, 7->23 NEVER sent with
       R, emits ERR_SOURCE_UNAVAILABLE to D-side RegistrationRecovery.
    4) Positive 2 (Gen 1 out-of-order inbox where tail chunk 2 arrives before
       healthy chunk 1 in the same drain batch): tail defers cleanly without
       blocking chunk 1; chunk 1 submits 6->22 then tail submits 7->23 with R
       and D settles cleanly."""
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_write_recovery import (
        _make_p_worker,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
        HostWireStager,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        encode_push_reg_wire,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
        _CHUNK_PROGRESS_PREFIX,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        DecodeCancellation,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.recovery import (
        PUSH_REG_NOTIF_PREFIX,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        typed_error_status,
    )

    monkeypatch.setattr(stager_mod, "current_platform", NS(set_device=lambda _: None))

    def _build_pair(rid: str, ep0: str, ep1: str, *, fail_blocks: set[int]):
        w_p = _make_p_worker(enable_recovery=True)
        w_p._worker_global_rank = 0
        w_p._remote_agents = {"eng-d0": {0: "d-agent-0"}}
        w_p.transfer_topo = NS(get_engine_info=lambda _eid: NS(remote_tp_size=1))
        w_p._effective_pp_producers_for_remote = lambda _eid, _pp: 1
        w_p._ordered_local_layers = lambda: ("l0",)
        w_p._pp_local_layer_range = lambda: (0, 1)
        w_p._record_chunk_event = lambda: None
        w_p._event_ready = lambda _ev: True
        w_p._host_staging_producer = True
        w_p._recovery.limit = 2
        w_p._recovery.write_recovery_peers["eng-d0"] = True
        w_p.nixl_wrapper = NS(send_notif=lambda agent, notif_msg=b"": None)

        w_d, rec_d = _make_hetero_recovery_worker(
            pp_rank=0, pp_split="40", tp_rank=0, world_size=1, global_rank=0
        )
        rec_d.peers["eng-p0"] = {0: True}
        rec_d.peer_writers["eng-p0"] = {0}
        w_d._recving_metadata[rid] = NS(remote=NS(engine_id="eng-p0", request_id=rid))

        # Wire P-side typed error emission directly into REAL D-side RegistrationRecovery!
        emitted_errs: list[tuple[str, str]] = []

        def _deliver_err_to_d(
            req_id, remote_req, engine, rkey, *, reason=None, epoch=None
        ):
            status = typed_error_status(reason)
            emitted_errs.append((str(epoch or ""), status))
            if epoch:
                notif = _make_tagged_result_notif(
                    rid, str(epoch), 0, 0, status=status, tp_size=1, pp_producers=1
                )
                rec_d.consume(notif, "agent0")

        w_p._emit_registration_error = _deliver_err_to_d

        sent: list[tuple[int, str, Any, Any, str]] = []

        def _fake_do_start(req_id, local_blocks, reg_data):
            w_p._wr.record_plan(req_id, local_blocks, reg_data)
            handle = object()
            w_p._wr.note_submit(req_id, handle)
            w_p._wr.note_handle_terminal(handle, True)
            gen = int(reg_data.get("write_generation", 0) or 0)
            ep = str(reg_data.get("reg_epoch") or "")
            rem_id = str(reg_data.get("request_id") or "")
            sent.append(
                (gen, ep, local_blocks, reg_data.get("local_block_ids"), rem_id)
            )
            # Tail chunk (formal request ID R) delivers OK notif to REAL D-side recovery.
            if rem_id == rid and ep:
                ok_notif = _make_tagged_result_notif(
                    rid, ep, 0, 0, status="OK", tp_size=1, pp_producers=1
                )
                rec_d.consume(ok_notif, "agent0")

        w_p._do_start_push_kv = _fake_do_start

        # Real HostWireStager backed by a deterministic pipeline: when a block in
        # fail_blocks is submitted, it raises RuntimeError WITHOUT marking
        # drain_unconfirmed (simulating streams drained cleanly).
        def _submit(layers, block_ids, first_page, num_valid_tokens, ready_event):
            if any(b in fail_blocks for b in block_ids):
                raise RuntimeError(f"clean-drain-staging-boom:{block_ids}")
            f: Future[None] = Future()
            f.set_result(None)
            return [f]

        pipeline = NS(plan=NS(layer_to_group={"l0": 0}), submit=_submit)
        stager = HostWireStager(
            pipeline,
            None,
            w_p._stage_inbox,
            w_p._chunk_inbox,
            w_p._push_writer_wake,
            device_id=0,
        )

        reg0 = {
            "request_id": rid,
            "producer_request_id": rid,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 5555,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "40",
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5556,
            "remote_tp_size": 1,
            "remote_pp_size": 1,
            "remote_pp_split": "40",
            "local_block_ids": ((10, 11, 12),),
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
            "write_generation": 0,
        }
        reg1 = dict(
            reg0,
            local_block_ids=((21, 22, 23),),
            allocation_epoch=ep1,
            reg_epoch=ep1,
            reg_seq=2,
            write_generation=1,
        )
        chunks = [
            ChunkPushReqMeta(
                local_block_ids=((5,),),
                decode_engine_id="eng-d0",
                prefill_tokens=32,
                block_offsets=(0,),
                chunk_index=0,
                is_last_chunk=False,
                quant_block_ids=((5,),),
                quant_first_pages=(0,),
                num_valid_tokens=32,
            ),
            ChunkPushReqMeta(
                local_block_ids=((6,),),
                decode_engine_id="eng-d0",
                prefill_tokens=64,
                block_offsets=(1,),
                chunk_index=1,
                is_last_chunk=False,
                quant_block_ids=((6,),),
                quant_first_pages=(0,),
                num_valid_tokens=32,
            ),
            ChunkPushReqMeta(
                local_block_ids=((7,),),
                decode_engine_id="eng-d0",
                prefill_tokens=96,
                block_offsets=(2,),
                chunk_index=2,
                is_last_chunk=True,
                quant_block_ids=((7,),),
                quant_first_pages=(0,),
                num_valid_tokens=32,
            ),
        ]
        return w_p, w_d, rec_d, stager, sent, emitted_errs, reg0, reg1, chunks

    def _wait_staging_idle(w_p, rid: str) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and w_p._staging_counts_for(rid)[0] > 0:
            time.sleep(0.01)
        assert w_p._staging_counts_for(rid)[0] == 0

    def _activate_d_gen1(rec_d, reg0, reg1):
        rid = reg0["request_id"]
        deadline = time.perf_counter() + 480.0
        rec_d.activate(rid, reg0["reg_epoch"], deadline, engine_id="eng-p0")
        assert rec_d.start(reg0, {0: "agent0"}, {0})
        st0 = rec_d.pending[rid]
        st0.settled = True
        st0.retry_requested = True
        st0.retry_dispatched = True
        rec_d.activate(
            rid, reg1["reg_epoch"], deadline, engine_id="eng-p0", retry_generation=True
        )
        assert rec_d.start(reg1, {0: "agent0"}, {0})

    # === Positive 1: sibling triggers retry, chunk 1 stages cleanly -> all 3 sent on Gen 1 ===
    rid_p1, ep0_p1, ep1_p1 = "req-109987-pos1", "a" * 32, "b" * 32
    w_p, w_d, rec_d, stager, sent, errs, reg0, reg1, chunks = _build_pair(
        rid_p1, ep0_p1, ep1_p1, fail_blocks=set()
    )
    stager.start()
    try:
        w_p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
        # Chunk 0 stages and submits on Gen 0.
        w_p._arm_one_chunk_request(rid_p1, chunks[0])
        w_p._activate_pending_chunks()
        w_p.finish_chunked_bulk_forward()
        _wait_staging_idle(w_p, rid_p1)
        w_p._drain_chunk_inbox()
        assert len(sent) == 1

        # Arm chunks 1 and 2 (pending / in-forward before retry drain).
        w_p._chunk_current = set()
        w_p._arm_one_chunk_request(rid_p1, chunks[1])
        w_p._arm_one_chunk_request(rid_p1, chunks[2])
        w_p._activate_pending_chunks()

        # Sibling rank triggers retry -> write_retry_drain demotes 1 & 2.
        cancel_rec = DecodeCancellation(
            dict(reg0, cancel_active_recv=True, write_retry_drain=True),
            time.perf_counter(),
        )
        w_p._wr.begin_retry_drain(rid_p1, cancel_rec.registration, cancel_rec)
        assert (rid_p1, ep0_p1) in w_p._wr.retry_drained
        assert (rid_p1, 1) in w_p._chunk_pending and (rid_p1, 2) in w_p._chunk_pending

        # D activates Gen 1 and sends reg1 to P.
        _activate_d_gen1(rec_d, reg0, reg1)
        assert w_p._wr.handle_new_generation(rid_p1, reg1, w_p._recovery) is True
        w_p._activate_pending_chunks()
        w_p.finish_chunked_bulk_forward()
        _wait_staging_idle(w_p, rid_p1)
        w_p._drain_chunk_inbox()

        gen1_sends = [s for s in sent if s[0] == 1]
        assert gen1_sends == [
            (1, ep1_p1, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid_p1}"),
            (1, ep1_p1, [[6]], ((22,),), f"{_CHUNK_PROGRESS_PREFIX}1:{rid_p1}"),
            (1, ep1_p1, [[7]], ((23,),), rid_p1),
        ]
        assert rec_d.pending[rid_p1].settled is True
        rec_d.deliver_terminals()
        assert w_d.completed == [rid_p1]
        assert w_d._failed_recv_reqs.empty()
    finally:
        stager.stop()
        stager.join(timeout=2.0)
        w_p._recovery.shutdown()
        rec_d.shutdown()

    # === Negative 1 (#109987 exact counterexample): chunk 1 fails staging (streams
    # drained), ghost plan stays in _chunk_plans, sibling triggers retry -> Gen 1 MUST reject ===
    rid_n1, ep0_n1, ep1_n1 = "req-109987-neg1", "c" * 32, "d" * 32
    w_p, w_d, rec_d, stager, sent, errs, reg0, reg1, chunks = _build_pair(
        rid_n1, ep0_n1, ep1_n1, fail_blocks={6}
    )
    active_at_stage_fail: list[int] = []
    orig_mark_fail = w_p._wr.mark_staging_chunk_failed

    def _spy_stage_fail(r, cidx, reason="", *, stage_gen=None):
        active_at_stage_fail.append(w_p._staging_counts_for(r)[0])
        orig_mark_fail(r, cidx, reason, stage_gen=stage_gen)

    w_p._wr.mark_staging_chunk_failed = _spy_stage_fail
    stager.start()
    try:
        w_p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
        # Chunk 0 succeeds and submits on Gen 0.
        w_p._arm_one_chunk_request(rid_n1, chunks[0])
        w_p._activate_pending_chunks()
        w_p.finish_chunked_bulk_forward()
        _wait_staging_idle(w_p, rid_n1)
        w_p._drain_chunk_inbox()
        assert len(sent) == 1

        # Chunk 1 fails in REAL HostWireStager (clean stream drain -> no drain_unconfirmed),
        # leaving ghost plan (rid_n1, 1) in _chunk_plans; tail chunk 2 succeeds staging.
        w_p._chunk_current = set()
        w_p._arm_one_chunk_request(rid_n1, chunks[1])
        w_p._arm_one_chunk_request(rid_n1, chunks[2])
        w_p._activate_pending_chunks()
        w_p.finish_chunked_bulk_forward()
        _wait_staging_idle(w_p, rid_n1)

        # Ordering & separation guarantees:
        assert active_at_stage_fail == [2] or active_at_stage_fail == [1]
        assert active_at_stage_fail[0] >= 1  # Strictly BEFORE _dec_stage_active!
        assert w_p._wr.is_staging_drain_unconfirmed(rid_n1) is False
        assert w_p._wr.has_staging_failed_chunk(rid_n1) is True
        assert (rid_n1, 1) in w_p._chunk_plans  # Ghost plan still present!

        # Sibling rank triggers retry -> begin_retry_drain demotes 1 & 2 to _chunk_pending.
        cancel_rec = DecodeCancellation(
            dict(reg0, cancel_active_recv=True, write_retry_drain=True),
            time.perf_counter(),
        )
        w_p._wr.begin_retry_drain(rid_n1, cancel_rec.registration, cancel_rec)
        assert (rid_n1, 1) in w_p._chunk_pending and (rid_n1, 2) in w_p._chunk_pending

        # D activates Gen 1 and sends reg1 -> P MUST reject with SOURCE_KV_UNAVAILABLE!
        _activate_d_gen1(rec_d, reg0, reg1)
        assert w_p._wr.source_available(rid_n1, allow_pending_tail=True) is False
        assert w_p._wr.handle_new_generation(rid_n1, reg1, w_p._recovery) is True
        # Drain inbox as well: tail chunk 2 MUST NOT fire either.
        w_p._drain_chunk_inbox()

        gen1_sends = [s for s in sent if s[0] == 1]
        assert gen1_sends == []
        assert w_p._wr.failed_epochs[rid_n1]["reason"] == "source_kv_unavailable"
        assert (ep1_n1, "ERR_SOURCE_UNAVAILABLE") in errs
        assert rec_d.pending[rid_n1].cancelling is True
        assert rec_d.pending[rid_n1].settled is False
        assert rec_d.retry_failures.get_nowait() == (
            rid_n1,
            ep1_n1,
            "source_kv_unavailable",
        )
        assert w_d.completed == []
    finally:
        stager.stop()
        stager.join(timeout=2.0)
        w_p._recovery.shutdown()
        rec_d.shutdown()

    # === Negative 2 (Gen 1 bound & chunk 0 replayed; THEN chunk 1 fails staging;
    # tail chunk 2 enters _drain_chunk_inbox -> Defense C MUST abort tail!) ===
    rid_n2, ep0_n2, ep1_n2 = "req-109987-neg2", "e" * 32, "f" * 32
    w_p, w_d, rec_d, stager, sent, errs, reg0, reg1, chunks = _build_pair(
        rid_n2, ep0_n2, ep1_n2, fail_blocks={6}
    )
    stager.start()
    try:
        w_p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
        w_p._arm_one_chunk_request(rid_n2, chunks[0])
        w_p._activate_pending_chunks()
        w_p.finish_chunked_bulk_forward()
        _wait_staging_idle(w_p, rid_n2)
        w_p._drain_chunk_inbox()

        # Arm 1 & 2 (not yet forwarded/staged) -> sibling triggers retry -> Gen 1 binds & replays 0!
        w_p._chunk_current = set()
        w_p._arm_one_chunk_request(rid_n2, chunks[1])
        w_p._arm_one_chunk_request(rid_n2, chunks[2])
        w_p._activate_pending_chunks()
        cancel_rec = DecodeCancellation(
            dict(reg0, cancel_active_recv=True, write_retry_drain=True),
            time.perf_counter(),
        )
        w_p._wr.begin_retry_drain(rid_n2, cancel_rec.registration, cancel_rec)
        _activate_d_gen1(rec_d, reg0, reg1)
        assert w_p._wr.handle_new_generation(rid_n2, reg1, w_p._recovery) is True
        # Gen 1 replayed chunk 0 (5->21).
        assert [s for s in sent if s[0] == 1] == [
            (1, ep1_n2, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid_n2}")
        ]

        # Now activate 1 & 2 on Gen 1 and run REAL HostWireStager: chunk 1 fails,
        # chunk 2 succeeds and pushes writer task to _chunk_inbox.
        w_p._activate_pending_chunks()
        w_p.finish_chunked_bulk_forward()
        _wait_staging_idle(w_p, rid_n2)
        assert w_p._wr.is_staging_drain_unconfirmed(rid_n2) is False
        assert w_p._wr.has_staging_failed_chunk(rid_n2) is True

        # Defense C in _drain_chunk_inbox() MUST abort tail chunk 2!
        w_p._drain_chunk_inbox()
        gen1_sends = [s for s in sent if s[0] == 1]
        assert gen1_sends == [
            (1, ep1_n2, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid_n2}")
        ]
        assert w_p._wr.failed_epochs[rid_n2]["reason"] == "source_kv_unavailable"
        assert (ep1_n2, "ERR_SOURCE_UNAVAILABLE") in errs
        assert rec_d.pending[rid_n2].cancelling is True
        assert rec_d.pending[rid_n2].settled is False
        assert rec_d.retry_failures.get_nowait() == (
            rid_n2,
            ep1_n2,
            "source_kv_unavailable",
        )
        assert w_d.completed == []
    finally:
        stager.stop()
        stager.join(timeout=2.0)
        w_p._recovery.shutdown()
        rec_d.shutdown()

    # === Positive 2 (Gen 1 out-of-order inbox: tail chunk 2 arrives before healthy
    # chunk 1 in the same _drain_chunk_inbox batch -> tail defers, chunk 1 submits,
    # then tail submits cleanly and D settles OK) ===
    rid_p2, ep0_p2, ep1_p2 = "req-109987-pos2", "1" * 32, "2" * 32
    w_p, w_d, rec_d, stager, sent, errs, reg0, reg1, chunks = _build_pair(
        rid_p2, ep0_p2, ep1_p2, fail_blocks=set()
    )
    stager.start()
    try:
        w_p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
        w_p._arm_one_chunk_request(rid_p2, chunks[0])
        w_p._activate_pending_chunks()
        w_p.finish_chunked_bulk_forward()
        _wait_staging_idle(w_p, rid_p2)
        w_p._drain_chunk_inbox()

        w_p._chunk_current = set()
        w_p._arm_one_chunk_request(rid_p2, chunks[1])
        w_p._arm_one_chunk_request(rid_p2, chunks[2])
        w_p._activate_pending_chunks()
        cancel_rec = DecodeCancellation(
            dict(reg0, cancel_active_recv=True, write_retry_drain=True),
            time.perf_counter(),
        )
        w_p._wr.begin_retry_drain(rid_p2, cancel_rec.registration, cancel_rec)
        _activate_d_gen1(rec_d, reg0, reg1)
        assert w_p._wr.handle_new_generation(rid_p2, reg1, w_p._recovery) is True
        w_p._activate_pending_chunks()

        # Enqueue chunk 2 BEFORE chunk 1 into real HostWireStager so tail chunk 2
        # enters _chunk_inbox ahead of healthy chunk 1!
        # Also verify tail_chunk_submission_gate defers (never falsely aborts)
        # while chunk 0 is still queued in replay / replay_active.
        with w_p._wr.state_lock:
            w_p._wr.replay_active.add(rid_p2)
        assert w_p._wr.tail_chunk_submission_gate(rid_p2, 2, reg1) == "defer"
        with w_p._wr.state_lock:
            w_p._wr.replay_active.discard(rid_p2)
        w_p._enqueue_stage_task(rid_p2, 2, ("l0",), None)
        _wait_staging_idle(w_p, rid_p2)
        # Pass 1: only tail chunk 2 in inbox while chunk 1 is still pending -> MUST defer!
        w_p._drain_chunk_inbox()
        assert [s for s in sent if s[0] == 1] == [
            (1, ep1_p2, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid_p2}")
        ]
        assert errs == []
        assert len(w_p._chunk_deferred) == 1 and w_p._chunk_deferred[0].chunk_index == 2

        # Now stage healthy chunk 1 -> enters inbox behind deferred tail chunk 2 ->
        # Pass 2: deferred=[task2, task1]: task2 defers WITHOUT blocking task1,
        # task1 submits 6->22; Pass 3: task2 submits 7->23 with formal R!
        w_p._enqueue_stage_task(rid_p2, 1, ("l0",), None)
        _wait_staging_idle(w_p, rid_p2)
        w_p._drain_chunk_inbox()
        assert [s for s in sent if s[0] == 1] == [
            (1, ep1_p2, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid_p2}"),
            (1, ep1_p2, [[6]], ((22,),), f"{_CHUNK_PROGRESS_PREFIX}1:{rid_p2}"),
        ]
        w_p._drain_chunk_inbox()
        assert [s for s in sent if s[0] == 1] == [
            (1, ep1_p2, [[5]], ((21,),), f"{_CHUNK_PROGRESS_PREFIX}0:{rid_p2}"),
            (1, ep1_p2, [[6]], ((22,),), f"{_CHUNK_PROGRESS_PREFIX}1:{rid_p2}"),
            (1, ep1_p2, [[7]], ((23,),), rid_p2),
        ]
        assert errs == []
        assert rec_d.pending[rid_p2].settled is True
        rec_d.deliver_terminals()
        assert w_d.completed == [rid_p2]
    finally:
        stager.stop()
        stager.join(timeout=2.0)
        w_p._recovery.shutdown()
        rec_d.shutdown()
