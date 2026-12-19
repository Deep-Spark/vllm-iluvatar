# SPDX-License-Identifier: Apache-2.0
"""Unit tests for P/D cancellation fast-:ERR release and chunked-push protection."""

from __future__ import annotations

import logging
import queue
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    encode_push_reg_wire,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    push_worker,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
    _CHUNK_PROGRESS_PREFIX,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    ChunkPushReqMeta,
    IluNixlPushConnectorMetadata,
    PushObservabilityStats,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_scheduler import (
    IluNixlPushConnectorScheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    PUSH_REG_NOTIF_PREFIX,
    IluNixlPushConnectorWorker,
)


def _make_push_scheduler(*, role: str = "kv_consumer") -> IluNixlPushConnectorScheduler:
    sched = object.__new__(IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
        ),
        kv_transfer_config=SimpleNamespace(kv_role=role),
    )
    sched.engine_id = "eng-d0" if role == "kv_consumer" else "eng-p0"
    sched.side_channel_host = "127.0.0.1"
    sched.side_channel_port = 6600
    sched.block_size = 64
    sched.transfer_tp_size = 1
    sched._TRANSFER_MODE = "push"
    sched._pp_split = ""
    sched._ilu_group_clips = ()
    sched._has_mamba = False
    sched._host_staging_producer = False
    sched._pool_dir = None
    sched.use_host_buffer = False
    sched._kv_lease_duration = 480
    sched._push_registration_timeout = 480.0
    sched._reg_allocations = {}
    sched._init_proxy_registration()
    sched._reqs_need_recv = {}
    sched._remote_block_starts = {}
    sched._reqs_need_send = {}
    sched._reqs_need_save = {}
    sched._reqs_in_batch = set()
    sched._reqs_not_processed = set()
    sched._heartbeat_by_engine = {}
    sched._heartbeat_req_engine = {}
    sched._last_heartbeat_time = 0.0
    sched._heartbeat_interval = 80
    sched._push_registration_deadlines = {}
    sched._push_pending_registrations = {}
    sched._finished_request_blocks = {}
    sched._newly_finished_push_blocks = {}
    sched._chunk_candidates = {}
    sched._chunk_blocks = {}
    sched._chunk_committed = set()
    sched._requantize_pending = {}
    sched._hit_prefix = {}
    sched._immediate_failed_recv_reqs = set()
    sched._aborted_recv_reqs = set()
    sched._aborted_chunk_send_reqs = set()
    sched._aborted_chunk_send_inflight = set()
    sched.get_exchange_clipped_blocks = lambda block_ids, clip_ssm=True: block_ids
    sched.compute_remote_block_starts = lambda blocks: [0]
    return sched


def _make_p_worker() -> IluNixlPushConnectorWorker:
    w = object.__new__(IluNixlPushConnectorWorker)
    w.engine_id = "eng-p0"
    w.world_size = 2
    w.pp_world_size = 1
    w.pp_rank = 0
    w.tp_rank = 0
    w.pp_split = ""
    w.pcp_rank = 0
    w.pcp_dcp_sharded = False
    w.use_host_buffer = False
    w._is_consumer_role = False
    w._is_hma_required = False
    w._kv_lease_duration_cfg = 480
    w._push_registration_timeout = 480.0
    w._max_lease_duration = 960.0
    w.kv_transfer_config = SimpleNamespace(kv_role="kv_producer")
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=(object(),))
    w.transfer_topo = SimpleNamespace(tp_ratio=lambda n: 1)
    w.xfer_stats = SimpleNamespace(
        expired_count=0,
        record_kv_expired_req=lambda: setattr(
            w.xfer_stats, "expired_count", w.xfer_stats.expired_count + 1
        ),
    )
    w._obs_stats = PushObservabilityStats()
    w._remote_agents = {"eng-d0": {0: "agent-d0-r0", 1: "agent-d0-r1"}}
    w._remote_sessions = {}
    w._session_lock = threading.Lock()
    w._handshake_lock = threading.Lock()
    w._reqs_to_send = {}
    w._reqs_to_process = set()
    w._recving_metadata = {}
    w._recving_transfers = {}
    w._recv_failures = set()
    w._failed_recv_reqs = queue.Queue()
    w._pending_recv_notifs = {}
    w._invalid_block_ids = queue.Queue()
    w.consumer_notification_counts_by_req = {}
    w.expected_consumer_notifications_by_req = {}
    w._sending_transfers = {}
    w._sending_transfers_lock = threading.Lock()
    w._send_failures = set()
    w._send_done_pending = {}
    w._send_done_pending_lock = threading.Lock()
    w._writer_done_sending = queue.Queue()
    w._reg_send_inbox = queue.Queue()
    w._deferred_push_inbox = queue.Queue()
    w._finished_blocks_inbox = queue.Queue()
    w._evict_finished_inbox = queue.Queue()
    w._source_retire_inbox = queue.Queue()
    w._source_draining = {}
    w._abort_err_inbox = queue.Queue()
    w._deferred_abort_err_inbox = queue.Queue()
    w._deferred_cancel_ack_inbox = queue.Queue()
    w._chunk_inbox = queue.Queue()
    w._pending_completion_notifs = queue.Queue()
    w._push_writer_wake = threading.Event()
    w._push_writer_stop = threading.Event()
    w._push_finished_blocks = {}
    w._pending_d_registrations = {}
    w._req_peer_targets = {}
    w._inflight_send_targets = {}
    w._inflight_send_engines = {}
    w._lease_hard_deadlines = {}
    w._lease_capped_reqs = set()
    w._lease_err_notified_reqs = set()
    w._aborted_req_tombstones = {}
    w._cancelled_d_regs = {}
    w._aborted_inflight_sends = set()
    w._cancel_ack_inflight_sends = set()
    w._aborted_recv_reqs = set()
    w._settled_recv_bases = {}
    w._chunk_lock = threading.Lock()
    w._chunk_plans = {}
    w._chunk_pending = {}
    w._chunk_expected_layers = {}
    w._chunk_meta = {}
    w._chunk_current = set()
    w._chunk_deferred = []
    w._chunk_open = set()
    w._chunk_registrations = {}
    w._recv_deadlines = {}
    w._scheduler_expired_recv_reqs = set()
    w._failed_pre_recvs = set()
    w.pre_recvs = set()
    w._ensure_req_indices()
    w._arm_chunk_requests = lambda metadata: None
    w._sync_device_after_direct_recv = lambda reqs: None
    w._cleanup_replaced_remote_engines = lambda: None
    w._send_heartbeats = lambda metadata: None
    return w


def _make_d_worker() -> IluNixlPushConnectorWorker:
    w = _make_p_worker()
    w.engine_id = "eng-d0"
    w._is_consumer_role = True
    w.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    w.world_size = 2
    w._physical_blocks_per_logical_kv_block = 1
    w._logical_to_kernel_block_ids = lambda block_ids, ratio: block_ids
    w._recv_state_lock = threading.Lock()
    w._recving_engine_by_req = {}
    w._disconnect_failed_recv_reqs = set()
    w._handle_failed_transfer = (
        lambda req_id, handle, failures, record_failed_transfer=True: failures.add(
            req_id
        )
    )
    w._pop_done_transfers = lambda transfers: (set(), set())
    return w


def _sample_push_reg(
    req_id: str,
    *,
    decode_engine_id: str = "eng-d0",
    notify_release_only: bool = False,
) -> dict:
    return {
        "request_id": req_id,
        "decode_engine_id": decode_engine_id,
        "decode_host": "127.0.0.1",
        "decode_port": 6610,
        "decode_tp_size": 2,
        "decode_pp_size": 1,
        "decode_pp_split": "",
        "local_block_ids": ((10, 11),),
        "notify_release_only": notify_release_only,
    }


def test_p_abort_after_push_reg_emits_fast_err_and_evicts():
    """Normal race: D PUSH_REG arrived first, then P aborts -> fast :ERR to all D ranks."""
    w = _make_p_worker()
    sent_errs: list[tuple[str, str, int]] = []
    w._emit_fast_err_notif = lambda rem_req_id, dst_eid, rkey: sent_errs.append(
        (rem_req_id, dst_eid, rkey)
    )

    reg = _sample_push_reg("cmpl-req1-0a1b2c3d")
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg))
    assert "cmpl-req1-0a1b2c3d" in w._pending_d_registrations

    meta = IluNixlPushConnectorMetadata()
    meta.reqs_not_processed = {"cmpl-req1-4e5f6a7b"}
    meta.producer_peers["cmpl-req1-4e5f6a7b"] = "eng-d0"
    w.start_load_kv(meta)

    rid, is_chunk = w._abort_err_inbox.get_nowait()
    assert (rid, is_chunk) == ("cmpl-req1-4e5f6a7b", False)
    w._handle_aborted_send_on_writer(rid, is_chunk_aborted=is_chunk)

    assert sent_errs == [
        ("cmpl-req1-0a1b2c3d", "eng-d0", 0),
        ("cmpl-req1-0a1b2c3d", "eng-d0", 1),
    ]
    assert not w._pending_d_registrations
    assert not w._req_peer_targets


def test_p_abort_before_push_reg_tombstone_replies_fast_err_once():
    """Reversed race: P aborts before D PUSH_REG arrives -> tombstone emits :ERR once."""
    w = _make_p_worker()
    sent_errs: list[tuple[str, str, int]] = []
    w._emit_fast_err_notif = lambda rem_req_id, dst_eid, rkey: sent_errs.append(
        (rem_req_id, dst_eid, rkey)
    )

    # P aborts first while no PUSH_REG has arrived yet.
    w._handle_aborted_send_on_writer("cmpl-race-11112222", is_chunk_aborted=False)
    assert sent_errs == []

    # D's PUSH_REG arrives later over UCX: must immediately reply :ERR, not park.
    reg = _sample_push_reg("cmpl-race-11112222")
    notif = PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg)
    w._handle_push_reg_notif(notif)
    assert sent_errs == [
        ("cmpl-race-11112222", "eng-d0", 0),
        ("cmpl-race-11112222", "eng-d0", 1),
    ]
    assert not w._pending_d_registrations

    # Duplicate PUSH_REG from sibling D rank must be dropped in O(1), no extra :ERR.
    w._handle_push_reg_notif(notif)
    assert len(sent_errs) == 2
    assert w._push_obs_stats().skipped_redundant_push_regs == 1

    # A notify_release_only PUSH_REG must never trigger a spurious :ERR.
    w._handle_aborted_send_on_writer("cmpl-rel-aaaabbbb", is_chunk_aborted=False)
    rel_reg = _sample_push_reg("cmpl-rel-ccccdddd", notify_release_only=True)
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(rel_reg))
    assert len(sent_errs) == 2


def test_p_abort_cold_start_triggers_full_handshake_then_deferred_err():
    """Cold start: P has not handshaked D yet -> full handshake then deferred :ERR."""
    w = _make_p_worker()
    w._remote_agents = {}
    sent_errs: list[tuple[str, str, int]] = []
    w._emit_fast_err_notif = lambda rem_req_id, dst_eid, rkey: sent_errs.append(
        (rem_req_id, dst_eid, rkey)
    )

    hs_calls: list[tuple] = []
    hs_future: Future = Future()

    def _fake_ensure_handshake(
        engine_id, host, port, tp_size, pp_size=1, pp_split="", notif_agents_only=False
    ):
        hs_calls.append(
            (engine_id, host, port, tp_size, pp_size, pp_split, notif_agents_only)
        )
        return hs_future

    w._ensure_handshake = _fake_ensure_handshake

    reg = _sample_push_reg("cmpl-cold-1234abcd")
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg))
    w._producer_peers["cmpl-cold-5678ef01"] = "eng-d0"
    w._producer_peer_index.add("cmpl-cold-5678ef01")
    w._handle_aborted_send_on_writer("cmpl-cold-5678ef01", is_chunk_aborted=False)

    # Must request full handshake (notif_agents_only=False) so later WRITEs work.
    assert hs_calls == [("eng-d0", "127.0.0.1", 6610, 2, 1, "", False)]
    assert sent_errs == []

    # Handshake completes on background thread -> installs agents & queues deferred :ERR.
    w._remote_agents["eng-d0"] = {0: "agent-d0-r0", 1: "agent-d0-r1"}
    hs_future.set_result(w._remote_agents["eng-d0"])
    rem_rid, dst_eid = w._deferred_abort_err_inbox.get_nowait()
    assert (rem_rid, dst_eid) == ("cmpl-cold-1234abcd", "eng-d0")
    for rkey in sorted(w._remote_agents[dst_eid]):
        w._emit_fast_err_notif(rem_rid, dst_eid, rkey)
    assert sent_errs == [
        ("cmpl-cold-1234abcd", "eng-d0", 0),
        ("cmpl-cold-1234abcd", "eng-d0", 1),
    ]


def test_chunked_push_abort_without_inflight_write_releases_p_and_notifies_d():
    """Chunked-push abort with no active PROC handle frees P immediately and notifies D."""
    p_sched = _make_push_scheduler(role="kv_producer")
    req = SimpleNamespace(
        request_id="req-chunk-0",
        status=RequestStatus.FINISHED_ABORTED,
        num_computed_tokens=64,
        kv_transfer_params={"do_remote_decode": True},
    )
    p_sched._chunk_committed.add(req.request_id)

    delay_free, params = p_sched.request_finished(req, ((1, 2),))
    assert delay_free is True
    assert params is None
    assert req.request_id not in p_sched._reqs_not_processed
    assert req.request_id in p_sched._reqs_need_send
    assert p_sched.has_pending_push_work() is True

    meta = p_sched.build_connector_meta(SimpleNamespace())
    assert meta.aborted_chunk_send_reqs == ("req-chunk-0",)
    assert "req-chunk-0" in meta.reqs_to_send

    w = _make_p_worker()
    sent_cancels: list[tuple[str, str, int]] = []
    w._emit_cancel_ack_notif = lambda rem_req_id, dst_eid, rkey: sent_cancels.append(
        (rem_req_id, dst_eid, rkey)
    )
    reg = _sample_push_reg("req-chunk-0")
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg))
    w._chunk_pending[("req-chunk-0", 0)] = SimpleNamespace(is_last_chunk=False)
    w._chunk_open.add("req-chunk-0")
    w._reqs_to_process.add("req-chunk-0")

    w.start_load_kv(meta)
    rid, is_chunk = w._abort_err_inbox.get_nowait()
    assert (rid, is_chunk) == ("req-chunk-0", True)
    w._handle_aborted_send_on_writer(rid, is_chunk_aborted=is_chunk)

    assert sent_cancels == [
        ("req-chunk-0", "eng-d0", 0),
        ("req-chunk-0", "eng-d0", 1),
    ]
    assert not w._chunk_pending
    assert "req-chunk-0" not in w._chunk_open

    res = w.get_transfer_results()
    assert res.finished_sending == {"req-chunk-0"}

    p_sched.update_connector_output(KVConnectorOutput(finished_sending={"req-chunk-0"}))
    assert p_sched.has_pending_push_work() is False


@pytest.mark.parametrize("xfer_state", ["DONE", "ERR"])
def test_chunked_push_abort_with_inflight_proc_write_waits_for_drain_then_notifies_and_frees(
    monkeypatch, xfer_state
):
    """In-flight PROC chunk WRITE must drain before P frees blocks or sends CANCEL to D."""
    w = _make_p_worker()
    w._explicit_ucx_progress = False
    w._cuda_device_id = 0
    monkeypatch.setattr(push_worker, "current_platform", Mock())

    sent_cancels: list[tuple[str, str, int]] = []
    sent_errs: list[tuple[str, str, int]] = []
    w._emit_cancel_ack_notif = lambda rem_req_id, dst_eid, rkey: sent_cancels.append(
        (rem_req_id, dst_eid, rkey)
    )
    w._emit_fast_err_notif = lambda rem_req_id, dst_eid, rkey: sent_errs.append(
        (rem_req_id, dst_eid, rkey)
    )

    handle_state = ["PROC"]
    released_handles: list[int] = []

    class _FakeNixlWrapper:
        def get_new_notifs(self):
            return {}

        def check_xfer_state(self, handle):
            return handle_state[0]

        def get_xfer_telemetry(self, handle):
            return SimpleNamespace(xferDuration=10, totalBytes=64)

        def release_xfer_handle(self, handle):
            released_handles.append(handle)

    w.nixl_wrapper = _FakeNixlWrapper()
    w.xfer_stats.record_transfer = lambda *args, **kwargs: None
    w._drain_single_owner_inboxes = lambda: None
    w._activate_pending_chunks = lambda: None
    w._drain_chunk_inbox = lambda: None
    w._progress_remote_sessions = lambda now: None
    w._has_draining_or_stuck_sessions = lambda: False

    def _fake_handle_failed_transfer(
        req_id, handle, failures, record_failed_transfer=True
    ):
        failures.add(req_id)
        if handle is not None:
            w.nixl_wrapper.release_xfer_handle(handle)
        return True

    w._handle_failed_transfer = _fake_handle_failed_transfer

    req_id = "req-proc-chunk"
    prog_req_id = f"{_CHUNK_PROGRESS_PREFIX}0:{req_id}"
    w._reqs_to_process.add(req_id)
    w._reqs_to_send[req_id] = 1e9
    w._sending_transfers[req_id] = [901]
    w._inflight_send_targets[req_id] = ("eng-d0", prog_req_id, [0, 1])
    w._chunk_open.add(req_id)
    w._chunk_pending[(req_id, 1)] = SimpleNamespace(is_last_chunk=True)

    # Enqueue chunked-push abort and run writer thread.
    w._abort_err_inbox.put((req_id, True))
    thread = threading.Thread(target=w._push_writer_loop, daemon=True)
    thread.start()
    try:
        # Wait until writer consumes _abort_err_inbox while handle is still PROC.
        deadline = threading.Event()
        for _ in range(100):
            if req_id in w._aborted_inflight_sends:
                break
            deadline.wait(0.01)
        assert req_id in w._aborted_inflight_sends
        assert not w._chunk_pending
        assert req_id not in w._chunk_open
        # Must NOT emit CANCEL/:ERR or finish sending while handle is still PROC!
        assert sent_cancels == []
        assert sent_errs == []
        res_proc = w.get_transfer_results()
        assert req_id not in res_proc.finished_sending

        # Duplicate late PUSH_REG during PROC must NOT prematurely emit CANCEL/:ERR.
        dup_reg = _sample_push_reg(req_id)
        w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(dup_reg))
        assert sent_cancels == []
        assert sent_errs == []

        # Transition handle out of PROC (DONE or ERR).
        handle_state[0] = xfer_state
        w._push_writer_wake.set()
        for _ in range(200):
            if sent_cancels and req_id not in w._aborted_inflight_sends:
                break
            deadline.wait(0.01)
        # Must emit quorum CANCEL (never 1-of-N :ERR) even on ERR handle drain!
        assert sent_cancels == [(prog_req_id, "eng-d0", 0), (prog_req_id, "eng-d0", 1)]
        assert sent_errs == []
        assert released_handles == [901]

        res_done = w.get_transfer_results()
        assert res_done.finished_sending == {req_id}
        assert req_id not in w._reqs_to_send
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


def test_d_aborted_recv_fast_err_releases_immediately_skips_invalid_blocks_and_dedupes(
    caplog,
):
    """D-side aborted WAITING_FOR_REMOTE_KVS frees immediately on :ERR without invalid_block_ids or leak."""
    d_sched = _make_push_scheduler(role="kv_consumer")
    req_id = "req-d-cancel-0"
    req = SimpleNamespace(
        request_id=req_id,
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
        num_prompt_tokens=128,
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_engine_id": "eng-p0",
            "remote_request_id": req_id,
            "remote_host": "127.0.0.1",
            "remote_port": 6600,
            "tp_size": 2,
            "pp_size": 1,
        },
    )
    blocks = SimpleNamespace(
        get_unhashed_block_ids_all_groups=lambda: ((4, 5, 6),),
        blocks=(
            tuple(SimpleNamespace(is_null=False, block_hash=None) for _ in range(3)),
        ),
    )
    d_sched.update_state_after_alloc(req, blocks, num_external_tokens=128)
    meta_alloc = d_sched.build_connector_meta(SimpleNamespace())
    assert req_id in meta_alloc.reqs_to_recv

    d_worker = _make_d_worker()
    d_worker.start_load_kv(meta_alloc)
    assert req_id in d_worker._recving_metadata

    # Client cancels while D is in WAITING_FOR_REMOTE_KVS.
    req.status = RequestStatus.FINISHED_ABORTED
    delay_free, _ = d_sched.request_finished(req, ((4, 5, 6),))
    assert (
        delay_free is False
    )  # Scheduler itself sets delay_free=True for WAITING_FOR_REMOTE_KVS
    assert d_sched.has_pending_push_work() is True

    meta_abort = d_sched.build_connector_meta(SimpleNamespace())
    assert meta_abort.aborted_recv_reqs == (req_id,)
    d_worker.start_load_kv(meta_abort)
    assert req_id in d_worker._aborted_recv_reqs

    # P rank 0 sends fast :ERR -> D releases immediately, logs INFO (not ERROR), skips invalid_block_ids.
    err_notif_p0 = f"{req_id}:2:2@0,0,ERR".encode()
    d_worker._pending_completion_notifs.put(err_notif_p0)
    with caplog.at_level(logging.INFO):
        res = d_worker.get_transfer_results()

    assert res.finished_recving == {req_id}
    assert res.failed_recving == {req_id}
    assert req_id not in d_worker._recving_metadata
    assert req_id not in d_worker._aborted_recv_reqs
    assert d_worker._invalid_block_ids.empty()
    assert not any(rec.levelno >= logging.ERROR for rec in caplog.records)

    # Sibling P rank 1 sends a duplicate late :ERR -> ignored, no _failed_pre_recvs leak, no ERROR log.
    caplog.clear()
    err_notif_p1 = f"{req_id}:2:2@1,0,ERR".encode()
    d_worker._pending_completion_notifs.put(err_notif_p1)
    with caplog.at_level(logging.INFO):
        res2 = d_worker.get_transfer_results()

    assert res2.finished_recving == set()
    assert res2.failed_recving == set()
    assert not d_worker._failed_pre_recvs
    assert not any(rec.levelno >= logging.ERROR for rec in caplog.records)


def test_d_cancel_active_recv_releases_when_p_never_saw_request_and_requires_pp_quorum(
    caplog,
):
    """S4 race: P EngineCore never saw req -> D cancel_active_recv triggers PP quorum CANCEL ack."""
    d_sched = _make_push_scheduler(role="kv_consumer")
    req_id = "cmpl-rapid-12345678"
    req = SimpleNamespace(
        request_id=req_id,
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
        num_prompt_tokens=128,
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_engine_id": "eng-p0",
            "remote_request_id": req_id,
            "remote_host": "127.0.0.1",
            "remote_port": 6600,
            "tp_size": 1,
            "pp_size": 2,
        },
    )
    blocks = SimpleNamespace(
        get_unhashed_block_ids_all_groups=lambda: ((7, 8),),
        blocks=(
            tuple(SimpleNamespace(is_null=False, block_hash=None) for _ in range(2)),
        ),
    )
    d_sched.update_state_after_alloc(req, blocks, num_external_tokens=128)
    meta_alloc = d_sched.build_connector_meta(SimpleNamespace())

    d_worker = _make_d_worker()
    d_worker.start_load_kv(meta_alloc)

    # Client cancels before P EngineCore ever received the request.
    req.status = RequestStatus.FINISHED_ABORTED
    d_sched.request_finished(req, ((7, 8),))
    meta_abort = d_sched.build_connector_meta(SimpleNamespace())
    assert meta_abort.aborted_recv_reqs == (req_id,)
    assert req_id in meta_abort.push_registrations
    cancel_reg = meta_abort.push_registrations[req_id]
    assert cancel_reg["cancel_active_recv"] is True
    assert cancel_reg["notify_release_only"] is True
    d_worker.start_load_kv(meta_abort)

    # Simulate P rank pp=0 receiving stale normal PUSH_REG then cancel_active_recv PUSH_REG.
    p_worker = _make_p_worker()
    p_worker.world_size = 1
    p_worker.pp_world_size = 2
    p_worker.pp_rank = 0
    sent_cancels: list[tuple[str, str, int]] = []
    p_worker._emit_cancel_ack_notif = lambda r, e, k: sent_cancels.append((r, e, k))

    stale_reg = _sample_push_reg(req_id)
    p_worker._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(stale_reg)
    )
    assert req_id in p_worker._pending_d_registrations

    p_worker._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg)
    )
    assert not p_worker._pending_d_registrations
    assert sent_cancels == [(req_id, "eng-d0", 0), (req_id, "eng-d0", 1)]

    # Duplicate cancel_active_recv from sibling D TP rank is dropped in O(1).
    p_worker._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg)
    )
    assert len(sent_cancels) == 2

    # Late reordered normal PUSH_REG after cancel must also be dropped.
    p_worker._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(stale_reg)
    )
    assert not p_worker._pending_d_registrations

    # On D side (PP=2): 1/2 CANCEL ack must NOT release yet (other PP stage may still DMA).
    d_worker._pending_completion_notifs.put(f"{req_id}:1:2@0,0,CANCEL".encode())
    res_partial = d_worker.get_transfer_results()
    assert res_partial.finished_recving == set()
    assert req_id in d_worker._recving_metadata

    # 2/2 CANCEL ack completes quorum -> D releases immediately with INFO log & no invalid blocks.
    d_worker._pending_completion_notifs.put(f"{req_id}:1:2@1,0,CANCEL".encode())
    with caplog.at_level(logging.INFO):
        res_quorum = d_worker.get_transfer_results()
    assert res_quorum.finished_recving == {req_id}
    assert res_quorum.failed_recving == {req_id}
    assert d_worker._invalid_block_ids.empty()
    assert not any(rec.levelno >= logging.ERROR for rec in caplog.records)


def test_d_cancel_active_recv_defers_ack_while_proc_write_inflight(monkeypatch):
    """P rank with active PROC WRITE defers CANCEL ack until DMA exits NIC/UCX."""
    w = _make_p_worker()
    w._explicit_ucx_progress = False
    w._cuda_device_id = 0
    monkeypatch.setattr(push_worker, "current_platform", Mock())

    sent_cancels: list[tuple[str, str, int]] = []
    w._emit_cancel_ack_notif = lambda r, e, k: sent_cancels.append((r, e, k))

    handle_state = ["PROC"]

    class _FakeNixlWrapper:
        def get_new_notifs(self):
            return {}

        def check_xfer_state(self, handle):
            return handle_state[0]

        def get_xfer_telemetry(self, handle):
            return SimpleNamespace(xferDuration=10, totalBytes=64)

        def release_xfer_handle(self, handle):
            return None

    w.nixl_wrapper = _FakeNixlWrapper()
    w.xfer_stats.record_transfer = lambda *args, **kwargs: None
    w._drain_single_owner_inboxes = lambda: None
    w._activate_pending_chunks = lambda: None
    w._drain_chunk_inbox = lambda: None
    w._progress_remote_sessions = lambda now: None
    w._has_draining_or_stuck_sessions = lambda: False

    req_id = "cmpl-dma-abcdef01"
    w._reqs_to_process.add(req_id)
    w._reqs_to_send[req_id] = 1e9
    w._sending_transfers[req_id] = [555]
    w._inflight_send_targets[req_id] = ("eng-d0", req_id, [0, 1])

    cancel_reg = _sample_push_reg(req_id, notify_release_only=True)
    cancel_reg["cancel_active_recv"] = True
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg))

    # Must NOT send CANCEL ack while handle 555 is still PROC!
    assert sent_cancels == []
    assert req_id in w._cancel_ack_inflight_sends

    # Run writer loop and release handle -> sends CANCEL ack & frees P.
    thread = threading.Thread(target=w._push_writer_loop, daemon=True)
    thread.start()
    try:
        handle_state[0] = "DONE"
        w._push_writer_wake.set()
        waiter = threading.Event()
        for _ in range(200):
            if sent_cancels and req_id not in w._cancel_ack_inflight_sends:
                break
            waiter.wait(0.01)
        assert sent_cancels == [(req_id, "eng-d0", 0), (req_id, "eng-d0", 1)]
        res = w.get_transfer_results()
        assert res.finished_sending == {req_id}
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


def test_d_cancel_active_recv_skips_write_if_p_finishes_later(monkeypatch):
    """If D cancels unilaterally before P finishes, P skips WRITE and frees blocks immediately."""
    w = _make_p_worker()
    w._explicit_ucx_progress = False
    w._cuda_device_id = 0
    monkeypatch.setattr(push_worker, "current_platform", Mock())

    sent_cancels: list[tuple[str, str, int]] = []
    w._emit_cancel_ack_notif = lambda r, e, k: sent_cancels.append((r, e, k))
    write_called: list[str] = []
    w._do_start_push_kv = lambda rid, blocks, rd: write_called.append(rid)

    class _IdleWrapper:
        def get_new_notifs(self):
            return {}

    w.nixl_wrapper = _IdleWrapper()
    w._drain_single_owner_inboxes = lambda: None
    w._activate_pending_chunks = lambda: None
    w._drain_chunk_inbox = lambda: None
    w._progress_remote_sessions = lambda now: None
    w._has_draining_or_stuck_sessions = lambda: False

    req_id = "cmpl-unilat-99887766"
    w._reqs_to_process.add(req_id)
    cancel_reg = _sample_push_reg(req_id, notify_release_only=True)
    cancel_reg["cancel_active_recv"] = True
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg))
    assert sent_cancels == [(req_id, "eng-d0", 0), (req_id, "eng-d0", 1)]

    # Later P finishes prefill and puts blocks into _finished_blocks_inbox.
    w._reqs_to_process.add(req_id)
    w._reqs_to_send[req_id] = 1e9
    w._finished_blocks_inbox.put((req_id, ((1, 2),)))

    thread = threading.Thread(target=w._push_writer_loop, daemon=True)
    thread.start()
    try:
        w._push_writer_wake.set()
        waiter = threading.Event()
        for _ in range(200):
            if w._finished_blocks_inbox.empty() and not w._writer_done_sending.empty():
                break
            waiter.wait(0.01)
        assert write_called == []
        res = w.get_transfer_results()
        assert res.finished_sending == {req_id}
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


@pytest.mark.parametrize("status", ["ERR", "CANCEL"])
def test_emit_control_notif_strips_chunk_progress_prefix_end_to_end(status):
    """_emit_control_notif must strip __ilu_chunk_progress__:<idx>: so D matches req_id."""
    pw = _make_p_worker()
    pw.pp_rank = 0
    pw.tp_rank = 0
    pw.world_size = 2
    pw._remote_pp_split_by_engine = {"eng-d0": ""}
    pw.transfer_topo = SimpleNamespace(
        tp_ratio=lambda n: 1,
        get_engine_info=lambda eid: SimpleNamespace(remote_tp_size=2),
    )
    pw._effective_pp_producers_for_remote = lambda eid, rpp: 1
    sent_wire: list[bytes] = []
    pw.nixl_wrapper = SimpleNamespace(
        send_notif=lambda agent, notif_msg: sent_wire.append(notif_msg)
    )

    req_id = "cmpl-prog-0a1b2c3d"
    prog_id = f"{_CHUNK_PROGRESS_PREFIX}0:{req_id}"
    if status == "ERR":
        pw._emit_fast_err_notif(prog_id, "eng-d0", 0)
    else:
        pw._emit_cancel_ack_notif(prog_id, "eng-d0", 0)

    assert sent_wire == [f"{req_id}:2:1@0,0,{status}".encode()]

    dw = _make_d_worker()
    dw._recving_metadata[req_id] = SimpleNamespace(
        local_block_ids=((1, 2),), remote=None
    )
    dw._recv_meta_index.add(req_id)
    dw._pending_completion_notifs.put(sent_wire[0])
    res = dw.get_transfer_results()
    assert res.finished_recving == {req_id}
    assert res.failed_recving == {req_id}
    assert not dw._failed_pre_recvs


def test_deferred_push_inbox_skips_write_after_cancel_or_abort(monkeypatch):
    """Handshake completion in _deferred_push_inbox must never RDMA WRITE after cancel/abort."""
    w = _make_p_worker()
    w._explicit_ucx_progress = False
    w._cuda_device_id = 0
    monkeypatch.setattr(push_worker, "current_platform", Mock())

    sent_cancels: list[tuple[str, str, int]] = []
    write_called: list[str] = []
    w._emit_cancel_ack_notif = lambda r, e, k: sent_cancels.append((r, e, k))
    w._do_start_push_kv = lambda rid, blocks, rd: write_called.append(rid)

    class _IdleWrapper:
        def get_new_notifs(self):
            return {}

    w.nixl_wrapper = _IdleWrapper()
    w._drain_single_owner_inboxes = lambda: None
    w._activate_pending_chunks = lambda: None
    w._drain_chunk_inbox = lambda: None
    w._progress_remote_sessions = lambda now: None
    w._has_draining_or_stuck_sessions = lambda: False

    req_cancel = "cmpl-uaf-11112222"
    w._reqs_to_process.add(req_cancel)
    cancel_reg = _sample_push_reg(req_cancel, notify_release_only=True)
    cancel_reg["cancel_active_recv"] = True
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg))
    assert sent_cancels == [(req_cancel, "eng-d0", 0), (req_cancel, "eng-d0", 1)]

    req_abort = "cmpl-uaf-33334444"
    w._handle_aborted_send_on_writer(req_abort, is_chunk_aborted=False)

    w._reqs_to_send[req_cancel] = 1e9
    w._reqs_to_send[req_abort] = 1e9
    w._deferred_push_inbox.put((req_cancel, ((1, 2),), _sample_push_reg(req_cancel)))
    w._deferred_push_inbox.put((req_abort, ((3, 4),), _sample_push_reg(req_abort)))

    thread = threading.Thread(target=w._push_writer_loop, daemon=True)
    thread.start()
    try:
        w._push_writer_wake.set()
        waiter = threading.Event()
        for _ in range(200):
            if w._deferred_push_inbox.empty() and w._writer_done_sending.qsize() >= 2:
                break
            waiter.wait(0.01)
        assert write_called == []
        res = w.get_transfer_results()
        assert res.finished_sending == {req_cancel, req_abort}
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


def test_chunked_push_abort_pp2_uses_quorum_cancel_and_handles_missing_target(
    monkeypatch,
):
    """Chunked-push abort across PP=2 uses CANCEL quorum even when target is None."""
    w = _make_p_worker()
    w._explicit_ucx_progress = False
    w._cuda_device_id = 0
    monkeypatch.setattr(push_worker, "current_platform", Mock())

    sent_cancels: list[tuple[str, str, int]] = []
    sent_errs: list[tuple[str, str, int]] = []
    w._emit_cancel_ack_notif = lambda r, e, k: sent_cancels.append((r, e, k))
    w._emit_fast_err_notif = lambda r, e, k: sent_errs.append((r, e, k))

    class _DoneWrapper:
        def get_new_notifs(self):
            return {}

        def check_xfer_state(self, handle):
            return "DONE"

        def get_xfer_telemetry(self, handle):
            return SimpleNamespace(xferDuration=10, totalBytes=64)

        def release_xfer_handle(self, handle):
            return None

    w.nixl_wrapper = _DoneWrapper()
    w.xfer_stats.record_transfer = lambda *args, **kwargs: None
    w._drain_single_owner_inboxes = lambda: None
    w._activate_pending_chunks = lambda: None
    w._drain_chunk_inbox = lambda: None
    w._progress_remote_sessions = lambda now: None
    w._has_draining_or_stuck_sessions = lambda: False

    # Simulate non-region-mapped path where _inflight_send_targets was not populated,
    # while _req_peer_targets holds the peer coordinates from PUSH_REG.
    req_id = "cmpl-notgt-12345678"
    w._reqs_to_send[req_id] = 1e9
    w._sending_transfers[req_id] = [777]
    w._req_peer_targets[req_id] = ("eng-d0", req_id)
    w._cancel_ack_inflight_sends.add(req_id)

    thread = threading.Thread(target=w._push_writer_loop, daemon=True)
    thread.start()
    try:
        w._push_writer_wake.set()
        waiter = threading.Event()
        for _ in range(200):
            if sent_cancels and req_id not in w._cancel_ack_inflight_sends:
                break
            waiter.wait(0.01)
        assert sent_cancels == [(req_id, "eng-d0", 0), (req_id, "eng-d0", 1)]
        assert sent_errs == []
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        thread.join(timeout=2)
        assert not thread.is_alive()

    # Late PUSH_REG on a sibling PP stage after chunked-push abort must also emit CANCEL.
    w2 = _make_p_worker()
    late_cancels: list[tuple[str, str, int]] = []
    late_errs: list[tuple[str, str, int]] = []
    w2._emit_cancel_ack_notif = lambda r, e, k: late_cancels.append((r, e, k))
    w2._emit_fast_err_notif = lambda r, e, k: late_errs.append((r, e, k))
    w2._handle_aborted_send_on_writer("cmpl-latechunk-aaaa1111", is_chunk_aborted=True)
    assert late_cancels == []
    w2._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX
        + encode_push_reg_wire(_sample_push_reg("cmpl-latechunk-aaaa1111"))
    )
    assert late_cancels == [
        ("cmpl-latechunk-aaaa1111", "eng-d0", 0),
        ("cmpl-latechunk-aaaa1111", "eng-d0", 1),
    ]
    assert late_errs == []


def test_send_cancel_ack_respects_inactive_keys_only_for_predictable_empty_producer():
    """Non-predictable inactive overlap ranks must still send CANCEL to satisfy D quorum."""
    w = _make_p_worker()
    w._inactive_remote_keys = {"eng-d0": {1}}
    sent: list[tuple[str, str, int]] = []
    w._emit_cancel_ack_notif = lambda r, e, k: sent.append((r, e, k))

    # Non-predictable empty producer: D's effective_pp_producers counts this rank -> send to both.
    w._is_predictable_empty_producer = lambda: False
    w._send_cancel_ack_to_paired_ranks("req-inact", "eng-d0")
    assert sent == [("req-inact", "eng-d0", 0), ("req-inact", "eng-d0", 1)]

    # Predictable empty producer: D excludes inactive overlap -> skip key 1.
    sent.clear()
    w._is_predictable_empty_producer = lambda: True
    w._send_cancel_ack_to_paired_ranks("req-inact", "eng-d0")
    assert sent == [("req-inact", "eng-d0", 0)]


def test_chunked_push_unilateral_d_cancel_drops_subsequent_chunks_and_frees_p():
    """Unilateral D cancel_active_recv must drop later armed chunks so P does not strand blocks."""
    w = _make_p_worker()
    w._emit_cancel_ack_notif = lambda r, e, k: None
    w._ordered_local_layers = lambda: ["layer0"]
    w._host_staging_producer = False

    req_id = "cmpl-chunkcancel-1234abcd"
    w._reqs_to_process.add(req_id)
    cancel_reg = _sample_push_reg(req_id, notify_release_only=True)
    cancel_reg["cancel_active_recv"] = True
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg))

    cm = ChunkPushReqMeta(
        local_block_ids=((1, 2),),
        decode_engine_id="eng-d0",
        prefill_tokens=128,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=True,
    )
    w._arm_one_chunk_request(req_id, cm)
    w._activate_pending_chunks()
    w._reqs_to_send[req_id] = 1e9

    assert not w._chunk_should_retain(req_id)
    assert w._send_ready_to_report(req_id)
    res = w.get_transfer_results()
    assert res.finished_sending == {req_id}


def test_settled_recv_bases_does_not_suppress_active_retry_and_matches_chatcmpl_prefix():
    """Retried request with same base ID must still process :ERR/CANCEL; chatcmpl- prefix matches."""
    dw = _make_d_worker()
    first_id = "chatcmpl-retry-11112222"
    dw._recving_metadata[first_id] = SimpleNamespace(
        local_block_ids=((1, 2),), remote=None
    )
    dw._recv_meta_index.add(first_id)
    dw._aborted_recv_reqs.add(first_id)
    # Bare ID (without chatcmpl-) from P must match chatcmpl- on D.
    dw._pending_completion_notifs.put(b"retry-33334444:2:1@0,0,ERR")
    res1 = dw.get_transfer_results()
    assert res1.finished_recving == {first_id}
    assert res1.failed_recving == {first_id}
    assert "retry" in dw._settled_recv_bases

    # Retry with same base ID enters _recving_metadata: must NOT be suppressed by _settled_recv_bases.
    retry_id = "chatcmpl-retry-55556666"
    dw._recving_metadata[retry_id] = SimpleNamespace(
        local_block_ids=((3, 4),), remote=None
    )
    dw._recv_meta_index.add(retry_id)
    dw._pending_completion_notifs.put(f"{retry_id}:2:1@0,0,ERR".encode())
    res2 = dw.get_transfer_results()
    assert res2.finished_recving == {retry_id}
    assert res2.failed_recving == {retry_id}


def test_cancelled_handshake_future_does_not_raise_in_abort_or_cancel_callbacks():
    """Cancelling a cold-start handshake future must not raise CancelledError in callbacks."""
    w = _make_p_worker()
    w._remote_agents = {}
    fut_err: Future = Future()
    fut_cancel: Future = Future()
    futs = iter([fut_err, fut_cancel])
    w._ensure_handshake = lambda *args, **kwargs: next(futs)

    reg1 = _sample_push_reg("cmpl-hs-11112222")
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg1))
    w._handle_aborted_send_on_writer("cmpl-hs-11112222", is_chunk_aborted=False)
    assert fut_err.cancel() is True

    reg2 = _sample_push_reg("cmpl-hs-33334444", notify_release_only=True)
    w._reqs_to_process.add(reg2["request_id"])
    reg2["cancel_active_recv"] = True
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg2))
    assert fut_cancel.cancel() is True
    assert w._deferred_abort_err_inbox.empty()
    assert w._deferred_cancel_ack_inbox.empty()


@pytest.mark.parametrize("pre_committed_plan", [False, True])
def test_chunked_push_armed_before_write_d_cancel_releases_p_immediately(
    pre_committed_plan: bool,
):
    """D cancel_active_recv while chunk is armed (not yet in _sending_transfers) frees P immediately."""
    w = _make_p_worker()
    sent_cancels: list[tuple[str, str, int]] = []
    w._emit_cancel_ack_notif = lambda r, e, k: sent_cancels.append((r, e, k))
    w._ordered_local_layers = lambda: ["layer0"]
    w._pp_local_layer_range = lambda: (0, 1)
    w._host_staging_producer = False

    p_req_id = "cmpl-armcancel-1111aaaa"
    d_req_id = "cmpl-armcancel-2222bbbb"
    if pre_committed_plan:
        # PUSH_REG arrived first so arming chunk 0 promotes straight into _chunk_plans + _chunk_registrations.
        reg = _sample_push_reg(d_req_id)
        w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg))

    cm = ChunkPushReqMeta(
        local_block_ids=((1, 2),),
        decode_engine_id="eng-d0",
        prefill_tokens=128,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=True,
    )
    w._arm_one_chunk_request(p_req_id, cm)
    if pre_committed_plan:
        assert (p_req_id, 0) in w._chunk_plans
        assert p_req_id in w._chunk_registrations
    else:
        assert (p_req_id, 0) in w._chunk_pending
    assert p_req_id in w._chunk_open
    assert not w._sending_transfers

    cancel_reg = _sample_push_reg(d_req_id, notify_release_only=True)
    cancel_reg["cancel_active_recv"] = True
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg))

    assert sent_cancels == [(d_req_id, "eng-d0", 0), (d_req_id, "eng-d0", 1)]
    assert not w._chunk_pending
    assert not w._chunk_plans
    assert not w._chunk_registrations
    assert not w._chunk_open

    # Scheduler finishes P request later and registers send lease -> must release immediately.
    w._reqs_to_send[p_req_id] = 1e9
    res = w.get_transfer_results()
    assert res.finished_sending == {p_req_id}
    assert w.xfer_stats.expired_count == 0


def test_inflight_chunk_cancel_clears_registrations_and_bypasses_open_suppression(
    monkeypatch,
):
    """Clearing aborted chunk state drops _chunk_registrations and lets Step 5 emit CANCEL ACK."""
    w = _make_p_worker()
    w._explicit_ucx_progress = False
    w._cuda_device_id = 0
    w._ordered_local_layers = lambda: ["layer0"]
    w._pp_local_layer_range = lambda: (0, 1)
    w._host_staging_producer = False
    w._stock_pop_done_transfers_supports_kind = False
    monkeypatch.setattr(push_worker, "current_platform", Mock())

    sent_cancels: list[tuple[str, str, int]] = []
    w._emit_cancel_ack_notif = lambda r, e, k: sent_cancels.append((r, e, k))

    class _DoneWrapper:
        def get_new_notifs(self):
            return {}

        def check_xfer_state(self, handle):
            return "DONE"

        def get_xfer_telemetry(self, handle):
            return SimpleNamespace(xferDuration=10, totalBytes=64)

        def release_xfer_handle(self, handle):
            return None

    w.nixl_wrapper = _DoneWrapper()
    w.xfer_stats.record_transfer = lambda *args, **kwargs: None
    w._drain_single_owner_inboxes = lambda: None
    # Simulate Step 4b NOT running before Step 5 (main thread armed chunk 1 between Step 4b and Step 5).
    w._activate_pending_chunks = lambda: None
    w._drain_chunk_inbox = lambda: None
    w._progress_remote_sessions = lambda now: None
    w._has_draining_or_stuck_sessions = lambda: False

    p_req_id = "cmpl-raceproc-1111aaaa"
    d_req_id = "cmpl-raceproc-2222bbbb"
    w._reqs_to_send[p_req_id] = 1e9
    w._sending_transfers[p_req_id] = [501]
    w._inflight_send_targets[p_req_id] = ("eng-d0", d_req_id, [0, 1])
    w._chunk_registrations[p_req_id] = _sample_push_reg(d_req_id)

    cancel_reg = _sample_push_reg(d_req_id, notify_release_only=True)
    cancel_reg["cancel_active_recv"] = True
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg))

    # _clear_aborted_chunk_pending_state must evict cached _chunk_registrations immediately.
    assert p_req_id in w._cancel_ack_inflight_sends
    assert p_req_id not in w._chunk_registrations

    # Main thread concurrently arms chunk 1 before h0 drains: must NOT commit into _chunk_plans,
    # and re-opening _chunk_open must NOT suppress h0 completion in _pop_done_transfers.
    cm1 = ChunkPushReqMeta(
        local_block_ids=((3, 4),),
        decode_engine_id="eng-d0",
        prefill_tokens=256,
        block_offsets=(2,),
        chunk_index=1,
        is_last_chunk=True,
    )
    w._arm_one_chunk_request(p_req_id, cm1)
    assert (p_req_id, 1) not in w._chunk_plans
    assert (p_req_id, 1) not in w._chunk_pending
    assert p_req_id not in w._chunk_open

    thread = threading.Thread(target=w._push_writer_loop, daemon=True)
    thread.start()
    try:
        w._push_writer_wake.set()
        waiter = threading.Event()
        for _ in range(200):
            if (
                sent_cancels
                and p_req_id not in w._cancel_ack_inflight_sends
                and not w._writer_done_sending.empty()
            ):
                break
            waiter.wait(0.01)
        assert sent_cancels == [(d_req_id, "eng-d0", 0), (d_req_id, "eng-d0", 1)]
        assert p_req_id not in w._cancel_ack_inflight_sends
        assert not w._chunk_open
        assert not w._chunk_pending
        res = w.get_transfer_results()
        assert res.finished_sending == {p_req_id}
    finally:
        w._push_writer_stop.set()
        w._push_writer_wake.set()
        thread.join(timeout=2)
        assert not thread.is_alive()

    # Also verify _aborted_inflight_sends bypasses premature_done suppression in _pop_done_transfers.
    w2 = _make_p_worker()
    w2._stock_pop_done_transfers_supports_kind = False
    w2.nixl_wrapper = _DoneWrapper()
    w2.xfer_stats.record_transfer = lambda *args, **kwargs: None
    abort_rid = "cmpl-abortopen-3333cccc"
    w2._sending_transfers[abort_rid] = [601]
    w2._chunk_open.add(abort_rid)
    w2._aborted_inflight_sends.add(abort_rid)
    done_ids, failed_ids = w2._pop_done_transfers(w2._sending_transfers)
    assert done_ids == {abort_rid}
    assert failed_ids == set()


def test_ok_quorum_clears_recv_cancel_bitsets_and_canonicalizes_chatcmpl_key():
    """OK quorum settlement must pop _recv_cancel_bitsets and share canonical recv: keys."""
    dw = _make_d_worker()

    def _pop_empty_recvs(transfers):
        done = {k for k, v in list(transfers.items()) if not v}
        for k in done:
            transfers.pop(k, None)
        return done, set()

    dw._pop_done_transfers = _pop_empty_recvs
    first_id = "chatcmpl-okcancel-11112222"
    dw._recving_metadata[first_id] = SimpleNamespace(
        local_block_ids=((1, 2),), remote=None
    )
    dw._recv_meta_index.add(first_id)

    # PP=2: rank 0 sends OK (with chatcmpl- prefix) then CANCEL (without chatcmpl- prefix).
    dw._pending_completion_notifs.put(f"{first_id}:2:2@0,0,OK".encode())
    dw._pending_completion_notifs.put(b"okcancel-11112222:2:2@0,0,CANCEL")
    res_mid = dw.get_transfer_results()
    assert res_mid.finished_recving == set()
    assert dw._recv_notif_bitsets["recv:okcancel"] == {(0, 0)}
    assert dw._recv_cancel_bitsets["recv:okcancel"] == {(0, 0)}

    # Rank 1 finishes WRITE and sends OK (without chatcmpl-) -> reaches OK quorum (2/2).
    dw._pending_completion_notifs.put(b"okcancel-11112222:2:2@1,0,OK")
    res_ok = dw.get_transfer_results()
    assert res_ok.finished_recving == {first_id}
    assert res_ok.failed_recving == set()
    assert "recv:okcancel" not in dw._recv_notif_bitsets
    assert "recv:okcancel" not in dw._recv_cancel_bitsets

    # Late CANCEL from rank 1 is ignored via _settled_recv_bases without re-populating bitsets.
    dw._pending_completion_notifs.put(b"okcancel-11112222:2:2@1,0,CANCEL")
    res_late = dw.get_transfer_results()
    assert res_late.finished_recving == set()
    assert "recv:okcancel" not in dw._recv_cancel_bitsets

    # Retried request with same base ID must require full 2/2 CANCEL quorum (not 1/2).
    retry_id = "chatcmpl-okcancel-33334444"
    dw._recving_metadata[retry_id] = SimpleNamespace(
        local_block_ids=((3, 4),), remote=None
    )
    dw._recv_meta_index.add(retry_id)
    dw._pending_completion_notifs.put(f"{retry_id}:2:2@1,0,CANCEL".encode())
    res_retry_half = dw.get_transfer_results()
    assert res_retry_half.finished_recving == set()
    assert dw._recv_cancel_bitsets["recv:okcancel"] == {(1, 0)}

    dw._pending_completion_notifs.put(b"okcancel-33334444:2:2@0,0,CANCEL")
    res_retry_done = dw.get_transfer_results()
    assert res_retry_done.finished_recving == {retry_id}
    assert res_retry_done.failed_recving == {retry_id}
    assert "recv:okcancel" not in dw._recv_cancel_bitsets

    # Disconnect/abort cleanup in base_worker must also clean canonical recv: key for chatcmpl-.
    third_id = "chatcmpl-okcancel-55556666"
    dw._recving_metadata[third_id] = SimpleNamespace(
        local_block_ids=((5, 6),), remote=None
    )
    dw._recv_meta_index.add(third_id)
    dw._aborted_recv_reqs.add(third_id)
    dw._recv_notif_bitsets["recv:okcancel"].add((0, 0))
    dw._recv_cancel_bitsets["recv:okcancel"].add((0, 0))
    dw._failed_recv_reqs.put(third_id)
    res_abort = dw.get_transfer_results()
    assert res_abort.finished_recving == {third_id}
    assert res_abort.failed_recving == {third_id}
    assert "recv:okcancel" not in dw._recv_notif_bitsets
    assert "recv:okcancel" not in dw._recv_cancel_bitsets
