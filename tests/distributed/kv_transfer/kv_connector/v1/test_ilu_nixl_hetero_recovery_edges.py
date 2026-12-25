# SPDX-License-Identifier: Apache-2.0
"""Heterogeneous DSv4.1 P->D reliable registration writer sets."""

from __future__ import annotations

import queue
import time
from types import SimpleNamespace

import msgspec
import pytest

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
    Dsv41Layout,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    decode_push_reg_wire,
    format_push_notif,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    recovery,
)

P_SPLIT = "2,3,3,3,3,2,3,21"


@pytest.fixture(autouse=True)
def _shutdown_recoveries_and_stub_relay(monkeypatch):
    """#109311: guarantee RegistrationRecovery.shutdown() and block real relay dials."""
    created: list[recovery.RegistrationRecovery] = []
    orig_init = recovery.RegistrationRecovery.__init__

    def _tracked_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(recovery.RegistrationRecovery, "__init__", _tracked_init)
    monkeypatch.setattr(
        recovery.RegistrationRecovery,
        "_queue_relay",
        lambda self, *args, **kwargs: None,
    )
    try:
        yield created
    finally:
        for rec in created:
            rec.shutdown()


def _layout() -> Dsv41Layout:
    return Dsv41Layout(
        num_hidden_layers=40,
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        compress_ratios=tuple([0, 0] + [2] * 18 + [1] * 20),
        swa_bounded_replay=True,
        producer_layer_end=20,
    )


class _FakeWorker:
    def __init__(self, *, pp_rank=0, pp_split="2,38", tp_rank=0, world_size=1):
        self.engine_id = "eng-d0"
        self.world_size = world_size
        self.tp_rank = tp_rank
        self.pp_rank = pp_rank
        self.pp_split = pp_split
        self.pp_world_size = len(pp_split.split(","))
        self.dsv41_layout = _layout()
        self._remote_pp_split_by_engine = {}
        self._remote_kv_layer_end_by_engine = {"eng-p0": 21}
        self.kv_transfer_config = SimpleNamespace(
            get_from_extra_config=lambda key, default=None: {
                "push_registration_max_retries": 2,
                "push_registration_retry_interval_s": 1.0,
            }.get(key, default)
        )
        self._failed_recv_reqs = queue.Queue()
        self.sent = []
        self.completed = []
        self.nixl_wrapper = SimpleNamespace(
            send_notif=lambda agent, notif_msg: self.sent.append((agent, notif_msg))
        )
        self.xfer_stats = SimpleNamespace(record_failed_notification=lambda: None)
        self._push_reg_retried_reqs = set()
        self._remote_sessions = {}
        self._recving_metadata = {}
        self._push_writer_wake = SimpleNamespace(set=lambda: None)
        self._max_lease_duration = 480.0
        self._push_registration_timeout = 480.0

    def _session_accepts_work(self, engine_id):
        return True

    def _push_obs_stats(self):
        return SimpleNamespace(
            registration_acks=0,
            registration_retries=0,
            registration_relays=0,
            registration_cancels=0,
            duplicate_notifs_ignored=0,
        )

    def _complete_d_recv_notif(self, rid):
        self.completed.append(rid)

    def _aborted_tombstone_ttl(self):
        return 480.0


def _data(*, req_id, decode_tp_size, remote_tp_size, remote_pp_split, decode_pp_split):
    return {
        "request_id": req_id,
        "decode_engine_id": "eng-d0",
        "decode_host": "127.0.0.1",
        "decode_port": 6610,
        "decode_tp_size": decode_tp_size,
        "decode_pp_size": len(decode_pp_split.split(",")),
        "decode_pp_split": decode_pp_split,
        "local_block_ids": ((10, 11),),
        "remote_engine_id": "eng-p0",
        "remote_host": "127.0.0.1",
        "remote_port": 6600,
        "remote_tp_size": remote_tp_size,
        "remote_pp_size": len(remote_pp_split.split(",")),
        "remote_pp_split": remote_pp_split,
        "allocation_epoch": "a" * 32,
        "reg_epoch": "a" * 32,
        "reg_seq": 1,
    }


def _rec_with_peers(worker, n_peers):
    rec = recovery.RegistrationRecovery(worker)
    rec.peers["eng-p0"] = {rank: True for rank in range(n_peers)}
    rec.peer_writers["eng-p0"] = set(range(n_peers))
    return rec


def _activate(rec, data):
    rid = data["request_id"]
    rec.activate(rid, data["allocation_epoch"], time.perf_counter() + 480.0)
    worker = rec.w
    worker._recving_metadata[rid] = SimpleNamespace(
        remote=SimpleNamespace(engine_id="eng-p0", request_id=rid)
    )


def test_exact_writers_drop_source_free_peers_and_complete_all_expected_once():
    worker = _FakeWorker(pp_rank=1, pp_split="2,38")
    rec = _rec_with_peers(worker, 8)
    data = _data(
        req_id="req-expected",
        decode_tp_size=1,
        remote_tp_size=1,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(8)}
    assert rec.start(data, targets, {0, 1, 2, 3, 4, 5, 6, 7})
    state = rec.pending["req-expected"]
    assert state.writers == {1, 3, 5, 7}
    assert state.expected_writers == frozenset({1, 3, 5, 7})
    assert state.send_ranks == set(range(8))

    parsed = SimpleNamespace(status="OK", tp_size=1, pp_producers=4)
    rec._consume_result(state, 0, parsed)
    assert not state.settled
    assert 0 not in state.completed
    for rank in (1, 3, 5):
        rec._consume_result(state, rank, parsed)
        assert not state.settled
    rec._consume_result(state, 7, parsed)
    assert state.settled
    assert state.completed == {1, 3, 5, 7}


def test_exact_writers_handle_decode_tp_larger_than_prefill_tp():
    worker = _FakeWorker(pp_rank=1, pp_split="2,38", tp_rank=0, world_size=4)
    rec = _rec_with_peers(worker, 16)
    data = _data(
        req_id="req-dtp4",
        decode_tp_size=4,
        remote_tp_size=2,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(16)}
    assert rec.start(data, targets, set(targets))
    state = rec.pending["req-dtp4"]
    assert state.writers == {2, 6, 10, 14}
    assert state.expected_writers == frozenset({2, 6, 10, 14})


def test_source_free_decode_slice_completes_without_waiting_for_prefill():
    worker = _FakeWorker(pp_rank=0, pp_split="2,38")
    rec = _rec_with_peers(worker, 8)
    data = _data(
        req_id="req-empty",
        decode_tp_size=1,
        remote_tp_size=1,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(8)}
    assert rec.start(data, targets, {0})
    state = rec.pending["req-empty"]
    assert state.writers == set()
    assert state.expected_writers == frozenset()
    assert worker.sent == []
    rec.deliver_terminals()
    assert worker.completed == ["req-empty"]
    rec.finished("req-empty", False)
    assert "req-empty" not in rec.pending
    assert rec._legacy_inflight == 0


def test_empty_handshake_does_not_release_unreserved_legacy_capacity():
    worker = _FakeWorker(pp_rank=0, pp_split="2,38")
    rec = _rec_with_peers(worker, 0)
    data = _data(
        req_id="req-empty-no-handshake",
        decode_tp_size=1,
        remote_tp_size=1,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    assert rec.start(data, {}, set())
    rec.deliver_terminals()
    assert worker.completed == [data["request_id"]]
    rec.finished(data["request_id"], False)
    assert rec._legacy_inflight == 0
    assert not worker.sent


def test_non_divisible_tp_fails_registration_explicitly():
    worker = _FakeWorker(pp_rank=1, pp_split="2,38", tp_rank=0, world_size=3)
    rec = _rec_with_peers(worker, 8)
    data = _data(
        req_id="req-bad-tp",
        decode_tp_size=3,
        remote_tp_size=2,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(8)}
    assert rec.start(data, targets, {0})
    assert worker._failed_recv_reqs.get_nowait() == "req-bad-tp"
    assert "req-bad-tp" not in rec.pending


def test_epoch_tagged_result_completes_decode_follower_without_own_registration():
    worker = _FakeWorker(pp_rank=1, pp_split="2,38", tp_rank=1, world_size=4)
    rec = _rec_with_peers(worker, 16)
    data = _data(
        req_id="req-follower",
        decode_tp_size=4,
        remote_tp_size=2,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(16)}
    assert rec.start(data, targets, set())
    state = rec.pending["req-follower"]
    assert state.reliable is False
    assert state.expected_writers == frozenset({2, 6, 10, 14})
    assert not worker.sent
    for rank in sorted(state.expected_writers):
        src_pp, src_tp = divmod(rank, 2)
        body = format_push_notif(
            "req-follower", 2, 4, src_pp=src_pp, src_tp=src_tp, status="OK"
        )
        notif = recovery.REG_RESULT + msgspec.msgpack.encode(
            (data["reg_epoch"], "eng-p0", body)
        )
        rec.consume(notif, f"agent{rank}")
    assert state.settled
    rec.deliver_terminals()
    assert worker.completed == ["req-follower"]


def _tagged_result(
    data, req_id, src_pp, src_tp, *, status="OK", tp_size=2, pp_producers=4
):
    body = format_push_notif(
        req_id, tp_size, pp_producers, src_pp=src_pp, src_tp=src_tp, status=status
    )
    return recovery.REG_RESULT + msgspec.msgpack.encode(
        (data["reg_epoch"], "eng-p0", body)
    )


def test_wrong_coord_and_late_duplicate_tagged_results_are_ignored():
    worker = _FakeWorker(pp_rank=1, pp_split="2,38", tp_rank=1, world_size=4)
    rec = _rec_with_peers(worker, 16)
    data = _data(
        req_id="req-dupes",
        decode_tp_size=4,
        remote_tp_size=2,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(16)}
    assert rec.start(data, targets, set())
    state = rec.pending["req-dupes"]

    rec.consume(_tagged_result(data, "req-dupes", 0, 0), "agent0")
    assert not state.settled
    assert not state.completed

    for rank in sorted(state.expected_writers):
        src_pp, src_tp = divmod(rank, 2)
        notif = _tagged_result(data, "req-dupes", src_pp, src_tp)
        rec.consume(notif, f"agent{rank}")
        rec.consume(notif, f"agent{rank}")
    assert state.settled
    rec.deliver_terminals()
    assert worker.completed == ["req-dupes"]

    rec.consume(_tagged_result(data, "req-dupes", 1, 0), "agent2")
    rec.deliver_terminals()
    assert worker.completed == ["req-dupes"]


def test_exact_writer_cancel_quorum_fails_follower_only_after_all_writers():
    worker = _FakeWorker(pp_rank=1, pp_split="2,38", tp_rank=1, world_size=4)
    rec = _rec_with_peers(worker, 16)
    data = _data(
        req_id="req-cancel",
        decode_tp_size=4,
        remote_tp_size=2,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(16)}
    assert rec.start(data, targets, set())
    state = rec.pending["req-cancel"]
    writers = sorted(state.expected_writers)
    for rank in writers[:-1]:
        src_pp, src_tp = divmod(rank, 2)
        rec.consume(
            _tagged_result(data, "req-cancel", src_pp, src_tp, status="CANCEL"),
            f"agent{rank}",
        )
    assert state.cancelling
    assert not state.settled
    assert worker._failed_recv_reqs.empty()
    rank = writers[-1]
    src_pp, src_tp = divmod(rank, 2)
    rec.consume(
        _tagged_result(data, "req-cancel", src_pp, src_tp, status="CANCEL"),
        f"agent{rank}",
    )
    assert state.settled
    rec.deliver_terminals()
    assert worker._failed_recv_reqs.get_nowait() == "req-cancel"
    rec.consume(
        _tagged_result(data, "req-cancel", src_pp, src_tp, status="CANCEL"),
        f"agent{rank}",
    )
    rec.deliver_terminals()
    assert worker._failed_recv_reqs.empty()


def test_pp_topology_mismatch_cancels_expected_writer_registration():
    worker = _FakeWorker(pp_rank=1, pp_split="2,38")
    rec = _rec_with_peers(worker, 8)
    data = _data(
        req_id="req-mismatch",
        decode_tp_size=1,
        remote_tp_size=1,
        remote_pp_split=P_SPLIT,
        decode_pp_split="2,38",
    )
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(8)}
    assert rec.start(data, targets, {0})
    state = rec.pending["req-mismatch"]
    parsed = SimpleNamespace(status="OK", tp_size=1, pp_producers=3)
    rec._consume_result(state, 1, parsed)
    assert state.cancelling


def test_push_only_hetero_tp_disconnect_recovery_and_retry_gate():
    """Push-retry-only (no Store) heterogeneous TP (P TP1 -> D TP2, PP1) control."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_scheduler import (
        IluNixlPushConnectorScheduler,
    )

    def _sched(*, retries: int, d_tp: int = 2, d_pp: int = 1):
        s = IluNixlPushConnectorScheduler.__new__(IluNixlPushConnectorScheduler)
        s._reg_retries = retries
        s._pp_split = "40"
        s.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=d_tp,
                pipeline_parallel_size=d_pp,
            ),
            kv_transfer_config=SimpleNamespace(
                kv_role="kv_consumer",
                kv_connector_extra_config={},
            ),
        )
        return s

    pending_ok = {
        "decode_tp_size": 2,
        "remote_tp_size": 1,
        "decode_pp_size": 1,
        "remote_pp_size": 1,
        "decode_pp_split": "40",
        "remote_pp_split": "40",
    }
    pending_bad_ratio = dict(pending_ok, remote_tp_size=3)

    # retries=0 disables epoch sequencing even on compatible heterogeneous TP
    assert not _sched(retries=0)._can_sequence_registration(pending_ok)
    # retries=1 enables epoch sequencing on compatible P TP1 -> D TP2 (no Store)
    assert _sched(retries=1)._can_sequence_registration(pending_ok)
    # non-divisible ratio P TP3 -> D TP2 is rejected
    assert not _sched(retries=1)._can_sequence_registration(pending_bad_ratio)

    # Full Push-only disconnect/cancel + recovery on P TP1 -> D TP2 (PP1)
    worker = _FakeWorker(pp_rank=0, pp_split="40", tp_rank=1, world_size=2)
    worker.dsv41_layout = None
    worker._remote_kv_layer_end_by_engine = {}
    rec = _rec_with_peers(worker, 1)
    data = _data(
        req_id="req-push-only-tp1-to-tp2",
        decode_tp_size=2,
        remote_tp_size=1,
        remote_pp_split="40",
        decode_pp_split="40",
    )
    _activate(rec, data)
    assert rec.start(data, {0: "agent0"}, set())
    state = rec.pending["req-push-only-tp1-to-tp2"]

    # Simulate peer disconnect / cancel notification -> request fails cleanly without hang
    rec.consume(
        _tagged_result(
            data,
            "req-push-only-tp1-to-tp2",
            0,
            0,
            status="CANCEL",
            tp_size=1,
            pp_producers=1,
        ),
        "agent0",
    )
    assert state.settled
    rec.deliver_terminals()
    assert worker._failed_recv_reqs.get_nowait() == "req-push-only-tp1-to-tp2"

    # Reconnected peer recovers on next sequenced request and completes normally
    data2 = _data(
        req_id="req-push-only-tp1-to-tp2-ok",
        decode_tp_size=2,
        remote_tp_size=1,
        remote_pp_split="40",
        decode_pp_split="40",
    )
    _activate(rec, data2)
    assert rec.start(data2, {0: "agent0"}, set())
    rec.consume(
        _tagged_result(
            data2,
            "req-push-only-tp1-to-tp2-ok",
            0,
            0,
            status="OK",
            tp_size=1,
            pp_producers=1,
        ),
        "agent0",
    )
    rec.deliver_terminals()
    assert worker.completed == ["req-push-only-tp1-to-tp2-ok"]


@pytest.mark.parametrize(
    "pp_rank,decode_pp_split",
    [
        (0, "40"),
        (1, "2,38"),
    ],
)
def test_follower_err_initiates_cancel_quorum_both_timings(pp_rank, decode_pp_split):
    """P1 #107428/#107444: D TP>P TP follower ERR must not prematurely fail or leak KV."""
    p_split = "20,20"
    # Timing A: early ERR from writer 0 while writer 1 is still writing.
    worker = _FakeWorker(
        pp_rank=pp_rank, pp_split=decode_pp_split, tp_rank=1, world_size=4
    )
    rec = _rec_with_peers(worker, 4)
    data = _data(
        req_id=f"req-follower-early-err-pp{pp_rank}",
        decode_tp_size=4,
        remote_tp_size=2,
        remote_pp_split=p_split,
        decode_pp_split=decode_pp_split,
    )
    data["producer_request_id"] = f"p-{data['request_id']}"
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(4)}
    assert rec.start(data, targets, set())
    state = rec.pending[data["request_id"]]
    writers = sorted(state.writers)
    assert len(writers) == 2
    assert state.tagged_results is True
    assert state.reliable is False
    assert state.send_ranks == set()

    first_pp, first_tp = divmod(writers[0], 2)
    rec.consume(
        _tagged_result(
            data,
            data["request_id"],
            first_pp,
            first_tp,
            status="ERR",
            tp_size=2,
            pp_producers=2,
        ),
        f"agent{writers[0]}",
    )
    # Must enter cancelling and send sequenced cancel_active_recv to ALL writers,
    # without prematurely queuing terminal failure before CANCEL quorum.
    assert state.cancelling is True
    assert state.settled is False
    rec.deliver_terminals()
    assert worker._failed_recv_reqs.empty()
    sent_agents = {agent for agent, _ in worker.sent}
    assert sent_agents == {f"agent{r}" for r in writers}
    for _agent, wire in worker.sent:
        assert wire.startswith(recovery.PUSH_REG_NOTIF_PREFIX)
        decoded = decode_push_reg_wire(wire[len(recovery.PUSH_REG_NOTIF_PREFIX) :])
        assert decoded["cancel_active_recv"] is True
        assert decoded["notify_release_only"] is True
        assert decoded["reg_epoch"] == data["reg_epoch"]
        assert decoded["reg_seq"] == data["reg_seq"]
        assert decoded["producer_request_id"] == data["producer_request_id"]

    # Detach via finished(failed=True) and simulate first writer CANCEL only:
    # KV must stay isolated even if drain_deadline expires before writer 1 drains.
    rec.finished(data["request_id"], failed=True)
    assert rec.safety.get_nowait() == (data["request_id"], data["reg_epoch"], False)
    rec.consume(
        _tagged_result(
            data,
            data["request_id"],
            first_pp,
            first_tp,
            status="CANCEL",
            tp_size=2,
            pp_producers=2,
        ),
        f"agent{writers[0]}",
    )
    assert state.settled is False
    assert rec.safety.empty()
    state.drain_deadline = time.perf_counter() - 1.0
    rec._tick(time.perf_counter())
    assert state.settled is False
    assert rec.safety.empty()

    # Final writer CANCEL arrives -> safety releases blocks ONCE.
    second_pp, second_tp = divmod(writers[1], 2)
    second_cancel = _tagged_result(
        data,
        data["request_id"],
        second_pp,
        second_tp,
        status="CANCEL",
        tp_size=2,
        pp_producers=2,
    )
    rec.consume(second_cancel, f"agent{writers[1]}")
    assert state.settled is True
    assert rec.safety.get_nowait() == (data["request_id"], data["reg_epoch"], True)
    # Duplicate CANCEL must not trigger a second release.
    rec.consume(second_cancel, f"agent{writers[1]}")
    assert rec.safety.empty()

    # Timing B: leader already settled OK, only follower receives ERR.
    leader_worker = _FakeWorker(
        pp_rank=pp_rank, pp_split=decode_pp_split, tp_rank=0, world_size=4
    )
    leader_rec = _rec_with_peers(leader_worker, 4)
    follower_worker = _FakeWorker(
        pp_rank=pp_rank, pp_split=decode_pp_split, tp_rank=1, world_size=4
    )
    follower_rec = _rec_with_peers(follower_worker, 4)
    data_b = _data(
        req_id=f"req-leader-ok-follower-err-pp{pp_rank}",
        decode_tp_size=4,
        remote_tp_size=2,
        remote_pp_split=p_split,
        decode_pp_split=decode_pp_split,
    )
    data_b["producer_request_id"] = f"p-{data_b['request_id']}"
    _activate(leader_rec, data_b)
    _activate(follower_rec, data_b)
    assert leader_rec.start(data_b, targets, set(targets))
    assert follower_rec.start(data_b, targets, set())
    leader_state = leader_rec.pending[data_b["request_id"]]
    follower_state = follower_rec.pending[data_b["request_id"]]
    leader_worker.sent.clear()
    # Leader settles OK from all its writers.
    for rank in sorted(leader_state.writers):
        spp, stp = divmod(rank, 2)
        leader_rec.consume(
            _tagged_result(
                data_b,
                data_b["request_id"],
                spp,
                stp,
                status="OK",
                tp_size=2,
                pp_producers=2,
            ),
            f"agent{rank}",
        )
    assert leader_state.settled is True
    # Late ERR to leader is ignored (leader sends 0 cancels).
    leader_rec.consume(
        _tagged_result(
            data_b,
            data_b["request_id"],
            first_pp,
            first_tp,
            status="ERR",
            tp_size=2,
            pp_producers=2,
        ),
        f"agent{writers[0]}",
    )
    assert leader_worker.sent == []

    # Follower receives ERR -> follower itself sends cancel_active_recv to ALL writers,
    # settles only after all writers ACK CANCEL, and fails cleanly once.
    follower_rec.consume(
        _tagged_result(
            data_b,
            data_b["request_id"],
            first_pp,
            first_tp,
            status="ERR",
            tp_size=2,
            pp_producers=2,
        ),
        f"agent{writers[0]}",
    )
    assert follower_state.cancelling is True
    assert {agent for agent, _ in follower_worker.sent} == {
        f"agent{r}" for r in sorted(follower_state.writers)
    }
    for rank in sorted(follower_state.writers):
        spp, stp = divmod(rank, 2)
        follower_rec.consume(
            _tagged_result(
                data_b,
                data_b["request_id"],
                spp,
                stp,
                status="CANCEL",
                tp_size=2,
                pp_producers=2,
            ),
            f"agent{rank}",
        )
    assert follower_state.settled is True
    follower_rec.deliver_terminals()
    assert follower_worker._failed_recv_reqs.get_nowait() == data_b["request_id"]
    assert follower_worker._failed_recv_reqs.empty()


def test_hetero_pp_write_failure_broadcasts_err_to_all_paired_ranks():
    """P1 #107428: hetero PP WRITE failure notifies all paired active remote keys."""
    import threading

    import numpy as np

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorker,
    )

    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker._sending_transfers_lock = threading.Lock()
    worker._send_failures = set()
    worker._remote_agents = {"eng-d0": {0: "d0", 1: "d1", 2: "d2", 3: "d3"}}
    worker._inactive_remote_keys = {"eng-d0": {2, 3}}
    worker._is_predictable_empty_producer = lambda: True
    worker._log_failure = lambda **kwargs: None
    worker._handle_failed_transfer = lambda req_id, handle: True
    worker._producer_epoch = lambda req_id: "e" * 32
    emitted: list[tuple[str, str, str, int]] = []
    worker._emit_registration_error = lambda rid, rrid, eid, rk: emitted.append(
        (rid, rrid, eid, rk)
    )
    worker._wire_plan = None
    worker._physical_blocks_per_logical_kv_block = 1
    worker._uses_region_mapped_xfer = lambda eid: True
    worker.transfer_topo = SimpleNamespace(
        block_size=64,
        get_engine_info=lambda eid: SimpleNamespace(
            remote_block_size=64,
            remote_physical_blocks_per_logical=1,
        ),
    )
    worker.nixl_wrapper = SimpleNamespace(
        make_prepped_xfer=lambda *a, **kw: (_ for _ in ()).throw(
            RuntimeError("transient submit error")
        )
    )
    bucket = SimpleNamespace(
        local_group_idx=0,
        remote_group_idx=0,
        is_ssm=False,
        local_page_ratio=1,
        compute_desc_pair=lambda l_ids, r_ids: (
            np.array([1], dtype=np.int64),
            np.array([2], dtype=np.int64),
        ),
    )
    compiled = SimpleNamespace(
        mode="pairings",
        buckets=(bucket,),
    )
    worker._get_or_compile_xfer_plan = lambda eid, rkey, ratio: compiled
    worker._make_pp_aware_notif_id = lambda *a, **kw: b"notif"

    read_spec = SimpleNamespace(
        remote_rank=1,
        local_block_ids=[[1]],
        remote_block_ids=[[1]],
    )
    handle = worker._xfer_blocks(
        read_spec,
        "eng-d0",
        "p-req-1",
        "d-req-1",
        100,
        200,
    )
    assert handle is None
    assert "p-req-1" in worker._send_failures
    # Both active paired ranks (0 leader + 1 follower) receive ERR; inactive (2, 3) do not.
    assert emitted == [
        ("p-req-1", "d-req-1", "eng-d0", 0),
        ("p-req-1", "d-req-1", "eng-d0", 1),
    ]


def test_partial_pp_leader_err_cancels_all_writers_and_retries_missing():
    """Partial PP-leader (send_ranks subset of writers) cancels & retries every writer."""
    worker = _FakeWorker(pp_rank=1, pp_split="2,38", tp_rank=0, world_size=4)
    rec = _rec_with_peers(worker, 4)
    data = _data(
        req_id="req-partial-pp-leader-err",
        decode_tp_size=4,
        remote_tp_size=2,
        remote_pp_split="20,20",
        decode_pp_split="2,38",
    )
    data["producer_request_id"] = "p-req-partial-pp-leader-err"
    _activate(rec, data)
    targets = {rank: f"agent{rank}" for rank in range(4)}
    # Real handshake.py on d_pp1 tp_rank=0: PP-leader for p_pp1 (rank 2) only,
    # PP-follower for p_pp0 (rank 0) -> send_ranks={2}, writers={0, 2}.
    assert rec.start(data, targets, {2})
    state = rec.pending[data["request_id"]]
    assert state.writers == {0, 2}
    assert state.send_ranks == {2}
    assert state.tagged_results is True
    worker.sent.clear()

    # p_pp1 (rank 2) sends ERR after p_pp0 already finished d_pp0.
    rec.consume(
        _tagged_result(
            data,
            data["request_id"],
            1,
            0,
            status="ERR",
            tp_size=2,
            pp_producers=2,
        ),
        "agent2",
    )
    assert state.cancelling is True
    assert {agent for agent, _ in worker.sent} == {"agent0", "agent2"}

    # Only rank 2 replies CANCEL; _tick() must retransmit cancel_active_recv to missing rank 0.
    worker.sent.clear()
    rec.consume(
        _tagged_result(
            data,
            data["request_id"],
            1,
            0,
            status="CANCEL",
            tp_size=2,
            pp_producers=2,
        ),
        "agent2",
    )
    assert state.settled is False
    rec._tick(state.next_send + 0.01)
    assert [agent for agent, _ in worker.sent] == ["agent0"]

    # Once rank 0 replies CANCEL, registration settles and reports terminal failure once.
    rec.consume(
        _tagged_result(
            data,
            data["request_id"],
            0,
            0,
            status="CANCEL",
            tp_size=2,
            pp_producers=2,
        ),
        "agent0",
    )
    assert state.settled is True
    rec.deliver_terminals()
    assert worker._failed_recv_reqs.get_nowait() == data["request_id"]
    assert worker._failed_recv_reqs.empty()


def _make_cold_start_follower(req_id: str):
    worker = _FakeWorker(pp_rank=1, pp_split="2,38", tp_rank=1, world_size=4)
    worker._engine_generations = {}
    rec = _rec_with_peers(worker, 4)
    data = _data(
        req_id=req_id,
        decode_tp_size=4,
        remote_tp_size=2,
        remote_pp_split="20,20",
        decode_pp_split="2,38",
    )
    targets = {rank: f"agent{rank}" for rank in range(4)}
    return worker, rec, data, targets


def _install_session(worker, generation: int, *, state=None):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteEngineSession,
        RemoteSessionState,
    )

    sess_state = RemoteSessionState.ACTIVE if state is None else state
    worker._engine_generations["eng-p0"] = max(
        worker._engine_generations.get("eng-p0", 0), generation
    )
    worker._remote_sessions["eng-p0"] = RemoteEngineSession(
        engine_id="eng-p0",
        generation=generation,
        role="consumer",
        state=sess_state,
    )


def _activate_shared(rec, data):
    rid = data["request_id"]
    rec.w._recving_metadata[rid] = SimpleNamespace(
        remote=SimpleNamespace(engine_id="eng-p0", request_id=rid)
    )
    rec.activate(
        rid,
        data["allocation_epoch"],
        time.perf_counter() + 480.0,
        shared=True,
        engine_id="eng-p0",
    )


def test_cold_start_preactivation_timing_a_promotes_across_first_handshake():
    """P1 #107535: gen=0 -> consume(OK) -> activate(0) -> hs(1) -> start(1)."""
    rid = "req-cold-timing-a"
    worker, rec, data, targets = _make_cold_start_follower(rid)

    # First writer completes before follower calls activate() or first handshake.
    assert rec.consume(
        _tagged_result(data, rid, 0, 0, status="OK", tp_size=2, pp_producers=2),
        "agent0",
    )
    assert len(rec._preactivation) == 1

    # Follower activates while still at gen=0, then first handshake installs gen=1.
    _activate_shared(rec, data)
    assert not rec._preactivation
    _install_session(worker, 1)

    assert rec.start(data, targets, set())
    state = rec.pending[rid]
    assert state.generation == 1
    assert state.completed == {0}
    assert state.settled is False

    # Second writer completes -> follower settles and completes normally.
    assert rec.consume(
        _tagged_result(data, rid, 1, 0, status="OK", tp_size=2, pp_producers=2),
        "agent2",
    )
    assert state.settled is True
    assert state.completed == {0, 2}
    rec.deliver_terminals()
    assert worker.completed == [rid]


def test_cold_start_preactivation_timing_b_promotes_when_handshake_wins_activate():
    """P1 #107535: gen=0 -> consume(OK) -> hs(1) -> activate(1) -> start(1)."""
    rid = "req-cold-timing-b"
    worker, rec, data, targets = _make_cold_start_follower(rid)

    # First writer completes at gen=0 before concurrent handshake and activate().
    assert rec.consume(
        _tagged_result(data, rid, 0, 0, status="OK", tp_size=2, pp_producers=2),
        "agent0",
    )
    assert len(rec._preactivation) == 1

    # Concurrent first handshake bumps session to gen=1 before follower activate().
    _install_session(worker, 1)
    _activate_shared(rec, data)
    assert not rec._preactivation

    assert rec.start(data, targets, set())
    state = rec.pending[rid]
    assert state.generation == 1
    assert state.completed == {0}
    assert state.settled is False

    # Second writer completes -> follower settles and completes normally.
    assert rec.consume(
        _tagged_result(data, rid, 1, 0, status="OK", tp_size=2, pp_producers=2),
        "agent2",
    )
    assert state.settled is True
    assert state.completed == {0, 2}
    rec.deliver_terminals()
    assert worker.completed == [rid]


@pytest.mark.parametrize("activate_before_hs", [True, False])
def test_cold_start_preactivation_rejects_gen_0_to_2(activate_before_hs):
    """P1 #107535 negative: gen=0 preactivation result must be rejected at gen=2."""
    rid = f"req-reject-0-to-2-{int(activate_before_hs)}"
    worker, rec, data, targets = _make_cold_start_follower(rid)

    assert rec.consume(
        _tagged_result(data, rid, 0, 0, status="OK", tp_size=2, pp_producers=2),
        "agent0",
    )
    if activate_before_hs:
        _activate_shared(rec, data)
        _install_session(worker, 2)
    else:
        _install_session(worker, 2)
        _activate_shared(rec, data)

    assert rec.start(data, targets, set())
    state = rec.pending[rid]
    assert state.generation == 2
    assert state.completed == set()
    assert state.settled is False


def test_cold_start_preactivation_rejects_closed_historical_session():
    """P1 #107535 negative: gen=0 must be rejected when a prior session closed."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteSessionState,
    )

    # Case 1: prior session history recorded (_engine_generations[engine] >= 1)
    # with no active session in _remote_sessions (_generation == 0).
    rid1 = "req-reject-closed-history"
    worker1, rec1, data1, targets1 = _make_cold_start_follower(rid1)
    worker1._engine_generations["eng-p0"] = 1
    assert rec1.consume(
        _tagged_result(data1, rid1, 0, 0, status="OK", tp_size=2, pp_producers=2),
        "agent0",
    )
    assert not rec1._preactivation
    _activate_shared(rec1, data1)
    _install_session(worker1, 1)
    assert rec1.start(data1, targets1, set())
    assert rec1.pending[rid1].completed == set()

    # Case 2: gen=0 result captured before gen=1 closed; CLOSED gen=1 must not
    # accept a 0 -> 1 upgrade on either Timing A or Timing B.
    for activate_before_close in (True, False):
        rid2 = f"req-reject-closed-sess-{int(activate_before_close)}"
        worker2, rec2, data2, targets2 = _make_cold_start_follower(rid2)
        assert rec2.consume(
            _tagged_result(data2, rid2, 0, 0, status="OK", tp_size=2, pp_producers=2),
            "agent0",
        )
        if activate_before_close:
            _activate_shared(rec2, data2)
            _install_session(worker2, 1, state=RemoteSessionState.CLOSED)
        else:
            _install_session(worker2, 1, state=RemoteSessionState.CLOSED)
            _activate_shared(rec2, data2)
        assert rec2.start(data2, targets2, set())
        assert rec2.pending[rid2].completed == set()


def _make_xfer_for_req_worker(
    *,
    remote_ranks=(0, 1, 2),
    on_make_prepped=None,
    on_compute_desc_pair=None,
    on_send_notif=None,
    on_invalidate=None,
):
    import threading
    from collections import defaultdict

    import numpy as np

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorker,
    )

    worker = IluNixlPushConnectorWorker.__new__(IluNixlPushConnectorWorker)
    worker._sending_transfers_lock = threading.Lock()
    worker._sending_transfers = defaultdict(list)
    worker._send_failures = set()
    worker._inflight_send_engines = {}
    worker._inflight_send_targets = {}
    worker._remote_sessions = {}
    worker._session_lock = threading.Lock()
    worker._remote_agents = {"eng-d0": {r: f"d{r}" for r in remote_ranks}}
    worker._inactive_remote_keys = {}
    worker._is_predictable_empty_producer = lambda: False
    worker._empty_producer_rank = False
    worker._log_failure = lambda **kwargs: None
    worker._handle_failed_transfer = lambda req_id, handle: True
    worker._producer_epoch = lambda req_id: "e" * 32
    worker._wire_plan = None
    worker._physical_blocks_per_logical_kv_block = 1
    worker._uses_region_mapped_xfer = lambda eid: True
    worker._needs_split_local_xfer_handles = lambda ratio, plan: False
    worker._local_xfer_handle = lambda rbs: 100
    worker.dst_xfer_side_handles = {"eng-d0": {r: 200 + r for r in remote_ranks}}
    worker.use_mla = True
    worker.tp_rank = 0
    worker._group_spec_types = ()
    worker._mamba_hma_routes = {}
    worker.region_pairings = {"eng-d0": True}
    worker.tp_mappings = {
        "eng-d0": SimpleNamespace(
            source_ranks_per_group=[list(remote_ranks)],
            all_source_ranks=list(remote_ranks),
        )
    }
    worker.transfer_topo = SimpleNamespace(
        block_size=64,
        tp_ratio=lambda rtp: -len(remote_ranks),
        get_engine_info=lambda eid: SimpleNamespace(
            remote_tp_size=len(remote_ranks),
            remote_block_size=64,
            remote_physical_blocks_per_logical=1,
        ),
    )
    obs = SimpleNamespace(compiled_xfer_submissions=0)
    worker._push_obs_stats = lambda: obs
    worker.xfer_stats = SimpleNamespace(record_failed_notification=lambda: None)
    worker._report_source_write = lambda req_id, send_failed=False: None

    emitted: list[tuple[str, str, str, int]] = []
    worker._emit_registration_error = lambda rid, rrid, eid, rk: emitted.append(
        (rid, rrid, eid, rk)
    )
    notifs_sent: list[tuple[str, bytes]] = []
    if on_send_notif is None:
        on_send_notif = lambda agent, notif_msg: notifs_sent.append((agent, notif_msg))

    submitted_ranks: list[int] = []
    transferred_handles: list[int] = []

    def _make_prepped(op, lh, l_descs, rh, r_descs, notif_msg=b""):
        rkey = rh - 200
        submitted_ranks.append(rkey)
        if on_make_prepped is not None:
            return on_make_prepped(rkey)
        return 1000 + rkey

    worker.nixl_wrapper = SimpleNamespace(
        make_prepped_xfer=_make_prepped,
        transfer=lambda h: transferred_handles.append(h),
        send_notif=on_send_notif,
    )
    if on_invalidate is not None:
        worker._mark_remote_engine_invalidated = on_invalidate

    def _get_plan(eid, rkey, ratio):
        def _compute(l_ids, r_ids):
            if on_compute_desc_pair is not None:
                return on_compute_desc_pair(rkey, l_ids, r_ids)
            return (
                np.array([1], dtype=np.int64),
                np.array([2], dtype=np.int64),
            )

        bucket = SimpleNamespace(
            local_group_idx=0,
            remote_group_idx=0,
            is_ssm=False,
            local_page_ratio=1,
            compute_desc_pair=_compute,
        )
        return SimpleNamespace(mode="pairings", buckets=(bucket,))

    worker._get_or_compile_xfer_plan = _get_plan
    worker._make_pp_aware_notif_id = lambda rrid, eid, rk, epoch=None: (
        f"{rrid}:{rk}".encode()
    )

    meta = SimpleNamespace(
        local_block_ids=((1,),),
        local_physical_block_ids=((1,),),
        remote=SimpleNamespace(
            engine_id="eng-d0",
            request_id="d-req-1",
            block_ids=((2,),),
        ),
        remote_block_starts=None,
        chunk_block_offsets=None,
    )
    return worker, meta, submitted_ranks, transferred_handles, emitted, notifs_sent


def test_xfer_blocks_for_req_stops_after_first_rank_failure_and_broadcasts_err():
    """P2 #107536: failure on rank 0 broadcasts ERR and stops submitting ranks 1, 2."""

    def _fail_rank0(rkey):
        if rkey == 0:
            raise RuntimeError("transient submit error")
        return 1000 + rkey

    worker, meta, submitted, transferred, emitted, _ = _make_xfer_for_req_worker(
        remote_ranks=(0, 1, 2), on_make_prepped=_fail_rank0
    )
    worker._xfer_blocks_for_req("p-req-1", meta)

    assert submitted == [0]
    assert transferred == []
    assert "p-req-1" in worker._send_failures
    assert worker._sending_transfers.get("p-req-1", []) == []
    assert emitted == [
        ("p-req-1", "d-req-1", "eng-d0", 0),
        ("p-req-1", "d-req-1", "eng-d0", 1),
        ("p-req-1", "d-req-1", "eng-d0", 2),
    ]


def test_xfer_blocks_for_req_preserves_prior_handle_when_later_rank_fails():
    """P2 #107536: rank 0 handle0 is retained for reaping when rank 1 fails."""

    def _fail_rank1(rkey):
        if rkey == 1:
            raise RuntimeError("rank 1 submit error")
        return 1000 + rkey

    worker, meta, submitted, transferred, emitted, _ = _make_xfer_for_req_worker(
        remote_ranks=(0, 1, 2), on_make_prepped=_fail_rank1
    )
    worker._xfer_blocks_for_req("p-req-2", meta)

    assert submitted == [0, 1]
    assert transferred == [1000]
    assert "p-req-2" in worker._send_failures
    assert worker._sending_transfers["p-req-2"] == [1000]
    assert emitted == [
        ("p-req-2", "d-req-1", "eng-d0", 0),
        ("p-req-2", "d-req-1", "eng-d0", 1),
        ("p-req-2", "d-req-1", "eng-d0", 2),
    ]


def test_xfer_blocks_for_req_continues_when_rank_has_empty_descs():
    """P2 #107536: normal None return (not local_descs_list) does not abort loop."""
    import numpy as np

    def _empty_rank0(rkey, l_ids, r_ids):
        if rkey == 0:
            return None
        return (np.array([1], dtype=np.int64), np.array([2], dtype=np.int64))

    worker, meta, submitted, transferred, emitted, notifs = _make_xfer_for_req_worker(
        remote_ranks=(0, 1, 2), on_compute_desc_pair=_empty_rank0
    )
    worker._xfer_blocks_for_req("p-req-3", meta)

    assert submitted == [1, 2]
    assert transferred == [1001, 1002]
    assert "p-req-3" not in worker._send_failures
    assert worker._sending_transfers["p-req-3"] == [1001, 1002]
    assert emitted == []
    assert notifs == [("d0", b"d-req-1:0")]


def test_xfer_blocks_for_req_stops_when_session_no_longer_accepts_work():
    """P2 #107536: peer_invalid / session DRAINING halts further rank submissions."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteEngineSession,
        RemoteSessionState,
    )

    # Case 1: peer_invalid raises on rank 0 -> marks engine invalidated (DRAINING)
    # and stops before rank 1/2 without broadcasting ERR.
    invalidated: list[str] = []

    def _invalidate(eid):
        invalidated.append(eid)
        worker._remote_sessions[eid] = RemoteEngineSession(
            engine_id=eid,
            generation=1,
            role="producer",
            state=RemoteSessionState.DRAINING,
        )

    def _peer_invalid_rank0(rkey):
        if rkey == 0:
            raise RuntimeError("NIXL_ERR_NOT_FOUND remote agent missing")
        return 1000 + rkey

    worker, meta, submitted, transferred, emitted, _ = _make_xfer_for_req_worker(
        remote_ranks=(0, 1, 2),
        on_make_prepped=_peer_invalid_rank0,
        on_invalidate=_invalidate,
    )
    worker._xfer_blocks_for_req("p-req-4a", meta)

    assert submitted == [0]
    assert transferred == []
    assert invalidated == ["eng-d0"]
    assert worker._session_accepts_work("eng-d0") is False
    assert emitted == []

    # Case 2: concurrent disconnect flips session to DRAINING during rank 0
    # without setting _send_failures -> rank 0 handle0 retained, ranks 1/2 skipped.
    worker2, meta2, submitted2, transferred2, emitted2, _ = _make_xfer_for_req_worker(
        remote_ranks=(0, 1, 2)
    )

    def _transfer_and_drain(h):
        transferred2.append(h)
        worker2._remote_sessions["eng-d0"] = RemoteEngineSession(
            engine_id="eng-d0",
            generation=1,
            role="producer",
            state=RemoteSessionState.DRAINING,
        )

    worker2.nixl_wrapper.transfer = _transfer_and_drain
    worker2._xfer_blocks_for_req("p-req-4b", meta2)

    assert submitted2 == [0]
    assert transferred2 == [1000]
    assert "p-req-4b" not in worker2._send_failures
    assert worker2._sending_transfers["p-req-4b"] == [1000]
    assert emitted2 == []


def test_cold_start_preactivation_survives_concurrent_handshake_during_promotion(
    monkeypatch,
):
    """P1 TOCTOU: handshake 0 -> 1 landing right as _remember_early runs must not drop OK."""
    import threading

    rid = "req-cold-toctou"
    worker, rec, data, targets = _make_cold_start_follower(rid)
    worker._session_lock = threading.Lock()

    assert rec.consume(
        _tagged_result(data, rid, 0, 0, status="OK", tp_size=2, pp_producers=2),
        "agent0",
    )
    assert len(rec._preactivation) == 1

    orig_remember = rec._remember_early

    def _upgrade_then_remember(*args, **kwargs):
        # Simulate writer thread completing _acquire_session() (0 -> 1) right
        # after _promote_preactivation pops the entry and before _remember_early
        # takes its atomic _session_snapshot().
        with worker._session_lock:
            _install_session(worker, 1)
        return orig_remember(*args, **kwargs)

    monkeypatch.setattr(rec, "_remember_early", _upgrade_then_remember)
    _activate_shared(rec, data)
    assert not rec._preactivation

    assert rec.start(data, targets, set())
    state = rec.pending[rid]
    assert state.generation == 1
    assert state.completed == {0}
    assert rec.consume(
        _tagged_result(data, rid, 1, 0, status="OK", tp_size=2, pp_producers=2),
        "agent2",
    )
    assert state.settled is True
    rec.deliver_terminals()
    assert worker.completed == [rid]


@pytest.mark.parametrize("activate_before_hs", [True, False])
@pytest.mark.parametrize(
    ("session_kind", "expect_accepted"),
    [
        ("CONNECTING", True),
        ("DRAINING", False),
        ("STUCK", False),
        ("CLOSED", False),
        ("MOCK_DRAINING", False),
    ],
)
def test_cold_start_preactivation_session_state_gating(
    activate_before_hs, session_kind, expect_accepted
):
    """P1: 0 -> 1 accepts CONNECTING, rejects DRAINING/STUCK/CLOSED and mock draining."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteSessionState,
    )

    rid = f"req-state-{session_kind}-{int(activate_before_hs)}"
    worker, rec, data, targets = _make_cold_start_follower(rid)

    assert rec.consume(
        _tagged_result(data, rid, 0, 0, status="OK", tp_size=2, pp_producers=2),
        "agent0",
    )

    def _apply_session():
        if session_kind == "MOCK_DRAINING":
            worker._engine_generations["eng-p0"] = 1
            worker._remote_sessions["eng-p0"] = SimpleNamespace(
                generation=1, is_draining_or_stuck=True
            )
        else:
            _install_session(worker, 1, state=RemoteSessionState[session_kind])

    if activate_before_hs:
        _activate_shared(rec, data)
        _apply_session()
    else:
        _apply_session()
        _activate_shared(rec, data)

    assert rec.start(data, targets, set())
    state = rec.pending[rid]
    assert state.generation == 1
    assert state.completed == ({0} if expect_accepted else set())


def test_xfer_blocks_for_req_skips_all_ranks_when_prior_chunk_already_failed():
    """P2: pre-existing _send_failures (e.g. failed chunk 0) prevents chunk 1 writes."""
    worker, meta, submitted, transferred, emitted, _ = _make_xfer_for_req_worker(
        remote_ranks=(0, 1, 2)
    )
    reported: list[tuple[str, bool]] = []
    worker._report_source_write = lambda req_id, send_failed=False: reported.append(
        (req_id, send_failed)
    )
    worker._send_failures.add("p-req-prior-fail")

    worker._xfer_blocks_for_req("p-req-prior-fail", meta)

    assert submitted == []
    assert transferred == []
    assert worker._sending_transfers.get("p-req-prior-fail", []) == []
    assert emitted == []
    assert reported == []


def test_xfer_blocks_for_req_stops_after_inactive_rank_notif_failure():
    """P2: failed notif on an inactive rank halts submission to subsequent active ranks."""

    def _fail_inactive_notif(agent, notif_msg):
        raise RuntimeError(f"notif send failed for {agent}")

    worker, meta, submitted, transferred, emitted, _ = _make_xfer_for_req_worker(
        remote_ranks=(0, 1, 2), on_send_notif=_fail_inactive_notif
    )
    worker._inactive_remote_keys = {"eng-d0": {0}}

    worker._xfer_blocks_for_req("p-req-inactive-fail", meta)

    assert "p-req-inactive-fail" in worker._send_failures
    assert submitted == []
    assert transferred == []
    assert worker._sending_transfers.get("p-req-inactive-fail", []) == []
    assert emitted == []


@pytest.mark.parametrize(
    "timing", ["A_before_activate", "B_hs_before_activate", "C_after_activate"]
)
def test_reconnect_closed_gen_k_to_active_gen_k_plus_1_accepts_tagged_only(timing):
    """#109301: epoch-tagged results survive CLOSED(k) -> ACTIVE(k+1) reconnect."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteSessionState,
    )

    rid = f"req-reconnect-{timing}"
    worker, rec, data, targets = _make_cold_start_follower(rid)
    _install_session(worker, 1, state=RemoteSessionState.CLOSED)

    tagged_ok = _tagged_result(data, rid, 0, 0, status="OK", tp_size=2, pp_producers=2)
    if timing == "A_before_activate":
        assert rec.consume(tagged_ok, "agent0")
        _activate_shared(rec, data)
        _install_session(worker, 2, state=RemoteSessionState.ACTIVE)
    elif timing == "B_hs_before_activate":
        assert rec.consume(tagged_ok, "agent0")
        _install_session(worker, 2, state=RemoteSessionState.ACTIVE)
        _activate_shared(rec, data)
    else:
        _activate_shared(rec, data)
        assert rec.consume(tagged_ok, "agent0")
        _install_session(worker, 2, state=RemoteSessionState.ACTIVE)

    assert rec.start(data, targets, set())
    state = rec.pending[rid]
    assert state.generation == 2
    assert state.completed == {0}
    assert rec.consume(
        _tagged_result(data, rid, 1, 0, status="OK", tp_size=2, pp_producers=2),
        "agent2",
    )
    assert state.settled is True
    rec.deliver_terminals()
    assert worker.completed == [rid]


@pytest.mark.parametrize(
    "case",
    [
        "skip_two_gens",
        "from_active",
        "from_draining",
        "active_then_closed_masquerade",
        "legacy_untagged",
    ],
)
def test_reconnect_upgrade_rejects_invalid_transitions_and_legacy(case):
    """#109301 negative: reject multi-gen jumps, non-CLOSED, DRAINING, and legacy."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        format_push_notif,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
        RemoteSessionState,
    )

    rid = f"req-reconnect-neg-{case}"
    worker, rec, data, targets = _make_cold_start_follower(rid)
    tagged_ok = _tagged_result(data, rid, 0, 0, status="OK", tp_size=2, pp_producers=2)

    if case == "skip_two_gens":
        _install_session(worker, 1, state=RemoteSessionState.CLOSED)
        assert rec.consume(tagged_ok, "agent0")
        _activate_shared(rec, data)
        _install_session(worker, 3, state=RemoteSessionState.ACTIVE)
    elif case == "from_active":
        _install_session(worker, 1, state=RemoteSessionState.ACTIVE)
        assert rec.consume(tagged_ok, "agent0")
        _activate_shared(rec, data)
        _install_session(worker, 2, state=RemoteSessionState.ACTIVE)
    elif case == "from_draining":
        _install_session(worker, 1, state=RemoteSessionState.DRAINING)
        assert rec.consume(tagged_ok, "agent0")
        _activate_shared(rec, data)
        _install_session(worker, 2, state=RemoteSessionState.ACTIVE)
    elif case == "active_then_closed_masquerade":
        _install_session(worker, 1, state=RemoteSessionState.ACTIVE)
        assert rec.consume(tagged_ok, "agent0")
        # Session closes before activate(); must not be promoted as CLOSED(1)->ACTIVE(2).
        _install_session(worker, 1, state=RemoteSessionState.CLOSED)
        _activate_shared(rec, data)
        _install_session(worker, 2, state=RemoteSessionState.ACTIVE)
    elif case == "legacy_untagged":
        rec.peers.clear()
        _install_session(worker, 1, state=RemoteSessionState.CLOSED)
        _activate_shared(rec, data)
        legacy_ok = format_push_notif(rid, 2, 2, src_pp=0, src_tp=0, status="OK")
        rec.consume(legacy_ok, "agent0")
        _install_session(worker, 2, state=RemoteSessionState.ACTIVE)

    assert rec.start(data, targets, set())
    assert rec.pending[rid].completed == set()
