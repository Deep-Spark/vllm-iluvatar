# SPDX-License-Identifier: Apache-2.0
"""Registration faults at the transport boundary, including real WRITE planning."""

from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, Thread
from types import SimpleNamespace as NS
from unittest.mock import Mock

import msgspec
import numpy as np
import pytest

from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
    _make_d_worker,
    _make_p_worker,
    _make_push_scheduler,
    _sample_push_reg,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    decode_push_reg_wire,
    encode_push_reg_wire,
    format_push_notif,
    parse_push_notif,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    base_worker,
    push_worker,
    recovery,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.connector import (
    IluNixlPushConnector,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    ChunkPushReqMeta,
    IluNixlPushAgentMetadata,
    IluNixlPushConnectorMetadata,
    NixlAgentMetadata,
    RegistrationSafety,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    PUSH_REG_NOTIF_PREFIX,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.xfer_plan import (
    CompiledGroupBucket,
    CompiledXferPlan,
)

RID = "chatcmpl-registration"
WRITERS = (1, 3, 5, 7)
SIZES = [0] * 43 + [313] * 3 + [157] * 3 + [0] * 3 + [626, 313]
GROUPS = {1: (43, 46), 3: (44, 47), 5: (45, 48), 7: (52, 53)}


def plan(pp):
    def bucket(group):
        base = (np.arange(2, dtype=np.int64)[:, None] + group * 2) * 4096
        return CompiledGroupBucket(group, group, False, base, base.copy())

    return CompiledXferPlan("pairings", tuple(bucket(g) for g in GROUPS[pp]))


class Bus:
    def __init__(self, monkeypatch, retries=2, *, rid=RID, producer=RID):
        self.t = 0.0
        self.rid = rid
        self.producer = producer
        monkeypatch.setattr(recovery, "time", NS(perf_counter=lambda: self.t))
        self.drop = set()
        self.drop_ack = set()
        self.lose_done = set()
        self.permanent = False
        self.sent = Counter()
        self.writes = Counter()
        self.acks = Counter()
        self.results = Counter()
        self.relay = []
        self.tx = {}
        self.d = _make_d_worker()
        self.ps = [_make_p_worker() for _ in range(8)]
        for w in [self.d, *self.ps]:
            w.world_size = 1
            w._push_registration_timeout = 480
            w.kv_transfer_config.kv_connector_extra_config = {
                "push_registration_max_retries": retries
            }
            w._recovery = recovery.RegistrationRecovery(w)
            w._ensure_handshake = lambda *a, **kw: None
            w._engine_last_active = {}
        d = self.d
        d._push_reg_retried_reqs = set()
        d._remote_agents = {"eng-p0": {i: i for i in range(8)}}
        d.nixl_wrapper = NS(send_notif=self.send)
        d._recovery._relay_executor = NS(submit=self.forward)
        d._recving_metadata[rid] = NS(
            remote=NS(request_id=rid, engine_id="eng-p0"), local_block_ids=()
        )
        d._recv_deadlines[rid] = 480
        self.data = dict(
            _sample_push_reg(rid),
            decode_tp_size=1,
            remote_engine_id="eng-p0",
            remote_host="127.0.0.1",
            remote_port=6600,
            remote_tp_size=1,
            remote_pp_size=8,
            remote_block_starts=[0 if n else -1 for n in SIZES],
            local_block_ids=[list(range(1000, 1000 + n)) for n in SIZES],
        )
        self.data["allocation_epoch"] = "a" * 32
        d._recovery.activate(rid, self.data["allocation_epoch"], 480)
        d._recovery.peer_writers["eng-p0"] = set(WRITERS)
        if retries:
            d._recovery.peers["eng-p0"] = {i: i in WRITERS for i in range(8)}
            self.data["reg_epoch"] = self.data["allocation_epoch"]
            self.data["reg_seq"] = 1
        for i, w in enumerate(self.ps):
            w.pp_rank = i
            w.pp_world_size = 8
            w._empty_producer_rank = i not in WRITERS
            w._is_predictable_empty_producer = lambda i=i: i not in WRITERS
            w._ensure_req_indices()
            w._producer_peers[producer] = d.engine_id
            w._producer_peer_index.add(producer)
            w._reqs_to_process.add(producer)
            w._effective_pp_producers_for_remote = lambda *a: 4
            w._remote_agents = {"eng-d0": {0: 0}}
            w.transfer_topo = NS(
                tp_ratio=lambda n: 1,
                block_size=128,
                get_engine_info=lambda e: NS(
                    remote_tp_size=1,
                    remote_block_size=128,
                    remote_physical_blocks_per_logical=1,
                ),
            )
            w.tp_mappings = {"eng-d0": NS(source_ranks_per_group=[[0] for _ in SIZES])}
            w.src_xfer_handles_by_block_size = {128: 100}
            w.dst_xfer_side_handles = {"eng-d0": {0: 101}}
            w.local_region_ids_by_group = {"eng-d0": []}
            w.remote_region_ids_by_group = {"eng-d0": []}
            w._physical_blocks_per_logical_kv_block = 1
            w._wire_plan = None
            w._is_hma_required = True
            w.use_mla = True
            w._get_or_compile_xfer_plan = lambda *a, i=i: plan(i)
            w._sending_transfers = defaultdict(list)
            w.nixl_wrapper = NS(
                make_prepped_xfer=lambda op, lh, source, rh, dest, notif_msg: (
                    source,
                    dest,
                    notif_msg,
                ),
                transfer=lambda h, i=i: self.write(i, *h),
                send_notif=lambda target, notif_msg, i=i: self.receive(i, notif_msg),
            )
            w._log_failure = self.fail

    @staticmethod
    def fail(**kwargs):
        raise AssertionError(kwargs) from kwargs.get("error")

    def forward(self, func, host, port, engine, targets, wire, timeout, send):
        assert func is recovery.relay_registration

        def deliver(body, *, flags):
            self.relay.append(targets)
            for rank in targets:
                self.send(rank, wire)

        send(NS(send=deliver), wire)
        done = Future()
        done.set_result(None)
        return done

    def send(self, rank, notif_msg):
        data = decode_push_reg_wire(notif_msg[len(PUSH_REG_NOTIF_PREFIX) :])
        if not data.get("cancel_active_recv"):
            assert self.tx.setdefault(rank, notif_msg) == notif_msg
            self.sent[rank] += 1
            if rank in self.drop and (self.permanent or self.sent[rank] == 1):
                return
        self.ps[rank]._handle_push_reg_notif(notif_msg)

    def receive(self, rank, wire):
        if wire.startswith(recovery.REG_ACK):
            self.acks[rank] += 1
            if rank in self.drop_ack and self.acks[rank] == 1:
                return
        else:
            body = wire
            if wire.startswith(recovery.REG_RESULT):
                _, _, body = msgspec.msgpack.decode(wire[len(recovery.REG_RESULT) :])
            self.results[rank, parse_push_notif(body.decode()).status] += 1
        if not self.d._recovery.consume(wire, rank):
            self.d._pending_completion_notifs.put(wire)

    def write(self, rank, src, dst, wire):
        assert np.array_equal(src + 999, dst)
        values = {int(k): int(v) * 1009 + rank for k, v in zip(dst, src)}
        assert len(values) == len(src) > 0
        assert all(v == (k - 999) * 1009 + rank for k, v in values.items())
        self.writes[rank] += 1
        if rank not in self.lose_done:
            self.receive(rank, wire)

    def blocks(self, ranks=None):
        for rank in range(8) if ranks is None else ranks:
            ids = [list(range(1, n + 1)) for n in SIZES]
            self.ps[rank]._handle_finished_blocks_on_writer(self.producer, ids)

    def start(self):
        self.d._send_registration_to_p(self.rid, self.data)

    def cancel_data(self):
        return dict(
            self.data,
            cancel_active_recv=True,
            notify_release_only=True,
            local_block_ids=(),
        )

    def tick(self, t):
        self.t = t
        return self.d._recovery.progress()


@pytest.mark.parametrize("mask", range(1, 16))
@pytest.mark.parametrize("blocks_first", [False, True])
def test_lost_registration(monkeypatch, mask, blocks_first):
    b = Bus(monkeypatch)
    b.drop = {pp for j, pp in enumerate(WRITERS) if mask & (1 << j)}
    if blocks_first:
        b.blocks()
    b.start()
    if not blocks_first:
        b.blocks()
    assert b.tick(0) == 1
    assert not b.d._recving_transfers
    b.tick(1)
    b.d._get_new_notifs()
    assert RID in b.d._recving_transfers
    assert b.writes == Counter(WRITERS)
    assert b.sent == Counter(range(8)) + Counter(b.drop)
    assert b.d._recovery.pending[RID].completed == set(WRITERS)
    for rank, w in enumerate(b.ps):
        w._evict_finished_request(RID)
        w._handle_push_reg_notif(b.tx[rank])
        assert not w._pending_d_registrations
    assert b.writes == Counter(WRITERS)
    b.d._recovery.finished(RID, False)
    b.tick(2)
    assert not b.d._recovery.pending


@pytest.mark.parametrize("drop", [{1}, {1, 5, 7}])
def test_disabled(monkeypatch, drop):
    b = Bus(monkeypatch, 0)
    b.drop = drop
    b.blocks()
    b.start()
    b.d._get_new_notifs()
    assert not b.d._recving_transfers
    assert b.writes == Counter(set(WRITERS) - drop)
    assert b.sent == Counter(range(8))
    monkeypatch.setattr(base_worker, "time", NS(perf_counter=lambda: b.t))
    b.d._reap_expired_recv_reqs(set())
    assert not b.d._recv_failures
    b.t = 480
    b.d._reap_expired_recv_reqs(set())
    assert RID in b.d._recv_failures


def test_ack_loss_before_match_and_epoch_fences(monkeypatch):
    b = Bus(monkeypatch)
    b.drop_ack = {1}
    b.start()
    b.tick(1)
    assert b.acks[1] == 2 and b.sent[1] == 2
    p = b.ps[1]
    for change in (dict(reg_epoch="b" * 32), dict(local_block_ids=[[55]])):
        p._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(dict(b.data, **change))
        )
    assert b.acks[1] == 2
    assert len(p._pending_d_registrations) == 1
    b.blocks()
    assert b.writes == Counter(WRITERS)


def test_no_repeat_write_on_missing_done(monkeypatch):
    b = Bus(monkeypatch)
    b.lose_done = {1}
    b.start()
    b.blocks()
    for t in (1, 2, 3, 479):
        b.tick(t)
    assert b.sent == Counter(range(8))
    assert b.writes == Counter(WRITERS)
    assert b.d._recovery.pending[RID].completed == {3, 5, 7}
    stale = recovery.REG_RESULT + msgspec.msgpack.encode(
        ("b" * 32, "eng-p0", f"{RID}:1:4@1,0,OK".encode())
    )
    b.d._recovery.consume(stale)
    assert not b.d._recovery.pending[RID].settled


def test_persistent_loss_drains_before_failure(monkeypatch):
    b = Bus(monkeypatch)
    b.drop = {1}
    b.permanent = True
    b.start()
    for t in (1, 2, 3):
        b.tick(t)
    assert b.sent[1] == 3 and b.relay == [[1]]
    b.d._get_new_notifs()
    assert b.d._failed_recv_reqs.get_nowait() == RID
    assert b.d._recovery.pending[RID].cancelled == set(WRITERS)
    b.ps[1]._handle_push_reg_notif(b.tx[1])
    b.blocks()
    assert not b.writes


def test_unsafe_blocks_held_until_last_drain():
    s = _make_push_scheduler()
    pool = s._reg_block_pool = Mock()
    blocks = (object(), object())
    s._reg_allocations = {RID: ("a", blocks)}
    s._reg_isolated = {}

    def update(rank, safe):
        s._apply_registration_safety(
            NS(kv_connector_worker_meta=RegistrationSafety({(RID, "a", rank, safe)}))
        )

    update(0, False)
    update(1, False)
    update(0, True)
    pool.touch.assert_called_once_with(blocks)
    pool.free_blocks.assert_not_called()
    update(1, True)
    pool.free_blocks.assert_called_once_with(blocks)


def test_old_peer_does_not_receive_epoch(monkeypatch):
    b = Bus(monkeypatch)
    b.d._recovery.peers["eng-p0"].pop(2)
    b.start()
    assert not b.d._recovery.pending[RID].reliable
    for raw in b.tx.values():
        wire = decode_push_reg_wire(raw[len(PUSH_REG_NOTIF_PREFIX) :])
        assert not {"reg_epoch", "reg_seq", "producer_request_id"} & wire.keys()
    assert not b.acks


def test_failed_notification_is_retried_only_for_its_target(monkeypatch):
    b = Bus(monkeypatch)
    d = b.d
    d.xfer_stats.record_failed_notification = Mock()
    d._log_failure = Mock()

    def send(rank, notif_msg):
        if rank == 5 and not d._log_failure.called:
            raise RuntimeError("transport")
        b.send(rank, notif_msg)

    d.nixl_wrapper.send_notif = send
    b.start()
    b.blocks()
    assert 5 not in b.writes
    b.tick(1)
    assert b.writes == Counter(WRITERS)
    assert d._push_obs_stats().registration_retries == 1


def test_abort_checks_all_ranks_even_when_acks_missing(monkeypatch):
    b = Bus(monkeypatch)
    b.start()
    p = b.ps[3]
    p._sending_transfers[RID] = [11]
    d = b.d
    reg = d._recovery.pending[RID]
    p._emit_fast_err_notif(RID, d.engine_id, 0, b.data["reg_epoch"])
    assert reg.cancelling and reg.cancelled == {1, 5, 7}
    assert RID in p._cancel_ack_inflight_sends
    b.tick(1)
    d._get_new_notifs()
    assert d._failed_recv_reqs.empty()
    d._recovery.finished(RID, True)
    b.tick(1.1)
    assert d._recovery.safety.get_nowait() == (RID, b.data["reg_epoch"], False)
    p._sending_transfers.pop(RID)
    p._send_cancel_ack_to_paired_ranks(RID, d.engine_id, b.data["reg_epoch"])
    assert d._recovery.safety.get_nowait() == (RID, b.data["reg_epoch"], True)
    assert not d._recovery.pending


def test_stale_handshake_and_unmatched_registration(monkeypatch):
    b = Bus(monkeypatch)
    b.start()
    b.tick(2)
    p = b.ps[1]
    p._push_finished_blocks["different"] = [[3]]
    assert not p._pop_matching_registration("different")
    assert b.sent == Counter(range(8))
    b.t = 961
    p._recovery.progress()
    assert not p._pending_d_registrations
    b.d._recovery.active.pop(RID)
    b.start()
    assert b.sent == Counter(range(8))


def test_dont_count_unscoped_notifications_or_stale_acks(monkeypatch):
    b = Bus(monkeypatch)
    b.drop = {1}
    b.start()
    b.blocks()
    rec = b.d._recovery
    assert rec.consume(f"{RID}:1:4@1,0,OK".encode(), 1)
    for epoch, eid in [("b" * 32, "eng-p0"), ("a" * 32, "wrong")]:
        assert rec.consume(
            recovery.REG_ACK + msgspec.msgpack.encode((RID, epoch, eid, 1)), 1
        )
    assert rec.pending[RID].missing == {1}
    b.tick(1)
    assert rec.pending[RID].settled


def test_relay_uses_only_selected_dealers():
    sock = Mock()
    wire = PUSH_REG_NOTIF_PREFIX + b"payload"
    msg = [recovery.REG_RELAY, "P", [3, 1], wire]
    recovery.forward_registration(
        sock, b"d", msg, "P", {1: b"one", 2: b"two", 3: b"three"}
    )
    sends = sock.send_multipart.call_args_list
    assert {s.args[0][0] for s in sends[:-1]} == {b"one", b"three"}
    assert sends[-1].args[0][-1] == b"queued"
    assert msgspec.msgpack.decode(sends[0].args[0][-1]) == [
        recovery.REG_RELAY,
        "P",
        wire,
    ]
    sock.reset_mock()
    recovery.forward_registration(sock, b"d", msg, "old-P", {1: b"one", 3: b"three"})
    sock.send_multipart.assert_called_once_with((b"d", b"", b"rejected"))


def registration_wire(data):
    return PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(data)


@pytest.mark.parametrize("retries", [0, 2])
def test_aliased_first_and_repeated_cancel_wait_for_all_proc_handles(
    monkeypatch, retries
):
    d_id = "chatcmpl-example-22222222"
    p_id = "chatcmpl-chatcmpl-example-11111111"
    b = Bus(monkeypatch, retries, rid=d_id, producer=p_id)
    if retries:
        b.data["producer_request_id"] = p_id
    p, d = b.ps[1], b.d
    b.lose_done = {1}
    b.start()
    b.blocks([1])
    assert p._producer_regs[p_id]["request_id"] == d_id
    handles = p._sending_transfers[p_id]
    assert b.writes == {1: 1} and len(handles) == 1

    # Model two in-flight chunks of the same allocation with distinct handles.
    p._do_start_push_kv(p_id, [list(range(1, n + 1)) for n in SIZES], b.data)
    assert b.writes == {1: 2} and len(handles) == 2
    second_handle = handles[-1]
    first_finished, second_finished = Event(), Event()
    p.nixl_wrapper.get_new_notifs = lambda: {}
    p.nixl_wrapper.check_xfer_state = lambda h: (
        "DONE"
        if (second_finished if h is second_handle else first_finished).is_set()
        else "PROC"
    )
    p.nixl_wrapper.get_xfer_telemetry = lambda _: None
    p.nixl_wrapper.release_xfer_handle = Mock()
    p.xfer_stats.record_transfer = Mock()
    p._stock_pop_done_transfers_supports_kind = False
    p._cuda_device_id = 0
    monkeypatch.setattr(push_worker, "current_platform", Mock())
    d._send_registration_to_p(d_id, b.cancel_data())
    p._handle_push_reg_notif(registration_wire(b.cancel_data()))
    assert b.results[1, "CANCEL"] == 0
    assert p_id in p._cancel_ack_inflight_sends
    p._deferred_push_inbox.put((p_id, [[17]], b.data))
    d._get_new_notifs()
    assert d._failed_recv_reqs.empty() and d_id in d._recving_metadata
    assert not d._recving_transfers

    # The reliable allocation may time out while DMA is live. Its scheduler
    # must hold an extra reference to the destination until the old epoch drains.
    if retries:
        b.t = 480
        monkeypatch.setattr(base_worker, "time", NS(perf_counter=lambda: b.t))
        expired = d.get_transfer_results()
        assert expired.finished_recving == expired.failed_recving == {d_id}
        scheduler = _make_push_scheduler()
        scheduler._reg_block_pool = Mock()
        blocks = (object(), object())
        epoch = b.data["reg_epoch"]
        scheduler._reg_allocations = {d_id: (epoch, blocks)}
        scheduler._reg_isolated = {}

        def apply_safety(result):
            req, token, safe = d._recovery.safety.get_nowait()
            scheduler._apply_registration_safety(
                NS(
                    finished_recving=result,
                    kv_connector_worker_meta=RegistrationSafety(
                        {(req, token, 0, safe)}
                    ),
                )
            )

        apply_safety(expired.finished_recving)
        scheduler._reg_block_pool.touch.assert_called_once_with(blocks)
        scheduler._reg_block_pool.free_blocks.assert_not_called()

    thread = Thread(target=p._push_writer_loop, daemon=True)
    thread.start()
    try:
        first_finished.set()
        for _ in range(200):
            if p.nixl_wrapper.release_xfer_handle.call_count == 1:
                break
            Event().wait(0.005)
        assert p.nixl_wrapper.release_xfer_handle.call_count == 1
        assert b.results[1, "CANCEL"] == 0
        p._handle_push_reg_notif(registration_wire(b.cancel_data()))
        second_finished.set()
        for _ in range(200):
            if b.results[1, "CANCEL"]:
                break
            Event().wait(0.005)
        assert b.results[1, "CANCEL"] == 1
        assert b.writes == {1: 2}
        if retries:
            apply_safety(set())
            scheduler._reg_block_pool.free_blocks.assert_called_once_with(blocks)
        else:
            result = d.get_transfer_results()
            assert result.finished_recving == result.failed_recving == {d_id}
        assert not d.get_transfer_results().finished_recving
    finally:
        p._push_writer_stop.set()
        p._push_writer_wake.set()
        thread.join(2)
        assert not thread.is_alive()


def test_old_raw_and_queued_terminals_cannot_finish_new_allocation(monkeypatch):
    rid = "chatcmpl-epoch-22222222"
    b = Bus(monkeypatch, rid=rid, producer=rid)
    b.lose_done = {7}
    b.start()
    b.blocks()
    d, rec = b.d, b.d._recovery
    stale_raw = b"chatcmpl-epoch-11111111:1:4@7,0,OK"
    d._pending_completion_notifs.put(stale_raw)
    d._get_new_notifs()
    assert not d._recving_transfers
    assert rec.pending[rid].completed == {1, 3, 5}
    assert b.writes == Counter(WRITERS)

    def notify(rank, epoch):
        wire = b.ps[rank]._make_pp_aware_notif_id(rid, d.engine_id, 0, epoch=epoch)
        assert rec.consume(wire, rank)

    old_epoch = b.data["reg_epoch"]
    notify(7, old_epoch)
    notify(7, old_epoch)
    assert rec.pending[rid].settled
    rec.finished(rid, True)
    epoch = "b" * 32
    rec.activate(rid, epoch, 480)
    b.data["reg_epoch"] = epoch
    b.data["allocation_epoch"] = epoch
    d.nixl_wrapper.send_notif = Mock()
    b.start()
    d._pending_completion_notifs.put(stale_raw)
    for rank in (5, 1, 5, 3):
        notify(rank, epoch)
    notify(7, old_epoch)
    d._get_new_notifs()
    assert not d._recving_transfers
    notify(7, epoch)
    notify(7, epoch)
    d._get_new_notifs()
    assert d._recving_transfers.pop(rid) == []
    d._get_new_notifs()
    assert not d._recving_transfers


@pytest.mark.parametrize("peer", ["eng-d0", "eng-d1"])
def test_retired_receipt_and_cancel_only_affect_old_identity(monkeypatch, peer):
    old = "chatcmpl-reuse-11111111"
    new = "chatcmpl-reuse-22222222"
    b = Bus(monkeypatch, rid=old, producer=old)
    p = b.ps[1]
    b.start()
    b.blocks([1])
    p._sending_transfers.pop(old)
    p._evict_finished_request(old)
    p._handle_push_reg_notif(registration_wire(b.cancel_data()))
    if peer != "eng-d0":
        for mapping in (
            p._remote_agents,
            p.tp_mappings,
            p.dst_xfer_side_handles,
            p.local_region_ids_by_group,
            p.remote_region_ids_by_group,
        ):
            mapping[peer] = mapping["eng-d0"]
    next_reg = dict(b.data, request_id=new, decode_engine_id=peer, reg_epoch="b" * 32)
    p._handle_push_reg_notif(registration_wire(next_reg))
    p._handle_push_reg_notif(registration_wire(b.data))
    p._handle_push_reg_notif(registration_wire(b.cancel_data()))
    b.producer = new
    p._producer_peers[new] = peer
    p._producer_peer_index.add(new)
    b.blocks([1])
    assert b.writes == {1: 2}
    assert p._producer_regs[new]["reg_epoch"] == "b" * 32
    next_cancel = dict(next_reg, cancel_active_recv=True, notify_release_only=True)
    p._handle_push_reg_notif(registration_wire(next_cancel))
    assert new in p._cancel_ack_inflight_sends
    assert len(p._sending_transfers[new]) == 1


@pytest.mark.parametrize("empty_rank", [0, 2, 4, 6])
@pytest.mark.parametrize("chunks_first", [False, True])
def test_predictable_empty_rank_releases_last_chunk_without_registration(
    monkeypatch, empty_rank, chunks_first
):
    b = Bus(monkeypatch)
    b.drop = {empty_rank}
    p = b.ps[empty_rank]
    p._writer_done_sending = push_worker.queue.SimpleQueue()

    def arm():
        for index in range(2):
            p._arm_one_chunk_request(
                RID,
                ChunkPushReqMeta(
                    local_block_ids=((1,),),
                    decode_engine_id="eng-d0",
                    prefill_tokens=index + 1,
                    block_offsets=(index,),
                    chunk_index=index,
                    is_last_chunk=index == 1,
                ),
            )

    if chunks_first:
        arm()
    b.start()
    b.blocks(WRITERS)
    if not chunks_first:
        arm()
    b.d._get_new_notifs()
    assert RID in b.d._recving_transfers
    assert b.writes == Counter(WRITERS)
    assert p._writer_done_sending.get_nowait() == (RID, False)
    p._handle_push_reg_notif(b.tx[empty_rank])
    p._activate_pending_chunks()
    assert p._writer_done_sending.empty()
    assert not (p._chunk_pending or p._chunk_open or p._pending_d_registrations)
    b.tick(1)
    assert b.sent[empty_rank] == 1


@pytest.mark.parametrize("invalidate", ["cancel", "deadline", "generation", "epoch"])
def test_relay_checks_current_registration_after_queueing(monkeypatch, invalidate):
    b = Bus(monkeypatch)
    b.drop = {1}
    b.permanent = True
    d, rec = b.d, b.d._recovery
    session = NS(generation=1)
    monkeypatch.setattr(rec, "_generation", lambda eid: session.generation)
    entered, resume = Event(), Event()
    sent = []

    @contextmanager
    def stalled_relay(*args):
        entered.set()
        assert resume.wait(3)
        yield NS(setsockopt=Mock(), send=lambda body, **kw: sent.append(body))

    monkeypatch.setattr(recovery, "zmq_ctx", stalled_relay)
    with ThreadPoolExecutor(max_workers=1) as relay:
        rec._relay_executor = relay
        b.start()
        b.tick(1)
        b.tick(2)
        try:
            assert entered.wait(2)
            assert d._push_obs_stats().registration_relays == 0
            if invalidate == "cancel":
                b.tick(3)
                assert rec.pending[RID].cancelling
            elif invalidate == "deadline":
                b.t = 480
            elif invalidate == "generation":
                session.generation += 1
            else:
                rec.activate(RID, "b" * 32, 480)
        finally:
            resume.set()
    assert not sent
    assert d._push_obs_stats().registration_relays == 0


def test_cancel_relay_uses_its_own_drain_deadline(monkeypatch):
    b = Bus(monkeypatch)
    b.drop = {1}
    b.permanent = True
    d, rec = b.d, b.d._recovery
    rec.activate(RID, b.data["reg_epoch"], 3.5)
    native = b.send
    lost = []

    def send(rank, notif_msg):
        data = decode_push_reg_wire(notif_msg[len(PUSH_REG_NOTIF_PREFIX) :])
        if rank == 1 and data.get("cancel_active_recv") and len(lost) < 2:
            lost.append(rank)
        else:
            native(rank, notif_msg)

    d.nixl_wrapper.send_notif = send
    b.start()
    for tick in (1, 2, 3, 4):
        b.tick(tick)
    state = rec.pending[RID]
    assert state.cancelling and not state.settled
    assert b.t > state.deadline
    b.tick(5)
    d._get_new_notifs()
    assert state.settled and b.relay[-1] == [1]
    assert d._failed_recv_reqs.get_nowait() == RID
    assert not b.writes


def use_legacy(b, mixed):
    if mixed:
        b.d._recovery.peers["eng-p0"].pop(2)


@pytest.mark.parametrize("mixed", [False, True])
def test_legacy_quorum_uses_exact_wire_request_and_bound_source(monkeypatch, mixed):
    current = "chatcmpl-legacy-22222222"
    prior = "chatcmpl-legacy-11111111"
    b = Bus(monkeypatch, 2 if mixed else 0, rid=current, producer=current)
    use_legacy(b, mixed)
    b.lose_done = {7}
    b.start()
    b.blocks()
    d, rec = b.d, b.d._recovery
    assert not rec.pending[current].reliable
    assert b.writes == Counter(WRITERS)
    # A real legacy completion belonging to the previous request's wire ID.
    # The receiver only accounts the exact ID, including its suffix.
    p7 = b.ps[7]
    p7._emit_control_notif(prior, d.engine_id, 0, status="OK")
    d._get_new_notifs()
    assert current not in d._recving_transfers
    assert rec.pending[current].completed == {1, 3, 5}
    p7._emit_control_notif(current, d.engine_id, 0, status="OK")
    p7._emit_control_notif(current, d.engine_id, 0, status="OK")
    d._get_new_notifs()
    assert d._recving_transfers.pop(current) == []
    d._get_new_notifs()
    assert not d._recving_transfers


def start_reaping(monkeypatch, worker, completed):
    worker._cuda_device_id = 0
    worker._stock_pop_done_transfers_supports_kind = False
    worker.nixl_wrapper.get_new_notifs = lambda: {}
    worker.nixl_wrapper.check_xfer_state = (
        lambda _: "DONE" if completed.is_set() else "PROC"
    )
    worker.nixl_wrapper.get_xfer_telemetry = lambda _: None
    worker.nixl_wrapper.release_xfer_handle = Mock()
    worker.xfer_stats.record_transfer = Mock()
    worker.xfer_stats.record_kv_expired_req = Mock()
    monkeypatch.setattr(push_worker, "current_platform", Mock())
    worker._push_writer_thread = Thread(target=worker._push_writer_loop, daemon=True)
    worker._push_writer_thread.start()


def stop_reaping(worker):
    worker._push_writer_stop.set()
    worker._push_writer_wake.set()
    worker._push_writer_thread.join(2)
    assert not worker._push_writer_thread.is_alive()


def wait_for(predicate):
    for _ in range(200):
        if predicate():
            return
        Event().wait(0.005)
    assert predicate()


@pytest.mark.parametrize("failure", ["err", "timeout"])
def test_legacy_business_failure_holds_blocks_until_original_write_drains(
    monkeypatch, failure
):
    b = Bus(monkeypatch, 0)
    d, p = b.d, b.ps[7]
    b.lose_done = {7}
    b.start()
    b.blocks([7])
    assert b.writes == {7: 1}
    if failure == "err":
        p._emit_fast_err_notif(RID, d.engine_id, 0)
    else:
        b.t = 480
        monkeypatch.setattr(base_worker, "time", NS(perf_counter=lambda: b.t))
    result = d.get_transfer_results()
    assert result.finished_recving == result.failed_recving == {RID}
    assert RID not in d._recving_transfers
    epoch = b.data["allocation_epoch"]
    sched = _make_push_scheduler()
    sched._reg_block_pool = Mock()
    blocks = (object(),)
    sched._reg_allocations, sched._reg_isolated = {RID: (epoch, blocks)}, {}

    def apply(finished):
        rid, token, safe = d._recovery.safety.get_nowait()
        assert (rid, token) == (RID, epoch)
        sched._apply_registration_safety(
            NS(
                finished_recving=finished,
                kv_connector_worker_meta=RegistrationSafety({(rid, token, 0, safe)}),
            )
        )
        return safe

    assert not apply(result.finished_recving)
    b.tick(b.t)
    assert RID in p._cancel_ack_inflight_sends
    assert b.results[7, "CANCEL"] == 0
    sched._reg_block_pool.touch.assert_called_once_with(blocks)
    sched._reg_block_pool.free_blocks.assert_not_called()
    completed = Event()
    start_reaping(monkeypatch, p, completed)
    try:
        completed.set()
        wait_for(lambda: not d._recovery.safety.empty())
        assert apply(set())
        sched._reg_block_pool.free_blocks.assert_called_once_with(blocks)
        assert b.writes == {7: 1} and not d.get_transfer_results().finished_recving
    finally:
        stop_reaping(p)


def test_reliable_drain_cannot_be_transferred_to_successor_session(monkeypatch):
    b = Bus(monkeypatch)
    d, p, rec = b.d, b.ps[7], b.d._recovery
    generation = [1]
    monkeypatch.setattr(rec, "_generation", lambda peer: generation[0])
    b.lose_done = {7}
    b.start()
    b.blocks([7])
    original = rec.pending[RID]
    d._send_registration_to_p(RID, b.cancel_data())
    assert original.generation == 1 and original.cancelled == {1, 3, 5}
    assert b.writes == {7: 1}
    d._recovery.finished(RID, True)
    assert rec.safety.get_nowait() == (RID, original.epoch, False)
    generation[0] = 2
    d.nixl_wrapper.send_notif = Mock()
    b.tick(1)
    d.nixl_wrapper.send_notif.assert_not_called()
    completed = Event()
    start_reaping(monkeypatch, p, completed)
    try:
        completed.set()
        wait_for(lambda: b.results[7, "CANCEL"] > 0)
        assert not rec.draining[RID, original.epoch].settled
        assert rec.safety.empty()
    finally:
        stop_reaping(p)


def test_source_expiry_cannot_race_unpublished_write_handle(monkeypatch):
    b = Bus(monkeypatch)
    p = b.ps[1]
    p._reqs_to_send[RID] = 1
    b.start()
    b.lose_done = {1}
    entered, submit, completed = Event(), Event(), Event()
    original = p.nixl_wrapper.transfer
    clock = Mock(wraps=push_worker.time)
    clock.perf_counter.side_effect = lambda: b.t
    monkeypatch.setattr(push_worker, "time", clock)

    def transport(handle):
        entered.set()
        assert submit.wait(3)
        original(handle)

    p.nixl_wrapper.transfer = transport
    start_reaping(monkeypatch, p, completed)
    try:
        p._finished_blocks_inbox.put((RID, [list(range(1, n + 1)) for n in SIZES]))
        p._push_writer_wake.set()
        assert entered.wait(2) and not p._sending_transfers
        b.t = 2
        assert not p.get_transfer_results().finished_sending
        submit.set()
        wait_for(lambda: RID in p._source_draining)
        assert p._sending_transfers[RID] and b.writes == {1: 1}
        p._deferred_push_inbox.put((RID, (), b.data))
        p._push_writer_wake.set()
        assert not p.get_transfer_results().finished_sending
        completed.set()
        wait_for(lambda: p.nixl_wrapper.release_xfer_handle.call_count == 1)
        wait_for(lambda: not p._writer_done_sending.empty())
        assert p.get_transfer_results().finished_sending == {RID}
        assert not p.get_transfer_results().finished_sending
        assert b.writes == {1: 1}
    finally:
        submit.set()
        stop_reaping(p)


@pytest.mark.parametrize("peer", ["eng-d0", "eng-d1"])
@pytest.mark.parametrize("prior_seen", [False, True])
def test_unknown_old_identity_does_not_claim_reused_basename(
    monkeypatch, peer, prior_seen
):
    prior_p = "chatcmpl-chatcmpl-reused-11111111"
    prior_d = "chatcmpl-reused-22222222"
    current = "chatcmpl-chatcmpl-reused-33333333"
    current_d = "chatcmpl-reused-44444444"
    b = Bus(monkeypatch, rid=prior_d, producer=current)
    p = b.ps[1]
    if prior_seen:
        p._evict_finished_request(prior_p)
    p._producer_peers[current] = peer
    b.blocks([1])
    p._handle_push_reg_notif(registration_wire(b.data))
    p._handle_push_reg_notif(registration_wire(b.cancel_data()))
    assert current in p._push_finished_blocks and current not in p._stopped_producers
    assert b.results[1, "CANCEL"] == 0 and not b.writes
    if peer != "eng-d0":
        for mapping in (
            p._remote_agents,
            p.tp_mappings,
            p.dst_xfer_side_handles,
            p.local_region_ids_by_group,
            p.remote_region_ids_by_group,
        ):
            mapping[peer] = mapping["eng-d0"]
    eligible = dict(
        b.data,
        request_id=current_d,
        decode_engine_id=peer,
        reg_epoch="b" * 32,
        producer_request_id=current,
    )
    p._handle_push_reg_notif(registration_wire(eligible))
    assert p._producer_regs[current]["request_id"] == current_d
    assert b.writes == {1: 1}


@pytest.mark.parametrize("retries", [0, 2])
def test_unbound_cancel_never_claims_live_alias_without_history(monkeypatch, retries):
    current = "chatcmpl-chatcmpl-reused-33333333"
    b = Bus(monkeypatch, retries, rid="chatcmpl-reused-22222222", producer=current)
    p = b.ps[1]
    b.blocks([1])
    assert not p._stopped_producers
    p._handle_push_reg_notif(registration_wire(b.cancel_data()))
    assert current in p._push_finished_blocks
    assert current not in p._stopped_producers
    assert b.results[1, "CANCEL"] == 0 and not b.writes
    valid = dict(b.data, request_id=current)
    if retries:
        valid.update(reg_epoch="b" * 32, producer_request_id=current)
    p._handle_push_reg_notif(registration_wire(valid))
    assert b.writes == {1: 1}


@pytest.mark.parametrize("retries", [0, 2])
@pytest.mark.parametrize("fail_after", [0, 1])
def test_scoped_disconnect_rehandshakes_only_before_first_send(
    monkeypatch, retries, fail_after
):
    b = Bus(monkeypatch, retries)
    d = b.d
    sent = []
    d._log_failure = Mock()
    d.xfer_stats.record_failed_notification = Mock()
    d._evict_invalidated_remote_engine = Mock(return_value=True)
    d._mark_remote_engine_invalidated = Mock()

    def send(rank, notif_msg):
        sent.append(rank)
        if len(sent) == fail_after + 1:
            raise RuntimeError("NIXL_ERR_REMOTE_DISCONNECT")
        b.send(rank, notif_msg)

    d.nixl_wrapper.send_notif = send
    b.start()
    if fail_after:
        d._mark_remote_engine_invalidated.assert_called_once_with("eng-p0")
        d._evict_invalidated_remote_engine.assert_not_called()
        assert len(sent) == 2
    else:
        d._evict_invalidated_remote_engine.assert_called_once_with(
            "eng-p0", exclude_req_id=RID
        )
        d._mark_remote_engine_invalidated.assert_not_called()
        assert len(sent) == 9
        b.blocks()
        assert d._recovery.pending[RID].completed == set(WRITERS)
    assert d._failed_recv_reqs.empty()


def test_epoch_cancel_cannot_claim_unbound_armed_alias(monkeypatch):
    current = "chatcmpl-chatcmpl-reused-33333333"
    b = Bus(monkeypatch, rid="chatcmpl-reused-22222222", producer=current)
    p = b.ps[1]
    p._ordered_local_layers = lambda: ["layer0"]
    p._pp_local_layer_range = lambda: (0, 1)
    p._host_staging_producer = False
    p._arm_one_chunk_request(
        current,
        ChunkPushReqMeta(
            local_block_ids=((1,),),
            decode_engine_id="eng-d0",
            prefill_tokens=128,
            block_offsets=(0,),
            chunk_index=0,
            is_last_chunk=True,
        ),
    )
    p._handle_push_reg_notif(registration_wire(b.cancel_data()))
    assert (current, 0) in p._chunk_pending
    assert current in p._chunk_open and current not in p._stopped_producers
    assert b.results[1, "CANCEL"] == 0 and not b.writes


@pytest.mark.parametrize("retries,mixed", [(0, False), (2, False), (2, True)])
@pytest.mark.parametrize("byte_handles", [False, True])
def test_nixl_sender_identity_across_binding_types(
    monkeypatch, retries, mixed, byte_handles
):
    b = Bus(monkeypatch, retries)
    use_legacy(b, mixed)
    d, rec = b.d, b.d._recovery
    names = [f"agent-{rank}" for rank in range(8)]
    handles = {
        i: name.encode() if byte_handles else name for i, name in enumerate(names)
    }
    d._remote_agents["eng-p0"] = handles

    def send(target, notif_msg):
        assert isinstance(target, bytes if byte_handles else str)
        b.send(next(i for i, value in handles.items() if value == target), notif_msg)

    d.nixl_wrapper.send_notif = send

    def receive(rank, wire):
        state = rec.pending[RID]
        before = (set(state.acked), set(state.completed))
        # A different sender must not be allowed to claim a real rank.
        rec.consume(wire, "agent-other")
        assert before == (state.acked, state.completed)
        assert rec.consume(wire, names[rank] if byte_handles else names[rank].encode())

    b.receive = receive
    b.start()
    state = rec.pending[RID]
    if retries and not mixed:
        assert state.acked == set(range(8))
    b.blocks()
    assert state.completed == set(WRITERS)
    d._get_new_notifs()
    assert d._recving_transfers.pop(RID) == []
    rec.finished(RID, False)
    assert not rec._legacy_receives
    if not state.reliable:
        assert set(rec._legacy_retired) == {(RID, names[i].encode()) for i in WRITERS}


def legacy_result(rid, rank, status="OK"):
    return format_push_notif(rid, 1, len(WRITERS), src_pp=rank, src_tp=0, status=status)


def test_default_legacy_steady_state_across_lease_windows(monkeypatch):
    b = Bus(monkeypatch, 0)
    d, rec = b.d, b.d._recovery
    d._max_lease_duration = lease = d._push_registration_timeout + 30
    assert lease == 510 and not rec.limit
    sent = Counter()
    targets = {rank: f"agent-{rank}" for rank in WRITERS}

    def send(target, notif_msg):
        sent[target] += 1

    d.nixl_wrapper.send_notif = send
    rate = 40
    # More than two full retention windows, crossing the former 65,536
    # (request, writer) ceiling at 409.6s before the first expiry at 510s.
    for i in range(2 * lease * rate + 1):
        b.t = i / rate
        rid = f"{RID}-{i}"
        epoch = f"{i:032x}"
        data = dict(
            b.data, request_id=rid, allocation_epoch=epoch, local_block_ids=[[1]]
        )
        rec.activate(rid, epoch, b.t + 480)
        rec.start(data, targets)
        assert d._failed_recv_reqs.empty(), (i, b.t)
        state = rec.pending[rid]
        for rank in WRITERS:
            assert rec.consume(legacy_result(rid, rank), targets[rank])
        assert state.settled and rec.terminals.get_nowait() == (state, False)
        rec.finished(rid, False)
        if i == lease * rate - 1:
            assert (f"{RID}-0", b"agent-1") in rec._legacy_retired
        # Allow one step for rounding of i / rate + lease.
        if i > lease * rate:
            assert (
                f"{RID}-{i - lease * rate - 1}",
                b"agent-1",
            ) not in rec._legacy_retired
    assert sent == {target: i + 1 for target in targets.values()}
    assert not rec.pending and not rec.draining and not rec._legacy_receives


def test_legacy_capacity_waits_without_evicting_live_history(monkeypatch):
    monkeypatch.setattr(recovery, "MAX_RECORDS", 1)
    b = Bus(monkeypatch, 0)
    d, rec = b.d, b.d._recovery
    d._max_lease_duration = 510
    d.nixl_wrapper.send_notif = Mock()
    targets = {rank: rank for rank in WRITERS}
    rec.start(b.data, targets)
    assert d.nixl_wrapper.send_notif.call_count == 4
    rec.finished(RID, False)
    b.t = 50
    for rid in ("waiting", "aborted"):
        rec.activate(rid, "b", b.t + 480)
        rec.start(dict(b.data, request_id=rid, allocation_epoch="b"), targets)
    assert d._failed_recv_reqs.empty()
    rec.finished("aborted", True)
    b.tick(509)
    assert d.nixl_wrapper.send_notif.call_count == 4
    assert set(rec._legacy_retired) == {(RID, rank) for rank in WRITERS}
    # Registration inbox runs before progress. A fresh arrival at expiry
    # cannot overtake the already queued allocation.
    b.t = 510
    rec.activate("new", "c", 990)
    rec.start(dict(b.data, request_id="new", allocation_epoch="c"), targets)
    b.tick(510)
    assert d.nixl_wrapper.send_notif.call_count == 8
    assert set(rec.pending) == {"waiting"}
    assert not rec._legacy_retired and not rec.draining and rec.safety.empty()


def apply_worker_safety(d, scheduler, finished):
    d._worker_global_rank = 0
    meta = IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=d))
    scheduler._apply_registration_safety(
        NS(finished_recving=finished, kv_connector_worker_meta=meta)
    )


@pytest.mark.parametrize("failure", ["conflict", "no_writer", "handshake"])
def test_unpublished_failure_never_pins_scheduler_blocks(monkeypatch, failure):
    b = Bus(monkeypatch, 0)
    d, rec = b.d, b.d._recovery
    if failure == "conflict":
        b.start()
        rec.finished(RID, False)
        b.data["allocation_epoch"] = "b" * 32
        rec.activate(RID, b.data["allocation_epoch"], 480)
    elif failure == "no_writer":
        rec.peer_writers["eng-p0"] = set()
    else:
        d._log_failure = Mock()
        failed = Future()
        failed.set_exception(RuntimeError("handshake"))
        d._ensure_handshake = Mock(return_value=failed)
    d.nixl_wrapper.send_notif = Mock()
    scheduler = _make_push_scheduler()
    pool = scheduler._reg_block_pool = Mock()
    scheduler._reg_allocations = {RID: (b.data["allocation_epoch"], (object(),))}
    scheduler._reg_isolated = {}
    b.start()
    result = d.get_transfer_results()
    assert result.finished_recving == result.failed_recving == {RID}
    apply_worker_safety(d, scheduler, result.finished_recving)
    b.tick(1100)
    apply_worker_safety(d, scheduler, set())
    d.nixl_wrapper.send_notif.assert_not_called()
    assert not rec.pending and not rec.draining
    assert not scheduler._reg_allocations and not scheduler._reg_isolated
    pool.touch.assert_not_called()
    pool.free_blocks.assert_not_called()


@pytest.mark.parametrize("failure", ["cancel", "exception", "follower"])
def test_possible_publication_pins_until_all_writers_cancel(monkeypatch, failure):
    b = Bus(monkeypatch, 0)
    d, rec = b.d, b.d._recovery
    if failure == "exception":
        d.xfer_stats.record_failed_notification = Mock()
        d._log_failure = Mock()
        d.nixl_wrapper.send_notif = Mock(side_effect=RuntimeError("ambiguous send"))
    else:
        d.nixl_wrapper.send_notif = Mock()
    if failure == "follower":
        d.world_size, d.tp_rank = 2, 1
        b.data["decode_tp_size"] = 2
    b.start()
    if failure == "exception":
        assert d.nixl_wrapper.send_notif.call_count == 1
    else:
        assert d.nixl_wrapper.send_notif.call_count == (
            0 if failure == "follower" else 8
        )
        d._failed_recv_reqs.put(RID)
    result = d.get_transfer_results()
    epoch = b.data["allocation_epoch"]
    assert result.finished_recving == result.failed_recving == {RID}
    scheduler = _make_push_scheduler()
    pool = scheduler._reg_block_pool = Mock()
    blocks = (object(),)
    scheduler._reg_allocations = {RID: (epoch, blocks)}
    scheduler._reg_isolated = {}
    apply_worker_safety(d, scheduler, result.finished_recving)
    pool.touch.assert_called_once_with(blocks)
    d.nixl_wrapper.send_notif = Mock()
    b.tick(1)
    assert rec.draining[RID, epoch].cancelling
    for rank in WRITERS:
        pool.free_blocks.assert_not_called()
        assert rec.consume(legacy_result(RID, rank, "CANCEL"), rank)
        apply_worker_safety(d, scheduler, set())
    pool.free_blocks.assert_called_once_with(blocks)
    assert not scheduler._reg_isolated and not rec.draining


def test_legacy_same_id_drains_and_expires_per_source(monkeypatch):
    b = Bus(monkeypatch, 0)
    d, rec = b.d, b.d._recovery
    d._max_lease_duration = 510
    d.nixl_wrapper.send_notif = Mock()
    first = {rank: f"first-{rank}" for rank in WRITERS}
    second = {rank: f"second-{rank}" for rank in WRITERS}
    rec.start(b.data, first)
    rec.finished(RID, True)
    assert rec.safety.get_nowait() == (RID, "a" * 32, False)
    b.tick(1)
    rec.activate(RID, "b", 480)
    rec.start(dict(b.data, allocation_epoch="b"), second)
    for rank in WRITERS:
        assert rec.consume(legacy_result(RID, rank, "CANCEL"), first[rank])
    assert rec.safety.get_nowait() == (RID, "a" * 32, True)
    assert not rec.pending[RID].completed and not rec.pending[RID].cancelling
    b.t = 30
    rec.finished(RID, False)
    b.t = 510
    rec.activate(RID, "c", 990)
    rec.start(dict(b.data, allocation_epoch="c"), first)
    assert d._failed_recv_reqs.get_nowait() == RID
    rec.finished(RID, True)
    assert rec.safety.empty()
    b.t = 511
    rec.activate(RID, "d", 991)
    rec.start(dict(b.data, allocation_epoch="d"), first)
    for rank in WRITERS:
        assert rec.consume(legacy_result(RID, rank), second[rank])
    assert not rec.pending[RID].completed
    assert set(rec._legacy_retired) == {
        (RID, name.encode()) for name in second.values()
    }


@pytest.mark.parametrize("retries", [0, 2])
def test_failed_rehandshake_cannot_forget_first_send(monkeypatch, retries):
    b = Bus(monkeypatch, retries)
    d, rec = b.d, b.d._recovery
    d.xfer_stats.record_failed_notification = Mock()
    d._log_failure = Mock()
    d._evict_invalidated_remote_engine = Mock(return_value=True)
    d.nixl_wrapper.send_notif = Mock(
        side_effect=RuntimeError("NIXL_ERR_REMOTE_DISCONNECT")
    )
    retry = Future()
    d._ensure_handshake = Mock(side_effect=[None, retry])
    b.start()
    d.nixl_wrapper.send_notif.assert_called_once()
    retry.set_exception(RuntimeError("handshake"))
    result = d.get_transfer_results()
    assert result.finished_recving == result.failed_recving == {RID}
    epoch = b.data["allocation_epoch"]
    assert rec.safety.get_nowait() == (RID, epoch, False)
    d.nixl_wrapper.send_notif = Mock()
    b.tick(1)
    assert rec.draining[RID, epoch].cancelling
    b.tick(1100)
    assert rec.safety.empty()


def remove_local_producer(b, rank=1):
    p = b.ps[rank]
    p._producer_peers.pop(b.producer)
    p._producer_peer_index.discard(b.producer)
    p._reqs_to_process.remove(b.producer)
    return p


def test_lost_registration_without_local_producer_fences_and_acks(monkeypatch):
    b = Bus(monkeypatch)
    p = remove_local_producer(b)
    b.drop, b.permanent = {1}, True
    b.start()
    for t in (1, 2, 3):
        b.tick(t)
    assert b.sent[1] == 3 and b.relay == [[1]]
    assert b.d._recovery.pending[RID].cancelled == set(WRITERS)
    assert b.results[1, "CANCEL"] == 1
    result = b.d.get_transfer_results()
    assert result.finished_recving == result.failed_recving == {RID}
    p._producer_peers[RID] = b.d.engine_id
    p._producer_peer_index.add(RID)
    p._reqs_to_process.add(RID)
    p._handle_push_reg_notif(b.tx[1])
    b.blocks([1])
    p._handle_push_reg_notif(registration_wire(b.cancel_data()))
    assert b.results[1, "CANCEL"] == 2
    assert not b.writes and not p._pending_d_registrations
    b.tick(5000)
    assert not b.d._recovery.draining and b.d._recovery.safety.empty()


def test_cancel_with_only_ambiguous_handle_cannot_ack(monkeypatch):
    b = Bus(monkeypatch)
    p = remove_local_producer(b)
    p._sending_transfers["opaque"] = [11]
    p._inflight_send_targets["opaque"] = (b.d.engine_id, RID, [0])
    wire = registration_wire(b.cancel_data())
    for t in (0, 1, 5000):
        b.t = t
        p._recovery.progress()
        p._handle_push_reg_notif(wire)
        assert b.results[1, "CANCEL"] == 0
        assert p._sending_transfers["opaque"] == [11]


def test_cancel_expiry_across_4096_and_renewed_fence(monkeypatch):
    b = Bus(monkeypatch)
    p = remove_local_producer(b)
    p._max_lease_duration = 510
    clock = Mock(wraps=push_worker.time)
    clock.perf_counter.side_effect = lambda: b.t
    monkeypatch.setattr(push_worker, "time", clock)
    cancel = b.cancel_data()
    first = registration_wire(cancel)
    p._handle_push_reg_notif(first)
    for i in range(4100):
        data = dict(
            cancel, request_id=f"absent-{i}", reg_epoch=f"{i:032x}", reg_seq=i + 2
        )
        p._handle_push_reg_notif(registration_wire(data))
    assert len(p._cancelled_d_regs) == 4101
    assert not getattr(p, "_draining_d_cancels", {})
    b.t = 500
    p._handle_push_reg_notif(first)
    b.t = 1009
    p._recovery.progress()
    p._handle_push_reg_notif(registration_wire(b.data))
    assert not p._pending_d_registrations and not b.writes
    assert len(p._cancelled_d_regs) == 1
    b.t = 10000
    p._recovery.progress()
    assert not p._recovery.receipts and not p._cancelled_d_regs


@pytest.mark.parametrize("retries", [0, 2])
def test_cancel_expiry_never_releases_live_write(monkeypatch, retries):
    b = Bus(monkeypatch, retries)
    p = b.ps[1]
    clock = Mock(wraps=push_worker.time)
    clock.perf_counter.side_effect = lambda: b.t
    monkeypatch.setattr(push_worker, "time", clock)
    b.lose_done = {1}
    b.start()
    b.blocks([1])
    assert b.writes == {1: 1}
    wire = registration_wire(b.cancel_data())
    b.d._send_registration_to_p(RID, b.cancel_data())
    b.t = 10000
    p._recovery.progress()
    assert p._cancelled_d_regs and RID in p._draining_d_cancels
    p._handle_push_reg_notif(wire)
    p._handle_push_reg_notif(b.tx[1])
    assert not b.results[1, "CANCEL"] and b.writes == {1: 1}
    completed = Event()
    start_reaping(monkeypatch, p, completed)
    try:
        completed.set()
        wait_for(lambda: b.results[1, "CANCEL"] == 1)
    finally:
        stop_reaping(p)
    assert not p._draining_d_cancels
    p._recovery.progress()
    assert len(p._cancelled_d_regs) == 1
    b.t = 20000
    p._recovery.progress()
    assert not p._cancelled_d_regs


@pytest.mark.parametrize("bad_split", ["", "2,2,invalid,2"])
def test_bad_pp_topology_isolated_to_registration(monkeypatch, bad_split):
    b = Bus(monkeypatch, 0)
    d = b.d
    d.pp_world_size, d.pp_rank, d.pp_split = 2, 0, "4,4"
    d._remote_agents["eng-p0"] = {1: 1, 3: 3}
    d.nixl_wrapper.send_notif = Mock()
    d._log_failure = Mock()
    bad_handshake = Future()
    d._ensure_handshake = lambda eid, *a, **kw: (
        bad_handshake if eid == "broken" else None
    )
    metadata = IluNixlPushConnectorMetadata()
    metadata.push_registrations["bad"] = dict(
        b.data,
        request_id="bad",
        remote_engine_id="broken",
        remote_pp_size=4,
        remote_pp_split=bad_split,
        allocation_epoch="x",
    )
    metadata.push_registrations[RID] = dict(b.data, remote_pp_split="1,1,1,1,1,1,1,1")
    d.start_load_kv(metadata)
    while not d._reg_send_inbox.empty():
        d._send_registration_to_p(*d._reg_send_inbox.get_nowait())
    bad_handshake.set_exception(RuntimeError("invalid remote PP topology"))
    assert d._failed_recv_reqs.get_nowait() == "bad"
    assert d._failed_recv_reqs.empty()
    assert d._recovery.pending[RID].send_ranks == {1, 3}
    assert d.nixl_wrapper.send_notif.call_count == 2
    d._recovery.finished("bad", True)
    assert d._recovery.safety.get_nowait() == ("bad", "x", False)


def test_shared_tp_capacity_drains_both_decoders_after_write(monkeypatch):
    monkeypatch.setattr(recovery, "MAX_RECORDS", 1)
    b = Bus(monkeypatch, 0)
    b.data["decode_tp_size"] = 2
    workers = (b.d, _make_d_worker())
    epoch = b.data["allocation_epoch"]
    for rank, d in enumerate(workers):
        d.world_size, d.tp_rank, d._worker_global_rank = 2, rank, rank
        d.kv_transfer_config.kv_connector_extra_config = {}
        d._ensure_handshake = b.d._ensure_handshake
        d._remote_agents = b.d._remote_agents
        d._recovery = rec = recovery.RegistrationRecovery(d)
        rec.peer_writers["eng-p0"] = set(WRITERS)
        d.nixl_wrapper = NS(send_notif=Mock())
        rec.activate("old", "old-epoch", 480)
        d._send_registration_to_p(
            "old", dict(b.data, request_id="old", allocation_epoch="old-epoch")
        )
        rec.finished("old", False)
        assert rec._legacy_retired
        meta = IluNixlPushConnectorMetadata()
        meta.push_registrations[RID] = b.data
        d.start_load_kv(meta)

    # Both ranks already have a full lease window. Only the leader publishes.
    b.d.nixl_wrapper.send_notif = b.send
    for d in workers:
        d._send_registration_to_p(*d._reg_send_inbox.get_nowait())
    assert b.sent == Counter(range(8))
    workers[1].nixl_wrapper.send_notif.assert_not_called()
    b.lose_done = {7}
    b.blocks([7])
    assert b.writes == {7: 1}
    for pp, p in enumerate(b.ps):
        p._remote_agents["eng-d0"] = {0: 0, 1: 1}
        p.nixl_wrapper.send_notif = lambda target, notif_msg, pp=pp: (
            workers[target]._recovery.consume(notif_msg, pp)
        )

    scheduler = _make_push_scheduler()
    pool = scheduler._reg_block_pool = Mock()
    blocks = (object(),)
    scheduler._reg_allocations, scheduler._reg_isolated = {RID: (epoch, blocks)}, {}

    def update(finished):
        a, b_meta = (
            IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=d))
            for d in workers
        )
        scheduler._apply_registration_safety(
            NS(finished_recving=finished, kv_connector_worker_meta=a.aggregate(b_meta))
        )

    for d in workers:
        d._recovery.finished(RID, True)
    update({RID})
    pool.touch.assert_called_once_with(blocks)
    for d in reversed(workers):
        d._recovery.progress()
    for d in workers:
        assert d._recovery.draining[RID, epoch].cancelled == {1, 3, 5}
    pool.free_blocks.assert_not_called()
    completed = Event()
    start_reaping(monkeypatch, b.ps[7], completed)
    try:
        completed.set()
        wait_for(lambda: all(not d._recovery.safety.empty() for d in workers))
        update(set())
        pool.free_blocks.assert_called_once_with(blocks)
    finally:
        stop_reaping(b.ps[7])
    assert not scheduler._reg_isolated
    b.t = 1500
    for d in workers:
        d._recovery.progress()
        assert not d._recovery.draining and not d._recovery._legacy_retired


def test_cancel_only_receipt_when_registration_table_full(monkeypatch):
    monkeypatch.setattr(recovery, "MAX_RECORDS", 1)
    b = Bus(monkeypatch)
    p = remove_local_producer(b)
    other = dict(b.data, request_id="other", reg_epoch="c" * 32, reg_seq=2)
    p._handle_push_reg_notif(registration_wire(other))
    assert len(p._recovery.receipts) == 1
    acks = []
    original = b.receive

    def receive(rank, wire):
        if rank == 1 and wire.startswith(recovery.REG_RESULT):
            acks.append(wire)
            if len(acks) < 3:
                return
        original(rank, wire)

    b.receive = receive
    b.start()
    for t in (1, 2, 3, 4, 5):
        b.tick(t)
    assert b.sent[1] == len(acks) == 3 and b.relay == [[1], [1]]
    assert b.d._recovery.pending[RID].cancelled == set(WRITERS)
    assert len(p._recovery.receipts) == 1
    assert RID not in p._pending_d_registrations
    b.d._recovery.finished(RID, True)
    b.tick(5000)
    assert not b.d._recovery.draining and b.d._recovery.safety.empty()
    p._recovery.progress()
    p._handle_push_reg_notif(b.tx[1])
    b.blocks([1])
    assert not b.writes


def scheduler_registration(sched, b, rid, producer):
    request = NS(
        request_id=rid,
        num_prompt_tokens=128,
        kv_transfer_params=dict(
            do_remote_prefill=True,
            remote_engine_id="eng-p0",
            remote_request_id=producer,
            remote_host="127.0.0.1",
            remote_port=6600,
            tp_size=1,
            pp_size=8,
        ),
    )
    blocks = NS(
        get_unhashed_block_ids_all_groups=lambda: ((1,),),
        blocks=((NS(is_null=False, block_hash=None),),),
    )
    sched.update_state_after_alloc(request, blocks, num_external_tokens=128)
    data = sched.build_connector_meta(NS()).push_registrations[rid]
    return dict(
        data,
        local_block_ids=b.data["local_block_ids"],
        remote_block_starts=b.data["remote_block_starts"],
    )


def test_cancel_sequence_fences_expired_replay_and_allows_new_epoch(monkeypatch):
    b = Bus(monkeypatch)
    p = remove_local_producer(b)
    p._max_lease_duration = 510
    scheduler = _make_push_scheduler()
    scheduler._reg_retries = 2
    scheduler._reg_seq = 0
    sibling = scheduler_registration(scheduler, b, "sibling", "sibling")
    old = scheduler_registration(scheduler, b, RID, RID)
    rec = b.d._recovery
    packets = []
    b.d.nixl_wrapper.send_notif = lambda target, notif_msg: (
        packets.append(notif_msg) if target == 1 else None
    )
    rec.activate(RID, old["allocation_epoch"], 480)
    b.d._send_registration_to_p(RID, old)
    b.d._send_registration_to_p(
        RID, dict(old, cancel_active_recv=True, notify_release_only=True)
    )
    original, cancel = packets
    p._handle_push_reg_notif(cancel)
    assert b.results[1, "CANCEL"] == 1
    # The next-lower allocation can still arrive within the same lease.
    b.t = 300
    p._handle_push_reg_notif(rec._registration_wire(sibling, True))
    assert "sibling" in p._pending_d_registrations
    b.t = 510.1
    p._recovery.progress()
    p._producer_peers[RID] = b.d.engine_id
    p._producer_peer_index.add(RID)
    p._reqs_to_process.add(RID)
    b.blocks([1])
    p._handle_push_reg_notif(original)
    p._recovery.enqueue("relay", original)
    p._recovery.progress()
    p._handle_push_reg_notif(cancel)
    assert RID not in p._stopped_producers and b.results[1, "CANCEL"] == 1
    assert not b.writes and not p._cancelled_d_regs
    new = scheduler_registration(scheduler, b, "successor", RID)
    assert sibling["reg_seq"] < old["reg_seq"] < new["reg_seq"]
    assert old["reg_epoch"] != new["reg_epoch"]
    p._handle_push_reg_notif(rec._registration_wire(new, True))
    assert b.writes == {1: 1}


def test_sequenced_ack_capability_downgrades_in_both_directions():
    @dataclass
    class PreviousPeer(NixlAgentMetadata):
        supports_registration_ack: bool = False

    fields = dict(
        engine_id="p",
        agent_metadata=b"meta",
        kv_caches_base_addr=[1000],
        device_id=0,
        num_blocks=4,
        block_lens=[4096],
        block_strides=[4096],
        kv_cache_layout="LBNHC",
        block_size=128,
        ssm_sizes=(0, 0),
        attn_backend_name="FLASHMLA_SPARSE",
        physical_blocks_per_logical_kv_block=1,
    )
    prior = PreviousPeer(**fields, supports_registration_ack=True)
    current = IluNixlPushAgentMetadata(
        **fields, supports_sequenced_registration_ack=True
    )
    encode, decode = msgspec.msgpack.encode, msgspec.msgpack.decode
    assert decode(encode(current))["supports_sequenced_registration_ack"]
    assert not decode(encode(current), type=PreviousPeer).supports_registration_ack
    assert not decode(
        encode(prior), type=IluNixlPushAgentMetadata
    ).supports_sequenced_registration_ack


def test_expired_later_cancel_does_not_mask_bound_write(monkeypatch):
    b = Bus(monkeypatch)
    p = b.ps[1]
    b.lose_done = {1}
    b.start()
    b.blocks([1])
    assert b.writes == {1: 1}
    later = dict(b.cancel_data(), request_id="later", reg_epoch="b" * 32, reg_seq=2)
    p._handle_push_reg_notif(registration_wire(later))
    assert b.results[1, "CANCEL"] == 1
    b.t = 1000
    p._recovery.progress()
    assert not p._cancelled_d_regs and not p._recovery.receipts
    b.d._send_registration_to_p(RID, b.cancel_data())
    assert RID in p._draining_d_cancels
    wire = registration_wire(b.cancel_data())
    p._handle_push_reg_notif(wire)
    assert b.results[1, "CANCEL"] == 1
    completed = Event()
    start_reaping(monkeypatch, p, completed)
    try:
        completed.set()
        wait_for(lambda: b.results[1, "CANCEL"] == 2)
    finally:
        stop_reaping(p)
    p._handle_push_reg_notif(wire)
    assert b.results[1, "CANCEL"] == 3 and not p._draining_d_cancels


@pytest.mark.parametrize("case", ["retired", "unseen", "staged"])
def test_first_cancel_delivered_after_later_sequence_expires(monkeypatch, case):
    b = Bus(monkeypatch)
    p = b.ps[1] if case == "retired" else remove_local_producer(b)
    rec = b.d._recovery
    epoch = b.data["reg_epoch"]
    b.d._max_lease_duration = p._max_lease_duration = 510
    rec.interval = 60 if case == "retired" else 200
    b.lose_done = {1}
    if case != "retired":
        b.drop = {1}
        b.permanent = case == "unseen"

    # Drop the first CANCEL, then the first ACK, forcing a normal retry
    # and a relay. Both happen after a later sequence has expired.
    cancels, acks = [], []
    send, receive = b.send, b.receive

    def send_with_loss(rank, notif_msg):
        if rank == 1 and b.t >= 480:
            msg = decode_push_reg_wire(notif_msg[len(PUSH_REG_NOTIF_PREFIX) :])
            assert msg["cancel_active_recv"] and msg["reg_epoch"] == epoch
            cancels.append(b.t)
            if len(cancels) == 1:
                return
        send(rank, notif_msg)

    def receive_with_loss(rank, wire):
        if rank == 1 and b.t >= 480 and wire.startswith(recovery.REG_RESULT):
            acks.append(b.t)
            if len(acks) == 1:
                return
        receive(rank, wire)

    b.send = b.d.nixl_wrapper.send_notif = send_with_loss
    b.receive = receive_with_loss
    b.start()
    b.t = 1
    p._handle_push_reg_notif(
        registration_wire(
            dict(b.cancel_data(), request_id="later", reg_epoch="b" * 32, reg_seq=2)
        )
    )
    if case == "retired":
        b.t = 200
        b.blocks([1])
        assert b.writes == {1: 1}
        done = Event()
        start_reaping(monkeypatch, p, done)
        try:
            done.set()
            wait_for(lambda: not p._writer_done_sending.empty())
        finally:
            stop_reaping(p)
        p._evict_finished_request(RID)
        assert (b.d.engine_id, RID, epoch) in p._retired_regs
    else:
        b.tick(200)
        b.tick(400)
        assert b.sent[1] == (3 if case == "unseen" else 2)
        assert (RID in p._pending_d_registrations) == (case == "staged")

    b.tick(480)
    assert rec.pending[RID].cancelled == {3, 5, 7}
    rec.finished(RID, True)
    assert rec.safety.get_nowait() == (RID, epoch, False)
    b.t = 511
    p._recovery.progress()
    assert p._recovery._cancel_floor[b.d.engine_id] == 2
    b.tick(480 + rec.interval)
    assert rec.safety.empty()
    b.tick(480 + 2 * rec.interval)
    assert cancels == [480, 480 + rec.interval, 480 + 2 * rec.interval]
    assert acks == cancels[1:] and b.relay[-1] == [1]
    assert rec.safety.get_nowait() == (RID, epoch, True)
    assert not rec.draining and RID not in p._pending_d_registrations
    p._handle_push_reg_notif(b.tx[1])
    assert RID not in p._pending_d_registrations


@pytest.mark.parametrize("retries", [0, 2])
def test_cancel_after_unmatched_producer_eviction(monkeypatch, retries):
    b = Bus(monkeypatch, retries)
    rec = b.d._recovery
    epoch = b.data["allocation_epoch"]
    for p in b.ps:
        p._reqs_to_process.discard(RID)
        p._evict_finished_request(RID)
    b.start()
    rec.finished(RID, True)
    assert rec.safety.get_nowait() == (RID, epoch, False)
    b.tick(b.t)
    assert all(b.results[r, "CANCEL"] == 1 for r in WRITERS)
    assert rec.safety.get_nowait() == (RID, epoch, True)
    assert not rec.draining


def test_legacy_cancel_after_eviction_drops_pending_reg(monkeypatch):
    b = Bus(monkeypatch, 0)
    rec = b.d._recovery
    epoch = b.data["allocation_epoch"]
    b.start()
    for r in WRITERS:
        p = b.ps[r]
        assert RID in p._pending_d_registrations
        p._reqs_to_process.discard(RID)
        p._evict_finished_request(RID)
        assert RID not in p._pending_d_registrations
        assert (b.d.engine_id, RID, None) in p._retired_regs
    rec.finished(RID, True)
    assert rec.safety.get_nowait() == (RID, epoch, False)
    b.tick(b.t)
    assert all(b.results[r, "CANCEL"] == 1 for r in WRITERS)
    assert rec.safety.get_nowait() == (RID, epoch, True)
    assert not rec.draining


@pytest.mark.parametrize("retries", [0, 2])
def test_drain_unproven_logs_once_at_deadline(monkeypatch, caplog, retries):
    b = Bus(monkeypatch, retries)
    rec = b.d._recovery
    epoch = b.data["allocation_epoch"]
    b.drop = set(WRITERS)
    b.permanent = True
    for r in WRITERS:
        b.ps[r]._handle_push_reg_notif = lambda *a, **kw: None
    b.start()
    rec.finished(RID, True)
    b.tick(0.0)
    state = rec.draining[RID, epoch]
    deadline = state.drain_deadline
    # Drive ticks before deadline until retries exhaust and next_send is inf.
    while state.next_send < deadline:
        b.tick(state.next_send)
    import math

    assert math.isinf(state.next_send)
    with caplog.at_level("ERROR", logger=recovery.logger.name):
        b.tick(deadline)
        b.tick(deadline + 10.0)
    hits = [
        r
        for r in caplog.records
        if "PUSH_REG drain unproven, keep KV isolated" in r.getMessage()
    ]
    assert len(hits) == 1
    assert state.unproven_logged is True


@pytest.mark.parametrize("retries", [0, 2])
def test_cancel_after_eviction_while_stale_in_reqs_to_send_and_process(
    monkeypatch, retries
):
    b = Bus(monkeypatch, retries)
    rec = b.d._recovery
    epoch = b.data["allocation_epoch"]
    for p in b.ps:
        p._reqs_to_send[RID] = object()
        p._reqs_to_process.add(RID)
        p._evict_finished_request(RID)
        assert RID in p._stopped_producers
        assert RID in p._reqs_to_send
        assert RID in p._reqs_to_process
    b.start()
    rec.finished(RID, True)
    assert rec.safety.get_nowait() == (RID, epoch, False)
    b.tick(b.t)
    assert all(b.results[r, "CANCEL"] == 1 for r in WRITERS)
    assert rec.safety.get_nowait() == (RID, epoch, True)
    assert not rec.draining


def test_evict_with_inflight_preserves_legacy_pending_until_drained(monkeypatch):
    b = Bus(monkeypatch, 0)
    b.start()
    p = b.ps[WRITERS[0]]
    key = (b.d.engine_id, RID, None)
    assert RID in p._pending_d_registrations
    assert key not in p._retired_regs

    # With in-flight DMA, eviction must not drop unmatched legacy pending or retire it.
    p._sending_transfers[RID] = [object()]
    p._evict_finished_request(RID)
    assert RID in p._pending_d_registrations
    assert key not in p._retired_regs

    # Once in-flight DMA clears, eviction retires and drops the legacy pending entry.
    p._sending_transfers.pop(RID)
    p._evict_finished_request(RID)
    assert RID not in p._pending_d_registrations
    assert key in p._retired_regs


def test_cancel_empty_send_ranks_updates_next_tick(monkeypatch, caplog):
    import math

    b = Bus(monkeypatch, 0)
    rec = b.d._recovery
    epoch = b.data["allocation_epoch"]
    b.start()
    state = rec.pending[RID]
    state.send_ranks = set()
    rec.next_tick = math.inf
    rec.cancel(state, "follower cancel")
    assert math.isinf(state.next_send)
    assert rec.next_tick <= state.drain_deadline
    rec.finished(RID, True)
    assert rec.safety.get_nowait() == (RID, epoch, False)
    with caplog.at_level("ERROR", logger=recovery.logger.name):
        b.tick(state.drain_deadline)
        b.tick(state.drain_deadline + 10.0)
    hits = [
        r
        for r in caplog.records
        if "PUSH_REG drain unproven, keep KV isolated" in r.getMessage()
    ]
    assert len(hits) == 1
    assert state.unproven_logged is True


@pytest.mark.parametrize("expired", [False, True])
def test_cancel_retry_after_active_alias_clears_acks_fenced_pending(
    monkeypatch, expired
):
    rid_a = "chatcmpl-example-11111111"
    rid_b = "chatcmpl-example-22222222"
    b = Bus(monkeypatch, 2, rid=rid_b, producer=rid_a)
    rec = b.d._recovery
    epoch = b.data["allocation_epoch"]
    key_b = (b.d.engine_id, rid_b, epoch)

    # Register B while only active alias A exists on Prefill; B stays pending.
    if expired:
        b.d._max_lease_duration = 510
        later_wire = registration_wire(
            dict(b.cancel_data(), request_id="later", reg_epoch="b" * 32, reg_seq=2)
        )
        for r in WRITERS:
            b.ps[r]._max_lease_duration = 510
            b.ps[r]._handle_push_reg_notif(later_wire)
        # Send B slightly later so B stays staged when seq=2 expires at t=510.
        b.t = 2
    b.start()
    for r in WRITERS:
        p = b.ps[r]
        assert rid_b in p._pending_d_registrations
        assert rid_b not in p._producer_peers
        assert rid_a in p._producer_peers
        p._reqs_to_send[rid_a] = float("inf")

    if expired:
        # Advance producer sequence floor so reg_seq=1 is expired on first CANCEL
        # while B's staged registration is still present.
        b.t = 510
        for r in WRITERS:
            p = b.ps[r]
            p._recovery.progress()
            assert p._recovery.sequence_expired(b.d.engine_id, 1)
            assert rid_b in p._pending_d_registrations

    # First CANCEL while alias A is active: drop B pending, fence it, do NOT ACK.
    b.results.clear()
    rec.finished(rid_b, True)
    assert rec.safety.get_nowait() == (rid_b, epoch, False)
    b.tick(b.t)
    assert all(b.results[r, "CANCEL"] == 0 for r in WRITERS)
    assert rec.safety.empty()
    assert (rid_b, epoch) in rec.draining
    assert not b.writes
    for r in WRITERS:
        p = b.ps[r]
        assert rid_b not in p._pending_d_registrations
        record = p._cancelled_d_regs[key_b]
        assert record.fenced_pending is True
        assert not record.drained

        # Subsequent late registration/bind attempt for fenced B must be blocked.
        p._handle_push_reg_notif(b.tx[r])
        assert rid_b not in p._pending_d_registrations
        assert key_b not in p._producer_ids

    # Evict alias A via real eviction path (stale _reqs_to_send/_reqs_to_process remain).
    for r in WRITERS:
        b.ps[r]._evict_finished_request(rid_a)
    b.tick(b.t + rec.interval)
    assert all(b.results[r, "CANCEL"] == 1 for r in WRITERS)
    assert rec.safety.get_nowait() == (rid_b, epoch, True)
    assert not rec.draining
    assert not b.writes


@pytest.mark.parametrize(
    "extra_cfg,expected_ttl", [({}, 0.0), ({"engine_ttl": 120}, 120.0)]
)
def test_engine_ttl_defaults_to_zero_and_honors_explicit_config(
    monkeypatch, extra_cfg, expected_ttl
):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        push_worker as pw,
    )

    class _FakeBase:
        def __init__(self, vllm_config, role, kv_cache_config):
            self.vllm_config = vllm_config
            self.kv_transfer_config = vllm_config.kv_transfer_config
            self.kv_cache_config = kv_cache_config
            self.use_host_buffer = True
            self._is_hma_required = False
            self._engine_ttl = 3600.0
            self.world_size = 1
            self.tp_rank = 0

        def _pop_done_transfers(self, transfers):
            return set()

        def _nixl_handshake(self, *a, notif_agents_only=False, **kw):
            return None

    class _TestWorker(pw.IluNixlPushConnectorWorkerMixin, _FakeBase):
        pass

    kv_cfg = NS(
        kv_role="kv_consumer",
        kv_connector_extra_config=dict(extra_cfg),
        get_from_extra_config=lambda k, d=None: extra_cfg.get(k, d),
    )
    vllm_cfg = NS(
        parallel_config=NS(pipeline_parallel_size=1, data_parallel_index=0),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=True),
        model_config=NS(hf_config=NS(num_hidden_layers=1)),
        kv_transfer_config=kv_cfg,
    )
    kv_cache_cfg = NS(kv_cache_groups=())

    @contextmanager
    def _no_ucx(*_a, **_kw):
        yield False

    monkeypatch.setattr(pw, "ucx_progress", _no_ucx)
    monkeypatch.setattr(pw, "resolve_dsv41_layout", lambda *_a, **_kw: None)
    monkeypatch.setattr(pw, "validate_decode_pp_split", lambda *_a, **_kw: None)
    monkeypatch.setattr(pw, "get_pp_group", lambda: NS(rank_in_group=0, world_size=1))
    monkeypatch.setattr(pw, "_infer_pp_split", lambda *_a, **_kw: "1")
    w = _TestWorker(vllm_cfg, "kv_consumer", kv_cache_cfg)
    assert w._engine_ttl == expected_ttl
    evicted = []
    w._engine_last_active = {"eng-p0": 0.0}
    w._engines_with_inflight_transfers = lambda: set()
    w._schedule_or_run_engine_eviction = lambda eid, **kw: evicted.append(eid)
    w._evict_stale_engines()
    if expected_ttl == 0.0:
        assert evicted == []
    else:
        assert evicted == ["eng-p0"]
    w._recovery.shutdown()


def test_fetch_and_validate_handshake_does_not_call_set_device(monkeypatch):
    from vllm.platforms import current_platform

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake as hs,
    )

    monkeypatch.setattr(
        current_platform,
        "set_device",
        lambda *_a, **_kw: pytest.fail("set_device must not run on handshake thread"),
    )

    class _FakeSock:
        def setsockopt(self, *_a, **_kw):
            pass

        def send(self, *_a, **_kw):
            pass

        def recv(self):
            return b"invalid"

    @contextmanager
    def _fake_ctx(*_a, **_kw):
        yield _FakeSock()

    monkeypatch.setattr(hs, "zmq_ctx", _fake_ctx)
    w = object.__new__(hs.HandshakeMixin)
    w.use_host_buffer = False
    w._worker_device_id = 0
    w.transfer_topo = NS(handshake_target_ranks=lambda _tp: [0])
    w._registration_stages = lambda _pp, _split: [0]
    w.xfer_handshake_metadata = hs.IluNixlPushHandshakePayload(
        mtp_depth=0,
        compatibility_hash="h",
        agent_metadata_bytes=b"",
    )
    w._handshake_uses_pp_tuple_protocol = False
    with pytest.raises(RuntimeError, match="Failed to decode"):
        w._fetch_and_validate_handshake("127.0.0.1", 5555, 1, "eng-p0", 1)


def test_register_kv_caches_skips_when_shutting_down():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    called = []
    w = object.__new__(RegistrationMixin)
    w._nixl_shutting_down = True
    w.nixl_wrapper = NS(
        get_reg_descs=lambda *_a, **_kw: called.append("get_reg_descs"),
        register_memory=lambda *_a, **_kw: called.append("register_memory"),
    )
    w.register_kv_caches({})
    w._init_packed_slab_registration(NS(nbytes=lambda: 64, data_ptr=lambda: 0))
    assert called == []


def test_shutdown_waits_for_in_progress_registration():
    import threading
    import time

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorkerMixin,
    )

    entered_reg = threading.Event()
    release_reg = threading.Event()
    events = []

    class _Base:
        def shutdown(self):
            events.append("super_shutdown")

    class _W(IluNixlPushConnectorWorkerMixin, _Base):
        pass

    w = object.__new__(_W)
    w._stager = None
    w._pipeline = None
    w._push_writer_thread = None
    w._recovery = None
    w._ctrl_listener_stop = None
    w._ctrl_listener_thread = None
    w._sending_transfers = {}
    w._sending_transfers_lock = threading.Lock()
    w._push_writer_wake = None
    w._writer_is_live = lambda: False

    def _reg():
        with w._get_nixl_lifecycle_lock():
            events.append("reg_enter")
            entered_reg.set()
            release_reg.wait(timeout=2.0)
            events.append("reg_exit")

    t_reg = threading.Thread(target=_reg)
    t_reg.start()
    assert entered_reg.wait(timeout=1.0)

    t_sd = threading.Thread(target=w.shutdown)
    t_sd.start()
    time.sleep(0.05)
    assert getattr(w, "_nixl_shutting_down", False) is True
    assert "super_shutdown" not in events
    release_reg.set()
    t_reg.join(timeout=2.0)
    t_sd.join(timeout=2.0)
    assert events == ["reg_enter", "reg_exit", "super_shutdown"]


def test_shutdown_waits_for_real_register_kv_caches_and_prevents_writer_start():
    import threading
    import time

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorkerMixin,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    entered_meta = threading.Event()
    release_meta = threading.Event()
    events = []

    class _Base:
        def shutdown(self):
            events.append("super_shutdown")

    class _W(IluNixlPushConnectorWorkerMixin, RegistrationMixin, _Base):
        pass

    w = object.__new__(_W)
    w._nixl_lifecycle_lock = threading.RLock()
    w._nixl_shutting_down = False
    w._stager = None
    w._pipeline = None
    w._push_writer_thread = None
    w._recovery = None
    w._ctrl_listener_stop = None
    w._ctrl_listener_thread = None
    w._sending_transfers = {}
    w._sending_transfers_lock = threading.Lock()
    w._push_writer_wake = None
    w._writer_is_live = lambda: False
    w._host_staging_producer = False
    w._physical_blocks_per_logical_kv_block = 1
    w.num_blocks = 4
    w.block_size = 128
    w.engine_id = "eng-d0"
    w.tp_rank = 0
    w.kv_transfer_config = NS(kv_role="kv_consumer")
    w.kv_cache_config = NS(kv_cache_groups=())
    w.kv_caches_base_addr = defaultdict(dict)
    w.dst_num_blocks = {}
    w.dst_region_mem_types = {}
    w._new_push_transfer_topology = lambda: NS()
    w._compute_push_compat_hash = lambda: "h"
    w._normalize_single_pp_split = lambda _l: None

    def _blocking_meta():
        events.append("reg_enter")
        entered_meta.set()
        release_meta.wait(timeout=2.0)
        events.append("reg_exit")

    w._set_push_handshake_metadata = _blocking_meta
    w._push_writer_loop = lambda: events.append("writer_started")
    w._ctrl_listener_loop = lambda: events.append("ctrl_started")
    w._scheduler_side_channel_addr = "tcp://127.0.0.1:1234"
    w._explicit_ucx_progress = False

    t_reg = threading.Thread(target=w.register_kv_caches, args=({},))
    t_reg.start()
    assert entered_meta.wait(timeout=1.0)

    t_sd = threading.Thread(target=w.shutdown)
    t_sd.start()
    time.sleep(0.05)
    assert w._nixl_shutting_down is True
    assert "super_shutdown" not in events
    release_meta.set()
    t_reg.join(timeout=2.0)
    t_sd.join(timeout=2.0)
    assert events == ["reg_enter", "reg_exit", "super_shutdown"]
    assert w._push_writer_thread is None
    assert w._ctrl_listener_thread is None


def test_host_staging_register_aborts_and_cleans_stager_on_shutdown(monkeypatch):
    import queue
    import threading

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    monkeypatch.setattr(
        stager_mod,
        "current_platform",
        NS(set_device=lambda _device_id: None),
    )

    events = []
    started = threading.Event()
    stage_inbox = queue.Queue()
    pipeline = NS(shutdown=lambda: events.append("pipeline_shutdown"))
    w = object.__new__(RegistrationMixin)
    w._nixl_shutting_down = False
    w._host_staging_producer = True
    w._wire_plan = NS(wire_config=NS(kv_cache_tensors=[]), wire_specs={})
    w.dsv41_layout = None
    w._stager = None
    w._pipeline = pipeline
    w._pool = NS(storage=lambda: NS(nbytes=lambda: 64, data_ptr=lambda: 0))
    w._start_push_writer = lambda: events.append("writer_started")
    real_stager = stager_mod.HostWireStager(
        pipeline=pipeline,
        pool=w._pool,
        stage_inbox=stage_inbox,
        writer_inbox=queue.Queue(),
        writer_wake=threading.Event(),
        device_id=0,
    )
    orig_run = real_stager.run

    def _run_and_signal():
        started.set()
        orig_run()

    real_stager.run = _run_and_signal

    def _setup(_caches, kv_cache_scales=None):
        events.append("setup_host_wire")
        w._stager = real_stager
        real_stager.start()
        assert started.wait(timeout=2.0)
        w._nixl_shutting_down = True

    w._setup_host_wire = _setup
    w._nixl_shutting_down = True
    assert w._register_packed_kv_cache(w._pool.storage(), active_layers={"l0"}) is False
    w._nixl_shutting_down = False
    w._register_kv_caches_locked({"l0": object()})
    assert not real_stager.is_alive()
    assert events == [
        "setup_host_wire",
        "pipeline_shutdown",
    ]
    assert w._stager is None
    assert w._pipeline is None


def test_stop_host_wire_on_shutdown_retains_pipeline_if_stager_stays_alive():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    events = []
    w = object.__new__(RegistrationMixin)
    stager = NS(
        stop=lambda: events.append("stager_stop"),
        join=lambda timeout=5.0: events.append(("stager_join", timeout)),
        is_alive=lambda: True,
    )
    pipeline = NS(shutdown=lambda: events.append("pipeline_shutdown"))
    w._stager = stager
    w._pipeline = pipeline

    w._stop_host_wire_on_shutdown()

    assert events == ["stager_stop", ("stager_join", 5.0)]
    assert w._stager is stager
    assert w._pipeline is pipeline


def test_host_staging_packed_slab_registration_shutdown_reclaims_resources(
    monkeypatch,
):
    import queue
    import threading
    import time

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
        stager as stager_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorkerMixin,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    monkeypatch.setattr(
        stager_mod,
        "current_platform",
        NS(set_device=lambda _device_id: None),
    )

    events = []
    started = threading.Event()
    entered_reg = threading.Event()
    release_reg = threading.Event()
    deregistered = []
    released_handles = []
    handle_seq = iter(["slab-handle", "final-handle"])
    fake_descs = object()

    class _Base:
        def shutdown(self):
            events.append("super_shutdown")
            assert w._pool is not None
            while w._registered_descs:
                d = w._registered_descs.pop()
                w.nixl_wrapper.deregister_memory(d)
            for h in list(w.src_xfer_handles_by_block_size.values()):
                w.nixl_wrapper.release_dlist_handle(h)
            w.src_xfer_handles_by_block_size.clear()

    class _W(IluNixlPushConnectorWorkerMixin, RegistrationMixin, _Base):
        pass

    def _nixl_reg_entry():
        events.append("nixl_reg_entry")
        return (0x200000, 64, 0, "")

    def _register_memory(descs, backends=None):
        assert descs is fake_descs
        events.append("register_memory_enter")
        entered_reg.set()
        assert release_reg.wait(timeout=2.0)
        events.append("register_memory_exit")

    pipeline = NS(shutdown=lambda: events.append("pipeline_shutdown"))
    w = object.__new__(_W)
    w._nixl_lifecycle_lock = threading.RLock()
    w._nixl_shutting_down = False
    w._pending_handshake_install_lock = threading.Lock()
    w._pending_handshake_install_futures = set()
    w._host_staging_producer = True
    w._wire_plan = NS(wire_config=NS(kv_cache_tensors=[]), wire_specs={})
    w.dsv41_layout = None
    w._stager = None
    w._pipeline = pipeline
    w._pool = NS(
        nixl_reg_entry=_nixl_reg_entry,
        storage=lambda: NS(nbytes=lambda: 64, data_ptr=lambda: 0x200000),
    )
    w.num_blocks = 4
    w.block_size = 16
    w.engine_id = "eng-p0"
    w.tp_rank = 0
    w.nixl_memory_type = "DRAM"
    w.nixl_backends = ["UCX"]
    w.kv_cache_config = NS(kv_cache_groups=())
    w.kv_caches_base_addr = defaultdict(dict)
    w._registered_descs = []
    w.dst_num_blocks = {}
    w.src_xfer_handles_by_block_size = {}
    w._new_push_transfer_topology = lambda: NS()
    w._compute_push_compat_hash = lambda: "h"
    w.register_local_xfer_handler = lambda _bs: (next(handle_seq), [])
    w.nixl_wrapper = NS(
        get_reg_descs=lambda entries, mem_type: (
            fake_descs
            if entries == [(0x200000, 64, 0, "")] and mem_type == "DRAM"
            else None
        ),
        register_memory=_register_memory,
        deregister_memory=lambda d: deregistered.append(d),
        release_dlist_handle=lambda h: released_handles.append(h),
    )
    w._push_writer_thread = None
    w._ctrl_listener_stop = None
    w._ctrl_listener_thread = None
    w._recovery = None
    w._sending_transfers = {}
    w._sending_transfers_lock = threading.Lock()
    w._push_writer_wake = None
    w._writer_is_live = lambda: False
    w._start_push_writer = lambda: events.append("writer_started")

    real_stager = stager_mod.HostWireStager(
        pipeline=pipeline,
        pool=w._pool,
        stage_inbox=queue.Queue(),
        writer_inbox=queue.Queue(),
        writer_wake=threading.Event(),
        device_id=0,
    )
    orig_run = real_stager.run

    def _run_and_signal():
        started.set()
        orig_run()

    real_stager.run = _run_and_signal

    def _setup(_caches, kv_cache_scales=None):
        events.append("setup_host_wire")
        w._stager = real_stager
        real_stager.start()
        assert started.wait(timeout=2.0)

    w._setup_host_wire = _setup

    reg_err = []
    sd_err = []

    def _run_reg():
        try:
            w.register_kv_caches({"l0": object()})
        except Exception as exc:
            reg_err.append(exc)

    def _run_sd():
        try:
            w.shutdown()
        except Exception as exc:
            sd_err.append(exc)

    t_reg = threading.Thread(target=_run_reg)
    t_reg.start()
    assert entered_reg.wait(timeout=2.0)

    t_sd = threading.Thread(target=_run_sd)
    t_sd.start()
    time.sleep(0.05)
    assert w._nixl_shutting_down is True
    assert "super_shutdown" not in events
    assert "pipeline_shutdown" not in events

    release_reg.set()
    t_reg.join(timeout=5.0)
    t_sd.join(timeout=5.0)

    assert reg_err == []
    assert sd_err == []
    assert not real_stager.is_alive()
    assert w._stager is None
    assert w._pipeline is None
    assert w._push_writer_thread is None
    assert w.device_id == 0
    assert w.nixl_memory_type == "DRAM"
    assert deregistered == [fake_descs]
    assert released_handles == ["slab-handle", "final-handle"]
    assert w._registered_descs == []
    assert w.src_xfer_handles_by_block_size == {}
    assert events == [
        "setup_host_wire",
        "nixl_reg_entry",
        "register_memory_enter",
        "register_memory_exit",
        "pipeline_shutdown",
        "super_shutdown",
    ]


def test_off_writer_nixl_handshake_aborts_when_shutting_down(monkeypatch):
    import threading
    import time

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake as hs,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    class _W(hs.HandshakeMixin, RegistrationMixin):
        pass

    installed = []
    w = object.__new__(_W)
    w._nixl_lifecycle_lock = threading.RLock()
    w._nixl_shutting_down = False
    w._writer_is_live = lambda: False
    w._fetch_and_validate_handshake = lambda *a, **kw: []
    w._install_fetched_handshake = lambda *a, **kw: installed.append(True) or {}

    err = []

    def _run():
        try:
            w._nixl_handshake("127.0.0.1", 5555, 1, "eng-p0", 1)
        except Exception as e:
            err.append(e)

    with w._nixl_lifecycle_lock:
        t = threading.Thread(target=_run)
        t.start()
        time.sleep(0.05)
        assert not installed
        w._nixl_shutting_down = True
    t.join(timeout=2.0)
    assert not installed
    assert len(err) == 1
    assert isinstance(err[0], RuntimeError)
    assert "NIXL shutdown in progress" in str(err[0])


def test_live_writer_nixl_handshake_aborts_on_shutdown_and_drains_pending_inbox():
    import queue
    import threading
    import time

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake as hs,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorkerMixin,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    class _Base:
        def shutdown(self):
            pass

    class _W(
        IluNixlPushConnectorWorkerMixin, hs.HandshakeMixin, RegistrationMixin, _Base
    ):
        pass

    # 1) Early abort before Phase-1 ZMQ fetch when already shutting down.
    fetch_calls = []
    w = object.__new__(_W)
    w._nixl_lifecycle_lock = threading.RLock()
    w._nixl_shutting_down = True
    w._writer_is_live = lambda: True
    w._handshake_install_inbox = queue.Queue()
    w._push_writer_wake = threading.Event()
    w._fetch_and_validate_handshake = lambda *a, **kw: fetch_calls.append(True) or []
    with pytest.raises(RuntimeError, match="NIXL shutdown in progress"):
        w._nixl_handshake("127.0.0.1", 5555, 1, "eng-p0", 1)
    assert fetch_calls == []
    assert w._handshake_install_inbox.empty()

    # 2) Shutdown flips while _nixl_lifecycle_lock is held after Phase-1 fetch.
    w._nixl_shutting_down = False
    err = []

    def _run_handshake():
        try:
            w._nixl_handshake("127.0.0.1", 5555, 1, "eng-p0", 1)
        except Exception as e:
            err.append(e)

    with w._nixl_lifecycle_lock:
        t = threading.Thread(target=_run_handshake)
        t.start()
        time.sleep(0.05)
        assert w._handshake_install_inbox.empty()
        w._nixl_shutting_down = True
    t.join(timeout=2.0)
    assert len(err) == 1
    assert isinstance(err[0], RuntimeError)
    assert "NIXL shutdown in progress" in str(err[0])
    assert w._handshake_install_inbox.empty()

    # 3) Already-enqueued task left behind when writer stops is failed by shutdown().
    w2 = object.__new__(_W)
    w2._nixl_lifecycle_lock = threading.RLock()
    w2._nixl_shutting_down = False
    w2._stager = None
    w2._pipeline = None
    w2._push_writer_thread = None
    w2._recovery = None
    w2._ctrl_listener_stop = None
    w2._ctrl_listener_thread = None
    w2._sending_transfers = {}
    w2._sending_transfers_lock = threading.Lock()
    w2._push_writer_wake = threading.Event()
    w2._writer_is_live = lambda: True
    w2._remote_sessions = {}
    w2._handshake_install_inbox = queue.Queue()
    w2._fetch_and_validate_handshake = lambda *a, **kw: []

    waiter_err = []

    def _wait_in_handshake():
        try:
            w2._nixl_handshake("127.0.0.1", 5555, 1, "eng-p0", 1)
        except Exception as e:
            waiter_err.append(e)

    t_wait = threading.Thread(target=_wait_in_handshake)
    t_wait.start()
    assert w2._push_writer_wake.wait(timeout=1.0)
    assert not w2._handshake_install_inbox.empty()

    # Simulate writer having exited before draining the task.
    w2._writer_is_live = lambda: False
    w2.shutdown()
    t_wait.join(timeout=2.0)
    assert not t_wait.is_alive()
    assert w2._handshake_install_inbox.empty()
    assert len(waiter_err) == 1
    assert isinstance(waiter_err[0], RuntimeError)
    assert "NIXL shutdown in progress" in str(waiter_err[0])


def test_shutdown_drains_handshake_inbox_and_stops_executors_when_writer_hangs():
    import queue
    import threading

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake as hs,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorkerMixin,
    )

    events = []

    class _Base:
        def shutdown(self):
            events.append("super_shutdown")

    class _W(IluNixlPushConnectorWorkerMixin, _Base):
        pass

    w = object.__new__(_W)
    w._nixl_lifecycle_lock = threading.RLock()
    w._nixl_shutting_down = False
    w._stager = None
    w._pipeline = None
    w._ctrl_listener_stop = None
    w._ctrl_listener_thread = None
    w._sending_transfers = {}
    w._sending_transfers_lock = threading.Lock()
    w._push_writer_stop = threading.Event()
    w._push_writer_wake = threading.Event()
    w._push_writer_thread = NS(
        join=lambda timeout=2: events.append(("writer_join", timeout)),
        is_alive=lambda: True,
    )
    w._writer_is_live = lambda: False
    w._recovery = NS(shutdown=lambda: events.append("recovery_shutdown"))
    w._handshake_initiation_executor = NS(
        shutdown=lambda wait=True: events.append(("executor_shutdown", wait))
    )
    w._handshake_install_inbox = queue.Queue()
    fut = Future()
    w._handshake_install_inbox.put(
        hs._HandshakeInstallTask(
            engine_id="eng-p0",
            host="127.0.0.1",
            port=5555,
            remote_tp_size=1,
            remote_pp_size=1,
            remote_pp_split="",
            notif_agents_only=True,
            fetched_ranks=[],
            done_future=fut,
            generation=1,
        )
    )

    with pytest.raises(RuntimeError, match="writer did not stop"):
        w.shutdown()

    assert w._handshake_install_inbox.empty()
    assert isinstance(fut.exception(), RuntimeError)
    assert "NIXL shutdown in progress" in str(fut.exception())
    assert events == [
        ("writer_join", 2),
        "recovery_shutdown",
        ("executor_shutdown", False),
    ]
    assert w._push_writer_thread is not None


def test_drain_single_owner_inboxes_rejects_handshake_task_during_shutdown():
    import queue

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake as hs,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorkerMixin,
    )

    installed = []
    w = object.__new__(IluNixlPushConnectorWorkerMixin)
    w._nixl_shutting_down = True
    w._handshake_install_inbox = queue.Queue()
    w._install_fetched_handshake = lambda **_kw: installed.append(True) or {}

    fut = Future()
    w._handshake_install_inbox.put(
        hs._HandshakeInstallTask(
            engine_id="eng-p0",
            host="127.0.0.1",
            port=5555,
            remote_tp_size=1,
            remote_pp_size=1,
            remote_pp_split="",
            notif_agents_only=True,
            fetched_ranks=[],
            done_future=fut,
            generation=1,
        )
    )
    w._drain_single_owner_inboxes()

    assert installed == []
    assert w._handshake_install_inbox.empty()
    assert isinstance(fut.exception(), RuntimeError)
    assert "NIXL shutdown in progress" in str(fut.exception())


def test_shutdown_fails_already_dequeued_handshake_when_writer_hangs():
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        handshake as hs,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
        IluNixlPushConnectorWorkerMixin,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    events = []
    install_entered = threading.Event()
    release_install = threading.Event()
    writer_errors = []

    class _Base:
        def shutdown(self):
            events.append("super_shutdown")

    class _W(
        IluNixlPushConnectorWorkerMixin, hs.HandshakeMixin, RegistrationMixin, _Base
    ):
        pass

    w = object.__new__(_W)
    w._nixl_lifecycle_lock = threading.RLock()
    w._nixl_shutting_down = False
    w._stager = None
    w._pipeline = None
    w._ctrl_listener_stop = None
    w._ctrl_listener_thread = None
    w._sending_transfers = {}
    w._sending_transfers_lock = threading.Lock()
    w._remote_sessions = {}
    w._push_writer_stop = threading.Event()
    w._push_writer_wake = threading.Event()
    w._handshake_install_inbox = queue.Queue()
    w._pending_handshake_install_lock = threading.Lock()
    w._pending_handshake_install_futures = set()
    w._recovery = NS(shutdown=lambda: events.append("recovery_shutdown"))
    w._fetch_and_validate_handshake = lambda *a, **kw: []

    def _blocking_install(**_kw):
        install_entered.set()
        release_install.wait(timeout=5.0)
        return {0: "late-agent"}

    w._install_fetched_handshake = _blocking_install

    def _writer_loop():
        try:
            while not w._push_writer_stop.is_set():
                w._drain_single_owner_inboxes()
                w._push_writer_wake.wait(timeout=0.05)
                w._push_writer_wake.clear()
        except Exception as exc:
            writer_errors.append(exc)

    writer = threading.Thread(target=_writer_loop, daemon=True)
    w._push_writer_thread = writer
    w._writer_is_live = writer.is_alive
    writer.start()

    executor = ThreadPoolExecutor(max_workers=1)
    w._handshake_initiation_executor = executor
    hs_fut = executor.submit(w._nixl_handshake, "127.0.0.1", 5555, 1, "eng-p0", 1)
    try:
        assert install_entered.wait(timeout=2.0)
        assert w._handshake_install_inbox.empty()

        with pytest.raises(RuntimeError, match="writer did not stop"):
            w.shutdown()

        # The dequeued in-flight waiter must wake immediately while install is stuck.
        with pytest.raises(RuntimeError, match="NIXL shutdown in progress"):
            hs_fut.result(timeout=1.0)
        assert events == ["recovery_shutdown"]
        assert w._push_writer_thread is writer
    finally:
        release_install.set()
        writer.join(timeout=2.0)
        executor.shutdown(wait=True)

    assert not writer.is_alive()
    assert writer_errors == []
    assert isinstance(hs_fut.exception(), RuntimeError)
    assert "NIXL shutdown in progress" in str(hs_fut.exception())
    assert w._pending_handshake_install_futures == set()
