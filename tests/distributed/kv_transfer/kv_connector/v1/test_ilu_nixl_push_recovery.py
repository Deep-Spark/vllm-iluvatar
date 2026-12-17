# SPDX-License-Identifier: Apache-2.0
"""Registration faults at the transport boundary, including real WRITE planning."""

from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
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
    parse_push_notif,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    base_worker,
    push_worker,
    recovery,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    ChunkPushReqMeta,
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
        assert "reg_epoch" not in decode_push_reg_wire(
            raw[len(PUSH_REG_NOTIF_PREFIX) :]
        )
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
    monkeypatch.setattr(push_worker, "time", NS(perf_counter=lambda: b.t))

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
