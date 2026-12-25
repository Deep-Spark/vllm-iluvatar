# SPDX-License-Identifier: Apache-2.0
"""Heterogeneous DSv4.1 worker pre-metadata ACK reconciliation."""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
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
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    IluNixlPushConnectorWorkerMixin,
)

P_SPLIT = "2,3,3,3,3,2,3,21"
RID = "req-hetero-worker"
EXPECTED = ((1, 0), (3, 0), (5, 0), (7, 0))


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


def _make_worker(*, pp_rank=1, pp_split="2,38"):
    w = object.__new__(IluNixlPushConnectorWorkerMixin)
    w.dsv41_layout = _layout()
    w.pp_rank = pp_rank
    w.pp_split = pp_split
    w.tp_rank = 0
    w.world_size = 1
    w._remote_pp_split_by_engine = {}
    w._remote_kv_layer_end_by_engine = {}
    w.transfer_topo = SimpleNamespace(tp_ratio=lambda _n: 1)
    w.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
    w._pending_completion_notifs = queue.Queue()
    w.consumer_notification_counts_by_req = defaultdict(int)
    w._recv_notif_bitsets = defaultdict(set)
    w._recv_cancel_bitsets = defaultdict(set)
    w._recving_metadata = {}
    w._recving_transfers = {}
    w._failed_recv_reqs = queue.Queue()
    w._failed_pre_recvs = set()
    w.pre_recvs = set()
    w._recovery = None
    w._settled_recv_bases = {}
    w._aborted_recv_reqs = set()
    return w


def _meta(req_id):
    return SimpleNamespace(
        remote=SimpleNamespace(engine_id="prefill", request_id=req_id),
        remote_pp_split=P_SPLIT,
        tp_size=1,
    )


def _ok(coord, *, pp_producers=4, tp_size=1):
    return format_push_notif(
        RID,
        tp_size,
        pp_producers,
        src_pp=coord[0],
        src_tp=coord[1],
        status="OK",
    )


def _cancel(coord, *, pp_producers=4, tp_size=1):
    return format_push_notif(
        RID,
        tp_size,
        pp_producers,
        src_pp=coord[0],
        src_tp=coord[1],
        status="CANCEL",
    )


def test_pre_metadata_ok_quorum_prunes_wrong_coords_then_completes():
    w = _make_worker()
    for coord in ((1, 0), (2, 0), (3, 0), (4, 0)):
        w._pending_completion_notifs.put(_ok(coord))
    w._get_new_notifs()
    assert RID in w.pre_recvs
    assert RID not in w._recving_transfers

    w._recving_metadata[RID] = _meta(RID)
    w._link_pre_recvs()
    assert RID in w.pre_recvs
    assert RID not in w._recving_transfers
    assert w._recv_notif_bitsets["recv:" + RID] == {(1, 0), (3, 0)}
    assert w.get_push_observability_stats()["duplicate_notifs_ignored"] == 2

    w._pending_completion_notifs.put(_ok((5, 0)))
    w._pending_completion_notifs.put(_ok((7, 0)))
    w._get_new_notifs()
    assert RID in w._recving_transfers
    assert RID not in w.pre_recvs


def test_pre_metadata_ok_legacy_anonymous_quorum_still_completes():
    w = _make_worker()
    for _ in range(4):
        w._pending_completion_notifs.put(format_push_notif(RID, 1, 4))
    w._get_new_notifs()
    assert RID in w.pre_recvs
    w._recving_metadata[RID] = _meta(RID)
    w._link_pre_recvs()
    assert RID in w._recving_transfers
    assert RID not in w.pre_recvs


def test_pre_metadata_cancel_quorum_prunes_wrong_coords_then_fails():
    w = _make_worker()
    for coord in ((1, 0), (2, 0), (3, 0), (4, 0)):
        w._pending_completion_notifs.put(_cancel(coord))
    w._get_new_notifs()
    assert RID in w._failed_pre_recvs
    assert w._failed_recv_reqs.empty()

    w._recving_metadata[RID] = _meta(RID)
    w._link_pre_recvs()
    assert RID in w._failed_pre_recvs
    assert w._failed_recv_reqs.empty()
    assert w._recv_cancel_bitsets["recv:" + RID] == {(1, 0), (3, 0)}

    w._pending_completion_notifs.put(_cancel((5, 0)))
    w._get_new_notifs()
    assert w._failed_recv_reqs.empty()
    w._pending_completion_notifs.put(_cancel((7, 0)))
    w._get_new_notifs()
    assert w._failed_recv_reqs.get_nowait() == RID
    assert not w._failed_pre_recvs


def test_source_free_decode_slice_pre_metadata_completes_after_link():
    w = _make_worker(pp_rank=0)
    w._pending_completion_notifs.put(
        format_push_notif(RID, 1, 0, src_pp=0, src_tp=0, status="OK")
    )
    w._get_new_notifs()
    assert RID in w.pre_recvs
    w._recving_metadata[RID] = _meta(RID)
    w._link_pre_recvs()
    assert RID in w._recving_transfers
    assert RID not in w.pre_recvs


@pytest.mark.parametrize("notice", [_ok, _cancel], ids=["OK", "CANCEL"])
def test_partial_pre_metadata_evidence_rechecked_before_counting_new_ack(notice):
    w = _make_worker()
    w._pending_completion_notifs.put(notice((2, 0)))
    w._get_new_notifs()
    # One unexpected notification is below the anonymous quorum. Metadata
    # arrives before the last three actual writers report.
    w._recving_metadata[RID] = _meta(RID)
    w._link_pre_recvs()
    for coord in EXPECTED[:-1]:
        w._pending_completion_notifs.put(notice(coord))
    w._get_new_notifs()
    assert RID not in w._recving_transfers
    assert w._failed_recv_reqs.empty()
    w._pending_completion_notifs.put(notice(EXPECTED[-1]))
    w._get_new_notifs()
    if notice is _cancel:
        assert w._failed_recv_reqs.get_nowait() == RID
        assert RID not in w._recving_transfers
    else:
        assert RID in w._recving_transfers
    assert w._failed_recv_reqs.empty()
    assert w.get_push_observability_stats()["duplicate_notifs_ignored"] == 1


def test_pre_metadata_cancel_legacy_anonymous_quorum_completes_without_origin_coord(
    monkeypatch,
):
    """Coordinate-less early CANCEL succeeds on slices excluding (0, 0) (D_PP=2 pp1 & D_TP=2/P_TP=4 tp1)."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        PushNotifParsed,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        push_worker as push_worker_mod,
    )

    def _parse_anon_cancel(msg: str) -> PushNotifParsed:
        req_id, tp_str, pp_str = msg.split(":")
        return PushNotifParsed(
            req_id=req_id,
            tp_size=int(tp_str),
            pp_producers=int(pp_str),
            src_pp=None,
            src_tp=None,
            status="CANCEL",
        )

    monkeypatch.setattr(push_worker_mod, "parse_push_notif", _parse_anon_cancel)

    # Case 1: D_PP=2 pp_rank=1 expecting ((1, 0), (3, 0), (5, 0), (7, 0)) — excludes (0, 0).
    w_pp = _make_worker(pp_rank=1, pp_split="2,38")
    for _ in range(4):
        w_pp._pending_completion_notifs.put(f"{RID}:1:4".encode())
    w_pp._get_new_notifs()
    assert RID in w_pp._failed_pre_recvs
    assert w_pp._failed_recv_reqs.empty()
    # _recv_cancel_bitsets must only store real coordinates (never dummy (len, 0)).
    assert "recv:" + RID not in w_pp._recv_cancel_bitsets
    assert w_pp._recv_cancel_anonymous_counts_by_req["recv:" + RID] == 4

    w_pp._recving_metadata[RID] = _meta(RID)
    w_pp._link_pre_recvs()
    assert w_pp._failed_recv_reqs.get_nowait() == RID
    assert not w_pp._failed_pre_recvs
    assert "recv:" + RID not in w_pp._recv_cancel_anonymous_counts_by_req

    # Case 2: D_TP=2, P_TP=4, tp_rank=1 expecting ((0, 2), (0, 3)) — excludes (0, 0).
    # One early anonymous CANCEL is below the resolved quorum (2), so it stays pending
    # until the second anonymous CANCEL arrives.
    w_tp = _make_worker(pp_rank=0, pp_split="40")
    w_tp.tp_rank = 1
    w_tp.world_size = 2
    w_tp.transfer_topo = SimpleNamespace(tp_ratio=lambda n: n // 2)
    w_tp._pending_completion_notifs.put(f"{RID}:1:1".encode())
    w_tp._get_new_notifs()
    assert RID in w_tp._failed_pre_recvs
    assert "recv:" + RID not in w_tp._recv_cancel_bitsets
    assert w_tp._recv_cancel_anonymous_counts_by_req["recv:" + RID] == 1

    w_tp._recving_metadata[RID] = SimpleNamespace(
        remote=SimpleNamespace(engine_id="prefill", request_id=RID),
        remote_pp_split="40",
        tp_size=4,
    )
    w_tp._link_pre_recvs()
    assert RID in w_tp._failed_pre_recvs
    assert w_tp._failed_recv_reqs.empty()

    w_tp._pending_completion_notifs.put(f"{RID}:4:1".encode())
    w_tp._get_new_notifs()
    assert w_tp._failed_recv_reqs.get_nowait() == RID
    assert not w_tp._failed_pre_recvs
    assert "recv:" + RID not in w_tp._recv_cancel_anonymous_counts_by_req


def test_pre_metadata_err_is_a_terminal_failure_without_cancel_quorum():
    w = _make_worker()
    w._pending_completion_notifs.put(
        format_push_notif(RID, 1, 4, src_pp=1, src_tp=0, status="ERR")
    )
    w._get_new_notifs()
    assert RID in w._failed_pre_recvs
    w._recving_metadata[RID] = _meta(RID)
    w._link_pre_recvs()
    w._link_pre_recvs()
    assert w._failed_recv_reqs.get_nowait() == RID
    assert w._failed_recv_reqs.empty()
    assert not w._failed_pre_recvs
    assert RID not in w._recving_transfers


def test_late_ok_after_settlement_cannot_seed_the_next_pre_receive():
    w = _make_worker()
    w._settled_recv_bases[RID] = time.perf_counter()
    for coord in EXPECTED:
        w._pending_completion_notifs.put(_ok(coord))
    w._get_new_notifs()
    assert not w.pre_recvs
    assert not w._recv_notif_bitsets


def test_pre_metadata_err_takes_precedence_over_late_ok_quorum():
    w = _make_worker()
    w._pending_completion_notifs.put(
        format_push_notif(RID, 1, 4, src_pp=1, src_tp=0, status="ERR")
    )
    for coord in EXPECTED:
        w._pending_completion_notifs.put(_ok(coord))
    w._get_new_notifs()
    w._recving_metadata[RID] = _meta(RID)
    w._link_pre_recvs()
    assert w._failed_recv_reqs.get_nowait() == RID
    assert RID not in w._recving_transfers
    assert not w.pre_recvs


def test_source_free_slice_with_active_recovery_uses_only_scoped_terminal():
    w = _make_worker(pp_rank=0)
    w._recovery = SimpleNamespace(active={RID: "epoch"})
    w._recving_metadata[RID] = _meta(RID)
    w._complete_empty_d_recvs([RID])
    assert RID not in w._recving_transfers
    assert w._failed_recv_reqs.empty()


def _metadata(retries, *, pp_split="8,32"):
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _make_push_scheduler,
    )

    sched = _make_push_scheduler()
    cfg = sched.vllm_config
    cfg.parallel_config.pipeline_parallel_size = len(pp_split.split(","))
    cfg.parallel_config.tensor_parallel_size = 4
    cfg.use_v2_model_runner = True
    cfg.cache_config = SimpleNamespace(swa_bounded_replay=True)
    layout = _layout()
    cfg.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            model_type="deepseek_v41",
            num_hidden_layers=40,
            kv_source_layer_ids=layout.kv_source_layers,
            index_source_layer_ids=layout.index_source_layers,
            # The 1017 checkpoint includes three trailing MTP slots.
            compress_ratios=layout.compress_ratios + (0, 0, 0),
        )
    )
    sched._pp_split = pp_split
    sched._reg_retries, sched._reg_seq = retries, 0
    req = SimpleNamespace(
        request_id=RID,
        num_prompt_tokens=128,
        kv_transfer_params=dict(
            do_remote_prefill=True,
            remote_engine_id="prefill",
            remote_request_id=RID,
            remote_host="127.0.0.1",
            remote_port=6600,
            tp_size=2,
            pp_size=2,
            pp_split="14,26",
        ),
    )
    blocks = SimpleNamespace(
        get_unhashed_block_ids_all_groups=lambda: ((4, 5),),
        blocks=((SimpleNamespace(is_null=False, block_hash=None),),),
    )
    sched.update_state_after_alloc(req, blocks, num_external_tokens=128)
    return sched.build_connector_meta(SimpleNamespace())


def _registration(retries, *, pp_split="8,32"):
    return _metadata(retries, pp_split=pp_split).push_registrations[RID]


@pytest.mark.parametrize("split", ["40", "8,32"])
def test_registration_epoch_is_opt_in_and_shared_in_scheduler_metadata(split):
    legacy = _registration(0, pp_split=split)
    assert not {"reg_epoch", "reg_seq", "producer_request_id"} & legacy.keys()
    tagged = _registration(2, pp_split=split)
    assert tagged["allocation_epoch"] == tagged["reg_epoch"]
    assert tagged["reg_seq"] == 1 and tagged["producer_request_id"] == RID


def _shared_worker(pp_rank, tp_rank):
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _make_d_worker,
    )

    w = _make_d_worker()
    w.dsv41_layout = _layout()
    w.pp_rank, w.pp_split = pp_rank, "8,32"
    w.pp_world_size = 2
    w.tp_rank, w.world_size = tp_rank, 4
    w._remote_agents = {"prefill": {0: "src0", 2: "src2"} if pp_rank else {0: "src0"}}
    w._handshake_lock = threading.Lock()
    w._remote_sessions = {}
    w._engine_last_active = {}
    w._session_accepts_work = lambda eid: eid == "prefill"
    w._push_registration_timeout = w._max_lease_duration = 480.0
    w._recving_metadata[RID] = _meta(RID)
    w._recving_metadata[RID].tp_size = 2
    w._recving_metadata[RID].remote_pp_split = "14,26"
    w.kv_transfer_config.kv_connector_extra_config = {
        "push_registration_max_retries": 2
    }
    w.sent = []
    w.nixl_wrapper = SimpleNamespace(
        send_notif=lambda agent, notif_msg: w.sent.append((agent, notif_msg))
    )
    w._recovery = recovery.RegistrationRecovery(w)
    w._recovery.peers["prefill"] = {0: True, 2: True}
    w._recovery.peer_writers["prefill"] = {0, 2}
    return w


def _result(epoch, pp_rank, count=2, *, status="OK"):
    body = format_push_notif(RID, 2, count, src_pp=pp_rank, src_tp=0, status=status)
    return recovery.REG_RESULT + msgspec.msgpack.encode((epoch, "prefill", body))


def test_shared_pp_leaders_publish_once_and_reconcile_early_tp_follower():
    data = _registration(2)
    epoch = data["allocation_epoch"]
    for pp, tp, send_agents in ((0, 0, ["src0"]), (1, 0, ["src2"]), (1, 1, [])):
        w = _shared_worker(pp, tp)
        rec = w._recovery
        assert w._registration_stages(2, "14,26") == ([0, 1] if pp else [0])
        assert w._registration_has_other_sender(data) is bool(pp or tp)
        rec.activate(RID, epoch, time.perf_counter() + 480, shared=bool(pp or tp))
        if pp:
            # The first PP sender can finish before the follower installs its
            # local registration. Wrong epochs and transport peers do not count.
            rec.consume(_result("b" * 32, 0), "src0")
            rec.consume(_result(epoch, 1), "src0")
            rec.consume(_result(epoch, 0), "src0")
        w._do_send_reg_notif(RID, data)
        assert [a for a, _ in w.sent] == send_agents
        for _, raw in w.sent:
            decoded = decode_push_reg_wire(raw[len(recovery.PUSH_REG_NOTIF_PREFIX) :])
            assert decoded["reg_epoch"] == epoch
        state = rec.pending[RID]
        if pp:
            assert state.completed == {0} and not state.settled
            rec.consume(_result(epoch, 1), "src2")
        else:
            rec.consume(_result(epoch, 0, count=1), "src0")
        rec.deliver_terminals()
        assert state.settled and RID in w._recving_transfers
        rec.finished(RID, False)
        assert rec._legacy_inflight == 0
        rec.shutdown()


def _start_shared(*, follower=False, legacy_peer=False, retries=2):
    data = _registration(retries)
    w = _shared_worker(1, int(follower))
    rec = w._recovery
    if legacy_peer:
        rec.peers.clear()
    epoch = data["allocation_epoch"]
    rec.activate(RID, epoch, time.perf_counter() + 480, shared=True)
    return w, rec, data, epoch


def test_shared_pp_retry_only_reaches_the_local_publishers_writers():
    w, rec, data, epoch = _start_shared()
    w._do_send_reg_notif(RID, data)
    state = rec.pending[RID]
    assert state.writers == {0, 2}
    assert state.send_ranks == {2}
    rec._tick(state.next_send)
    assert [a for a, _ in w.sent] == ["src2", "src2"]
    assert w.sent[0] == w.sent[1]
    rec.consume(_result(epoch, 1), "src2")
    assert not state.settled
    rec.consume(_result(epoch, 0), "src0")
    assert state.settled
    rec.deliver_terminals()
    assert RID in w._recving_transfers
    rec.finished(RID, False)
    rec.shutdown()


def test_shared_pp_early_cancel_must_prevent_publication_and_wait_for_quorum():
    w, rec, data, epoch = _start_shared()
    for _ in range(2):
        rec.consume(_result(epoch, 0, status="CANCEL"), "src0")
    w._do_send_reg_notif(RID, data)
    assert [a for a, _ in w.sent] == ["src2"]
    wire = decode_push_reg_wire(w.sent[0][1][len(recovery.PUSH_REG_NOTIF_PREFIX) :])
    assert wire["cancel_active_recv"] and not wire["local_block_ids"]
    rec.deliver_terminals()
    assert w._failed_recv_reqs.empty()
    rec.consume(_result(epoch, 1, status="CANCEL"), "src2")
    rec.deliver_terminals()
    assert w._failed_recv_reqs.get_nowait() == RID
    assert RID not in w._recving_transfers
    rec.finished(RID, True)
    rec.shutdown()


def test_shared_tp_follower_rejects_untagged_completion_for_tagged_epoch():
    w, rec, data, epoch = _start_shared(follower=True)
    w._do_send_reg_notif(RID, data)
    for pp in range(2):
        rec.consume(format_push_notif(RID, 2, 2, src_pp=pp, src_tp=0), f"src{2 * pp}")
    assert not rec.pending[RID].completed
    for pp in range(2):
        rec.consume(_result(epoch, pp), f"src{2 * pp}")
    rec.deliver_terminals()
    assert RID in w._recving_transfers and not w.sent
    rec.finished(RID, False)
    rec.shutdown()


@pytest.mark.parametrize(("retries", "legacy_peer"), [(0, False), (2, True)])
def test_shared_pp_keeps_legacy_wire_and_never_retries_without_negotiation(
    retries, legacy_peer
):
    w, rec, data, epoch = _start_shared(retries=retries, legacy_peer=legacy_peer)
    w._do_send_reg_notif(RID, data)
    state = rec.pending[RID]
    assert not state.reliable
    rec._tick(state.next_send)
    assert len(w.sent) == 1
    wire = decode_push_reg_wire(w.sent[0][1][len(recovery.PUSH_REG_NOTIF_PREFIX) :])
    assert (
        not {"reg_seq", "reg_epoch", "allocation_epoch", "producer_request_id"}
        & wire.keys()
    )
    rec.consume(_result(epoch, 0), "src0")
    assert not state.completed
    for pp in range(2):
        rec.consume(format_push_notif(RID, 2, 2, src_pp=pp, src_tp=0), f"src{2 * pp}")
    assert state.settled
    rec.deliver_terminals()
    assert RID in w._recving_transfers
    rec.finished(RID, False)
    assert rec._legacy_inflight == 0
    rec.shutdown()


def test_shared_pp_retry_rejects_a_cut_inside_a_kv_group():
    with pytest.raises(ValueError, match="cannot cut inside a KV-sharing group"):
        _registration(2, pp_split="5,35")


def _activate_follower(retries, legacy_peer):
    metadata = _metadata(retries)
    w = _shared_worker(1, 1)
    w._recving_metadata.clear()
    w._ensure_handshake = lambda *args, **kwargs: None
    w._recovery.limit = retries
    if legacy_peer:
        w._recovery.peers.clear()
    w.start_load_kv(metadata)
    rid, data = w._reg_send_inbox.get_nowait()
    epoch = data["allocation_epoch"]
    assert w._recovery.active == {RID: epoch}
    assert w._expected_d_producer_coords(RID) == ((0, 0), (1, 0))
    return w, rid, data


def _legacy_result(pp, status="OK"):
    return format_push_notif(RID, 2, 2, src_pp=pp, src_tp=0, status=status)


@pytest.mark.parametrize(
    ("retries", "legacy_peer"), [(0, False), (2, False), (2, True)]
)
@pytest.mark.parametrize("first_handshake", [False, True])
def test_scheduler_to_follower_worker_shares_epoch_across_partial_handshake(
    retries, legacy_peer, first_handshake
):
    w, rid, data = _activate_follower(retries, legacy_peer)

    def result(pp):
        if retries and not legacy_peer:
            return _result(data["reg_epoch"], pp)
        return _legacy_result(pp)

    w._recovery.consume(result(0), "src0")
    w._recovery.consume(result(0), b"src0")
    if first_handshake:
        # The real initial _ensure_handshake establishes generation 1.
        w._engine_generations = {"prefill": 1}
        w._remote_sessions["prefill"] = SimpleNamespace(generation=1)
    w._send_registration_to_p(rid, data)
    w._get_new_notifs()
    assert not w.sent and RID not in w._recving_transfers
    assert w._recovery.pending[rid].completed == {0}
    w._recovery.consume(result(1), "src2")
    w._get_new_notifs()
    assert RID in w._recving_transfers
    w._recovery.finished(RID, False)
    assert not w._recovery.pending and not w._recovery._early_results
    w._recovery.shutdown()


@pytest.mark.parametrize(("retries", "legacy_peer"), [(0, False), (2, True)])
@pytest.mark.parametrize("status", ["ERR", "CANCEL"])
def test_follower_legacy_early_error_or_cancel_wins_over_early_and_late_ok(
    retries, legacy_peer, status, monkeypatch
):
    monkeypatch.setattr(recovery, "MAX_RECORDS", 2)
    w, rid, data = _activate_follower(retries, legacy_peer)
    rec = w._recovery
    rec.consume(_legacy_result(0), "src0")
    rec.consume(_legacy_result(1), "src2")
    rec.consume(_legacy_result(0, status), "src0")
    w._send_registration_to_p(rid, data)
    rec.consume(_legacy_result(1), "src2")
    w._get_new_notifs()
    assert RID not in w._recving_transfers
    assert rec.pending[rid].cancelling
    if status == "CANCEL":
        assert w._failed_recv_reqs.empty()
        rec.consume(_legacy_result(1, "CANCEL"), "src2")
        w._get_new_notifs()
    assert w._failed_recv_reqs.get_nowait() == RID
    assert w._failed_recv_reqs.empty()
    rec.shutdown()


def test_follower_legacy_pending_window_revalidates_source_coords_and_bound(
    monkeypatch,
):
    w, rid, data = _activate_follower(0, False)
    rec = w._recovery
    monkeypatch.setattr(recovery, "MAX_RECORDS", 2)
    for _ in range(3):
        rec.consume(_legacy_result(0), "other")
    rec.consume(_legacy_result(0), "src2")
    rec.consume(_legacy_result(1), "src2")
    assert rec._early_count == 2
    w._send_registration_to_p(rid, data)
    assert rec._early_count == 0
    assert not rec.pending[RID].completed
    rec.shutdown()


@pytest.mark.parametrize("bound", [False, True])
def test_follower_legacy_same_name_cannot_reuse_an_old_receive(bound):
    w, rid, data = _activate_follower(0, False)
    rec = w._recovery
    rec.consume(_legacy_result(0), "src0")
    if bound:
        w._send_registration_to_p(rid, data)
        rec.consume(_legacy_result(1), "src2")
        rec.deliver_terminals()
        assert rid in w._recving_transfers
    rec.finished(rid, failed=not bound)
    w._recving_transfers.clear()
    assert rec._early_count == 0
    data["allocation_epoch"] = "b" * 32
    rec.activate(rid, data["allocation_epoch"], time.perf_counter() + 480, shared=True)
    rec.consume(_legacy_result(0), "src0")
    w._send_registration_to_p(rid, data)
    rec.consume(_legacy_result(1), "src2")
    rec.deliver_terminals()
    assert rid not in w._recving_transfers
    assert w._failed_recv_reqs.get_nowait() == rid
    rec.shutdown()


def test_follower_legacy_nonactivated_and_expired_windows_do_not_cache():
    w = _shared_worker(1, 1)
    rec = w._recovery
    assert not rec.consume(_legacy_result(0), "src0")
    assert not rec._early_count
    rec.activate(RID, "a" * 32, time.perf_counter() - 1, shared=True)
    assert rec.consume(_legacy_result(0), "src0")
    assert not rec._early_count
    rec.shutdown()


def test_follower_may_reuse_wire_name_only_after_legacy_lease_expires(monkeypatch):
    w, rid, data = _activate_follower(0, False)
    rec = w._recovery
    w._send_registration_to_p(rid, data)
    for pp in (0, 1):
        rec.consume(_legacy_result(pp), f"src{2 * pp}")
    rec.deliver_terminals()
    rec.finished(rid, False)
    now = time.perf_counter() + w._max_lease_duration + 1
    monkeypatch.setattr(recovery, "time", SimpleNamespace(perf_counter=lambda: now))
    data["allocation_epoch"] = "b" * 32
    rec.activate(rid, data["allocation_epoch"], now + 480, shared=True)
    rec.consume(_legacy_result(0), "src0")
    w._send_registration_to_p(rid, data)
    assert rec.pending[rid].completed == {0}
    rec.shutdown()


@pytest.mark.parametrize("end", [8, 20, 21, None])
def test_producer_bound_must_cover_every_source_before_receive_completion(end):
    w, rec, data, _epoch = _start_shared()
    w._remote_pp_split_by_engine = {"prefill": "14,26"}
    w._remote_kv_layer_end_by_engine = {"prefill": end}
    w._hetero_cfg = SimpleNamespace(enabled=False)
    peer = SimpleNamespace(kv_layer_end=end)
    if end in (8, 20):
        with pytest.raises(ValueError, match="kv_layer_end"):
            w._validate_wire_compatibility(peer)
        with pytest.raises(ValueError, match="kv_layer_end"):
            w._expected_d_producer_coords(RID)
    else:
        w._validate_wire_compatibility(peer)
        assert w._expected_d_producer_coords(RID) == ((0, 0), (1, 0))
    w._do_send_reg_notif(RID, data)
    rec.deliver_terminals()
    assert RID not in w._recving_transfers
    if end in (8, 20):
        assert not w.sent and RID not in rec.pending
        assert w._failed_recv_reqs.get_nowait() == RID
    else:
        assert rec.pending[RID].expected_writers == {0, 2}
        assert w._failed_recv_reqs.empty()
    rec.shutdown()


@pytest.mark.parametrize(
    "mismatch", ["local_split", "local_tp", "remote_split", "remote_pp", "cached_peer"]
)
def test_registration_rejects_stale_geometry_before_publishing(mismatch):
    w, rec, data, epoch = _start_shared()
    if mismatch == "local_split":
        # A stale split must not turn a real writer slice into an empty one.
        w.pp_rank = 0
        data["decode_pp_split"] = "2,38"
    elif mismatch == "local_tp":
        data["decode_tp_size"] = 2
    elif mismatch == "remote_split":
        data["remote_pp_split"] = "14,,26"
    elif mismatch == "remote_pp":
        data["remote_pp_size"] = 3
    elif mismatch == "cached_peer":
        w._remote_pp_split_by_engine = {"prefill": "8,32"}
    w._do_send_reg_notif(RID, data)
    rec.deliver_terminals()
    assert not w.sent and RID not in w._recving_transfers
    assert w._failed_recv_reqs.get_nowait() == RID
    rec.finished(RID, True)
    assert not rec._early_results
    rec.shutdown()


def test_tagged_early_results_expire_on_new_allocation_and_peer_generation():
    w, rec, data, epoch = _start_shared(follower=True)
    rec.consume(_result(epoch, 0), "src0")
    rec.finished(RID, True)
    assert rec._early_count == 0
    replacement = "b" * 32
    data.update(reg_epoch=replacement, allocation_epoch=replacement)
    rec.activate(RID, replacement, time.perf_counter() + 480, shared=True)
    rec.consume(_result(epoch, 0), "src0")
    w._remote_sessions["prefill"] = SimpleNamespace(generation=1)
    rec.consume(_result(replacement, 1), "src2")
    w._remote_sessions["prefill"] = SimpleNamespace(generation=2)
    w._do_send_reg_notif(RID, data)
    assert not rec.pending[RID].completed
    assert rec._early_count == 0
    rec.shutdown()


def test_legacy_early_result_does_not_cross_peer_reconnect():
    w, rid, data = _activate_follower(0, False)
    w._remote_sessions["prefill"] = SimpleNamespace(generation=1)
    w._recovery.consume(_legacy_result(0), "src0")
    w._remote_sessions["prefill"] = SimpleNamespace(generation=2)
    w._send_registration_to_p(rid, data)
    w._recovery.consume(_legacy_result(1), "src2")
    assert w._recovery.pending[RID].completed == {2}
    w._recovery.shutdown()


def _before_activation():
    metadata = _metadata(2)
    w = _shared_worker(1, 1)
    w._recving_metadata.clear()
    w._ensure_handshake = lambda *args, **kwargs: None
    w._remote_sessions["prefill"] = SimpleNamespace(
        generation=1, is_draining_or_stuck=False
    )
    return w, metadata, metadata.push_registrations[RID]["reg_epoch"]


def _start_follower(w, metadata):
    w.start_load_kv(metadata)
    rid, data = w._reg_send_inbox.get_nowait()
    w._send_registration_to_p(rid, data)
    return w._recovery.pending[rid]


def test_tagged_peer_completion_before_activation_requires_full_identity():
    w, meta, epoch = _before_activation()
    rec = w._recovery
    for _ in range(3):
        assert rec.consume(_result(epoch, 0), "src0")
    assert not rec.pending and not rec.active and not rec._early_results
    assert not w._recving_transfers
    state = _start_follower(w, meta)
    assert state.completed == {0} and not state.settled
    rec.consume(_result(epoch, 1), "src2")
    w._get_new_notifs()
    assert RID in w._recving_transfers
    assert not rec._preactivation and not rec._early_count
    rec.finished(RID, False)
    rec.shutdown()


@pytest.mark.parametrize(
    "mismatch", ["rid", "epoch", "engine", "source", "coord", "generation", "protocol"]
)
def test_unbound_result_cannot_complete_a_different_allocation(mismatch):
    w, meta, epoch = _before_activation()
    rec = w._recovery
    rid = "another" if mismatch == "rid" else RID
    eid = "another" if mismatch == "engine" else "prefill"
    source = "other" if mismatch == "source" else "src0"
    old = "b" * 32 if mismatch == "epoch" else epoch
    pp = 1 if mismatch == "coord" else 0
    body = format_push_notif(rid, 2, 2, src_pp=pp, src_tp=0)
    rec.consume(recovery.REG_RESULT + msgspec.msgpack.encode((old, eid, body)), source)
    if mismatch == "generation":
        w._remote_sessions["prefill"].generation = 2
    if mismatch == "protocol":
        rec.peers.clear()
    state = _start_follower(w, meta)
    assert not state.completed and not state.settled
    rec.shutdown()


def test_unbound_results_are_bounded_and_expire_without_new_messages(monkeypatch):
    w, meta, epoch = _before_activation()
    rec = w._recovery
    now = time.perf_counter()
    monkeypatch.setattr(recovery, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(recovery, "MAX_PREACTIVATION_RESULTS", 1)
    rec.consume(_result(epoch, 0), "src0")
    rec.consume(_result(epoch, 1), "src2")
    assert len(rec._preactivation) == 1
    assert 0 < rec.progress() <= recovery.PREACTIVATION_TTL_S
    now += recovery.PREACTIVATION_TTL_S + 1
    rec.progress()
    assert not rec._preactivation
    assert not _start_follower(w, meta).completed
    rec.shutdown()


@pytest.mark.parametrize("activated", [False, True])
@pytest.mark.parametrize("status", ["ERR", "CANCEL"])
def test_failure_replaces_a_buffered_ok_even_at_capacity(
    monkeypatch, activated, status
):
    w, meta, epoch = _before_activation()
    rec = w._recovery
    monkeypatch.setattr(recovery, "MAX_RECORDS", 1)
    monkeypatch.setattr(recovery, "MAX_PREACTIVATION_RESULTS", 1)
    if activated:
        w.start_load_kv(meta)
    rec.consume(_result(epoch, 0), "src0")
    rec.consume(_result(epoch, 0, status=status), "src0")
    rec.consume(_result(epoch, 0), "src0")
    if not activated:
        w.start_load_kv(meta)
    rid, data = w._reg_send_inbox.get_nowait()
    w._send_registration_to_p(rid, data)
    assert rec.pending[rid].cancelling and not rec.pending[rid].completed
    rec.consume(_result(epoch, 1), "src2")
    w._get_new_notifs()
    assert RID not in w._recving_transfers
    rec.shutdown()


@pytest.mark.parametrize(("ptp", "dtp"), [(1, 4), (2, 4), (4, 2), (8, 1), (4, 4)])
def test_worker_expected_writers_match_upstream_tp_handshake(ptp, dtp):
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology

    for dtp_rank in range(dtp):
        w = _make_worker()
        w.tp_rank, w.world_size = dtp_rank, dtp
        w.transfer_topo = TransferTopology(
            tp_rank=dtp_rank,
            tp_size=dtp,
            block_size=256,
            engine_id="decode",
            is_mla=True,
            is_mamba=False,
            total_num_kv_heads=1,
            attn_backends=[],
        )
        w._recving_metadata[RID] = _meta(RID)
        w._recving_metadata[RID].tp_size = ptp
        peers = w.transfer_topo.handshake_target_ranks(ptp)
        assert w._expected_d_producer_coords(RID) == tuple(
            (pp, tp) for pp in (1, 3, 5, 7) for tp in peers
        )


def test_missing_remote_pp_split_falls_back_to_cached_peer_split_for_d_pp4_p_pp1():
    """#109293: D PP=4 ('2,6,12,20') + P PP=1 ('40') with omitted remote_pp_split.

    D PP0 owns no source layers and must settle locally without blocking;
    D PP1 (first stage with source layers) must send PUSH_REG and heartbeats
    by falling back to ``_remote_pp_split_by_engine``; D PP2..3 act as
    followers and complete once P reports write completion.
    """
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _make_d_worker,
    )

    epoch = "a" * 32
    reg_base = {
        "request_id": RID,
        "producer_request_id": RID,
        "remote_engine_id": "prefill",
        "remote_host": "127.0.0.1",
        "remote_port": 15000,
        "remote_tp_size": 1,
        "remote_pp_size": 1,
        "remote_pp_split": "",
        "remote_dcp_size": 1,
        "decode_tp_size": 1,
        "decode_pp_size": 4,
        "decode_pp_split": "2,6,12,20",
        "reg_epoch": epoch,
        "allocation_epoch": epoch,
        "reg_seq": 1,
    }
    sent_by_pp: dict[int, list[tuple[str, bytes]]] = {}
    hb_by_pp: dict[int, list[tuple[str, bytes]]] = {}
    for pp_rank in range(4):
        w = _make_d_worker()
        w.dsv41_layout = _layout()
        w.pp_rank = pp_rank
        w.pp_world_size = 4
        w.pp_split = "2,6,12,20"
        w.tp_rank = 0
        w.world_size = 1
        w._remote_agents = {"prefill": {0: "src0"}}
        w._remote_pp_split_by_engine = {"prefill": "40"}
        w._remote_kv_layer_end_by_engine = {"prefill": 21}
        w._handshake_lock = threading.Lock()
        w._remote_sessions = {}
        w._engine_last_active = {}
        w._session_accepts_work = lambda eid: eid == "prefill"
        w._ensure_handshake = lambda *args, **kwargs: None
        w._push_registration_timeout = w._max_lease_duration = 480.0
        w._recving_metadata[RID] = SimpleNamespace(
            remote=SimpleNamespace(engine_id="prefill", request_id=RID),
            remote_pp_split="",
            tp_size=1,
        )
        w.kv_transfer_config.kv_connector_extra_config = {
            "push_registration_max_retries": 2
        }
        w.sent = []
        w.nixl_wrapper = SimpleNamespace(
            send_notif=lambda agent, notif_msg, _s=w.sent: _s.append((agent, notif_msg))
        )
        w._recovery = recovery.RegistrationRecovery(w)
        w._recovery.peers["prefill"] = {0: True}
        w._recovery.peer_writers["prefill"] = {0}
        w._recovery.activate(RID, epoch, time.perf_counter() + 480, shared=pp_rank != 1)

        w._do_send_reg_notif(RID, dict(reg_base))
        w._recovery.deliver_terminals()
        sent_by_pp[pp_rank] = list(w.sent)

        if pp_rank == 0:
            # Source-free D PP0 settles immediately without sending PUSH_REG.
            assert not w.sent
            assert RID in w._recving_transfers
            assert w._failed_recv_reqs.empty()
        else:
            state = w._recovery.pending[RID]
            assert state.expected_writers == {0}
            if pp_rank == 1:
                assert [a for a, _ in w.sent] == ["src0"]
            else:
                assert not w.sent
            body = format_push_notif(RID, 1, 1, src_pp=0, src_tp=0, status="OK")
            w._recovery.consume(
                recovery.REG_RESULT + msgspec.msgpack.encode((epoch, "prefill", body)),
                "src0",
            )
            w._recovery.deliver_terminals()
            assert state.settled and RID in w._recving_transfers
            assert w._failed_recv_reqs.empty()

        # Verify _writer_send_heartbeat also falls back to cached peer pp_split.
        w.sent.clear()
        hb_info = SimpleNamespace(
            req_ids=[RID],
            host="127.0.0.1",
            port=15000,
            tp_size=1,
            pp_size=1,
            pp_split="",
            dcp_size=1,
        )
        w._writer_send_heartbeat("prefill", hb_info)
        hb_by_pp[pp_rank] = list(w.sent)
        w._recovery.shutdown()

    assert sum(len(v) for v in sent_by_pp.values()) == 1
    assert [a for a, _ in sent_by_pp[1]] == ["src0"]
    assert sum(len(v) for v in hb_by_pp.values()) == 1
    assert [a for a, _ in hb_by_pp[1]] == ["src0"]


@pytest.mark.parametrize("pp_rank", [0, 1])
@pytest.mark.parametrize("with_recovery", [True, False])
def test_truncated_remote_pp_split_index_error_fails_recv_req(pp_rank, with_recovery):
    """#109293: truncated remote_pp_split triggering IndexError fails fast with 0 sends."""
    w, rec, data, _epoch = _start_shared()
    w.pp_rank = pp_rank
    w.pp_split = "20,20"
    if not with_recovery:
        w._recovery = None
    # Cached agents contain remote_pp_rank=1 (key=1, remote_tp_size=1),
    # while remote_pp_split has only 1 stage ("40") -> pp_stage_layer_set raises IndexError.
    # Even when pp_rank=0 is leader for stage 0, pre-validation must ensure 0 sends.
    w._remote_agents = {"prefill": {0: "src0", 1: "src1"}}
    w._ensure_handshake = lambda *args, **kwargs: None
    data["remote_tp_size"] = 1
    data["remote_pp_size"] = 2
    data["remote_pp_split"] = "40"

    w._do_send_reg_notif(RID, data)
    assert not w.sent
    assert w._failed_recv_reqs.get_nowait() == RID

    hb_info = SimpleNamespace(
        req_ids=[RID],
        host="127.0.0.1",
        port=15000,
        tp_size=1,
        pp_size=2,
        pp_split="40",
        dcp_size=1,
    )
    w._writer_send_heartbeat("prefill", hb_info)
    assert not w.sent
    rec.shutdown()
