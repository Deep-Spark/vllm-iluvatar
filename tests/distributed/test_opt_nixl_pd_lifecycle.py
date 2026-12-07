# SPDX-License-Identifier: Apache-2.0
"""CPU ownership contracts using the production NIXL scheduler and worker."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import msgspec
import numpy as np
import pytest
import zmq
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl import (
    scheduler,
    worker,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.lifecycle import (
    IluReceiveLease,
    RemoteEngineSession,
    SendRequestState,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.metadata import (
    CANCEL_RECEIVE_MSG,
    QUEUED_RECEIVE_MSG,
    IluNixlReceiveWorkerMetadata,
    TransferNotificationStatus,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.scheduler import (
    NixlConnectorScheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.utils import (
    NotifyPayload,
    TransferWrapper,
)


def test_rank_readiness_waits_for_full_forward_and_publishes_once():
    engine = worker.NixlConnectorWorker.__new__(worker.NixlConnectorWorker)
    engine.is_consumer = False
    engine._connector_metadata = object()
    engine._step_rank_sends = {"r": object()}
    engine._step_layerwise_sends = {}
    engine.layer_index = 0
    ready = []
    engine._async_loop = SimpleNamespace(call_soon_threadsafe=lambda fn, arg: fn(arg))
    engine._send_ready_queue = SimpleNamespace(put_nowait=ready.append)
    record = Mock(return_value=object())
    with (
        patch.object(worker, "host_kv_enabled", return_value=False),
        patch.object(
            worker.torch.cuda,
            "current_stream",
            return_value=SimpleNamespace(record_event=record),
        ),
    ):
        engine.save_kv_layer_cuda("layer0", None, None)
        engine.save_kv_layer_cuda("layer1", None, None)
        assert not ready
        engine.complete_model_forward()
        engine.complete_model_forward()
    assert len(ready) == record.call_count == 1
    assert ready[0].layer_index == -1
    assert set(ready[0].requests) == {"r"}
    assert not engine._step_rank_sends


@pytest.mark.parametrize("finished", [False, True])
def test_cancel_waits_only_for_a_live_receive_lease(finished):
    engine = NixlConnectorScheduler.__new__(NixlConnectorScheduler)
    engine.is_consumer = True
    engine._queued_receives = {}
    engine._pending_worker_receives = {"r": "P"}
    engine._cancelled_receives = set()
    engine._reqs_not_processed_recv = set()
    engine.engine_id = "D"
    engine.prefix_state = None
    engine._get_or_connect_peer = Mock()
    engine._async_loop = SimpleNamespace(call_soon_threadsafe=lambda fn, arg: fn(arg))
    outbound = []
    engine.send_to_peer_infos = SimpleNamespace(put_nowait=outbound.append)
    request = SimpleNamespace(
        request_id="r",
        status=RequestStatus.FINISHED_ABORTED,
        kv_transfer_params={"do_remote_prefill": False},
    )
    if finished:
        engine.update_connector_output(KVConnectorOutput(finished_recving={"r"}))
    delay, _ = engine.request_finished_all_groups(request, ([1, 2],))
    assert delay == (not finished)
    assert ("r" in engine._reqs_not_processed_recv) == (not finished)
    if not finished:
        engine.update_connector_output(KVConnectorOutput(failed_recving={"r"}))
        engine.update_connector_output(KVConnectorOutput(finished_recving={"r"}))
    assert outbound == ([] if finished else [("P", (CANCEL_RECEIVE_MSG, ("r", "D")))])
    assert not engine._pending_worker_receives
    assert not engine._cancelled_receives


def test_receive_cancellation_reaches_scheduler_before_local_tp_completes():
    engine = NixlConnectorScheduler.__new__(NixlConnectorScheduler)
    engine.is_consumer = True
    engine.prefix_state = None
    engine.engine_id = "D"
    engine._pending_worker_receives = {"r": "P"}
    engine._cancelled_receives = set()
    engine._get_or_connect_peer = Mock()
    engine._async_loop = SimpleNamespace(call_soon_threadsafe=lambda f, arg: f(arg))
    outbound = []
    engine.send_to_peer_infos = SimpleNamespace(put_nowait=outbound.append)
    aggregation = KVOutputAggregator(expected_finished_count=2)
    out = aggregation.aggregate(
        [
            ModelRunnerOutput.with_kv_conn_output_only(
                KVConnectorOutput(
                    kv_connector_worker_meta=IluNixlReceiveWorkerMetadata({"r"})
                )
            ),
            ModelRunnerOutput.with_kv_conn_output_only(
                KVConnectorOutput(
                    kv_connector_worker_meta=IluNixlReceiveWorkerMetadata({"r"})
                )
            ),
        ]
    ).kv_connector_output
    assert not out.finished_recving
    engine.update_connector_output(out)
    assert outbound == [("P", (CANCEL_RECEIVE_MSG, ("r", "D")))]
    assert engine._pending_worker_receives == {"r": "P"}


def test_no_transfer_cancellation_needs_no_worker_ack():
    engine = NixlConnectorScheduler.__new__(NixlConnectorScheduler)
    engine.is_consumer = True
    engine._queued_receives = {}
    engine._pending_worker_receives = {}
    engine._reqs_not_processed_recv = set()
    request = SimpleNamespace(
        request_id="r",
        status=RequestStatus.FINISHED_ABORTED,
        kv_transfer_params={"do_remote_prefill": False},
    )
    assert engine.request_finished_all_groups(request, ([],)) == (False, None)
    assert not engine._reqs_not_processed_recv


@pytest.mark.parametrize("cancel_first", [False, True])
@pytest.mark.parametrize("remote_engine", ["decode-dp1", "decode-dp0"])
def test_wire_cancel_releases_producer_using_its_local_request_id(
    cancel_first, remote_engine
):
    transfer_id = "chatcmpl-bf654789-d35b-4ce2-a664-a375c2c04372"
    local_request_id = f"chatcmpl-{transfer_id}"
    engine = NixlConnectorScheduler.__new__(NixlConnectorScheduler)
    engine.is_consumer = False
    engine._has_mamba = False
    engine._aligned_mamba_block_sizes = {}
    engine.prefer_layer_wise = False
    engine.prefix_state = None
    engine.kv_group_nums = 1
    engine._kv_lease_duration = 480
    engine._reqs_to_send = {}
    engine._reqs_blocks = {}
    engine._reqs_to_send_time_record = {}
    engine._pending_worker_sends = set()
    engine._pending_worker_receives = {}
    engine._sends_completed_early = set()
    engine._sends_awaiting_release = set()
    engine.get_sw_clipped_blocks = lambda blocks: blocks
    request = SimpleNamespace(
        request_id=local_request_id,
        prompt_token_ids=[1, 2],
        kv_transfer_params={
            "do_remote_decode": True,
            "remote_engine_id": "decode-dp1",
            "transfer_id": transfer_id,
        },
    )
    engine.get_num_new_matched_tokens(request, 0)
    meta = engine.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(
                    req_id=local_request_id,
                    num_computed_tokens=0,
                    block_ids=([1],),
                )
            ],
            num_scheduled_tokens={local_request_id: 2},
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            kv_connector_block_state=None,
        )
    )
    send = meta.reqs_to_send[local_request_id]
    send.local_block_ids_np = [np.array([[1]], dtype=np.int32)]
    engine._await_send_release(local_request_id)

    producer = worker.NixlConnectorWorker.__new__(worker.NixlConnectorWorker)
    producer.is_consumer = False
    producer._accepting_work = True
    producer._kv_lease_duration = 480
    producer._max_queued_lease_duration = 3600
    producer.num_groups = 1
    producer.scheduler_addr = "inproc://test"
    producer.ctx = None
    producer.stop_event = SimpleNamespace(is_set=lambda: True)
    producer._send_requests = {}
    producer._expired_sends = {}
    producer._send_transfers = {}
    producer._send_failures = {}
    producer._early_send_cancellations = {}
    producer._session_role = "producer"
    peer = RemoteEngineSession("decode-dp1", 1, "producer")
    peer.activate()
    producer.remote_sessions = {peer.engine_id: peer}
    completions = []
    producer._put_completion = completions.append

    def register_local_send():
        producer._apply_start_load(
            {}, meta.reqs_to_send, {}, set(), meta.reqs_to_send_time_record
        )

    def deliver_cancel():
        message = msgspec.msgpack.encode(
            ("block_ids", (transfer_id, "cancel", [[]], remote_engine))
        )
        socket = Mock()
        socket.send = AsyncMock()
        socket.recv = AsyncMock(side_effect=[b"READY", message, zmq.Again()])
        with patch.object(worker, "make_zmq_socket", return_value=nullcontext(socket)):
            asyncio.run(producer._scheduler_listener())

    if cancel_first:
        deliver_cancel()
        register_local_send()
    else:
        register_local_send()
        deliver_cancel()

    state = producer._send_requests[local_request_id]
    assert not completions
    # Rank completion is still required before releasing live forward buffers.
    state.ready_layers.append((-1, send))
    producer._maybe_start_or_continue_send(state)
    producer._poll_send_transfers()

    if remote_engine != peer.engine_id:
        assert not completions
        assert local_request_id in producer._send_requests
        return
    assert len(completions) == 1
    assert completions[0].done_sending == {local_request_id}
    assert not completions[0].failures
    assert not producer._send_requests
    assert peer.request_count == 0
    engine.update_connector_output(
        KVConnectorOutput(finished_sending={local_request_id})
    )
    assert not engine.has_pending_push_work()


def test_queued_request_renews_until_destination_allocation():
    engine = NixlConnectorScheduler.__new__(NixlConnectorScheduler)
    engine.is_consumer = True
    engine.engine_id = "D"
    engine._queued_receives = {}
    engine._next_queue_heartbeat = 0
    engine._queue_heartbeat_interval = 2
    engine.prefix_state = None
    engine.kv_group_nums = 1
    engine._get_or_connect_peer = Mock()
    sent = Mock()
    engine.send_to_peer_infos = SimpleNamespace(put_nowait=sent)
    engine._async_loop = SimpleNamespace(call_soon_threadsafe=lambda f, v: f(v))
    request = SimpleNamespace(
        request_id="r",
        kv_transfer_params={"do_remote_prefill": True, "remote_engine_id": "P"},
    )
    engine.on_new_request(request)
    engine._renew_queued_receives(10)
    engine._renew_queued_receives(11)
    sent.assert_called_once_with(("P", (QUEUED_RECEIVE_MSG, ("D", ["r"]))))
    engine.update_state_after_alloc(request, object(), 0)
    assert sent.call_args.args[0] == (
        "P",
        ("block_ids", ("r", "no_transfer", [[]], "D", [-1])),
    )
    engine._renew_queued_receives(14)
    assert sent.call_count == 2
    assert not engine._queued_receives


def test_queued_renewal_survives_proxy_timeout(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_NIXL_PROXY_ADDR", "tcp://127.0.0.1:1")
    engine = NixlConnectorScheduler.__new__(NixlConnectorScheduler)
    engine.engine_id = "D"
    engine._queued_receives = {"a": "P-timeout", "b": "P-ready"}
    engine._next_queue_heartbeat = 0
    engine._queue_heartbeat_interval = 2
    engine.peer_node_metas = {"P-ready": object()}
    sent = Mock()
    engine.send_to_peer_infos = SimpleNamespace(put_nowait=sent)
    engine._async_loop = SimpleNamespace(call_soon_threadsafe=lambda f, v: f(v))

    with (
        patch.object(scheduler, "zmq_ctx", return_value=nullcontext(Mock())),
        patch.object(scheduler, "zmq_comm2proxy", return_value=None),
    ):
        engine._renew_queued_receives(10)
    sent.assert_called_once_with(("P-ready", (QUEUED_RECEIVE_MSG, ("D", ["b"]))))
    assert engine._queued_receives == {"a": "P-timeout", "b": "P-ready"}

    # A later heartbeat can renew the original lease after the peer recovers.
    sent.reset_mock()
    engine.peer_node_metas["P-timeout"] = object()
    engine._renew_queued_receives(12)
    sent.assert_any_call(("P-timeout", (QUEUED_RECEIVE_MSG, ("D", ["a"]))))
    sent.assert_any_call(("P-ready", (QUEUED_RECEIVE_MSG, ("D", ["b"]))))


def test_producer_renews_only_the_matching_live_queued_lease(monkeypatch):
    p = worker.NixlConnectorWorker.__new__(worker.NixlConnectorWorker)
    peer = RemoteEngineSession("D", 1, "producer")
    peer.activate()
    other = RemoteEngineSession("D-other", 1, "producer")
    other.activate()
    p.remote_sessions = {x.engine_id: x for x in [peer, other]}
    state = SendRequestState(
        "r", metadata=object(), session=peer, deadline=10, queue_deadline=17
    )
    p._send_requests = {"r": state}
    p._kv_lease_duration = 5
    monkeypatch.setattr(worker.time, "perf_counter", lambda: 8)
    p._renew_queued_sends("D-other", ["r"])
    assert state.deadline == 10
    p._renew_queued_sends("D", ["r"])
    assert state.deadline == 13
    monkeypatch.setattr(worker.time, "perf_counter", lambda: 12.5)
    p._renew_queued_sends("D", ["r"])
    assert state.deadline == 17
    monkeypatch.setattr(worker.time, "perf_counter", lambda: 18)
    p._renew_queued_sends("D", ["r"])
    assert state.deadline == 17
    state.deadline = 21
    state.queue_deadline = 30
    state.transfer_intent = "receive_kv"
    state.started = True
    p._renew_queued_sends("D", ["r"])
    assert state.deadline == 21


def test_late_destination_does_not_revive_expired_write():
    p = worker.NixlConnectorWorker.__new__(worker.NixlConnectorWorker)
    peer = RemoteEngineSession("D", 1, "producer")
    peer.activate()
    p.remote_sessions = {"D": peer}
    p.is_consumer = False
    p.scheduler_addr = "inproc://test"
    p.ctx = None
    p.stop_event = SimpleNamespace(is_set=lambda: True)
    p._max_queued_lease_duration = 30
    p._send_requests = {
        "r": SendRequestState(
            "r", metadata=SimpleNamespace(engine_id="D"), session=peer
        )
    }
    p._expired_sends = {}
    p._send_failures = {}
    p._send_transfers = {}
    p._remote_agents_per_rank = {
        "D": [
            [
                SimpleNamespace(
                    remote_agent_name="remote", notify_msg="0-0-1:0-0-1:0-0-1-1"
                )
            ]
        ]
    }
    p.nixl_wrapper = Mock()
    p.xfer_stats = Mock()
    p._put_completion = Mock()
    p._expire_send(p._send_requests["r"], 10)
    assert not p._send_requests
    assert p._put_completion.call_args.args[0].done_sending == {"r"}
    message = msgspec.msgpack.encode(("block_ids", ("r", "receive_kv", [[4]], "D")))
    socket = Mock()
    socket.send = AsyncMock()
    socket.recv = AsyncMock(side_effect=[b"READY", message, message, zmq.Again()])
    with patch.object(worker, "make_zmq_socket", return_value=nullcontext(socket)):
        asyncio.run(p._scheduler_listener())
    assert not p._send_requests
    p.nixl_wrapper.send_notif.assert_called_once_with(
        "remote", b"r:0-0-1:0-0-1:0-0-1-1:expired"
    )
    p.nixl_wrapper.transfer.assert_not_called()


@pytest.mark.parametrize("expired_first", [True, False])
def test_receive_expiry_waits_for_every_producer_rank(expired_first):
    d = worker.NixlConnectorWorker.__new__(worker.NixlConnectorWorker)
    d._recv_requests = {"r": object()}
    d._recv_leases = {"r": IluReceiveLease(float("inf"), float("inf"))}
    d._receive_drain_timeout = 30
    d._kv_lease_duration = 480
    d._put_completion = Mock()
    d._recv_notification_status = {}
    d._fail_recv = Mock()
    d._complete_recv = Mock()
    records = [
        (
            TransferNotificationStatus.EXPIRED,
            NotifyPayload(0, 0, 2, 0, 0, 2, 0, 0, 1, 1),
        ),
        (
            TransferNotificationStatus.SUCCESS,
            NotifyPayload(1, 0, 2, 1, 0, 2, 0, 0, 1, 1),
        ),
    ]
    if not expired_first:
        records.reverse()
    d._apply_recv_notification("r", *records[0])
    d._fail_recv.assert_not_called()
    d._complete_recv.assert_not_called()
    d._apply_recv_notification("r", *records[1])
    d._fail_recv.assert_called_once_with(
        "r", "producer KV lease expired before transfer"
    )
    d._complete_recv.assert_not_called()


def test_cancelled_layerwise_sender_acknowledges_only_after_write_drains():
    p = worker.NixlConnectorWorker.__new__(worker.NixlConnectorWorker)
    peer = RemoteEngineSession("D", 1, "producer")
    peer.activate()
    peer.inflight_send.add("r")
    state = SendRequestState(
        "r",
        metadata=SimpleNamespace(engine_id="D"),
        session=peer,
        started=True,
        layerwise=True,
    )
    p._send_requests = {"r": state}
    p.remote_sessions = {"D": peer}
    p._send_transfers = {"r": TransferWrapper(False, [[123, False, 1.0, "D"]])}
    p._send_failures = {}
    p._expired_sends = {}
    p._max_queued_lease_duration = 3600
    p._accepting_work = True
    p._put_completion = Mock()
    p._cleanup_session_if_drained = Mock()
    p._write_blocks = Mock()
    p.xfer_stats = Mock()
    p.nixl_wrapper = Mock()
    p.nixl_wrapper.check_xfer_state.side_effect = ["PROC", "DONE"]
    p._remote_agents_per_rank = {
        "D": [
            [
                SimpleNamespace(
                    remote_agent_name="remote", notify_msg="0-0-1:0-0-1:0-0-1-1"
                )
            ]
        ]
    }
    p._cancel_active_send("r", "D")
    p._poll_send_transfers()
    p.nixl_wrapper.send_notif.assert_not_called()
    p.nixl_wrapper.release_xfer_handle.assert_not_called()
    assert p._send_requests["r"] is state

    p._poll_send_transfers()
    assert not p._send_requests and not peer.inflight_send
    p.nixl_wrapper.release_xfer_handle.assert_called_once_with(123)
    p.nixl_wrapper.send_notif.assert_called_once_with(
        "remote", b"r:0-0-1:0-0-1:0-0-1-1:drained"
    )
    assert p._put_completion.call_args.args[0].done_sending == {"r"}
