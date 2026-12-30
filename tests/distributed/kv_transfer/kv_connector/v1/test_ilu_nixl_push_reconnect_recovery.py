# SPDX-License-Identifier: Apache-2.0
"""Unit tests for symmetric keepalive teardown and NIXL disconnect self-healing."""

from __future__ import annotations

import asyncio
import contextlib
import queue
import socket
import threading
import time
from types import SimpleNamespace

import msgspec
import zmq

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    base_scheduler as base_scheduler_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_scheduler import (
    IluNixlPushBaseConnectorScheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.handshake import (
    is_nixl_peer_invalid_error,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
    MAX_OBSERVED_TEARDOWN_IDS,
    RemoteEngineSession,
    RemoteSessionState,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    DISCONNECT_ALL_ENGINE_ID,
    TEARDOWN_COMPLETE_MSG,
    TEARDOWN_RESULT_FAILED,
    TEARDOWN_RESULT_OK,
    WORKER_CTRL_REGISTER_MSG,
    WORKER_CTRL_REGISTERED_REPLY,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.proxy_registration import (
    ProxyRegistrationMixin,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    IluNixlPushConnectorWorkerMixin,
)


class _FakeRemoteDisconnectError(RuntimeError):
    pass


_FakeRemoteDisconnectError.__name__ = "nixlRemoteDisconnectError"


class _FakeNotFoundError(RuntimeError):
    pass


_FakeNotFoundError.__name__ = "nixlNotFoundError"


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeWorker(IluNixlPushConnectorWorkerMixin):
    """Lightweight worker test harness avoiding CUDA/NIXL initialization."""

    def __init__(self, *, is_consumer: bool = False):
        self._is_consumer_role = is_consumer
        self._session_role = "consumer" if is_consumer else "producer"
        self._worker_global_rank = 0
        self.world_size = 1
        self.tp_rank = 0
        self.pp_world_size = 1
        self.pp_rank = 0
        self.pp_split = ""
        self._handshake_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._sending_transfers_lock = threading.Lock()
        self._recv_state_lock = threading.Lock()
        self._chunk_lock = threading.Lock()

        self._remote_agents: dict[str, dict[int, str]] = {}
        self._inbound_notif_agents: dict[str, set[str]] = {}
        self._handshake_futures: dict[str, object] = {}
        self._push_engine_by_address: dict[tuple, str] = {}
        self._remote_sessions: dict[str, RemoteEngineSession] = {}
        self._engine_generations: dict[str, int] = {}
        self._acked_teardown_ids: dict[int, str] = {}
        self._acked_teardown_reports: dict[int, tuple] = {}
        self._pending_bulk_teardowns: dict[int, set[str]] = {}
        self._disconnect_inbox: queue.Queue[
            tuple[str, int] | tuple[str, int, tuple[int, ...]]
        ] = queue.Queue()
        self._push_writer_wake = threading.Event()
        self._writer_done_sending: queue.Queue = queue.Queue()
        self._teardown_report_outbox: queue.Queue = queue.Queue()
        self._failed_recv_reqs: queue.Queue = queue.Queue()
        self._sending_transfers: dict[str, list[int]] = {}
        self._send_failures: set[str] = set()
        self._inflight_send_engines: dict[str, str] = {}
        self._recving_engine_by_req: dict[str, str] = {}
        self._recving_metadata: dict[str, object] = {}
        self._recving_transfers: dict[str, list[int]] = {}
        self._disconnect_failed_recv_reqs: set[str] = set()
        self._pending_d_registrations: dict[str, dict] = {}
        self._chunk_pending: dict = {}
        self._chunk_plans: dict = {}
        self._chunk_registrations: dict = {}
        self._chunk_expected_layers: dict = {}
        self._chunk_meta: dict = {}
        self._consumer_disconnect_grace = 0.0
        self._producer_disconnect_drain_timeout = 45.0
        self._cleaned_engines: list[str] = []
        self._removed_agents: list[str] = []
        self._failed_notifs = 0
        self.xfer_stats = SimpleNamespace(
            record_failed_notification=self._inc_failed_notif,
        )
        self.nixl_wrapper = SimpleNamespace(
            remove_remote_agent=self._removed_agents.append,
            send_notif=self._default_send_notif,
        )

    def _inc_failed_notif(self) -> None:
        self._failed_notifs += 1

    def _default_send_notif(self, agent_name: str, notif_msg: bytes) -> None:
        return None

    def _log_failure(self, **kwargs) -> None:
        return None

    def _cleanup_remote_engine(
        self, engine_id: str, *, log_eviction: bool = True
    ) -> None:
        self._cleaned_engines.append(engine_id)
        with self._handshake_lock:
            agents = self._remote_agents.pop(engine_id, None) or {}
            inbound = self._inbound_notif_agents.pop(engine_id, None) or set()
        for name in set(agents.values()) | set(inbound):
            self.nixl_wrapper.remove_remote_agent(name)


def test_is_nixl_peer_invalid_error():
    assert is_nixl_peer_invalid_error(_FakeRemoteDisconnectError("boom"))
    assert is_nixl_peer_invalid_error(_FakeNotFoundError("missing"))
    assert is_nixl_peer_invalid_error(RuntimeError("NIXL_ERR_REMOTE_DISCONNECT"))
    assert is_nixl_peer_invalid_error(RuntimeError("NIXL_ERR_NOT_FOUND"))
    assert not is_nixl_peer_invalid_error(RuntimeError("NIXL_ERR_BACKEND"))


def test_worker_disconnect_all_idle_and_inflight_drain():
    w = _FakeWorker(is_consumer=False)

    # 1. Zero peers -> immediate closed ACK.
    w._mark_engine_disconnected(DISCONNECT_ALL_ENGINE_ID, teardown_id=-1)
    rep = w._teardown_report_outbox.get_nowait()
    assert rep == (DISCONNECT_ALL_ENGINE_ID, 0, -1, 0, "closed")

    # Replay of same negative teardown_id must replay cached report without re-draining.
    w._mark_engine_disconnected(DISCONNECT_ALL_ENGINE_ID, teardown_id=-1)
    assert w._teardown_report_outbox.get_nowait() == rep

    # 2. Two peers: d1 idle, d2 has an inflight WRITE.
    w._remote_agents["d1"] = {0: "agent-d1"}
    w._remote_agents["d2"] = {0: "agent-d2"}
    w._inbound_notif_agents["d3"] = {"agent-d3-in"}
    w._sending_transfers["req-1"] = [42]
    w._inflight_send_engines["req-1"] = "d2"

    w._mark_engine_disconnected(DISCONNECT_ALL_ENGINE_ID, teardown_id=-2)
    # d1 and d3 cleaned immediately; d2 stays draining until req-1 completes.
    assert "d1" in w._cleaned_engines
    assert "d3" in w._cleaned_engines
    assert "d2" not in w._cleaned_engines
    assert w._teardown_report_outbox.empty()
    assert w._remote_sessions["d2"].state == RemoteSessionState.DRAINING

    # Once inflight transfer completes, _progress_remote_sessions closes d2 and emits ACK.
    w._sending_transfers.clear()
    w._inflight_send_engines.clear()
    w._progress_remote_sessions(time.perf_counter())
    assert "d2" in w._cleaned_engines
    assert w._remote_sessions["d2"].state == RemoteSessionState.CLOSED
    rep2 = w._teardown_report_outbox.get_nowait()
    assert rep2 == (DISCONNECT_ALL_ENGINE_ID, 0, -2, 0, "closed")


def test_decoder_push_reg_self_heals_once_then_fast_fails():
    w = _FakeWorker(is_consumer=True)
    w._remote_agents["p1"] = {0: "stale-p1-agent"}
    w._remote_sessions["p1"] = RemoteEngineSession(
        engine_id="p1", generation=1, role="consumer", state=RemoteSessionState.ACTIVE
    )

    sent_agents: list[str] = []

    def _send_notif(agent_name: str, notif_msg: bytes) -> None:
        sent_agents.append(agent_name)
        if agent_name == "stale-p1-agent":
            raise _FakeRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")

    w.nixl_wrapper.send_notif = _send_notif

    def _fake_ensure_handshake(engine_id, *args, **kwargs):
        w._remote_agents[engine_id] = {0: "fresh-p1-agent"}
        w._remote_sessions[engine_id] = RemoteEngineSession(
            engine_id=engine_id,
            generation=2,
            role="consumer",
            state=RemoteSessionState.ACTIVE,
        )
        return None

    w._ensure_handshake = _fake_ensure_handshake
    reg_data = {
        "remote_engine_id": "p1",
        "remote_host": "127.0.0.1",
        "remote_port": 6600,
        "remote_tp_size": 1,
        "remote_pp_size": 1,
        "remote_pp_split": "",
    }

    # First attempt fails on stale agent -> evicts, re-handshakes, retries once -> succeeds.
    w._do_send_reg_notif("req-heal", reg_data)
    assert sent_agents == ["stale-p1-agent", "fresh-p1-agent"]
    assert "p1" in w._cleaned_engines
    assert w._failed_recv_reqs.empty()

    # If the peer remains broken even after re-handshake, fast-fail instead of hanging.
    w._cleaned_engines.clear()
    sent_agents.clear()
    w._remote_agents["p1"] = {0: "stale-p1-agent"}

    def _always_fail(agent_name: str, notif_msg: bytes) -> None:
        sent_agents.append(agent_name)
        raise _FakeRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")

    w.nixl_wrapper.send_notif = _always_fail
    w._do_send_reg_notif("req-fail-fast", reg_data)
    assert len(sent_agents) == 2
    assert w._failed_recv_reqs.get_nowait() == "req-fail-fast"


def test_producer_invalidated_engine_drains_and_closes_session():
    w = _FakeWorker(is_consumer=False)
    w._remote_agents["d7"] = {0: "agent-d7"}
    w._remote_sessions["d7"] = RemoteEngineSession(
        engine_id="d7", generation=1, role="producer", state=RemoteSessionState.ACTIVE
    )
    w._sending_transfers["req-inflight"] = [99]
    w._inflight_send_engines["req-inflight"] = "d7"

    w._mark_remote_engine_invalidated("d7")
    # Enters DRAINING immediately: rejects new work while waiting for handle 99 to finish.
    assert w._remote_sessions["d7"].state == RemoteSessionState.DRAINING
    assert not w._session_accepts_work("d7")
    assert "d7" not in w._cleaned_engines

    # New push during drain fast-fails cleanly instead of starving eviction.
    handshake_called = []
    w._ensure_handshake = lambda *a, **kw: (handshake_called.append(a) or None)
    w._do_start_push_kv(
        "req-during-drain",
        [[1]],
        {
            "decode_engine_id": "d7",
            "decode_host": "127.0.0.1",
            "decode_port": 6610,
            "decode_tp_size": 1,
            "request_id": "req-during-drain",
            "local_block_ids": [[1]],
        },
    )
    assert handshake_called == []
    assert w._writer_done_sending.get_nowait() == ("req-during-drain", False)

    # Once inflight transfer completes, _progress_remote_sessions cleans up and closes d7.
    w._sending_transfers.clear()
    w._inflight_send_engines.clear()
    w._progress_remote_sessions(time.perf_counter())
    assert "d7" in w._cleaned_engines
    assert w._remote_sessions["d7"].state == RemoteSessionState.CLOSED


def test_scheduler_listener_handles_local_disconnect_all_roundtrip():
    class _DummyScheduler(ProxyRegistrationMixin, IluNixlPushBaseConnectorScheduler):
        def __init__(self, port: int):
            self.engine_id = "p1-engine"
            self.side_channel_host = "127.0.0.1"
            self.side_channel_port = port
            self._teardown_timeout = 10.0
            self._teardown_retry_interval_s = 0.2
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                )
            )
            self._init_proxy_registration()
            self._proxy_meta_cache["d1"] = {"tp_size": 1}

    port = _free_tcp_port()
    sched = _DummyScheduler(port)
    ready = threading.Event()
    stop = threading.Event()
    t = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )
    t.start()
    assert ready.wait(timeout=3.0)

    received: list[tuple[str, int]] = []
    worker_ready = threading.Event()

    def _fake_worker_ctrl():
        ctx = zmq.Context()
        dealer = ctx.socket(zmq.DEALER)
        try:
            dealer.setsockopt(zmq.LINGER, 0)
            dealer.setsockopt(zmq.RCVTIMEO, 100)
            dealer.connect(f"tcp://127.0.0.1:{port}")
            dealer.send_multipart(
                (b"", msgspec.msgpack.encode((WORKER_CTRL_REGISTER_MSG, 0)))
            )
            frames = dealer.recv_multipart()
            assert frames[-1] == WORKER_CTRL_REGISTERED_REPLY
            worker_ready.set()
            while not stop.is_set():
                try:
                    frames = dealer.recv_multipart()
                except zmq.Again:
                    continue
                msg = msgspec.msgpack.decode(frames[-1])
                if msg[0] == "disconnect":
                    dead_eid, tid = msg[1]
                    received.append((dead_eid, tid))
                    req = ctx.socket(zmq.REQ)
                    try:
                        req.setsockopt(zmq.LINGER, 0)
                        req.setsockopt(zmq.RCVTIMEO, 2000)
                        req.connect(f"tcp://127.0.0.1:{port}")
                        req.send(
                            msgspec.msgpack.encode(
                                (
                                    TEARDOWN_COMPLETE_MSG,
                                    (dead_eid, 0, tid, 0, "closed"),
                                )
                            )
                        )
                        req.recv()
                    finally:
                        req.close(linger=0)
                    break
        finally:
            dealer.close(linger=0)
            ctx.destroy(linger=0)

    wt = threading.Thread(target=_fake_worker_ctrl, daemon=True)
    wt.start()
    assert worker_ready.wait(timeout=3.0)

    try:
        sched._teardown_all_peers_on_keepalive_drop(stop)
        assert sched._proxy_meta_cache == {}
        assert len(received) == 1
        assert received[0][0] == DISCONNECT_ALL_ENGINE_ID
        assert received[0][1] < 0
        # Negative teardown_id recorded as completed so build_connector_meta won't replay it.
        assert received[0][1] in sched._completed_teardown_ids
    finally:
        stop.set()
        wt.join(timeout=2.0)
        t.join(timeout=2.0)


def test_keepalive_drop_triggers_symmetric_teardown_before_reconnect(monkeypatch):
    class _FakeKeepalive(ProxyRegistrationMixin):
        def __init__(self):
            self.engine_id = "p1-engine"
            self.side_channel_host = "127.0.0.1"
            self.side_channel_port = 6600
            self._init_proxy_registration()
            self.events: list[str] = []

        def _proxy_node_info(self):
            return {
                "engine_id": self.engine_id,
                "kv_role": "kv_producer",
                "tp_size": 1,
                "pp_size": 8,
            }

        def _teardown_all_peers_on_keepalive_drop(self, stop):
            self.events.append("teardown_all")

    obj = _FakeKeepalive()
    stop = threading.Event()
    connect_calls = 0

    class _FakeReader:
        async def readexactly(self, n):
            if connect_calls == 1:
                raise ConnectionResetError("SOCK_DESTROY")
            stop.set()
            raise asyncio.IncompleteReadError(b"", n)

    class _FakeWriter:
        def write(self, data):
            return None

        async def drain(self):
            obj.events.append(f"registered_{connect_calls}")

        def close(self):
            return None

        async def wait_closed(self):
            return None

    async def _fake_open_connection(host, port):
        nonlocal connect_calls
        connect_calls += 1
        return _FakeReader(), _FakeWriter()

    async def _fast_sleep(stop_ev, seconds):
        return None

    monkeypatch.setattr(asyncio, "open_connection", _fake_open_connection)
    monkeypatch.setattr(obj, "_proxy_sleep", _fast_sleep)

    asyncio.run(obj._proxy_keepalive_loop(("127.0.0.1", 19857), stop))
    assert obj.events == ["registered_1", "teardown_all", "registered_2"]


def test_already_closed_session_cleans_residual_inbound_agents_and_pending_sends():
    w = _FakeWorker(is_consumer=False)
    # Previously closed session receives a late inbound PUSH_REG without re-activating session.
    w._remote_sessions["d9"] = RemoteEngineSession(
        engine_id="d9", generation=1, role="producer", state=RemoteSessionState.CLOSED
    )
    w._inbound_notif_agents["d9"] = {"stale-d9-inbound"}
    w._pending_d_registrations["req-late"] = {"decode_engine_id": "d9"}
    w._pending_reg_index = {"req-late"}

    w._mark_engine_disconnected(DISCONNECT_ALL_ENGINE_ID, teardown_id=-7)
    assert "d9" in w._cleaned_engines
    assert "stale-d9-inbound" in w._removed_agents
    assert "req-late" not in w._pending_d_registrations
    assert w._teardown_report_outbox.get_nowait() == (
        DISCONNECT_ALL_ENGINE_ID,
        0,
        -7,
        0,
        "closed",
    )


def test_bulk_teardown_retry_is_idempotent_while_draining():
    w = _FakeWorker(is_consumer=False)
    w._remote_agents["d2"] = {0: "agent-d2"}
    w._sending_transfers["req-1"] = [101]
    w._inflight_send_engines["req-1"] = "d2"

    w._mark_engine_disconnected(DISCONNECT_ALL_ENGINE_ID, teardown_id=-3)
    assert -3 in w._pending_bulk_teardowns
    assert w._pending_bulk_teardowns[-3] == {"d2"}
    assert w._teardown_report_outbox.empty()

    # Simulate a new peer arriving while -3 is still draining, plus a retry of -3.
    w._remote_agents["d_new"] = {0: "agent-d-new"}
    w._mark_engine_disconnected(DISCONNECT_ALL_ENGINE_ID, teardown_id=-3)
    # Must be idempotent: must NOT sweep d_new or overwrite pending set for -3.
    assert "d_new" not in w._cleaned_engines
    assert w._pending_bulk_teardowns[-3] == {"d2"}
    assert w._teardown_report_outbox.empty()


def test_async_check_xfer_state_disconnect_enqueues_teardown_on_premature_done():
    w = _FakeWorker(is_consumer=False)
    w._writer_is_live = lambda: True
    w._chunk_open = {"req-chunked"}
    w._chunk_pending = {}
    w._sending_transfers["req-chunked"] = [555]
    w._inflight_send_engines["req-chunked"] = "d4"
    w._chunk_matches_any = lambda rid, s: rid in s
    w._handle_failed_transfer = lambda rid, h, failed: (failed.add(rid) or True)

    def _check_xfer_state(handle: int):
        raise _FakeRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")

    w.nixl_wrapper.check_xfer_state = _check_xfer_state

    # Simulate _push_writer_loop Step 5 holding _sending_transfers_lock: must NOT deadlock!
    # Failed intermediate chunks must NOT be suppressed from ``done`` so Step 5
    # always processes the failure instead of silently continuing subsequent chunks.
    with w._sending_transfers_lock:
        done, failed = w._pop_done_transfers(w._sending_transfers)
    assert "req-chunked" in done
    assert "req-chunked" in failed
    assert w._disconnect_inbox.get_nowait() == ("d4", 0)


def test_send_push_notif_safe_absorbs_error_and_schedules_disconnect():
    w = _FakeWorker(is_consumer=False)
    w._writer_is_live = lambda: True

    def _boom(agent_name: str, notif_msg: bytes) -> None:
        raise _FakeRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")

    w.nixl_wrapper.send_notif = _boom
    ok = w._send_push_notif_safe(
        "agent-d8",
        b"notif",
        req_id="req-1",
        dst_engine_id="d8",
        remote_key=0,
    )
    assert ok is False
    assert "req-1" in w._send_failures
    assert w._failed_notifs == 1
    assert w._disconnect_inbox.get_nowait() == ("d8", 0)


def test_real_cleanup_remote_engine_inbound_only_and_dedup():
    """Exercise the real IluNixlPushConnectorWorkerMixin._cleanup_remote_engine."""
    super_calls: list[str] = []

    class _BaseCleanupStub:
        def _cleanup_remote_engine(
            self, engine_id: str, *, log_eviction: bool = True
        ) -> None:
            assert engine_id in self._remote_agents
            super_calls.append(engine_id)
            agents = self._remote_agents.pop(engine_id)
            for name in agents.values():
                self.nixl_wrapper.remove_remote_agent(name)

    class _RealCleanupWorker(IluNixlPushConnectorWorkerMixin, _BaseCleanupStub):
        def __init__(self) -> None:
            self._handshake_lock = threading.Lock()
            self._remote_agents: dict[str, dict[int, str]] = {}
            self._inbound_notif_agents: dict[str, set[str]] = {}
            self._known_inbound_agents: set[str] = set()
            self._agent_engine_history: dict[str, str] = {}
            self._pending_invalidated_eids: set[str] = set()
            self.removed: list[str] = []
            self.nixl_wrapper = SimpleNamespace(
                remove_remote_agent=self.removed.append,
            )

        def _cleanup_remote_engine_aux_state(self, engine_id: str) -> None:
            return None

    w = _RealCleanupWorker()
    # 1. Inbound-only peer (has_remote=False): must NOT call super(), still removes inbound agent.
    w._record_inbound_notif_agent("p_in", "agent-p-in")
    w._pending_invalidated_eids.add("p_in")
    w._cleanup_remote_engine("p_in", log_eviction=False)
    assert super_calls == []
    assert w.removed == ["agent-p-in"]
    assert "agent-p-in" not in w._known_inbound_agents
    assert w._agent_engine_history["agent-p-in"] == "p_in"
    assert "p_in" not in w._pending_invalidated_eids

    # 2. Mixed peer: shared agent must only be removed once via super(), extra inbound removed once.
    w.removed.clear()
    w._remote_agents["p_mix"] = {0: "agent-shared"}
    w._record_inbound_notif_agent("p_mix", "agent-shared")
    w._record_inbound_notif_agent("p_mix", "agent-extra-in")
    w._cleanup_remote_engine("p_mix", log_eviction=False)
    assert super_calls == ["p_mix"]
    assert sorted(w.removed) == ["agent-extra-in", "agent-shared"]
    assert len(w.removed) == 2
    assert "agent-shared" not in w._known_inbound_agents
    assert "agent-extra-in" not in w._known_inbound_agents
    assert w._agent_engine_history["agent-shared"] == "p_mix"
    assert w._agent_engine_history["agent-extra-in"] == "p_mix"


def test_record_inbound_notif_for_msg_hb_completion_history_and_unmapped_sweep():
    w = _FakeWorker(is_consumer=True)
    w._recv_state_lock = threading.Lock()
    w._recving_engine_by_req = {"req-comp-1": "p1"}
    w._req_peer_targets = {"req-hb-1": ("d1", "req-hb-1")}
    w._known_inbound_agents = set()
    w._agent_engine_history = {}
    w._unmapped_inbound_agents = set()

    # 1. HB: notification resolves via _req_peer_targets and populates _known_inbound_agents.
    w._record_inbound_notif_for_msg(b"HB:req-hb-1", "agent-d1-hb")
    assert w._inbound_notif_agents["d1"] == {"agent-d1-hb"}
    assert "agent-d1-hb" in w._known_inbound_agents

    # 2. Completion notification resolves via locked _recving_engine_by_req (not _recving_metadata).
    w._recving_metadata = None  # ensure _recving_metadata is never touched
    w._record_inbound_notif_for_msg(b"req-comp-1:1:1@0,0,OK", "agent-p1-comp")
    assert w._inbound_notif_agents["p1"] == {"agent-p1-comp"}
    assert "agent-p1-comp" in w._known_inbound_agents

    # 3. Late post-CLOSED notif after req_id cleanup resolves via _agent_engine_history.
    w._recving_engine_by_req.clear()
    w._inbound_notif_agents.pop("p1")
    w._known_inbound_agents.discard("agent-p1-comp")
    w._record_inbound_notif_for_msg(b"req-already-gone:1:1@0,0,OK", "agent-p1-comp")
    assert w._inbound_notif_agents["p1"] == {"agent-p1-comp"}

    # 4. Brand-new unmapped HB: is queued in _unmapped_inbound_agents and swept on disconnect("*").
    w._record_inbound_notif_for_msg(b"HB:unknown-req", "agent-orphan")
    assert "agent-orphan" in w._unmapped_inbound_agents
    w._mark_engine_disconnected(DISCONNECT_ALL_ENGINE_ID, teardown_id=-11)
    assert "agent-orphan" in w._removed_agents
    assert "agent-orphan" not in w._unmapped_inbound_agents


def test_build_connector_meta_disconnect_all_keeps_heartbeat_maps_in_sync():
    def _make_sched() -> IluNixlPushBaseConnectorScheduler:
        s = object.__new__(IluNixlPushBaseConnectorScheduler)
        s._disconnected_peer_engines = queue.Queue()
        s._proxy_meta_cache = {"p1": {"tp_size": 1}, "p2": {"tp_size": 1}}
        s._proxy_meta_cache_lock = threading.Lock()
        s._push_pending_registrations = {}
        s._pending_reg_staged_at = {}
        s._completed_teardown_ids = {}
        s._completed_teardown_lock = threading.Lock()
        s._reqs_need_recv = {}
        s._reqs_need_send = {}
        s._remote_block_starts = {}
        s._reqs_in_batch = set()
        s._reqs_not_processed = set()
        s.use_host_buffer = False
        s._heartbeat_interval = 5.0
        s._last_heartbeat_time = time.perf_counter()
        s._heartbeat_by_engine = {
            "p1": SimpleNamespace(req_ids={"r-wait-1"}),
            "p2": SimpleNamespace(req_ids={"r-wait-2"}),
        }
        s._heartbeat_req_engine = {
            "r-wait-1": ("p1", "r-wait-1"),
            "r-wait-2": ("p2", "r-wait-2"),
        }
        return s

    # Case 1: already_acked=True with DISCONNECT_ALL -> neither heartbeat map may be torn apart.
    s_acked = _make_sched()
    s_acked._completed_teardown_ids[-1] = time.monotonic()
    s_acked._disconnected_peer_engines.put((DISCONNECT_ALL_ENGINE_ID, -1))
    meta_acked = s_acked.build_connector_meta(scheduler_output=SimpleNamespace())
    assert meta_acked.disconnected_engines == ()
    assert set(s_acked._heartbeat_by_engine.keys()) == {"p1", "p2"}
    assert set(s_acked._heartbeat_req_engine.keys()) == {"r-wait-1", "r-wait-2"}

    # Case 2: already_acked=False with DISCONNECT_ALL -> both heartbeat maps are cleared together.
    s_unacked = _make_sched()
    s_unacked._disconnected_peer_engines.put((DISCONNECT_ALL_ENGINE_ID, -2))
    meta_unacked = s_unacked.build_connector_meta(scheduler_output=SimpleNamespace())
    assert meta_unacked.disconnected_engines == ((DISCONNECT_ALL_ENGINE_ID, -2),)
    assert s_unacked._heartbeat_by_engine == {}
    assert s_unacked._heartbeat_req_engine == {}


def test_push_reg_partial_delivery_and_cancel_active_recv_do_not_fast_fail():
    # Case 1: PP>1 where pp0 succeeded and pp1 failed -> must NOT put req_id into _failed_recv_reqs.
    w = _FakeWorker(is_consumer=True)
    w._writer_is_live = lambda: True
    w._remote_agents["p1"] = {0: "agent-pp0", 1: "agent-pp1"}
    w._is_tp_leader_for_remote = lambda tp, dcp=1: True
    w._is_pp_leader_for_remote_stage = lambda pp_rank, pp_split: True
    w._ensure_handshake = lambda *args, **kwargs: None

    sent: list[str] = []

    def _partial_send(agent_name: str, notif_msg: bytes) -> None:
        if agent_name == "agent-pp0":
            sent.append(agent_name)
            return
        raise _FakeRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")

    w.nixl_wrapper.send_notif = _partial_send
    reg = {
        "request_id": "req-pp2",
        "decode_engine_id": "d0",
        "decode_host": "127.0.0.1",
        "decode_port": 10000,
        "decode_tp_size": 1,
        "decode_pp_size": 1,
        "local_block_ids": [1, 2],
        "remote_engine_id": "p1",
        "remote_host": "127.0.0.1",
        "remote_port": 20000,
        "remote_tp_size": 1,
        "remote_pp_size": 2,
    }
    w._send_registration_to_p("req-pp2", reg)
    assert sent == ["agent-pp0"]
    assert w._failed_recv_reqs.empty()
    assert w._disconnect_inbox.get_nowait() == ("p1", 0)

    # Case 2: cancel_active_recv=True failure -> must NOT fast-fail _failed_recv_reqs.
    w2 = _FakeWorker(is_consumer=True)
    w2._writer_is_live = lambda: True
    w2._remote_agents["p1"] = {0: "agent-pp0"}
    w2._is_tp_leader_for_remote = lambda tp, dcp=1: True
    w2._is_pp_leader_for_remote_stage = lambda pp_rank, pp_split: True
    w2._ensure_handshake = lambda *args, **kwargs: None
    w2.nixl_wrapper.send_notif = lambda *a, **kw: (_ for _ in ()).throw(
        _FakeRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")
    )
    cancel_reg = dict(reg, request_id="req-cancel", cancel_active_recv=True)
    w2._send_registration_to_p("req-cancel", cancel_reg)
    assert w2._failed_recv_reqs.empty()
    assert w2._disconnect_inbox.get_nowait() == ("p1", 0)


def test_consumer_evict_respects_draining_other_recvs_and_heartbeat_grace():
    # 1. Already DRAINING session -> _evict_invalidated_remote_engine returns False without cleanup.
    w = _FakeWorker(is_consumer=True)
    w._remote_agents["p1"] = {0: "agent-p1"}
    w._remote_sessions["p1"] = RemoteEngineSession(
        engine_id="p1", generation=1, role="consumer", state=RemoteSessionState.DRAINING
    )
    assert w._evict_invalidated_remote_engine("p1", exclude_req_id="req-new") is False
    assert w._cleaned_engines == []
    assert "p1" in w._remote_agents

    # 2. Consumer with ANOTHER pending recv -> routes to DRAINING instead of synchronous CLOSED.
    w2 = _FakeWorker(is_consumer=True)
    w2._writer_is_live = lambda: True
    w2._recv_state_lock = threading.Lock()
    w2._recving_engine_by_req = {"req-other": "p1", "req-new": "p1"}
    w2._remote_agents["p1"] = {0: "agent-p1"}
    w2._remote_sessions["p1"] = RemoteEngineSession(
        engine_id="p1", generation=1, role="consumer", state=RemoteSessionState.ACTIVE
    )
    assert w2._evict_invalidated_remote_engine("p1", exclude_req_id="req-new") is False
    assert w2._cleaned_engines == []
    assert w2._remote_sessions["p1"].state == RemoteSessionState.ACTIVE
    assert w2._disconnect_inbox.get_nowait() == ("p1", 0)

    # 3. Consumer with ONLY the current req_id (exclude_req_id=req_id) -> synchronous eviction OK.
    w3 = _FakeWorker(is_consumer=True)
    w3._recv_state_lock = threading.Lock()
    w3._recving_engine_by_req = {"req-only": "p1"}
    w3._remote_agents["p1"] = {0: "agent-p1"}
    w3._remote_sessions["p1"] = RemoteEngineSession(
        engine_id="p1", generation=1, role="consumer", state=RemoteSessionState.ACTIVE
    )
    assert w3._evict_invalidated_remote_engine("p1", exclude_req_id="req-only") is True
    assert w3._cleaned_engines == ["p1"]
    assert w3._remote_sessions["p1"].state == RemoteSessionState.CLOSED

    # 4. HB: failure (exclude_req_id=None) while pending recv exists -> enters DRAINING, not CLOSED.
    w4 = _FakeWorker(is_consumer=True)
    w4._writer_is_live = lambda: True
    w4._recv_state_lock = threading.Lock()
    w4._recving_engine_by_req = {"req-hb": "p1"}
    w4._remote_agents["p1"] = {0: "agent-p1"}
    w4._remote_sessions["p1"] = RemoteEngineSession(
        engine_id="p1", generation=1, role="consumer", state=RemoteSessionState.ACTIVE
    )
    assert w4._evict_invalidated_remote_engine("p1") is False
    assert w4._cleaned_engines == []
    assert w4._disconnect_inbox.get_nowait() == ("p1", 0)


def test_collect_all_known_remote_engines_skips_recving_metadata_when_locked_map_exists():
    class _ExplodingDict(dict):
        def values(self):
            raise AssertionError(
                "_recving_metadata must not be iterated when _recving_engine_by_req exists"
            )

    w = _FakeWorker(is_consumer=True)
    w._recv_state_lock = threading.Lock()
    w._recving_engine_by_req = {"r1": "p_locked"}
    w._recving_metadata = _ExplodingDict(
        {"r2": SimpleNamespace(remote=SimpleNamespace(engine_id="p_unsafe"))}
    )
    assert w._collect_all_known_remote_engines() == {"p_locked"}


def test_pending_invalidated_eids_dedupes_disconnect_and_clears_on_disconnect():
    w = _FakeWorker(is_consumer=False)
    w._writer_is_live = lambda: True

    w._mark_remote_engine_invalidated("d7")
    w._mark_remote_engine_invalidated("d7")
    assert "d7" in w._pending_invalidated_eids
    assert w._disconnect_inbox.qsize() == 1
    assert w._disconnect_inbox.get_nowait() == ("d7", 0)

    # Processing the queued disconnect clears _pending_invalidated_eids.
    w._mark_engine_disconnected("d7", 0)
    assert "d7" not in w._pending_invalidated_eids


def test_worker_stuck_to_closed_and_retry_same_and_new_teardown_id():
    """STUCK must not permanently ack teardown_id; STUCK->CLOSED and retries report closed."""
    w = _FakeWorker(is_consumer=False)
    w._producer_disconnect_drain_timeout = 0.05
    w._remote_agents["d5"] = {0: "agent-d5"}
    w._sending_transfers["req-proc"] = [7001]
    w._inflight_send_engines["req-proc"] = "d5"

    # 1. Enter DRAINING with tid=101.
    w._mark_engine_disconnected("d5", teardown_id=101)
    assert w._remote_sessions["d5"].state == RemoteSessionState.DRAINING
    assert w._teardown_report_outbox.empty()

    # 2. Drain timeout -> STUCK -> emits "stuck" once, NOT cached in _acked_teardown_ids.
    t_after = time.perf_counter() + 1.0
    w._progress_remote_sessions(t_after)
    sess = w._remote_sessions["d5"]
    assert sess.state == RemoteSessionState.STUCK
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 101, 0, "stuck")
    assert sess.reported_teardown_id is None
    assert 101 not in w._acked_teardown_ids
    assert 101 not in w._acked_teardown_reports

    # Repeated writer-loop ticks while STUCK must NOT spam the outbox.
    w._progress_remote_sessions(t_after + 0.1)
    w._progress_remote_sessions(t_after + 0.2)
    assert w._teardown_report_outbox.empty()

    # 3. Retry while STILL STUCK with SAME tid=101 -> reports "stuck" again, no leak/crash.
    w._mark_engine_disconnected("d5", teardown_id=101)
    assert sess.state == RemoteSessionState.STUCK
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 101, 0, "stuck")
    assert 101 not in w._acked_teardown_ids
    w._progress_remote_sessions(t_after + 0.3)
    assert w._teardown_report_outbox.empty()

    # 4. Retry while STILL STUCK with NEW tid=102 -> reports "stuck" for 102, not cached.
    w._mark_engine_disconnected("d5", teardown_id=102)
    assert sess.state == RemoteSessionState.STUCK
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 102, 0, "stuck")
    assert 102 not in w._acked_teardown_ids
    assert "d5" not in w._cleaned_engines

    # 5. In-flight PROC completes -> STUCK transitions to CLOSED and emits "closed" for 102!
    # All teardown_ids observed during this generation (both 101 and 102) are cached.
    w._sending_transfers.clear()
    w._inflight_send_engines.clear()
    w._progress_remote_sessions(t_after + 0.4)
    assert sess.state == RemoteSessionState.CLOSED
    assert "d5" in w._cleaned_engines
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 102, 0, "closed")
    assert sess.reported_teardown_id == 102
    assert sess.observed_teardown_ids == {}
    assert w._acked_teardown_ids[102] == "d5"
    assert w._acked_teardown_reports[102] == ("d5", 1, 102, 0, "closed")
    assert w._acked_teardown_ids[101] == "d5"
    assert w._acked_teardown_reports[101] == ("d5", 1, 101, 0, "closed")

    # 6. Retry after CLOSED with SAME tid=102 -> replays cached "closed".
    w._mark_engine_disconnected("d5", teardown_id=102)
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 102, 0, "closed")

    # 7. Retry after CLOSED with ORIGINAL tid=101 -> hits cache directly and replays "closed".
    cleaned_before_step7 = len(w._cleaned_engines)
    w._mark_engine_disconnected("d5", teardown_id=101)
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 101, 0, "closed")
    assert w._acked_teardown_ids[101] == "d5"
    assert len(w._cleaned_engines) == cleaned_before_step7

    # 8. Retry after CLOSED with FRESH tid=103 -> returns "closed" cleanly.
    w._mark_engine_disconnected("d5", teardown_id=103)
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 103, 0, "closed")
    assert w._acked_teardown_ids[103] == "d5"

    # 9. Retry after session removed from _remote_sessions with FRESH tid=104 -> returns "closed".
    w._remote_sessions.pop("d5")
    w._mark_engine_disconnected("d5", teardown_id=104)
    assert w._remote_sessions["d5"].state == RemoteSessionState.CLOSED
    assert w._teardown_report_outbox.get_nowait() == ("d5", 2, 104, 0, "closed")


def test_worker_stuck_retry_closes_immediately_when_sends_already_finished():
    """Retry arriving on a STUCK session whose PROC send just finished closes immediately."""
    w = _FakeWorker(is_consumer=False)
    w._producer_disconnect_drain_timeout = 0.05
    w._remote_agents["d8"] = {0: "agent-d8"}
    w._sending_transfers["req-proc"] = [7002]
    w._inflight_send_engines["req-proc"] = "d8"

    w._mark_engine_disconnected("d8", teardown_id=201)
    w._progress_remote_sessions(time.perf_counter() + 1.0)
    assert w._remote_sessions["d8"].state == RemoteSessionState.STUCK
    assert w._teardown_report_outbox.get_nowait() == ("d8", 1, 201, 0, "stuck")

    # PROC finishes before the next writer tick; retry arrives directly.
    w._sending_transfers.clear()
    w._inflight_send_engines.clear()
    w._mark_engine_disconnected("d8", teardown_id=201)
    assert w._remote_sessions["d8"].state == RemoteSessionState.CLOSED
    assert "d8" in w._cleaned_engines
    assert w._teardown_report_outbox.get_nowait() == ("d8", 1, 201, 0, "closed")
    assert w._acked_teardown_ids[201] == "d8"


def test_worker_bulk_teardown_stuck_is_not_cached_as_acked():
    w = _FakeWorker(is_consumer=False)
    w._producer_disconnect_drain_timeout = 0.05
    w._remote_agents["d2"] = {0: "agent-d2"}
    w._sending_transfers["req-1"] = [7003]
    w._inflight_send_engines["req-1"] = "d2"

    w._mark_engine_disconnected(DISCONNECT_ALL_ENGINE_ID, teardown_id=-9)
    w._progress_remote_sessions(time.perf_counter() + 1.0)
    assert w._teardown_report_outbox.get_nowait() == (
        DISCONNECT_ALL_ENGINE_ID,
        0,
        -9,
        0,
        "stuck",
    )
    assert -9 not in w._acked_teardown_ids
    assert -9 not in w._acked_teardown_reports


def test_scheduler_never_caches_teardown_failed_and_retries_same_or_new_tid():
    """Scheduler must NOT cache teardown_failed; retries re-query workers until ok."""

    class _DummyScheduler(ProxyRegistrationMixin, IluNixlPushBaseConnectorScheduler):
        def __init__(self, port: int):
            self.engine_id = "p2-engine"
            self.side_channel_host = "127.0.0.1"
            self.side_channel_port = port
            self._teardown_timeout = 0.25
            self._teardown_retry_interval_s = 0.05
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=2,
                    pipeline_parallel_size=1,
                )
            )
            self._init_proxy_registration()

    port = _free_tcp_port()
    sched = _DummyScheduler(port)
    ready = threading.Event()
    stop = threading.Event()
    t = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({(0, 0): b"m0", (0, 1): b"m1"}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )

    ctx = zmq.Context()
    open_sockets: list[zmq.Socket] = []
    try:
        t.start()
        assert ready.wait(timeout=3.0)

        ack_sock = ctx.socket(zmq.REQ)
        open_sockets.append(ack_sock)
        ack_sock.setsockopt(zmq.LINGER, 0)
        ack_sock.setsockopt(zmq.RCVTIMEO, 2000)
        ack_sock.connect(f"tcp://127.0.0.1:{port}")

        def _send_ack(eid: str, tid: int, rank: int, status: str) -> None:
            ack_sock.send(
                msgspec.msgpack.encode(
                    (TEARDOWN_COMPLETE_MSG, (eid, 1, tid, rank, status))
                )
            )
            assert ack_sock.recv() == b""

        def _req_socket() -> zmq.Socket:
            s = ctx.socket(zmq.REQ)
            open_sockets.append(s)
            s.setsockopt(zmq.LINGER, 0)
            s.setsockopt(zmq.RCVTIMEO, 3000)
            s.connect(f"tcp://127.0.0.1:{port}")
            return s

        # Case 1: tid=501 fails with one "stuck" rank -> retry with SAME tid=501 succeeds.
        r1 = _req_socket()
        r1.send(msgspec.msgpack.encode(("disconnect", ["d-stuck", 501])))
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() < 1 and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        _send_ack("d-stuck", 501, 0, "closed")
        _send_ack("d-stuck", 501, 1, "stuck")
        assert r1.recv() == TEARDOWN_RESULT_FAILED
        assert 501 not in sched._completed_teardown_ids

        # Retrying SAME tid=501 must NOT replay teardown_failed; it queries workers again.
        r1.send(msgspec.msgpack.encode(("disconnect", ["d-stuck", 501])))
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() < 2 and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        _send_ack("d-stuck", 501, 0, "closed")
        _send_ack("d-stuck", 501, 1, "closed")
        assert r1.recv() == TEARDOWN_RESULT_OK
        # State commit happens-before waiter reply: caches are populated immediately.
        assert 501 in sched._completed_teardown_ids
        assert sched._completed_teardown_engine_seq.get("d-stuck", 0) >= 2

        # Once OK, replaying tid=501 returns cached OK immediately without new side effects.
        q_before = sched._disconnected_peer_engines.qsize()
        r1.send(msgspec.msgpack.encode(("disconnect", ["d-stuck", 501])))
        assert r1.recv() == TEARDOWN_RESULT_OK
        assert sched._disconnected_peer_engines.qsize() == q_before
        r1.close(linger=0)

        # Case 2: tid=502 times out -> retry with SAME tid=502 succeeds.
        r2 = _req_socket()
        r2.send(msgspec.msgpack.encode(("disconnect", ["d-timeout", 502])))
        assert r2.recv() == TEARDOWN_RESULT_FAILED
        assert 502 not in sched._completed_teardown_ids

        q_before2 = sched._disconnected_peer_engines.qsize()
        r2.send(msgspec.msgpack.encode(("disconnect", ["d-timeout", 502])))
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() <= q_before2
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        _send_ack("d-timeout", 502, 0, "closed")
        _send_ack("d-timeout", 502, 1, "closed")
        assert r2.recv() == TEARDOWN_RESULT_OK
        r2.close(linger=0)

        # Case 3: Concurrent duplicate disconnect for in-flight tid=503 coalesces cleanly.
        r3a = _req_socket()
        r3b = _req_socket()
        q_before3 = sched._disconnected_peer_engines.qsize()
        r3a.send(msgspec.msgpack.encode(("disconnect", ["d-dup", 503])))
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() <= q_before3
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        r3b.send(msgspec.msgpack.encode(("disconnect", ["d-dup", 503])))
        time.sleep(0.05)
        # Duplicate in-flight disconnect must not enqueue a second sink entry.
        assert sched._disconnected_peer_engines.qsize() == q_before3 + 1
        _send_ack("d-dup", 503, 0, "closed")
        _send_ack("d-dup", 503, 1, "closed")
        assert r3a.recv() == TEARDOWN_RESULT_OK
        assert r3b.recv() == TEARDOWN_RESULT_OK
        r3a.close(linger=0)
        r3b.close(linger=0)
        ack_sock.close(linger=0)
    finally:
        stop.set()
        for sock in open_sockets:
            if not sock.closed:
                sock.close(linger=0)
        ctx.destroy(linger=0)
        if t.ident is not None:
            t.join(timeout=2.0)


def test_end_to_end_scheduler_and_worker_stuck_to_closed_recovery():
    """Full DRAINING->STUCK->teardown_failed->CLOSED->retry(same & new tid)->ok loop."""

    class _DummyScheduler(ProxyRegistrationMixin, IluNixlPushBaseConnectorScheduler):
        def __init__(self, port: int):
            self.engine_id = "p2-e2e"
            self.side_channel_host = "127.0.0.1"
            self.side_channel_port = port
            self._teardown_timeout = 5.0
            self._teardown_retry_interval_s = 0.5
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                )
            )
            self._init_proxy_registration()

    port = _free_tcp_port()
    sched = _DummyScheduler(port)
    w = _FakeWorker(is_consumer=False)
    w._producer_disconnect_drain_timeout = 0.08
    w._remote_agents["d5"] = {0: "agent-d5"}
    w._sending_transfers["req-stuck"] = [8801]
    w._inflight_send_engines["req-stuck"] = "d5"

    ready = threading.Event()
    stop = threading.Event()
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({(0, 0): b"m0"}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )

    worker_ready = threading.Event()
    worker_lock = threading.Lock()

    def _worker_bridge():
        ctx = zmq.Context()
        dealer = ctx.socket(zmq.DEALER)
        try:
            dealer.setsockopt(zmq.LINGER, 0)
            dealer.setsockopt(zmq.RCVTIMEO, 2000)
            dealer.connect(f"tcp://127.0.0.1:{port}")
            dealer.send_multipart(
                (b"", msgspec.msgpack.encode((WORKER_CTRL_REGISTER_MSG, 0)))
            )
            frames = dealer.recv_multipart()
            assert frames[-1] == WORKER_CTRL_REGISTERED_REPLY
            dealer.setsockopt(zmq.RCVTIMEO, 20)
            worker_ready.set()
            while not stop.is_set():
                try:
                    frames = dealer.recv_multipart()
                except zmq.Again:
                    frames = None
                if frames is not None:
                    msg = msgspec.msgpack.decode(frames[-1])
                    if (
                        isinstance(msg, (list, tuple))
                        and msg
                        and msg[0] == "disconnect"
                    ):
                        dead_eid, tid = msg[1]
                        with worker_lock:
                            w._mark_engine_disconnected(str(dead_eid), int(tid))
                with worker_lock:
                    w._progress_remote_sessions(time.perf_counter())
                while True:
                    try:
                        report = w._teardown_report_outbox.get_nowait()
                    except queue.Empty:
                        break
                    req = ctx.socket(zmq.REQ)
                    try:
                        req.setsockopt(zmq.LINGER, 0)
                        req.setsockopt(zmq.RCVTIMEO, 2000)
                        req.connect(f"tcp://127.0.0.1:{port}")
                        req.send(
                            msgspec.msgpack.encode((TEARDOWN_COMPLETE_MSG, report))
                        )
                        req.recv()
                    finally:
                        req.close(linger=0)
        finally:
            dealer.close(linger=0)
            ctx.destroy(linger=0)

    wt = threading.Thread(target=_worker_bridge, daemon=True)
    ctx = zmq.Context()
    proxy = ctx.socket(zmq.REQ)
    try:
        listener.start()
        assert ready.wait(timeout=3.0)
        wt.start()
        assert worker_ready.wait(timeout=3.0)

        proxy.setsockopt(zmq.LINGER, 0)
        proxy.setsockopt(zmq.RCVTIMEO, 3000)
        proxy.connect(f"tcp://127.0.0.1:{port}")

        # 1. Initial disconnect (tid=701): drains past timeout -> STUCK -> teardown_failed.
        proxy.send(msgspec.msgpack.encode(("disconnect", ["d5", 701])))
        assert proxy.recv() == TEARDOWN_RESULT_FAILED
        with worker_lock:
            assert w._remote_sessions["d5"].state == RemoteSessionState.STUCK

        # 2. Retry while STILL STUCK with same tid=701 -> teardown_failed.
        proxy.send(msgspec.msgpack.encode(("disconnect", ["d5", 701])))
        assert proxy.recv() == TEARDOWN_RESULT_FAILED

        # 3. Retry while STILL STUCK with new tid=702 -> teardown_failed.
        proxy.send(msgspec.msgpack.encode(("disconnect", ["d5", 702])))
        assert proxy.recv() == TEARDOWN_RESULT_FAILED

        # 4. UCX disconnect completes -> PROC finishes -> worker transitions STUCK -> CLOSED.
        with worker_lock:
            w._sending_transfers.clear()
            w._inflight_send_engines.clear()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with worker_lock:
                if w._remote_sessions["d5"].state == RemoteSessionState.CLOSED:
                    break
            time.sleep(0.01)
        with worker_lock:
            assert w._remote_sessions["d5"].state == RemoteSessionState.CLOSED

        # 5. Retry after CLOSED with SAME tid=701 -> teardown_complete!
        proxy.send(msgspec.msgpack.encode(("disconnect", ["d5", 701])))
        assert proxy.recv() == TEARDOWN_RESULT_OK

        # 6. Retry after CLOSED with NEW tid=703 -> teardown_complete!
        proxy.send(msgspec.msgpack.encode(("disconnect", ["d5", 703])))
        assert proxy.recv() == TEARDOWN_RESULT_OK
    finally:
        stop.set()
        proxy.close(linger=0)
        ctx.destroy(linger=0)
        if wt.ident is not None:
            wt.join(timeout=2.0)
        if listener.ident is not None:
            listener.join(timeout=2.0)


def test_build_connector_meta_suppresses_superseded_failed_disconnect_after_later_ok():
    """An earlier failed teardown queued on an idle DP rank must not replay after a later OK."""
    s = object.__new__(IluNixlPushBaseConnectorScheduler)
    s._disconnected_peer_engines = queue.Queue()
    s._proxy_meta_cache = {"d5": {"tp_size": 1}}
    s._proxy_meta_cache_lock = threading.Lock()
    s._push_pending_registrations = {}
    s._pending_reg_staged_at = {}
    s._completed_teardown_ids = {602: "d5"}
    s._completed_teardown_engine_ts = {"d5": 200.0}
    s._completed_teardown_lock = threading.Lock()
    s._reqs_need_recv = {}
    s._reqs_need_send = {}
    s._remote_block_starts = {}
    s._reqs_in_batch = set()
    s._reqs_not_processed = set()
    s.use_host_buffer = False
    s._heartbeat_interval = 5.0
    s._last_heartbeat_time = time.perf_counter()
    s._heartbeat_by_engine = {}
    s._heartbeat_req_engine = {}

    # 601 failed at t=100, 602 succeeded at t=200, 603 is a brand-new disconnect at t=300.
    s._disconnected_peer_engines.put(("d5", 601, 100.0))
    s._disconnected_peer_engines.put(("d5", 602, 195.0))
    s._disconnected_peer_engines.put(("d5", 603, 300.0))

    meta = s.build_connector_meta(scheduler_output=SimpleNamespace())
    assert meta.disconnected_engines == (("d5", 603),)

    # Monotonic sequence ordering must still distinguish events with identical timestamps.
    s._completed_teardown_engine_seq = {"d6": 2}
    s._completed_teardown_ids[702] = "d6"
    s._disconnected_peer_engines.put(("d6", 701, 500.0, 1))
    s._disconnected_peer_engines.put(("d6", 702, 500.0, 2))
    s._disconnected_peer_engines.put(("d6", 703, 500.0, 3))
    meta_seq = s.build_connector_meta(scheduler_output=SimpleNamespace())
    assert meta_seq.disconnected_engines == (("d6", 703),)


def test_scheduler_new_teardown_id_retires_older_pending_for_same_engine():
    """Retry with a fresh tid2 must retire overlapping pending tid1 so it never re-pushes."""

    class _DummyScheduler(ProxyRegistrationMixin, IluNixlPushBaseConnectorScheduler):
        def __init__(self, port: int):
            self.engine_id = "p2-overlap"
            self.side_channel_host = "127.0.0.1"
            self.side_channel_port = port
            self._teardown_timeout = 5.0
            self._teardown_retry_interval_s = 0.05
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                )
            )
            self._init_proxy_registration()

    port = _free_tcp_port()
    sched = _DummyScheduler(port)
    ready = threading.Event()
    stop = threading.Event()
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({(0, 0): b"m0"}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )

    worker_ready = threading.Event()
    pushed_lock = threading.Lock()
    pushed: list[tuple[str, int, tuple[int, ...]]] = []
    two_tid2_received = threading.Event()
    ack_tid2_now = threading.Event()

    def _mock_worker():
        ctx = zmq.Context()
        dealer = ctx.socket(zmq.DEALER)
        try:
            dealer.setsockopt(zmq.LINGER, 0)
            dealer.setsockopt(zmq.RCVTIMEO, 2000)
            dealer.connect(f"tcp://127.0.0.1:{port}")
            dealer.send_multipart(
                (b"", msgspec.msgpack.encode((WORKER_CTRL_REGISTER_MSG, 0)))
            )
            frames = dealer.recv_multipart()
            assert frames[-1] == WORKER_CTRL_REGISTERED_REPLY
            dealer.setsockopt(zmq.RCVTIMEO, 10)
            worker_ready.set()
            acked_802 = False
            tid2_count = 0
            while not stop.is_set():
                try:
                    frames = dealer.recv_multipart()
                except zmq.Again:
                    frames = None
                if frames is not None:
                    msg = msgspec.msgpack.decode(frames[-1])
                    if (
                        isinstance(msg, (list, tuple))
                        and msg
                        and msg[0] == "disconnect"
                    ):
                        dead_eid, tid = msg[1]
                        superseded = tuple(msg[2]) if len(msg) > 2 else ()
                        with pushed_lock:
                            pushed.append((str(dead_eid), int(tid), superseded))
                        if int(tid) == 802:
                            tid2_count += 1
                            if tid2_count >= 2:
                                two_tid2_received.set()
                if not acked_802 and ack_tid2_now.is_set():
                    req = ctx.socket(zmq.REQ)
                    try:
                        req.setsockopt(zmq.LINGER, 0)
                        req.setsockopt(zmq.RCVTIMEO, 2000)
                        req.connect(f"tcp://127.0.0.1:{port}")
                        req.send(
                            msgspec.msgpack.encode(
                                (
                                    TEARDOWN_COMPLETE_MSG,
                                    ("d5", 1, 802, 0, "closed"),
                                )
                            )
                        )
                        req.recv()
                    finally:
                        req.close(linger=0)
                    acked_802 = True
        finally:
            dealer.close(linger=0)
            ctx.destroy(linger=0)

    wt = threading.Thread(target=_mock_worker, daemon=True)
    ctx = zmq.Context()
    r1 = ctx.socket(zmq.REQ)
    r2 = ctx.socket(zmq.REQ)
    try:
        listener.start()
        assert ready.wait(timeout=3.0)
        wt.start()
        assert worker_ready.wait(timeout=3.0)

        for sock in (r1, r2):
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVTIMEO, 3000)
            sock.connect(f"tcp://127.0.0.1:{port}")

        # 1. Router sends tid1=801; worker does not ACK yet (simulates pending tid1).
        r1.send(msgspec.msgpack.encode(("disconnect", ["d5", 801])))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with pushed_lock:
                if ("d5", 801, ()) in pushed:
                    break
            time.sleep(0.01)
        with pushed_lock:
            assert ("d5", 801, ()) in pushed

        # 2. Router retries with fresh tid2=802 -> tid1 must be retired immediately
        # and tid2 pushes must carry superseded_tids=(801,) on first & retry pushes!
        r2.send(msgspec.msgpack.encode(("disconnect", ["d5", 802])))
        assert r1.recv() == TEARDOWN_RESULT_FAILED

        assert two_tid2_received.wait(timeout=2.0)
        with pushed_lock:
            t802_pushes = [item for item in pushed if item[1] == 802]
            assert len(t802_pushes) >= 2
            assert all(item == ("d5", 802, (801,)) for item in t802_pushes)

        # 3. Worker ACKs tid2=802 -> r2 receives teardown_complete.
        ack_tid2_now.set()
        assert r2.recv() == TEARDOWN_RESULT_OK

        # 4. Wait several retry intervals: neither tid1=801 nor tid2=802 may ever re-push!
        with pushed_lock:
            pushed_after_ok = len(pushed)
        time.sleep(0.25)
        with pushed_lock:
            assert len(pushed) == pushed_after_ok
    finally:
        stop.set()
        ack_tid2_now.set()
        r1.close(linger=0)
        r2.close(linger=0)
        ctx.destroy(linger=0)
        if wt.ident is not None:
            wt.join(timeout=2.0)
        if listener.ident is not None:
            listener.join(timeout=2.0)


def test_worker_late_meta_superseded_teardown_id_does_not_abort_new_registration():
    """Late async meta carrying an earlier stuck tid1 must not abort a new PUSH_REG or gen 2."""
    w = _FakeWorker(is_consumer=False)
    w._producer_disconnect_drain_timeout = 0.05
    w._remote_agents["d5"] = {0: "agent-d5-gen1"}
    w._sending_transfers["req-proc"] = [9101]
    w._inflight_send_engines["req-proc"] = "d5"

    # 1. (c) tid1=101 enters DRAINING -> times out to STUCK; same-ID and fresh-ID
    # retries during STUCK still report "stuck" and are never prematurely acked.
    w._mark_engine_disconnected("d5", teardown_id=101)
    t_after = time.perf_counter() + 1.0
    w._progress_remote_sessions(t_after)
    sess = w._remote_sessions["d5"]
    assert sess.state == RemoteSessionState.STUCK
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 101, 0, "stuck")
    assert 101 not in w._acked_teardown_ids
    assert 101 in sess.observed_teardown_ids

    w._mark_engine_disconnected("d5", teardown_id=101)
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 101, 0, "stuck")
    assert 101 not in w._acked_teardown_ids

    w._mark_engine_disconnected("d5", teardown_id=102)
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 102, 0, "stuck")
    assert 102 not in w._acked_teardown_ids
    assert list(sess.observed_teardown_ids) == [101, 102]

    # 2. Verify observed_teardown_ids stays bounded under abnormal retry storms.
    bounded_sess = RemoteEngineSession(
        engine_id="d-bound", generation=1, role="producer"
    )
    for i in range(1, MAX_OBSERVED_TEARDOWN_IDS + 25):
        bounded_sess.record_teardown_id(i)
    assert len(bounded_sess.observed_teardown_ids) == MAX_OBSERVED_TEARDOWN_IDS
    assert 1 not in bounded_sess.observed_teardown_ids
    assert (MAX_OBSERVED_TEARDOWN_IDS + 24) in bounded_sess.observed_teardown_ids

    # 3. In-flight send drains -> STUCK -> CLOSED with tid2=102; both 101 and 102 are acked.
    w._sending_transfers.clear()
    w._inflight_send_engines.clear()
    w._progress_remote_sessions(t_after + 0.1)
    assert sess.state == RemoteSessionState.CLOSED
    assert sess.observed_teardown_ids == {}
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 102, 0, "closed")
    assert w._acked_teardown_ids[101] == "d5"
    assert w._acked_teardown_ids[102] == "d5"

    # 4. (a) While gen 1 is still CLOSED, Router unfences d5 and a new PUSH_REG
    # ("new", epoch=4) is staged before late async meta [("d5", 101), ("d5", 102)]
    # is consumed through _disconnect_inbox / _drain_single_owner_inboxes.
    new_reg = {
        "request_id": "new",
        "decode_engine_id": "d5",
        "epoch": 4,
        "decode_host": "127.0.0.1",
        "decode_port": 6699,
        "decode_tp_size": 1,
    }
    w._pending_d_registrations["new"] = new_reg
    w._pending_reg_index = {"new"}
    w._inbound_notif_agents["d5"] = {"agent-d5-gen2-in"}
    cleaned_before = len(w._cleaned_engines)

    w._disconnect_inbox.put(("d5", 101))
    w._disconnect_inbox.put(("d5", 102))
    w._drain_single_owner_inboxes()

    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 101, 0, "closed")
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 102, 0, "closed")
    assert "new" in w._pending_d_registrations
    assert w._pending_d_registrations["new"]["epoch"] == 4
    assert not getattr(w, "_cancelled_d_regs", {})
    assert "agent-d5-gen2-in" in w._inbound_notif_agents["d5"]
    assert len(w._cleaned_engines) == cleaned_before

    # 5. (b) Once gen 2 becomes ACTIVE, replaying late ("d5", 101) must keep gen 2 ACTIVE.
    w._engine_generations["d5"] = 2
    w._remote_agents["d5"] = {0: "agent-d5-gen2"}
    w._remote_sessions["d5"] = RemoteEngineSession(
        engine_id="d5",
        generation=2,
        role="producer",
        state=RemoteSessionState.ACTIVE,
    )
    w._disconnect_inbox.put(("d5", 101))
    w._drain_single_owner_inboxes()
    assert w._teardown_report_outbox.get_nowait() == ("d5", 1, 101, 0, "closed")
    assert w._remote_sessions["d5"].generation == 2
    assert w._remote_sessions["d5"].state == RemoteSessionState.ACTIVE
    assert w._remote_sessions["d5"].observed_teardown_ids == {}
    assert "d5" in w._remote_agents
    assert "new" in w._pending_d_registrations
    assert not getattr(w, "_cancelled_d_regs", {})
    assert len(w._cleaned_engines) == cleaned_before

    # 6. (d) A subsequent real disconnect on gen 2 (even with a smaller fresh tid=99
    # as can happen after Router PID-XOR restart) must still drain and close gen 2.
    w._disconnect_inbox.put(("d5", 99))
    w._drain_single_owner_inboxes()
    assert w._remote_sessions["d5"].generation == 2
    assert w._remote_sessions["d5"].state == RemoteSessionState.CLOSED
    assert len(w._cleaned_engines) == cleaned_before + 1
    assert "d5" not in w._remote_agents
    assert "d5" not in w._inbound_notif_agents
    assert w._teardown_report_outbox.get_nowait() == ("d5", 2, 99, 0, "closed")
    assert w._acked_teardown_ids[99] == "d5"


def test_scheduler_teardown_state_commits_before_waiter_reply(monkeypatch):
    """Memory state commits strictly before send_multipart under pause + 50ms delay."""

    class _DummyScheduler(ProxyRegistrationMixin, IluNixlPushBaseConnectorScheduler):
        def __init__(self, port: int):
            self.engine_id = "p2-hb"
            self.side_channel_host = "127.0.0.1"
            self.side_channel_port = port
            self._teardown_timeout = 0.08
            self._teardown_retry_interval_s = 0.05
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                )
            )
            self._init_proxy_registration()
            self._push_pending_registrations = {}
            self._pending_reg_staged_at = {}
            self._reqs_need_recv = {}
            self._reqs_need_send = {}
            self._remote_block_starts = {}
            self._reqs_in_batch = set()
            self._reqs_not_processed = set()
            self.use_host_buffer = False
            self._heartbeat_interval = 5.0
            self._last_heartbeat_time = time.perf_counter()
            self._heartbeat_by_engine = {}
            self._heartbeat_req_engine = {}

    delay_hits = 0
    pause_on_ok = threading.Event()
    resume_listener = threading.Event()
    resume_listener.set()
    real_zmq_ctx = base_scheduler_mod.zmq_ctx

    class _DelayedSocketProxy:
        def __init__(self, real_sock: zmq.Socket):
            self._sock = real_sock

        def send_multipart(self, parts, *args, **kwargs):
            nonlocal delay_hits
            ret = self._sock.send_multipart(parts, *args, **kwargs)
            if (
                isinstance(parts, (tuple, list))
                and parts
                and parts[-1] in (TEARDOWN_RESULT_OK, TEARDOWN_RESULT_FAILED)
            ):
                delay_hits += 1
                # Delay AFTER wire send so client recv() unblocks while the
                # listener thread is still inside send_multipart().
                time.sleep(0.05)
                if parts[-1] == TEARDOWN_RESULT_OK and pause_on_ok.is_set():
                    resume_listener.wait(timeout=2.0)
            return ret

        def __getattr__(self, name: str):
            return getattr(self._sock, name)

    @contextlib.contextmanager
    def _delayed_zmq_ctx(*args, **kwargs):
        with real_zmq_ctx(*args, **kwargs) as real_sock:
            yield _DelayedSocketProxy(real_sock)

    monkeypatch.setattr(base_scheduler_mod, "zmq_ctx", _delayed_zmq_ctx)

    port = _free_tcp_port()
    sched = _DummyScheduler(port)
    ready = threading.Event()
    stop = threading.Event()
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({(0, 0): b"m0"}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )

    ctx = zmq.Context()
    open_sockets: list[zmq.Socket] = []
    try:
        listener.start()
        assert ready.wait(timeout=3.0)

        def _req_socket() -> zmq.Socket:
            s = ctx.socket(zmq.REQ)
            open_sockets.append(s)
            s.setsockopt(zmq.LINGER, 0)
            s.setsockopt(zmq.RCVTIMEO, 3000)
            s.connect(f"tcp://127.0.0.1:{port}")
            return s

        ack_sock = _req_socket()
        r_fail = _req_socket()
        r_ok = _req_socket()
        r_timeout = _req_socket()

        # Case 1: Fail tid=502 first, then succeed with a smaller tid=501 for the
        # same engine. Pause listener right after send_multipart(TEARDOWN_RESULT_OK)
        # emits on the wire; client must immediately observe committed state and
        # build_connector_meta() must suppress BOTH 502 and 501.
        r_fail.send(msgspec.msgpack.encode(("disconnect", ["d-hb", 502])))
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() < 1 and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        ack_sock.send(
            msgspec.msgpack.encode(
                (TEARDOWN_COMPLETE_MSG, ("d-hb", 1, 502, 0, "stuck"))
            )
        )
        assert ack_sock.recv() == b""
        assert r_fail.recv() == TEARDOWN_RESULT_FAILED
        assert 502 not in sched._completed_teardown_ids

        pause_on_ok.set()
        resume_listener.clear()
        r_ok.send(msgspec.msgpack.encode(("disconnect", ["d-hb", 501])))
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() < 2 and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        ack_sock.send(
            msgspec.msgpack.encode(
                (TEARDOWN_COMPLETE_MSG, ("d-hb", 1, 501, 0, "closed"))
            )
        )
        assert ack_sock.recv() == b""
        assert r_ok.recv() == TEARDOWN_RESULT_OK

        # Listener thread is deterministically paused inside send_multipart()
        # right after wire send; state must already be published and visible.
        assert 501 in sched._completed_teardown_ids
        assert sched._completed_teardown_engine_seq.get("d-hb", 0) >= 2
        assert "d-hb" in sched._completed_teardown_engine_ts
        meta = sched.build_connector_meta(scheduler_output=SimpleNamespace())
        assert meta.disconnected_engines == ()
        pause_on_ok.clear()
        resume_listener.set()

        # Case 2: _expire_teardowns commits negative DISCONNECT_ALL tid BEFORE
        # waiter receives TEARDOWN_RESULT_FAILED on timeout.
        r_timeout.send(
            msgspec.msgpack.encode(("disconnect", [DISCONNECT_ALL_ENGINE_ID, -902]))
        )
        assert r_timeout.recv() == TEARDOWN_RESULT_FAILED
        assert -902 in sched._completed_teardown_ids
        assert delay_hits >= 3
    finally:
        resume_listener.set()
        stop.set()
        for sock in open_sockets:
            if not sock.closed:
                sock.close(linger=0)
        ctx.destroy(linger=0)
        if listener.ident is not None:
            listener.join(timeout=2.0)


def test_overlapping_pending_teardown_retry_reconnect_protects_late_meta():
    """Overlapping pending retries (101->102->103) propagate superseded_tids across reconnect."""

    class _DummyScheduler(ProxyRegistrationMixin, IluNixlPushBaseConnectorScheduler):
        def __init__(self, port: int):
            self.engine_id = "p-overlap-meta"
            self.side_channel_host = "127.0.0.1"
            self.side_channel_port = port
            self._teardown_timeout = 30.0
            self._teardown_retry_interval_s = 0.05
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                )
            )
            self._init_proxy_registration()
            self._push_pending_registrations = {}
            self._pending_reg_staged_at = {}
            self._reqs_need_recv = {}
            self._reqs_need_send = {}
            self._remote_block_starts = {}
            self._reqs_in_batch = set()
            self._reqs_not_processed = set()
            self.use_host_buffer = False
            self._heartbeat_interval = 5.0
            self._last_heartbeat_time = time.perf_counter()
            self._heartbeat_by_engine = {}
            self._heartbeat_req_engine = {}

    class _NoopBaseStartLoad:
        def start_load_kv(self, metadata) -> None:
            return None

    class _CtrlStartLoadWorker(_FakeWorker, _NoopBaseStartLoad):
        def __init__(self, engine_id: str, addr: str):
            super().__init__(is_consumer=False)
            self.engine_id = engine_id
            self.pcp_rank = 0
            self.pcp_dcp_sharded = False
            self.use_host_buffer = False
            self._scheduler_side_channel_addr = addr
            self._ctrl_listener_stop = threading.Event()
            self._ctrl_listener_thread = None
            self._recovery = None
            self._stopped_producers: set[str] = set()
            self._producer_peers: dict[str, object] = {}
            self._producer_peer_index: set[str] = set()
            self._reqs_to_send: dict[str, float] = {}
            self._kv_lease_duration_cfg = 30
            self._send_done_pending: dict[str, float] = {}
            self._send_done_pending_lock = threading.Lock()
            self.pre_recvs: set[str] = set()
            self._cancelled_d_regs: dict = {}

        def _writer_is_live(self) -> bool:
            return True

        def _link_pre_recvs(self) -> None:
            return None

        def _arm_chunk_requests(self, metadata) -> None:
            return None

        def _retain_d_cancellation(self, record) -> None:
            return None

        def _forget_pending_reg_received_at(self, req_id: str) -> None:
            return None

    port = _free_tcp_port()
    addr = f"tcp://127.0.0.1:{port}"
    sched = _DummyScheduler(port)
    ready = threading.Event()
    stop = threading.Event()
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({(0, 0): b"m0"}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )
    w = _CtrlStartLoadWorker("p-overlap-meta", addr)
    w._engine_generations["d5"] = 1
    w._remote_agents["d5"] = {0: "agent-d5-gen1"}
    w._remote_sessions["d5"] = RemoteEngineSession(
        engine_id="d5",
        generation=1,
        role="producer",
        state=RemoteSessionState.ACTIVE,
    )

    pump_stop = threading.Event()
    worker_lock = threading.Lock()

    def _pump_worker() -> None:
        while not pump_stop.is_set():
            with worker_lock:
                w._drain_single_owner_inboxes()
                w._progress_remote_sessions(time.perf_counter())
            time.sleep(0.01)

    pump_thread = threading.Thread(target=_pump_worker, daemon=True)
    ctx = zmq.Context()
    open_sockets: list[zmq.Socket] = []
    try:
        listener.start()
        assert ready.wait(timeout=3.0)

        def _req_socket() -> zmq.Socket:
            s = ctx.socket(zmq.REQ)
            open_sockets.append(s)
            s.setsockopt(zmq.LINGER, 0)
            s.setsockopt(zmq.RCVTIMEO, 3000)
            s.connect(addr)
            return s

        # 1. Worker control channel connects once, then disconnects (same ROUTING_ID
        # will be reused when it reconnects in step 3).
        w._start_ctrl_listener()
        time.sleep(0.15)
        w._ctrl_listener_stop.set()
        if w._ctrl_listener_thread is not None:
            w._ctrl_listener_thread.join(timeout=2.0)

        # Router sends tid=101 while worker ctrl is disconnected; 101 stays pending
        # (not timed out on scheduler). Build delayed metadata containing only 101.
        r1 = _req_socket()
        r1.send(msgspec.msgpack.encode(("disconnect", ["d5", 101])))
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() < 1 and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        late_meta_101 = sched.build_connector_meta(scheduler_output=SimpleNamespace())
        assert late_meta_101.disconnected_engines == (("d5", 101),)

        # 2. Overlapping retry tid=102 arrives -> retires pending 101.
        # Build delayed metadata containing 102, then chain tid=103 -> retires 102.
        r2 = _req_socket()
        r2.send(msgspec.msgpack.encode(("disconnect", ["d5", 102])))
        assert r1.recv() == TEARDOWN_RESULT_FAILED
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() < 1 and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        late_meta_102 = sched.build_connector_meta(scheduler_output=SimpleNamespace())
        assert late_meta_102.disconnected_engines == (("d5", 102),)

        r3 = _req_socket()
        r3.send(msgspec.msgpack.encode(("disconnect", ["d5", 103])))
        assert r2.recv() == TEARDOWN_RESULT_FAILED

        # 3. Worker reconnects with the SAME ROUTING_ID -> scheduler L599 replays
        # tid=103 carrying superseded_tids=[101, 102]. Gen 1 closes and returns OK.
        pump_thread.start()
        w._start_ctrl_listener()
        assert r3.recv() == TEARDOWN_RESULT_OK

        with worker_lock:
            assert w._remote_sessions["d5"].generation == 1
            assert w._remote_sessions["d5"].state == RemoteSessionState.CLOSED
            assert w._acked_teardown_ids.get(101) == "d5"
            assert w._acked_teardown_ids.get(102) == "d5"
            assert w._acked_teardown_ids.get(103) == "d5"

            # 4. Router unfences d5: new registration ("new", epoch=4) arrives while
            # gen 1 is still CLOSED. Delivering delayed ("d5", 101) via start_load_kv
            # must preserve the new registration without cancelling it.
            new_reg = {
                "request_id": "new",
                "decode_engine_id": "d5",
                "epoch": 4,
                "decode_host": "127.0.0.1",
                "decode_port": 6699,
                "decode_tp_size": 1,
            }
            w._pending_d_registrations["new"] = new_reg
            w._pending_reg_index = {"new"}
            cleaned_before = len(w._cleaned_engines)

            w.start_load_kv(late_meta_101)
            w._drain_single_owner_inboxes()
            assert "new" in w._pending_d_registrations
            assert w._pending_d_registrations["new"]["epoch"] == 4
            assert not w._cancelled_d_regs
            assert len(w._cleaned_engines) == cleaned_before

            # 5. Once gen 2 becomes ACTIVE, delivering delayed ("d5", 101) and
            # ("d5", 102) via real start_load_kv() must still preserve ("new", epoch=4)
            # and keep gen 2 ACTIVE.
            w._engine_generations["d5"] = 2
            w._remote_agents["d5"] = {0: "agent-d5-gen2"}
            w._remote_sessions["d5"] = RemoteEngineSession(
                engine_id="d5",
                generation=2,
                role="producer",
                state=RemoteSessionState.ACTIVE,
            )
            w.start_load_kv(late_meta_101)
            w.start_load_kv(late_meta_102)
            w._drain_single_owner_inboxes()

            assert "new" in w._pending_d_registrations
            assert w._pending_d_registrations["new"]["epoch"] == 4
            assert not w._cancelled_d_regs
            assert w._remote_sessions["d5"].generation == 2
            assert w._remote_sessions["d5"].state == RemoteSessionState.ACTIVE
            assert "d5" in w._remote_agents
            assert len(w._cleaned_engines) == cleaned_before

        # 6. Subsequent real disconnect on gen 2 with a SMALLER fresh tid=99
        # (e.g. after Router restart) must still drain and close gen 2 normally.
        r4 = _req_socket()
        r4.send(msgspec.msgpack.encode(("disconnect", ["d5", 99])))
        assert r4.recv() == TEARDOWN_RESULT_OK

        with worker_lock:
            assert w._remote_sessions["d5"].generation == 2
            assert w._remote_sessions["d5"].state == RemoteSessionState.CLOSED
            assert "d5" not in w._remote_agents
            assert w._acked_teardown_ids.get(99) == "d5"
    finally:
        pump_stop.set()
        w._ctrl_listener_stop.set()
        stop.set()
        for sock in open_sockets:
            if not sock.closed:
                sock.close(linger=0)
        ctx.destroy(linger=0)
        if w._ctrl_listener_thread is not None and w._ctrl_listener_thread.ident:
            w._ctrl_listener_thread.join(timeout=2.0)
        if pump_thread.ident is not None:
            pump_thread.join(timeout=2.0)
        if listener.ident is not None:
            listener.join(timeout=2.0)


def test_overlapping_pending_teardown_stuck_and_already_closed_boundaries():
    """STUCK defers superseded_tids acking until CLOSED; already_closed/acked backfill them."""

    class _DummyScheduler(ProxyRegistrationMixin, IluNixlPushBaseConnectorScheduler):
        def __init__(self, port: int):
            self.engine_id = "p-overlap-stuck"
            self.side_channel_host = "127.0.0.1"
            self.side_channel_port = port
            self._teardown_timeout = 30.0
            self._teardown_retry_interval_s = 0.05
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                )
            )
            self._init_proxy_registration()

    port = _free_tcp_port()
    addr = f"tcp://127.0.0.1:{port}"
    sched = _DummyScheduler(port)
    ready = threading.Event()
    stop = threading.Event()
    listener = threading.Thread(
        target=sched._nixl_handshake_listener,
        args=({(0, 0): b"m0"}, ready, stop, "127.0.0.1", port),
        daemon=True,
    )

    w = _FakeWorker(is_consumer=False)
    w.engine_id = "p-overlap-stuck"
    w._scheduler_side_channel_addr = addr
    w._ctrl_listener_stop = threading.Event()
    w._ctrl_listener_thread = None
    w._recovery = None
    w._writer_is_live = lambda: True  # type: ignore[method-assign]
    w._producer_disconnect_drain_timeout = 0.02
    w._engine_generations["d5"] = 1
    w._remote_agents["d5"] = {0: "agent-d5-gen1"}
    w._remote_sessions["d5"] = RemoteEngineSession(
        engine_id="d5",
        generation=1,
        role="producer",
        state=RemoteSessionState.ACTIVE,
    )
    w._sending_transfers["req-stuck"] = [9201]
    w._inflight_send_engines["req-stuck"] = "d5"

    pump_stop = threading.Event()
    worker_lock = threading.Lock()

    def _pump_worker() -> None:
        while not pump_stop.is_set():
            with worker_lock:
                w._drain_single_owner_inboxes()
                w._progress_remote_sessions(time.perf_counter())
            time.sleep(0.01)

    pump_thread = threading.Thread(target=_pump_worker, daemon=True)
    ctx = zmq.Context()
    open_sockets: list[zmq.Socket] = []
    try:
        listener.start()
        assert ready.wait(timeout=3.0)

        def _req_socket() -> zmq.Socket:
            s = ctx.socket(zmq.REQ)
            open_sockets.append(s)
            s.setsockopt(zmq.LINGER, 0)
            s.setsockopt(zmq.RCVTIMEO, 3000)
            s.connect(addr)
            return s

        # 1. Worker ctrl offline: 101 enters pending, then 102 retires 101.
        r1 = _req_socket()
        r1.send(msgspec.msgpack.encode(("disconnect", ["d5", 101])))
        deadline = time.monotonic() + 2.0
        while (
            sched._disconnected_peer_engines.qsize() < 1 and time.monotonic() < deadline
        ):
            time.sleep(0.01)

        r2 = _req_socket()
        r2.send(msgspec.msgpack.encode(("disconnect", ["d5", 102])))
        assert r1.recv() == TEARDOWN_RESULT_FAILED

        # 2. Worker reconnects while in-flight send stays pinned -> enters STUCK.
        # Neither 101 nor 102 may be written to _acked_teardown_ids while STUCK.
        pump_thread.start()
        w._start_ctrl_listener()
        assert r2.recv() == TEARDOWN_RESULT_FAILED

        with worker_lock:
            sess = w._remote_sessions["d5"]
            assert sess.state == RemoteSessionState.STUCK
            assert 101 not in w._acked_teardown_ids
            assert 102 not in w._acked_teardown_ids
            assert 101 not in w._acked_teardown_reports
            assert 102 not in w._acked_teardown_reports
            assert 101 in sess.observed_teardown_ids
            assert 102 in sess.observed_teardown_ids

            # 3. Drain completes -> STUCK transitions to CLOSED -> BOTH 101 and 102
            # are now committed into _acked_teardown_ids / _acked_teardown_reports.
            w._sending_transfers.clear()
            w._inflight_send_engines.clear()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with worker_lock:
                if w._remote_sessions["d5"].state == RemoteSessionState.CLOSED:
                    break
            time.sleep(0.01)
        with worker_lock:
            assert w._remote_sessions["d5"].state == RemoteSessionState.CLOSED
            assert w._remote_sessions["d5"].observed_teardown_ids == {}
            assert w._acked_teardown_ids.get(101) == "d5"
            assert w._acked_teardown_ids.get(102) == "d5"
            assert w._acked_teardown_reports[101] == ("d5", 1, 101, 0, "closed")
            assert w._acked_teardown_reports[102] == ("d5", 1, 102, 0, "closed")
    finally:
        pump_stop.set()
        w._ctrl_listener_stop.set()
        stop.set()
        for sock in open_sockets:
            if not sock.closed:
                sock.close(linger=0)
        ctx.destroy(linger=0)
        if w._ctrl_listener_thread is not None and w._ctrl_listener_thread.ident:
            w._ctrl_listener_thread.join(timeout=2.0)
        if pump_thread.ident is not None:
            pump_thread.join(timeout=2.0)
        if listener.ident is not None:
            listener.join(timeout=2.0)

    # 4. Unit checks for already_closed and already-acked replay paths.
    w2 = _FakeWorker(is_consumer=False)
    w2._engine_generations["d6"] = 1
    w2._remote_sessions["d6"] = RemoteEngineSession(
        engine_id="d6",
        generation=1,
        role="producer",
        state=RemoteSessionState.CLOSED,
    )
    w2._mark_engine_disconnected("d6", teardown_id=202, superseded_tids=(201, -5, 0))
    assert w2._teardown_report_outbox.get_nowait() == ("d6", 1, 202, 0, "closed")
    assert w2._acked_teardown_ids.get(201) == "d6"
    assert w2._acked_teardown_ids.get(202) == "d6"
    assert -5 not in w2._acked_teardown_ids

    # If 302 was already acked earlier (e.g. via start_load_kv without superseded_tids)
    # and gen 2 is already ACTIVE, a replayed control push carrying superseded_tids=(301,)
    # backfills 301 into _acked_teardown_ids without draining gen 2.
    w2._mark_engine_disconnected("d7", teardown_id=302)
    assert w2._teardown_report_outbox.get_nowait() == ("d7", 1, 302, 0, "closed")
    w2._engine_generations["d7"] = 2
    w2._remote_agents["d7"] = {0: "agent-d7-gen2"}
    w2._remote_sessions["d7"] = RemoteEngineSession(
        engine_id="d7",
        generation=2,
        role="producer",
        state=RemoteSessionState.ACTIVE,
    )
    w2._mark_engine_disconnected("d7", teardown_id=302, superseded_tids=(301,))
    assert w2._teardown_report_outbox.get_nowait() == ("d7", 1, 302, 0, "closed")
    assert w2._acked_teardown_ids.get(301) == "d7"
    assert w2._remote_sessions["d7"].state == RemoteSessionState.ACTIVE
    assert "d7" in w2._remote_agents

    # 5. Late metadata carrying retired tid=401 arriving while DRAINING/STUCK under
    # newer tid=402 must not overwrite session.teardown_id back to 401.
    w2._engine_generations["d8"] = 1
    w2._remote_agents["d8"] = {0: "agent-d8-gen1"}
    w2._remote_sessions["d8"] = RemoteEngineSession(
        engine_id="d8",
        generation=1,
        role="producer",
        state=RemoteSessionState.ACTIVE,
    )
    w2._sending_transfers["req-d8"] = [9301]
    w2._inflight_send_engines["req-d8"] = "d8"
    w2._mark_engine_disconnected("d8", teardown_id=402, superseded_tids=(401,))
    assert w2._remote_sessions["d8"].state == RemoteSessionState.DRAINING
    assert w2._remote_sessions["d8"].teardown_id == 402
    # Deliver late metadata for retired 401 while still DRAINING.
    w2._mark_engine_disconnected("d8", teardown_id=401)
    assert w2._remote_sessions["d8"].teardown_id == 402
    # Once drain finishes, worker reports closed under active tid=402 and caches both.
    w2._sending_transfers.clear()
    w2._inflight_send_engines.clear()
    w2._progress_remote_sessions(time.perf_counter())
    assert w2._remote_sessions["d8"].state == RemoteSessionState.CLOSED
    assert w2._teardown_report_outbox.get_nowait() == ("d8", 1, 402, 0, "closed")
    assert w2._acked_teardown_ids.get(401) == "d8"
    assert w2._acked_teardown_ids.get(402) == "d8"
    assert w2._remote_sessions["d8"].observed_teardown_ids == {}
    assert w2._remote_sessions["d8"].superseded_teardown_ids == {}
