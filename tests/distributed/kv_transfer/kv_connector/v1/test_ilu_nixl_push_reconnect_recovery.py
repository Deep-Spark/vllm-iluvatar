# SPDX-License-Identifier: Apache-2.0
"""Unit tests for symmetric keepalive teardown and NIXL disconnect self-healing."""

from __future__ import annotations

import asyncio
import queue
import socket
import threading
import time
from types import SimpleNamespace

import msgspec
import zmq

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.base_scheduler import (
    IluNixlPushBaseConnectorScheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.handshake import (
    is_nixl_peer_invalid_error,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.lifecycle import (
    RemoteEngineSession,
    RemoteSessionState,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    DISCONNECT_ALL_ENGINE_ID,
    TEARDOWN_COMPLETE_MSG,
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
        self._disconnect_inbox: queue.Queue[tuple[str, int]] = queue.Queue()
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
    with w._sending_transfers_lock:
        done, failed = w._pop_done_transfers(w._sending_transfers)
    assert "req-chunked" not in done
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
