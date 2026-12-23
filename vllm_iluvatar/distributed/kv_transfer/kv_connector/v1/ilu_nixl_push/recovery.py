# SPDX-License-Identifier: Apache-2.0
"""Optional reliable PUSH_REG. Only nixl-push-writer touches NIXL or retry state."""

from __future__ import annotations

import hashlib
import math
import queue
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import msgspec
import zmq
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import zmq_ctx
from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_path

from ..ilu_nixl_common.types import encode_push_reg_wire, parse_push_notif
from .chunk_tracker import RegistrationKey, registration_key
from .handshake import is_nixl_peer_invalid_error

logger = init_logger(__name__)
REG_ACK = b"PUSH_REG_ACK:"
REG_RESULT = b"PUSH_REG_RESULT:"
REG_RELAY = "push_reg_relay_v1"
MAX_RECORDS = 65536
MAX_RELAY_BYTES = 8 << 20
MAX_RELAY_JOBS = 64


def _agent_key(agent: str | bytes) -> bytes:
    """NIXL 1.3.2 returns bytes on add_remote_agent, str on get_new_notifs.

    Compare the exact UTF-8 bytes without changing the transport handle used
    to send notifications. Never coerce an unknown sender to a known peer.
    """
    return agent.encode("utf-8") if isinstance(agent, str) else agent


def recovery_config(config):
    get = getattr(config, "get_from_extra_config", None)
    if not callable(get):
        get = getattr(config, "kv_connector_extra_config", {}).get
    count = int(get("push_registration_max_retries", 0))
    interval = float(get("push_registration_retry_interval_s", 1.0))
    if count < 0 or not math.isfinite(interval) or interval <= 0:
        raise ValueError("Invalid push registration retry count or interval")
    return count, interval


@dataclass
class Registration:
    data: dict[str, Any]
    wire: bytes
    targets: dict[int, str | bytes]
    writers: set[int]
    generation: int
    deadline: float
    next_send: float
    epoch: str
    reliable: bool
    send_ranks: set[int]
    acked: set[int] = field(default_factory=set)
    completed: set[int] = field(default_factory=set)
    cancelled: set[int] = field(default_factory=set)
    attempts: int = 0
    cancelling: bool = False
    settled: bool = False
    detached: bool = False
    drain_deadline: float = math.inf
    terminal_queued: bool = False
    rehandshaking: bool = False
    unproven_logged: bool = False

    @property
    def missing(self):
        return self.targets.keys() - self.acked - self.completed

    def snapshot(self):
        return dict(
            req=self.data["request_id"],
            epoch=self.epoch,
            peer=self.data["remote_engine_id"],
            generation=self.generation,
            writers=sorted(self.writers),
            ack=sorted(self.acked),
            done=sorted(self.completed),
            cancel=sorted(self.cancelled),
            missing=sorted(self.missing),
            attempts=self.attempts,
        )


@dataclass
class Receipt:
    epoch: str
    engine: str
    request: str
    digest: bytes
    lookup: str
    expires: float
    sequence: int
    cancelled: bool = False
    accepted: bool = False


def relay_registration(host, port, engine, targets, wire, timeout_ms, send):
    """Run on an executor. The scheduler reply is *only* forwarding status."""
    try:
        with zmq_ctx(zmq.REQ, make_zmq_path("tcp", host, port)) as sock:
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
            body = msgspec.msgpack.encode((REG_RELAY, engine, targets, wire))
            if not send(sock, body):
                return
            if sock.recv() != b"queued":
                logger.warning(
                    "Registration relay rejected peer=%s targets=%s", engine, targets
                )
    except Exception:
        logger.warning(
            "Registration relay failed peer=%s targets=%s",
            engine,
            targets,
            exc_info=True,
        )


def forward_registration(sock, identity, message, engine, worker_ids):
    """Forward to existing worker DEALERs without waiting on the handshake loop."""
    ok = False
    if len(message) == 4:
        _, dst, targets, wire = message
        if (
            dst == engine
            and isinstance(targets, list)
            and 0 < len(targets) <= len(worker_ids)
            and all(type(k) is int and k in worker_ids for k in targets)
            and isinstance(wire, bytes)
            and len(wire) <= MAX_RELAY_BYTES
            and wire.startswith(PUSH_REG_NOTIF_PREFIX)
        ):
            body = msgspec.msgpack.encode((REG_RELAY, dst, wire))
            try:
                for rank in set(targets):
                    sock.send_multipart(
                        (worker_ids[rank], b"", body), flags=zmq.DONTWAIT
                    )
                ok = True
            except zmq.ZMQError:
                logger.warning("Registration relay unavailable peer=%s", dst)
    sock.send_multipart((identity, b"", b"queued" if ok else b"rejected"))


class RegistrationRecovery:
    """One instance per worker. The scheduler assigns a fresh epoch per allocation."""

    def __init__(self, worker):
        self.w = worker
        self.limit, self.interval = recovery_config(worker.kv_transfer_config)
        self.peers: dict[str, dict[int, bool]] = {}
        self.peer_writers: dict[str, set[int]] = {}
        self.pending: dict[str, Registration] = {}
        self.draining: dict[tuple[str, str], Registration] = {}
        self._legacy_receives: dict[tuple[str, bytes], Registration] = {}
        # One reservation per allocation, independent of writer fan-out.
        # Keep the exact sender index through drain and the full late-packet
        # window. Only the expiry queue needs ordering.
        self._legacy_retired: set[tuple[str, bytes]] = set()
        self._legacy_expiry: deque[tuple[float, tuple[tuple[str, bytes], ...]]] = (
            deque()
        )
        self._legacy_inflight = 0
        self._legacy_waiting: OrderedDict[str, Registration] = OrderedDict()
        self.receipts: OrderedDict[RegistrationKey, Receipt] = OrderedDict()
        self._cancel_expiry: OrderedDict[RegistrationKey, float] = OrderedDict()
        self._cancel_floor: dict[str, int] = {}
        self.inbox = queue.SimpleQueue()
        self.terminals = queue.SimpleQueue()
        self.safety = queue.SimpleQueue()
        self._lock = threading.RLock()
        self.active: dict[str, str] = {}
        self._unpublished: dict[str, str] = {}
        self._deadlines: dict[str, float] = {}
        self._relay_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="nixl-push-relay"
        )
        self._relay_slots = threading.BoundedSemaphore(MAX_RELAY_JOBS)
        self.next_tick = math.inf

    def activate(self, rid, epoch, deadline, *, shared=False):
        with self._lock:
            # Only the exclusive publisher can prove that no writer has seen
            # these pages. Repeated activation must not erase a previous send.
            if shared:
                self._unpublished.pop(rid, None)
            elif self.active.get(rid) != epoch:
                self._unpublished[rid] = epoch
            self.active[rid] = epoch
            self._deadlines[rid] = deadline

    @staticmethod
    def _allocation_epoch(data):
        return data.get("allocation_epoch") or data.get("reg_epoch")

    @staticmethod
    def _registration_wire(data, reliable):
        wire_data = dict(data)
        wire_data.pop("allocation_epoch", None)
        if not reliable:
            wire_data.pop("reg_epoch", None)
            wire_data.pop("reg_seq", None)
            wire_data.pop("producer_request_id", None)
        return PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(wire_data)

    def registration_current(self, data):
        rid, epoch = data["request_id"], self._allocation_epoch(data)
        if not epoch or data.get("cancel_active_recv"):
            return True
        with self._lock:
            return self.active.get(rid) == epoch and time.perf_counter() < (
                self._deadlines.get(rid, math.inf)
            )

    def shutdown(self):
        self._relay_executor.shutdown(wait=False, cancel_futures=True)

    def enqueue(self, kind, value):
        self.inbox.put((kind, value))
        self.w._push_writer_wake.set()

    def _generation(self, engine):
        return getattr(
            getattr(self.w, "_remote_sessions", {}).get(engine), "generation", 0
        )

    def start(self, data, targets, send_ranks=None):
        with self._lock:
            return self._start(data, targets, send_ranks)

    def _start(self, data, targets, send_ranks, *, queued=False):
        rid = data["request_id"]
        engine = data["remote_engine_id"]
        epoch = self._allocation_epoch(data)
        if data.get("cancel_active_recv"):
            state = self.pending.get(rid)
            if state is not None and epoch == state.epoch:
                self.cancel(state, "scheduler")
                return True
            if epoch and self.active.get(rid) == epoch and state is None:
                self._legacy_waiting.pop(rid, None)
                self._deadlines[rid] = -math.inf
            return epoch is not None
        if not epoch or data.get("notify_release_only"):
            return False
        if not self.registration_current(data):
            logger.warning(
                "Discard stale registration before send req=%s epoch=%s", rid, epoch
            )
            return True
        previous = self.pending.get(rid)
        if previous is not None and not (
            previous.rehandshaking
            and previous.epoch == epoch
            and not previous.cancelling
            and not previous.settled
        ):
            return True
        if rid in self._legacy_waiting:
            return True
        now = time.perf_counter()
        deadline = self._deadlines.get(
            rid,
            getattr(self.w, "_recv_deadlines", {}).get(
                rid, now + self.w._push_registration_timeout
            ),
        )
        if send_ranks is None:
            send_ranks = set(targets)
        if send_ranks != targets.keys():
            self._unpublished.pop(rid, None)
        caps = self.peers.get(engine, {})
        reliable = bool(
            self.limit
            and data.get("reg_epoch")
            and send_ranks
            and targets
            and targets.keys() <= caps.keys()
        )
        writers = (
            {rank for rank in targets if caps[rank]}
            if reliable
            else targets.keys() & self.peer_writers.get(engine, set(targets))
        )
        if not writers:
            # A receive with no provable writer quorum cannot consume KV.
            self.w._failed_recv_reqs.put(rid)
            return True
        if not reliable:
            candidates = {(rid, _agent_key(targets[rank])) for rank in writers}
            self._expire_legacy_receipts(now)
            if any(
                key in self._legacy_retired
                or (
                    key in self._legacy_receives
                    and self._legacy_receives[key] is not previous
                )
                for key in candidates
            ):
                logger.warning(
                    "PUSH_REG cannot disambiguate legacy receive req=%s", rid
                )
                self.w._failed_recv_reqs.put(rid)
                return True
        wire = self._registration_wire(data, reliable)
        state = Registration(
            data,
            wire,
            targets,
            writers,
            self._generation(engine),
            deadline,
            now,
            epoch,
            reliable,
            send_ranks,
        )
        if self.active.get(rid) != epoch or now >= deadline:
            return True
        if previous is not None:
            self._unbind_legacy(previous)
        if not reliable:
            # Independent workers cannot queue a shared publication: the
            # leader could time out without sending while followers are
            # already waiting for its cancellation. Retain these by lease.
            if (
                self.w.world_size <= int(data["remote_tp_size"])
                and getattr(self.w, "pp_world_size", 1) == 1
                and self._unpublished.get(rid) == epoch
                and (self._legacy_full() or (self._legacy_waiting and not queued))
            ):
                self._legacy_waiting[rid] = state
                return True
            self._legacy_inflight += 1
            self._legacy_receives.update((key, state) for key in candidates)
        self.pending[rid] = state
        if send_ranks:
            self._send(state, send_ranks, now)
        else:
            state.next_send = math.inf
            self.next_tick = min(self.next_tick, state.deadline)
        return True

    def _send_allowed(self, state, cancelling, generation, now):
        rid, epoch = state.data["request_id"], state.epoch
        eid = state.data["remote_engine_id"]
        if (
            state.cancelling != cancelling
            or state.settled
            or generation != state.generation
            or generation != self._generation(eid)
            or not self.w._session_accepts_work(eid)
        ):
            return False
        if cancelling:
            return now < state.drain_deadline and (
                self.pending.get(rid) is state
                or self.draining.get((rid, epoch)) is state
            )
        return (
            self.pending.get(rid) is state
            and self.active.get(rid) == epoch
            and generation == state.generation
            and now < state.deadline
        )

    def _queue_relay(self, state, keys, wire, generation):
        rid, epoch = state.data["request_id"], state.epoch
        eid = state.data["remote_engine_id"]
        cancelling = state.cancelling
        if not self._relay_slots.acquire(blocking=False):
            logger.warning("PUSH_REG relay queue full req=%s epoch=%s", rid, epoch)
            return

        def send(sock, body):
            with self._lock:
                if not self._send_allowed(
                    state, cancelling, generation, time.perf_counter()
                ):
                    return False
                if not cancelling:
                    self._unpublished.pop(rid, None)
                sock.send(body, flags=zmq.DONTWAIT)
                self.w._push_obs_stats().registration_relays += len(keys)
                logger.debug(
                    "PUSH_REG relay sent req=%s epoch=%s cancel=%s targets=%s",
                    rid,
                    epoch,
                    cancelling,
                    keys,
                )
                return True

        try:
            future = self._relay_executor.submit(
                relay_registration,
                state.data["remote_host"],
                int(state.data["remote_port"]),
                eid,
                keys,
                wire,
                max(1, min(1000, int(self.interval * 800))),
                send,
            )
        except RuntimeError:
            self._relay_slots.release()
            return
        future.add_done_callback(lambda _: self._relay_slots.release())
        logger.debug(
            "PUSH_REG relay queued req=%s epoch=%s cancel=%s targets=%s",
            rid,
            epoch,
            cancelling,
            keys,
        )

    def _send(self, state, keys, now):
        w = self.w
        data = state.data
        eid = data["remote_engine_id"]
        wire = state.wire
        cancelling = state.cancelling
        if cancelling:
            wire = self._registration_wire(
                dict(
                    data,
                    local_block_ids=(),
                    notify_release_only=True,
                    cancel_active_recv=True,
                ),
                state.reliable,
            )
        generation = state.generation
        relay = state.reliable and state.attempts == self.limit
        stats = w._push_obs_stats()
        if state.attempts:
            logger.warning(
                "PUSH_REG retransmit relay=%s targets=%s %s",
                relay,
                sorted(keys),
                state.snapshot(),
            )
            stats.registration_retries += len(keys)
        state.attempts += 1
        state.next_send = now + self.interval
        deadline = state.drain_deadline if state.cancelling else state.deadline
        self.next_tick = min(self.next_tick, state.next_send, deadline)
        if not self._send_allowed(state, cancelling, generation, now):
            return
        if relay:
            self._queue_relay(state, sorted(keys), wire, generation)
            return
        sent_any = False
        for key in keys:
            if not self._send_allowed(
                state, cancelling, generation, time.perf_counter()
            ):
                return
            try:
                logger.debug(
                    "PUSH_REG send req=%s epoch=%s peer=%s rank=%d bytes=%d try=%d",
                    data["request_id"],
                    state.epoch,
                    eid,
                    key,
                    len(wire),
                    state.attempts,
                )
                # Transport failure may follow submission. Invalidate the
                # proof before entering NIXL, including on the first rank.
                if not cancelling:
                    self._unpublished.pop(data["request_id"], None)
                w.nixl_wrapper.send_notif(state.targets[key], notif_msg=wire)
                sent_any = True
            except Exception as e:
                w._log_failure(
                    failure_type="push_reg_notif_failed",
                    req_id=data["request_id"],
                    error=e,
                    remote_rank=key,
                )
                w.xfer_stats.record_failed_notification()
                disconnected = is_nixl_peer_invalid_error(e)
                # Never redirect an allocation across sessions after any rank
                # could have received a writable address (including a retry).
                if (
                    not cancelling
                    and state.attempts == 1
                    and not sent_any
                    and (disconnected or not state.reliable)
                    and state.send_ranks == state.targets.keys()
                ):
                    rid = data["request_id"]
                    # Retain the old identity until the replacement actually
                    # starts. If re-handshake fails, finished() must still be
                    # able to drain the original attempt.
                    state.next_send = math.inf
                    if disconnected:
                        state.rehandshaking = True
                        if w._retry_invalidated_registration(rid, data):
                            return
                        state.rehandshaking = False
                    w._push_reg_retried_reqs.discard(rid)
                    w._failed_recv_reqs.put(rid)
                    return
                if disconnected:
                    w._mark_remote_engine_invalidated(eid)
                    return
                # A transient exception can follow a successful submission.
                # Treat it as potentially delivered for the rest of this batch.
                sent_any = True
        w._push_reg_retried_reqs.discard(data["request_id"])

    def cancel(self, state, reason):
        if state.cancelling or state.settled:
            return
        logger.error("PUSH_REG cancel reason=%s %s", reason, state.snapshot())
        state.cancelling = True
        state.wire = b""
        state.data = dict(state.data, local_block_ids=())
        state.drain_deadline = time.perf_counter() + max(
            self.w._max_lease_duration, (self.limit + 1) * self.interval
        )
        state.attempts = 0
        self.w._push_obs_stats().registration_cancels += 1
        if state.send_ranks:
            self._send(state, state.send_ranks, time.perf_counter())
        else:
            state.next_send = math.inf
            self.next_tick = min(self.next_tick, state.drain_deadline)

    def _tick(self, now):
        self.next_tick = math.inf
        for state in (*self.pending.values(), *self.draining.values()):
            if state.settled:
                continue
            if not state.cancelling:
                if state.detached:
                    self.cancel(state, "failed receive")
                elif now >= state.deadline:
                    self.cancel(state, "receive deadline")
                elif (
                    not state.rehandshaking
                    and self._generation(state.data["remote_engine_id"])
                    != state.generation
                ):
                    self.cancel(state, "peer generation changed")
            expiry = state.drain_deadline if state.cancelling else state.deadline
            if state.cancelling and now >= expiry:
                if not state.unproven_logged:
                    logger.error(
                        "PUSH_REG drain unproven, keep KV isolated %s", state.snapshot()
                    )
                    state.unproven_logged = True
                    state.next_send = math.inf
                continue
            if now >= state.next_send:
                missing = (
                    state.writers - state.cancelled
                    if state.cancelling
                    else state.missing
                )
                missing = missing & state.send_ranks
                if state.reliable and missing and state.attempts <= self.limit:
                    self._send(state, missing, now)
                elif (
                    state.reliable and not state.cancelling and missing & state.writers
                ):
                    self.cancel(state, "missing ACK")
                else:
                    state.next_send = math.inf
            expiry = state.drain_deadline if state.cancelling else state.deadline
            self.next_tick = min(self.next_tick, expiry, state.next_send)
        self._expire_receipts(now)

    def progress(self):
        while not self.inbox.empty():
            kind, value = self.inbox.get_nowait()
            if kind == "relay":
                self.w._handle_push_reg_notif(value)
            elif kind == "ack":
                self._ack(*value)
        with self._lock:
            now = time.perf_counter()
            self._expire_legacy_receipts(now)
            while self._legacy_waiting and not self._legacy_full():
                rid, state = self._legacy_waiting.popitem(last=False)
                if not self.registration_current(state.data):
                    continue
                if state.generation != self._generation(state.data["remote_engine_id"]):
                    self.w._failed_recv_reqs.put(rid)
                    continue
                self._start(state.data, state.targets, state.send_ranks, queued=True)
            if self.next_tick <= now:
                self._tick(now)
            wake = self.next_tick
            if self._legacy_waiting and self._legacy_expiry:
                wake = min(wake, self._legacy_expiry[0][0])
            return None if math.isinf(wake) else max(0.0, wake - now)

    def finished(self, rid, failed):
        with self._lock:
            epoch = self.active.pop(rid, None)
            self._deadlines.pop(rid, None)
            if epoch is None:
                return
            unpublished = self._unpublished.pop(rid, None) == epoch
            self._legacy_waiting.pop(rid, None)
            state = self.pending.get(rid)
            if state is None or state.epoch != epoch:
                if failed and not unpublished:
                    self.safety.put((rid, epoch, False))
                return
            self.pending.pop(rid)
            if unpublished:
                self._unbind_legacy(state)
            elif failed and not state.settled:
                logger.error("PUSH_REG isolate pending DMA %s", state.snapshot())
                self.safety.put((rid, epoch, False))
                state.detached = True
                self.draining[rid, epoch] = state
                self.next_tick = min(self.next_tick, time.perf_counter())
                self.w._push_writer_wake.set()
            else:
                self._retire_legacy(state)

    def _legacy_full(self):
        return self._legacy_inflight + len(self._legacy_expiry) >= MAX_RECORDS

    def _expire_legacy_receipts(self, now):
        while self._legacy_expiry and self._legacy_expiry[0][0] <= now:
            _, keys = self._legacy_expiry.popleft()
            self._legacy_retired.difference_update(keys)

    def _unbind_legacy(self, state):
        if state.reliable:
            return ()
        self._legacy_inflight -= 1
        rid = state.data["request_id"]
        keys = tuple((rid, _agent_key(state.targets[rank])) for rank in state.writers)
        for key in keys:
            self._legacy_receives.pop(key)
        if self._legacy_waiting:
            self.w._push_writer_wake.set()
        return keys

    def _retire_legacy(self, state):
        keys = self._unbind_legacy(state)
        if keys:
            deadline = time.perf_counter() + self.w._max_lease_duration
            self._legacy_retired.update(keys)
            self._legacy_expiry.append((deadline, keys))

    def deliver_terminals(self):
        """Deliver one scoped terminal event after checking the live allocation."""
        with self._lock:
            while not self.terminals.empty():
                state, failed = self.terminals.get_nowait()
                rid, epoch = state.data["request_id"], state.epoch
                eid = state.data["remote_engine_id"]
                meta = self.w._recving_metadata.get(rid)
                if (
                    self.active.get(rid) != epoch
                    or self.pending.get(rid) is not state
                    or getattr(getattr(meta, "remote", None), "engine_id", None) != eid
                ):
                    continue
                if failed:
                    self.w._failed_recv_reqs.put(rid)
                elif self._generation(
                    eid
                ) == state.generation and self.w._session_accepts_work(eid):
                    self.w._complete_d_recv_notif(rid)

    def consume(self, notif, source=None):
        """Account for a completion while its transport source is still known."""
        if notif.startswith((PUSH_REG_NOTIF_PREFIX, b"HB:")):
            return False
        source = _agent_key(source) if source is not None else None
        tagged_ack = notif.startswith(REG_ACK)
        tagged_result = notif.startswith(REG_RESULT)
        try:
            if tagged_ack:
                rid, epoch, eid, rank = msgspec.msgpack.decode(notif[len(REG_ACK) :])
            elif tagged_result:
                epoch, eid, body = msgspec.msgpack.decode(notif[len(REG_RESULT) :])
                parsed = parse_push_notif(body.decode())
                rid = parsed.req_id
            else:
                parsed = parse_push_notif(notif.decode())
        except (ValueError, TypeError, AttributeError, msgspec.DecodeError):
            if tagged_ack or tagged_result:
                logger.warning("Invalid PUSH_REG control notification", exc_info=True)
            return tagged_ack or tagged_result

        with self._lock:
            if not (tagged_ack or tagged_result):
                return self._consume_legacy(parsed, source)
            state = self.pending.get(rid)
            if state is None or state.epoch != epoch:
                state = self.draining.get((rid, epoch))
            if (
                state is None
                or not state.reliable
                or state.settled
                or state.data["remote_engine_id"] != eid
                or not self._original_session(state)
            ):
                return True
            if tagged_ack:
                if (
                    not state.cancelling
                    and rank in state.targets
                    and _agent_key(state.targets[rank]) == source
                    and rank not in state.acked
                ):
                    state.acked.add(rank)
                    self.w._push_obs_stats().registration_acks += 1
                return True
            tp = int(state.data["remote_tp_size"])
            if (
                parsed.src_pp is None
                or parsed.src_tp is None
                or not 0 <= parsed.src_tp < tp
            ):
                return True
            rank = parsed.src_pp * tp + parsed.src_tp
            if rank in state.writers and _agent_key(state.targets[rank]) == source:
                self._consume_result(state, rank, parsed)
            return True

    def _original_session(self, state):
        rid, eid = state.data["request_id"], state.data["remote_engine_id"]
        return self._generation(eid) == state.generation and (
            state.detached or self.active.get(rid) == state.epoch
        )

    def _consume_legacy(self, parsed, source):
        state = self._legacy_receives.get((parsed.req_id, source))
        if state is None:
            # The producer may also receive legacy notifications, so let its
            # main poller dispatch anything that is not a scoped D result.
            return parsed.req_id in self.active
        if state.settled or not self._original_session(state):
            return True
        (rank,) = (
            key for key in state.writers if _agent_key(state.targets[key]) == source
        )
        tp = int(state.data["remote_tp_size"])
        if (
            parsed.src_pp is not None
            and parsed.src_tp is not None
            and (
                not 0 <= parsed.src_tp < tp
                or rank != parsed.src_pp * tp + parsed.src_tp
            )
        ):
            return True
        self._consume_result(state, rank, parsed)
        return True

    def _queue_terminal(self, state, failed):
        if not state.detached and not state.terminal_queued:
            state.terminal_queued = True
            self.terminals.put((state, failed))

    def _consume_result(self, state, rank, parsed):
        rid, epoch = state.data["request_id"], state.epoch
        if not state.cancelling and time.perf_counter() >= state.deadline:
            self.cancel(state, "receive deadline")
        if parsed.status == "ERR":
            self.cancel(state, "WRITE error")
            if not state.reliable:
                self._queue_terminal(state, True)
            return
        if parsed.status == "CANCEL" and not state.cancelling:
            self.cancel(state, "producer aborted")
        if state.settled or parsed.status != ("CANCEL" if state.cancelling else "OK"):
            return
        tp = int(state.data["remote_tp_size"])
        if parsed.tp_size != tp or parsed.pp_producers * max(
            tp // self.w.world_size, 1
        ) != len(state.writers):
            self.cancel(state, "producer topology mismatch")
            return
        seen = state.cancelled if state.cancelling else state.completed
        if rank in seen:
            self.w._push_obs_stats().duplicate_notifs_ignored += 1
            return
        seen.add(rank)
        logger.debug(
            "PUSH_REG %s req=%s epoch=%s rank=%d", parsed.status, rid, epoch, rank
        )
        if seen == state.writers:
            state.settled = True
            if state.detached:
                self.draining.pop((rid, epoch), None)
                self._retire_legacy(state)
                self.safety.put((rid, epoch, True))
            else:
                self._queue_terminal(state, state.cancelling)

    def retain_cancellation(self, key):
        # Start a full window from the last cancellation or WRITE drain,
        # independent of when a registration receipt may have been created.
        expires = time.perf_counter() + max(
            self.w._max_lease_duration,
            self.w._push_registration_timeout,
            self.w._aborted_tombstone_ttl(),
        )
        self._cancel_expiry[key] = expires
        self._cancel_expiry.move_to_end(key)
        self.next_tick = min(self.next_tick, expires)

    def expire_cancellations(self):
        now = time.perf_counter()
        while self._cancel_expiry:
            key, deadline = next(iter(self._cancel_expiry.items()))
            if deadline > now:
                self.next_tick = min(self.next_tick, deadline)
                break
            self._cancel_expiry.pop(key)
            record = self.w._cancelled_d_regs.get(key)
            if record is not None and not record.draining:
                # Advance only after a full lease. Other live registrations
                # from the same engine may arrive out of order before then.
                if key[2] is not None:
                    self._cancel_floor[key[0]] = max(
                        self._cancel_floor.get(key[0], 0),
                        record.registration["reg_seq"],
                    )
                self.w._cancelled_d_regs.pop(key)

    def _expire_receipts(self, now):
        self.expire_cancellations()
        while self.receipts:
            key, record = next(iter(self.receipts.items()))
            if record.expires > now:
                self.next_tick = min(self.next_tick, record.expires)
                break
            self.receipts.pop(key)
            # A registration that never matched must not survive its lease.
            expired_ids: list[str] = []
            with self.w._chunk_lock:
                for rid in self.w._pending_reg_index.match_all(record.lookup):
                    reg = self.w._pending_d_registrations.get(rid)
                    if reg is not None and registration_key(reg) == key:
                        logger.error(
                            "PUSH_REG unmatched req=%s epoch=%s", rid, record.epoch
                        )
                        self.w._pending_d_registrations.pop(rid, None)
                        self.w._pending_reg_index.discard(rid)
                        expired_ids.append(rid)
                if expired_ids:
                    forget = getattr(self.w, "_forget_pending_reg_received_at", None)
                    if callable(forget):
                        forget(*expired_ids, record.lookup)
            if expired_ids:
                expired_ids.append(record.lookup)
                recorder = getattr(self.w, "_record_store_recovery_expired", None)
                if callable(recorder):
                    recorder(*expired_ids)

    def sequence_expired(self, engine, sequence):
        return sequence <= self._cancel_floor.get(engine, 0)

    def accept(self, data, wire) -> Receipt | None:
        """Return a validated receipt, or consume invalid/duplicate messages."""
        w = self.w
        rid = data["request_id"]
        key = registration_key(data)
        epoch = data.get("reg_epoch")
        sequence = data.get("reg_seq")
        cancel = bool(data.get("cancel_active_recv"))
        eid = data.get("decode_engine_id")
        lookup = data.get("producer_request_id") or rid
        if (
            not isinstance(epoch, str)
            or len(epoch) != 32
            or type(sequence) is not int
            or sequence <= 0
            or not isinstance(eid, str)
            or not eid
            or data.get("remote_engine_id") != w.engine_id
            or not data.get("decode_host")
            or not data.get("decode_port")
            or not data.get("decode_tp_size")
            or not w._session_accepts_work(eid)
            or not cancel
            and (not data.get("local_block_ids") or data.get("notify_release_only"))
        ):
            logger.error("Reject invalid PUSH_REG req=%s", rid)
            return None
        now = time.perf_counter()
        self._expire_receipts(now)
        # Expired registrations cannot start writes. A delayed first CANCEL
        # still needs the writer's binding and in-flight checks before ACK.
        if not cancel and self.sequence_expired(eid, sequence):
            return None
        digest = hashlib.blake2s(wire, digest_size=16).digest()
        prev = self.receipts.get(key)
        if prev:
            if (
                prev.sequence != sequence
                or prev.lookup != lookup
                or not cancel
                and not prev.cancelled
                and prev.digest != digest
            ):
                logger.error(
                    "PUSH_REG identity or block conflict req=%s epoch=%s", rid, epoch
                )
                return None
            if cancel:
                prev.cancelled = True
                return prev
            if not prev.cancelled and not prev.accepted:
                return prev
            if not prev.cancelled:
                self._ack(data, prev)
            w._push_obs_stats().skipped_redundant_push_regs += 1
            return None
        expires = now + max(w._max_lease_duration, w._push_registration_timeout)
        record = Receipt(
            epoch, eid, rid, digest, lookup, expires, sequence, cancelled=cancel
        )
        if cancel:
            # The worker installs an independent cancellation fence before
            # replying, even if every registration slot is already occupied.
            return record
        if len(self.receipts) >= MAX_RECORDS:
            logger.error("PUSH_REG receipt cache full, rejecting req=%s", rid)
            return None
        self.receipts[key] = record
        self.next_tick = min(self.next_tick, expires)
        return record

    def acknowledge(self, data):
        record = self.receipts[registration_key(data)]
        record.accepted = True
        self._ack(data, record)

    def _ack(self, data, record):
        w = self.w
        eid = record.engine
        if (
            record.cancelled
            or not w._session_accepts_work(eid)
            or self.receipts.get(registration_key(data)) is not record
        ):
            return
        try:
            # Empty producers need only a reverse notification endpoint. A real
            # producer must install its full descriptor state on the first fetch.
            fut = w._ensure_handshake(
                eid,
                data["decode_host"],
                int(data["decode_port"]),
                int(data["decode_tp_size"]),
                int(data.get("decode_pp_size", 1)),
                data.get("decode_pp_split", "") or "",
                notif_agents_only=w._empty_producer_rank
                and w._is_predictable_empty_producer(),
            )
            if fut is not None:

                def ready(f):
                    if not f.cancelled() and f.exception() is None:
                        self.enqueue("ack", (data, record))

                fut.add_done_callback(ready)
                return
            wire = REG_ACK + msgspec.msgpack.encode(
                (
                    record.request,
                    record.epoch,
                    w.engine_id,
                    w.pp_rank * w.world_size + w.tp_rank,
                )
            )
            for agent in w._remote_agents.get(eid, {}).values():
                w.nixl_wrapper.send_notif(agent, notif_msg=wire)
            w._engine_last_active[eid] = time.perf_counter()
            logger.debug(
                "PUSH_REG accepted req=%s epoch=%s pp=%d tp=%d",
                record.request,
                record.epoch,
                w.pp_rank,
                w.tp_rank,
            )
        except Exception:
            logger.warning("PUSH_REG ACK failed req=%s", record.request, exc_info=True)

    def result(self, epoch, wire):
        return REG_RESULT + msgspec.msgpack.encode((epoch, self.w.engine_id, wire))
