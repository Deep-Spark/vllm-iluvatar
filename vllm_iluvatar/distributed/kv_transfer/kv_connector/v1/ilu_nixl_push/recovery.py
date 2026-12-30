# SPDX-License-Identifier: Apache-2.0
"""Optional reliable PUSH_REG. Only nixl-push-writer touches NIXL or retry state."""

from __future__ import annotations

import contextlib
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

from ..ilu_nixl_common.dsv41 import expected_producer_coordinates
from ..ilu_nixl_common.types import encode_push_reg_wire, parse_push_notif
from .chunk_tracker import RegistrationKey, registration_key
from .handshake import is_nixl_peer_invalid_error
from .lifecycle import RemoteSessionState
from .write_recovery import (
    WRITE_RETRY_REASON,
    WriteFailureReason,
    split_typed_status,
    write_recovery_enabled,
)

logger = init_logger(__name__)
REG_ACK = b"PUSH_REG_ACK:"
REG_RESULT = b"PUSH_REG_RESULT:"
REG_RELAY = "push_reg_relay_v1"
MAX_RECORDS = 65536
# Only for sequenced results that can overtake a sibling's model step.
MAX_PREACTIVATION_RESULTS = 1024
PREACTIVATION_TTL_S = 5.0
_RESULT_PRIORITY = {"CANCEL": 0, "ERR": 1, "OK": 2}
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
    raw_count = get("push_registration_max_retries", None)
    if raw_count is None:
        count = 2 if write_recovery_enabled(config) else 0
    else:
        count = int(raw_count)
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
    expected_writers: frozenset[int] | None = None
    tagged_results: bool = False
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
    write_generation: int = 0
    write_recovery_enabled: bool = False
    has_recovery_scope: bool = False
    retry_requested: bool = False
    retry_dispatched: bool = False
    retry_rejected: bool = False
    failed_reason: str = ""
    settled_expires: float = math.inf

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
        self._legacy_retired: set[tuple[str, bytes | None]] = set()
        self._legacy_expiry: deque[
            tuple[float, tuple[tuple[str, bytes | None], ...]]
        ] = deque()
        self._legacy_inflight = 0
        self._legacy_waiting: OrderedDict[str, Registration] = OrderedDict()
        self.receipts: OrderedDict[RegistrationKey, Receipt] = OrderedDict()
        self._cancel_expiry: OrderedDict[RegistrationKey, float] = OrderedDict()
        self._cancel_floor: dict[str, int] = {}
        self.inbox = queue.SimpleQueue()
        self.terminals = queue.SimpleQueue()
        self.safety = queue.SimpleQueue()
        self.retry_requests = queue.SimpleQueue()
        self.retry_failures = queue.SimpleQueue()
        self.recv_settled = queue.SimpleQueue()
        self.recv_failed = queue.SimpleQueue()
        self.staging_states = queue.SimpleQueue()
        self.write_recovery_peers: dict[str, bool] = {}
        self._retried_reqs: OrderedDict[str, float] = OrderedDict()
        self._rejected_retries: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._settled_epochs: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._isolated_epochs: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._lock = threading.RLock()
        self.active: dict[str, str] = {}
        # The elected PP/TP sender may publish before a follower's local
        # handshake finishes. Only live shared allocations can buffer results.
        self._early_results: dict[str, dict[tuple, tuple]] = {}
        self._early_engines: dict[str, str] = {}
        self._early_count = 0
        self._preactivation: OrderedDict[tuple, tuple] = OrderedDict()
        self._prestart_retry_epochs: dict[str, str] = {}
        self._unpublished: dict[str, str] = {}
        self._deadlines: dict[str, float] = {}
        self._recovery_scoped: dict[str, str] = {}
        self._aborted_epochs: dict[str, str] = {}
        self._relay_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="nixl-push-relay"
        )
        self._relay_slots = threading.BoundedSemaphore(MAX_RELAY_JOBS)
        self.next_tick = math.inf

    def peer_supports_write_recovery(self, engine: str) -> bool:
        return bool(self.write_recovery_peers.get(engine, False))

    def activate(
        self,
        rid,
        epoch,
        deadline,
        *,
        shared=False,
        engine_id=None,
        retry_generation=False,
        has_recovery_scope=False,
    ):
        with self._lock:
            self._prestart_retry_epochs.pop(rid, None)
            if self.active.get(rid) != epoch:
                self._abandon_early(rid)
                if shared:
                    self._expire_legacy_receipts(time.perf_counter())
                    self._early_results[rid] = {}
                    if engine_id is None:
                        meta = getattr(self.w, "_recving_metadata", {}).get(rid)
                        engine_id = getattr(
                            getattr(meta, "remote", None), "engine_id", None
                        )
                    if engine_id:
                        self._early_engines[rid] = engine_id
            # Only the exclusive publisher can prove that no writer has seen
            # these pages. Repeated activation must not erase a previous send.
            if shared:
                self._unpublished.pop(rid, None)
            elif self.active.get(rid) != epoch:
                self._unpublished[rid] = epoch
            self.active[rid] = epoch
            if has_recovery_scope:
                if (
                    len(self._recovery_scoped) >= MAX_RECORDS
                    and rid not in self._recovery_scoped
                ):
                    for stale_rid in [
                        k for k in self._recovery_scoped if k not in self.active
                    ]:
                        self._recovery_scoped.pop(stale_rid, None)
                    if len(self._recovery_scoped) >= MAX_RECORDS:
                        self._recovery_scoped.pop(next(iter(self._recovery_scoped)))
                self._recovery_scoped[rid] = epoch
            else:
                self._recovery_scoped.pop(rid, None)
            if self._aborted_epochs.get(rid) not in (None, epoch):
                self._aborted_epochs.pop(rid, None)
            if retry_generation and rid in self._deadlines:
                # One logical request keeps its original deadline.
                self._deadlines[rid] = min(self._deadlines[rid], deadline)
            else:
                self._deadlines[rid] = deadline
            if self._preactivation:
                self._promote_preactivation(rid, epoch, self._early_engines.get(rid))

    def _clear_epoch_aux_locked(self, rid: str, epoch: str) -> tuple[bool, bool, bool]:
        """Clear per-epoch auxiliary flags only when they match ``epoch``.

        Caller must hold ``self._lock``. Never deletes entries belonging to a
        newer generation for ``rid``.
        """
        scoped = self._recovery_scoped.get(rid) == epoch
        if scoped:
            self._recovery_scoped.pop(rid, None)
        aborted = self._aborted_epochs.get(rid) == epoch
        if aborted:
            self._aborted_epochs.pop(rid, None)
        unpublished = self._unpublished.get(rid) == epoch
        if unpublished:
            self._unpublished.pop(rid, None)
        return scoped, aborted, unpublished

    def _record_aborted_epoch_locked(self, rid: str, epoch: str) -> None:
        if len(self._aborted_epochs) >= MAX_RECORDS and rid not in self._aborted_epochs:
            for stale_rid in [k for k in self._aborted_epochs if k not in self.active]:
                self._aborted_epochs.pop(stale_rid, None)
            if len(self._aborted_epochs) >= MAX_RECORDS:
                self._aborted_epochs.pop(next(iter(self._aborted_epochs)))
        self._aborted_epochs[rid] = epoch

    def mark_aborted(self, rid: str) -> None:
        with self._lock:
            epoch = self.active.get(rid)
            if epoch:
                self._record_aborted_epoch_locked(rid, epoch)

    def _expire_preactivation(self, now):
        while (
            self._preactivation and next(iter(self._preactivation.values()))[0] <= now
        ):
            self._preactivation.popitem(last=False)

    def _quarantine_tagged(self, parsed, notif, source, epoch, engine):
        # Until a local allocation exists a notification can neither confirm
        # completion nor create a registration. Never infer a legacy epoch.
        status = (
            split_typed_status(parsed.status)[0]
            if isinstance(parsed.status, str)
            else ""
        )
        if (
            not self.limit
            or not isinstance(source, bytes)
            or not source
            or not engine
            or not parsed.req_id
            or len(epoch) != 32
            or any(c not in "0123456789abcdef" for c in epoch)
            or parsed.src_pp is None
            or parsed.src_tp is None
            or status not in _RESULT_PRIORITY
            or len(notif) + len(source) > 8192
        ):
            return
        now = time.perf_counter()
        self._expire_preactivation(now)
        generation, max_gen, _accepts, is_closed, is_draining_or_stuck = (
            self._session_snapshot(engine)
        )
        if is_draining_or_stuck or (not generation and max_gen):
            return
        key = (
            parsed.req_id,
            epoch,
            engine,
            source,
            generation,
            is_closed,
            parsed.src_pp,
            parsed.src_tp,
        )
        previous = self._preactivation.get(key)
        priority = _RESULT_PRIORITY[status]
        if previous is not None:
            if priority >= previous[1]:
                return
            deadline = previous[0]  # Duplicates cannot prolong retention.
        else:
            if len(self._preactivation) >= MAX_PREACTIVATION_RESULTS:
                return
            deadline = now + PREACTIVATION_TTL_S
        self._preactivation[key] = (deadline, priority, notif, parsed, max_gen)

    def _session_snapshot(self, engine):
        lock = getattr(self.w, "_session_lock", None)
        with lock or contextlib.nullcontext():
            session = getattr(self.w, "_remote_sessions", {}).get(engine)
            gen = getattr(session, "generation", 0)
            max_gen = getattr(self.w, "_engine_generations", {}).get(engine, 0)
            state = getattr(session, "state", None)
            is_closed = state == RemoteSessionState.CLOSED
            is_draining_or_stuck = bool(
                getattr(session, "is_draining_or_stuck", False)
            ) or state in (RemoteSessionState.DRAINING, RemoteSessionState.STUCK)
            accepts = (
                True
                if session is None
                else getattr(
                    session,
                    "accepts_work",
                    not is_draining_or_stuck and not is_closed,
                )
            )
        return gen, max_gen, accepts, is_closed, is_draining_or_stuck

    def _is_handshake_upgrade(
        self,
        engine,
        captured_gen,
        current_gen,
        *,
        tagged: bool,
        captured_closed: bool = False,
        captured_max_gen: int = 0,
    ):
        gen, max_gen, accepts, is_closed, is_draining_or_stuck = self._session_snapshot(
            engine
        )
        if not accepts or is_closed or is_draining_or_stuck or gen != current_gen:
            return False
        if (
            captured_gen == 0
            and current_gen == 1
            and not captured_closed
            and captured_max_gen == 0
            and max_gen <= 1
        ):
            return True
        return bool(
            tagged
            and captured_closed
            and captured_gen >= 1
            and captured_max_gen == captured_gen
            and current_gen == captured_gen + 1
            and max_gen <= current_gen
        )

    def _promote_preactivation(self, rid, epoch, engine):
        self._expire_preactivation(time.perf_counter())
        for key in tuple(self._preactivation):
            if key[0] != rid:
                continue
            _, _, notif, parsed, captured_max_gen = self._preactivation.pop(key)
            if key[1] != epoch or key[2] != engine:
                continue
            self._remember_early(
                parsed,
                notif,
                key[3],
                epoch=epoch,
                engine=engine,
                captured_generation=key[4],
                captured_closed=key[5],
                captured_max_gen=captured_max_gen,
            )

    def _take_early(self, rid):
        self._early_engines.pop(rid, None)
        results = self._early_results.pop(rid, {})
        self._early_count -= len(results)
        return results.values()

    def _abandon_early(self, rid):
        if rid not in self._early_results:
            return
        self._take_early(rid)
        # A sibling may have published before this worker learned any peer
        # names. An untagged result for this ID cannot yet be attributed to a
        # subsequent allocation. Reserve the ID for the usual late-packet lease.
        key = (rid, None)
        if key not in self._legacy_retired:
            self._legacy_retired.add(key)
            deadline = time.perf_counter() + self.w._max_lease_duration
            self._legacy_expiry.append((deadline, (key,)))

    def _remember_early(
        self,
        parsed,
        notif,
        source,
        *,
        epoch=None,
        engine=None,
        captured_generation=None,
        captured_closed=False,
        captured_max_gen=0,
    ):
        rid = parsed.req_id
        bucket = self._early_results.get(rid)
        status = (
            split_typed_status(parsed.status)[0]
            if isinstance(parsed.status, str)
            else ""
        )
        if (
            bucket is None
            or source is None
            or status not in _RESULT_PRIORITY
            or time.perf_counter() >= self._deadlines[rid]
        ):
            return
        expected_engine = self._early_engines.get(rid)
        tagged = epoch is not None
        if tagged:
            if self.active.get(rid) != epoch or (
                expected_engine and engine != expected_engine
            ):
                return
        else:
            engine = expected_engine
            if (rid, source) in self._legacy_retired or (
                rid,
                None,
            ) in self._legacy_retired:
                return
        if not isinstance(engine, str) or not engine:
            return
        generation, max_gen, _accepts, is_closed, is_draining_or_stuck = (
            self._session_snapshot(engine)
        )
        if is_draining_or_stuck:
            return
        if captured_generation is not None:
            if generation != captured_generation:
                if not self._is_handshake_upgrade(
                    engine,
                    captured_generation,
                    generation,
                    tagged=tagged,
                    captured_closed=captured_closed,
                    captured_max_gen=captured_max_gen,
                ):
                    return
            elif not captured_closed and is_closed:
                return
        if generation == 0 and max_gen:
            return  # A closed session is not a first handshake.
        key = (
            tagged,
            engine,
            generation,
            is_closed,
            source,
            parsed.src_pp,
            parsed.src_tp,
        )
        priority = _RESULT_PRIORITY[status]
        previous = bucket.get(key)
        if previous is None:
            if self._early_count >= MAX_RECORDS:
                return
            self._early_count += 1
        elif priority >= previous[0]:
            return
        # Failures supersede a buffered OK even if the global budget is full.
        bucket[key] = (
            priority,
            notif,
            source,
            engine,
            generation,
            tagged,
            is_closed,
            max_gen,
        )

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
        with self._lock:
            self._prestart_retry_epochs.clear()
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

    def _exact_writer_keys(self, data):
        w = self.w
        layout = getattr(w, "dsv41_layout", None)
        if (
            layout is None
            or not getattr(layout, "swa_bounded_replay", False)
            or not getattr(layout, "kv_source_layers", ())
        ):
            return None
        eid = data.get("remote_engine_id")
        peer_split = getattr(w, "_remote_pp_split_by_engine", {}).get(eid, "")
        local_split = getattr(w, "pp_split", "")
        producer_pp_split = str(data.get("remote_pp_split") or peer_split or "")
        consumer_pp_split = str(data.get("decode_pp_split") or local_split or "")
        if not producer_pp_split or not consumer_pp_split:
            return None
        tp = int(data.get("remote_tp_size") or 0)
        if tp <= 0:
            return None
        consumer_tp_size = int(
            getattr(w, "world_size", 0) or data.get("decode_tp_size") or 1
        )
        # A stale registration must not turn a nonempty local slice into a
        # source-free success, or publish addresses to a previous layout.
        p_counts = tuple(map(int, producer_pp_split.split(",")))
        d_counts = tuple(map(int, consumer_pp_split.split(",")))
        if (
            len(p_counts) != int(data.get("remote_pp_size", len(p_counts)))
            or len(d_counts) != int(data.get("decode_pp_size", len(d_counts)))
            or len(d_counts) != int(getattr(w, "pp_world_size", len(d_counts)))
            or consumer_tp_size != int(data.get("decode_tp_size", consumer_tp_size))
            or (peer_split and p_counts != tuple(map(int, peer_split.split(","))))
            or (local_split and d_counts != tuple(map(int, local_split.split(","))))
            or sum(p_counts) <= max(layout.kv_source_layers)
            or sum(d_counts) != layout.num_hidden_layers
        ):
            raise ValueError("DSv4.1 registration disagrees with the PP/TP topology")
        coords = expected_producer_coordinates(
            consumer_pp_rank=int(getattr(w, "pp_rank", 0)),
            consumer_pp_split=consumer_pp_split,
            producer_pp_split=producer_pp_split,
            consumer_tp_rank=int(getattr(w, "tp_rank", 0)),
            consumer_tp_size=consumer_tp_size,
            producer_tp_size=tp,
            dsv41_layout=layout,
            kv_layer_end=getattr(w, "_remote_kv_layer_end_by_engine", {}).get(eid),
        )
        return {pp_rank * tp + tp_rank for pp_rank, tp_rank in coords}

    def _start(self, data, targets, send_ranks, *, queued=False):
        rid = data["request_id"]
        engine = data["remote_engine_id"]
        epoch = self._allocation_epoch(data)
        if data.get("cancel_active_recv"):
            state = self.pending.get(rid)
            if epoch and (
                self.active.get(rid) == epoch
                or (state is not None and state.epoch == epoch)
            ):
                self._record_aborted_epoch_locked(rid, epoch)
            if state is not None and epoch == state.epoch:
                if (state.retry_requested and state.retry_dispatched) or state.settled:
                    self.w._failed_recv_reqs.put(rid)
                    return True
                self.cancel(state, "scheduler")
                return True
            if (
                epoch
                and self.active.get(rid) == epoch
                and (state is None or state.epoch != epoch)
            ):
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
        successor = bool(
            previous is not None
            and previous.settled
            and previous.retry_requested
            and previous.retry_dispatched
            and previous.write_generation == 0
            and previous.epoch != epoch
            and int(data.get("write_generation", 0) or 0)
            == previous.write_generation + 1
        )
        if previous is not None and not (
            successor
            or (
                previous.rehandshaking
                and previous.epoch == epoch
                and not previous.cancelling
                and not previous.settled
            )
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
        # Followers never retransmit, but they must enforce the same
        # sequenced result protocol as the elected publisher.
        tagged_results = bool(
            self.limit
            and data.get("reg_epoch") == epoch
            and targets
            and targets.keys() <= caps.keys()
        )
        reliable = tagged_results and bool(send_ranks)
        try:
            expected_writers = self._exact_writer_keys(data)
        except (TypeError, ValueError) as exc:
            logger.error(
                "Reject unsupported heterogeneous PUSH_REG topology req=%s: %s",
                rid,
                exc,
            )
            self.w._failed_recv_reqs.put(rid)
            return True
        source_free = expected_writers is not None and not expected_writers
        if int(data.get("write_generation", 0) or 0) > 0 and not tagged_results:
            logger.error(
                "Reject retry generation without reliable registration req=%s epoch=%s",
                rid,
                epoch,
            )
            self.w._failed_recv_reqs.put(rid)
            return True
        writers = (
            {rank for rank in targets if caps[rank]}
            if tagged_results
            else targets.keys() & self.peer_writers.get(engine, set(targets))
        )
        if expected_writers is not None:
            if source_free:
                writers = set()
            else:
                missing_expected = expected_writers - writers
                if missing_expected:
                    logger.error(
                        "PUSH_REG heterogeneous topology missing expected writers "
                        "req=%s missing=%s",
                        rid,
                        sorted(missing_expected),
                    )
                    self.w._failed_recv_reqs.put(rid)
                    return True
                writers = set(expected_writers)
        if not writers and not source_free:
            # A receive with no provable writer quorum cannot consume KV.
            self.w._failed_recv_reqs.put(rid)
            return True
        if not tagged_results and not source_free:
            candidates = {(rid, _agent_key(targets[rank])) for rank in writers}
            self._expire_legacy_receipts(now)
            if (
                len(candidates) != len(writers)
                or (rid, None) in self._legacy_retired
                or any(
                    key in self._legacy_retired
                    or (
                        key in self._legacy_receives
                        and self._legacy_receives[key] is not previous
                    )
                    for key in candidates
                )
            ):
                logger.warning(
                    "PUSH_REG cannot disambiguate legacy receive req=%s", rid
                )
                self.w._failed_recv_reqs.put(rid)
                return True
        wire = self._registration_wire(data, reliable)
        if self.active.get(rid) != epoch or now >= deadline:
            return True
        write_recovery_enabled = bool(
            tagged_results
            and getattr(self.w, "_write_recovery_enabled", False)
            and self.peer_supports_write_recovery(engine)
        )
        if source_free:
            self._unpublished.pop(rid, None)
            self._take_early(rid)
            state = Registration(
                data,
                wire,
                targets,
                set(),
                self._generation(engine),
                deadline,
                now,
                epoch,
                reliable,
                send_ranks,
                expected_writers=frozenset(),
                tagged_results=tagged_results,
                write_generation=int(data.get("write_generation", 0) or 0),
                write_recovery_enabled=write_recovery_enabled,
                has_recovery_scope=(self._recovery_scoped.get(rid) == epoch),
            )
            state.settled = True
            self._record_settled_epoch(rid, epoch, now)
            if previous is not None:
                if successor:
                    previous.settled_expires = now + max(
                        float(getattr(self.w, "_max_lease_duration", 0.0) or 0.0),
                        float(
                            getattr(self.w, "_push_registration_timeout", 0.0) or 0.0
                        ),
                    )
                    self.draining[rid, previous.epoch] = previous
                    self.pending.pop(rid, None)
                    self.next_tick = min(self.next_tick, previous.settled_expires)
                else:
                    self._unbind_legacy(previous)
            self.pending[rid] = state
            if self._multi_d_gen0_sync_required(state):
                rank = int(getattr(self.w, "_worker_global_rank", 0) or 0)
                self.recv_settled.put((rid, epoch, rank))
            else:
                self._queue_terminal(state, False)
            return True
        expected_frozen = (
            frozenset(expected_writers) if expected_writers is not None else None
        )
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
            expected_writers=expected_frozen,
            tagged_results=tagged_results,
            write_generation=int(data.get("write_generation", 0) or 0),
            write_recovery_enabled=write_recovery_enabled,
            has_recovery_scope=(self._recovery_scoped.get(rid) == epoch),
        )
        if previous is not None:
            if successor:
                # Keep the drained predecessor bounded for late messages.
                previous.settled_expires = now + max(
                    float(getattr(self.w, "_max_lease_duration", 0.0) or 0.0),
                    float(getattr(self.w, "_push_registration_timeout", 0.0) or 0.0),
                )
                self.draining[rid, previous.epoch] = previous
                self.pending.pop(rid, None)
                self.next_tick = min(self.next_tick, previous.settled_expires)
            else:
                self._unbind_legacy(previous)
        if not tagged_results:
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
        # Errors and cancellation take precedence over buffered OKs. Before
        # publication only writers served by a sibling could have completed.
        early = self._take_early(rid)
        if early:
            sibling_sources = {
                _agent_key(targets[rank]) for rank in state.writers - state.send_ranks
            }
            for (
                _,
                notif,
                source,
                eid,
                generation,
                tagged,
                captured_closed,
                captured_max_gen,
            ) in sorted(early, key=lambda item: item[0]):
                if eid != engine or source not in sibling_sources:
                    continue
                if (
                    generation == state.generation and not captured_closed
                ) or self._is_handshake_upgrade(
                    engine,
                    generation,
                    state.generation,
                    tagged=tagged,
                    captured_closed=captured_closed,
                    captured_max_gen=captured_max_gen,
                ):
                    # Recheck the negotiated protocol, source and coordinates
                    # against the installed state under this reentrant lock.
                    self.consume(notif, source)
        if state.cancelling or state.settled:
            return True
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
        wire_sequenced = state.tagged_results if cancelling else state.reliable
        if cancelling:
            cancel_data = dict(
                data,
                local_block_ids=(),
                notify_release_only=True,
                cancel_active_recv=True,
            )
            if state.retry_requested:
                cancel_data["write_retry_drain"] = True
            wire = self._registration_wire(cancel_data, wire_sequenced)
        generation = state.generation
        relay = wire_sequenced and state.attempts == self.limit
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

    def cancel(self, state, reason, *, skip=()):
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
        cancel_ranks = (
            (state.writers | state.send_ranks) - state.cancelled - set(skip)
            if state.tagged_results
            else state.send_ranks
        )
        if cancel_ranks:
            self._send(state, cancel_ranks, time.perf_counter())
        else:
            state.next_send = math.inf
            self.next_tick = min(self.next_tick, state.drain_deadline)

    def _retry_window(self) -> float:
        return max(
            float(getattr(self.w, "_max_lease_duration", 0.0) or 0.0),
            float(getattr(self.w, "_push_registration_timeout", 0.0) or 0.0),
        )

    def _expire_retried_reqs(self, now: float) -> None:
        while self._retried_reqs:
            rid, expires = next(iter(self._retried_reqs.items()))
            if expires > now:
                break
            self._retried_reqs.pop(rid)
        if len(self._retried_reqs) > MAX_RECORDS:
            for rid in list(self._retried_reqs)[
                : len(self._retried_reqs) - MAX_RECORDS
            ]:
                self._retried_reqs.pop(rid, None)
        for table in (self._settled_epochs, self._isolated_epochs):
            while table:
                key, expires = next(iter(table.items()))
                if expires > now:
                    break
                table.pop(key)
            while len(table) > MAX_RECORDS:
                table.popitem(last=False)

    def _record_drain_epoch(self, table, rid, epoch, now):
        if not rid or not epoch:
            return
        key = (str(rid), str(epoch))
        expires = now + self._retry_window()
        table[key] = expires
        table.move_to_end(key)
        while len(table) > MAX_RECORDS:
            table.popitem(last=False)
        self.next_tick = min(self.next_tick, expires)

    def _record_settled_epoch(self, rid, epoch, now):
        self._isolated_epochs.pop((str(rid), str(epoch)), None)
        self._record_drain_epoch(self._settled_epochs, rid, epoch, now)

    def _record_isolated_epoch(self, rid, epoch, now):
        if (str(rid), str(epoch)) not in self._settled_epochs:
            self._record_drain_epoch(self._isolated_epochs, rid, epoch, now)

    def write_drain_state(self, rid: str, epoch: str) -> str:
        """Local D-side proof state for one failed WRITE generation."""
        rid = str(rid or "")
        epoch = str(epoch or "")
        if not rid or not epoch:
            return "unproven"
        with self._lock:
            now = time.perf_counter()
            self._expire_retried_reqs(now)
            state = self.pending.get(rid)
            if state is not None and state.epoch == epoch:
                return "terminated" if state.settled else "unproven"
            draining = self.draining.get((rid, epoch))
            if draining is not None and draining.settled:
                return "terminated"
            if (rid, epoch) in self._settled_epochs:
                return "terminated"
            if (rid, epoch) in self._isolated_epochs:
                return "isolated"
            return "unproven"

    def fence_unpublished(self, rid: str, epoch: str) -> bool:
        """Atomically fence an active unpublished epoch so _start() cannot send it."""
        rid = str(rid or "")
        epoch = str(epoch or "")
        if not rid or not epoch:
            return False
        with self._lock:
            state = self.pending.get(rid)
            if state is not None and state.epoch == epoch:
                return False
            if self.active.get(rid) != epoch or self._unpublished.get(rid) != epoch:
                return False
            self._legacy_waiting.pop(rid, None)
            self._deadlines[rid] = -math.inf
            self._unpublished.pop(rid, None)
            self._record_settled_epoch(rid, epoch, time.perf_counter())
            return True

    def is_drain_unproven_terminal(self, rid: str, epoch: str) -> bool:
        """Return True when (rid, epoch) permanently timed out unproven."""
        rid = str(rid or "")
        epoch = str(epoch or "")
        if not rid or not epoch:
            return False
        with self._lock:
            state = self.pending.get(rid)
            if state is not None and state.epoch == epoch:
                return bool(state.unproven_logged and not state.settled)
            draining = self.draining.get((rid, epoch))
            if draining is not None:
                return bool(draining.unproven_logged and not draining.settled)
            return False

    def _dispatch_retry_or_fail(self, state, now: float) -> None:
        rid, epoch = state.data["request_id"], state.epoch
        if (
            not state.retry_requested
            or state.write_generation != 0
            or rid in self._retried_reqs
            or now >= state.deadline
            or self.active.get(rid) != epoch
            or self.pending.get(rid) is not state
        ):
            state.retry_requested = False
            if not state.retry_dispatched:
                self.retry_failures.put(
                    (rid, epoch, WriteFailureReason.RETRY_EXHAUSTED.value)
                )
            self._queue_terminal(state, True)
            return
        state.retry_dispatched = True
        self._retried_reqs[rid] = now + self._retry_window()
        rank = int(getattr(self.w, "_worker_global_rank", 0) or 0)
        self.retry_requests.put((rid, epoch, rank))
        logger.warning(
            "PUSH_REG drained, minting one bounded retry generation %s",
            state.snapshot(),
        )

    def _tick(self, now):
        self.next_tick = math.inf
        self._expire_retried_reqs(now)
        for key, state in list(self.draining.items()):
            if state.settled:
                if state.settled_expires <= now:
                    self.draining.pop(key, None)
                else:
                    self.next_tick = min(self.next_tick, state.settled_expires)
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
                    if state.retry_requested and not state.retry_dispatched:
                        state.retry_requested = False
                        self.retry_failures.put(
                            (
                                state.data["request_id"],
                                state.epoch,
                                WriteFailureReason.DRAIN_UNPROVEN.value,
                            )
                        )
                        self._queue_terminal(state, True)
                continue
            if now >= state.next_send:
                if state.cancelling:
                    cancel_ranks = (
                        state.writers | state.send_ranks
                        if state.tagged_results
                        else state.send_ranks
                    )
                    missing = (state.writers - state.cancelled) & cancel_ranks
                    if (
                        state.tagged_results
                        and missing
                        and state.attempts <= self.limit
                    ):
                        self._send(state, missing, now)
                    else:
                        state.next_send = math.inf
                else:
                    missing = state.missing & state.send_ranks
                    if state.reliable and missing and state.attempts <= self.limit:
                        self._send(state, missing, now)
                    elif state.reliable and missing & state.writers:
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
            self._expire_preactivation(now)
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
            if self._preactivation:
                wake = min(wake, next(iter(self._preactivation.values()))[0])
            if self._legacy_waiting and self._legacy_expiry:
                wake = min(wake, self._legacy_expiry[0][0])
            return None if math.isinf(wake) else max(0.0, wake - now)

    def _record_rejected_retry(self, rid: str, epoch: str) -> None:
        key = (rid, epoch)
        self._rejected_retries[key] = time.perf_counter()
        self._rejected_retries.move_to_end(key)
        while len(self._rejected_retries) > MAX_RECORDS:
            self._rejected_retries.popitem(last=False)

    def _expected_d_ranks(self) -> int:
        return int(getattr(self.w, "world_size", 1) or 1) * int(
            getattr(self.w, "pp_world_size", 1) or 1
        )

    def reject_retry(self, rid, epoch, reason=""):
        with self._lock:
            state = self.pending.get(rid)
            reject_reason = reason or WriteFailureReason.RETRY_EXHAUSTED.value
            if state is None:
                if (
                    self.active.get(rid) != epoch
                    and self._prestart_retry_epochs.get(rid) != epoch
                ):
                    logger.debug(
                        "PUSH_REG reject write retry ignored req=%s epoch=%s "
                        "state=missing reason=%s",
                        rid,
                        epoch,
                        reason,
                    )
                    return False
                # Sibling D rank was activated for this epoch (e.g., waiting on
                # handshake) before _start() ran, or already joined the pre-start
                # retry barrier awaiting Gen 1. Poison the deadline so any late
                # _start() is dropped by registration_current(), record rejection
                # to suppress recv_failed echo in finished(), and fail locally
                # immediately instead of waiting for 480s timeout.
                self._prestart_retry_epochs.pop(rid, None)
                self._legacy_waiting.pop(rid, None)
                self._deadlines[rid] = -math.inf
                self._record_rejected_retry(rid, epoch)
                self.retry_failures.put((rid, epoch, reject_reason))
                self.w._failed_recv_reqs.put(rid)
                logger.warning(
                    "PUSH_REG reject write retry (pre-start) req=%s epoch=%s reason=%s",
                    rid,
                    epoch,
                    reject_reason,
                )
                return True
            if state.epoch != epoch:
                logger.debug(
                    "PUSH_REG reject write retry ignored req=%s epoch=%s "
                    "state=epoch_mismatch reason=%s",
                    rid,
                    epoch,
                    reason,
                )
                return False
            state.retry_rejected = True
            self._record_rejected_retry(rid, epoch)
            if state.settled:
                self.pending.pop(rid, None)
                self._deadlines.pop(rid, None)
                if self.active.get(rid) == epoch:
                    self.active.pop(rid, None)
                self._clear_epoch_aux_locked(rid, epoch)
            else:
                # Keep pending/active intact so finished(rid, failed=True)
                # isolates in-flight DMA into draining until cancel ACK arrives.
                state.retry_requested = False
                self.cancel(state, reject_reason)
            self.retry_failures.put((rid, epoch, reject_reason))
            self.w._failed_recv_reqs.put(rid)
            logger.warning(
                "PUSH_REG reject write retry req=%s epoch=%s reason=%s "
                "write_generation=%s settled=%s",
                rid,
                epoch,
                reject_reason,
                state.write_generation,
                state.settled,
            )
            return True

    def commit_recv(self, rid, epoch):
        with self._lock:
            state = self.pending.get(rid)
            if (
                state is None
                or state.epoch != epoch
                or not state.settled
                or state.cancelling
                or state.retry_requested
                or state.detached
            ):
                return False
            self._queue_terminal(state, False)
            return True

    def sync_write_retry(self, rid, epoch):
        with self._lock:
            state = self.pending.get(rid)
            if state is None:
                if self.active.get(rid) != epoch:
                    return False
                now = time.perf_counter()
                deadline = self._deadlines.get(rid, math.inf)
                # Pre-start sibling D rank (e.g., still waiting on handshake):
                # remove E0 from active so late _start(E0) cannot publish it,
                # while preserving _deadlines[rid] for Gen 1 activation so
                # activate(rid, E1, T1, retry_generation=True) inherits
                # min(T0, T1) instead of -inf.
                self._legacy_waiting.pop(rid, None)
                self.active.pop(rid, None)
                if (
                    self._unpublished.get(rid) == epoch
                    and rid not in self._retried_reqs
                    and now < deadline
                ):
                    self._unpublished.pop(rid, None)
                    if (
                        len(self._prestart_retry_epochs) >= MAX_RECORDS
                        and rid not in self._prestart_retry_epochs
                    ):
                        self._prestart_retry_epochs.pop(
                            next(iter(self._prestart_retry_epochs))
                        )
                    self._prestart_retry_epochs[rid] = epoch
                    self._record_settled_epoch(rid, epoch, now)
                    self._retried_reqs[rid] = now + self._retry_window()
                    rank = int(getattr(self.w, "_worker_global_rank", 0) or 0)
                    self.retry_requests.put((rid, epoch, rank))
                    return True
                self._prestart_retry_epochs.pop(rid, None)
                self._unpublished.pop(rid, None)
                self._deadlines[rid] = -math.inf
                self.retry_failures.put(
                    (rid, epoch, WriteFailureReason.RETRY_EXHAUSTED.value)
                )
                self.w._failed_recv_reqs.put(rid)
                return False
            if state.epoch != epoch or state.write_generation != 0 or state.detached:
                return False
            if state.retry_dispatched:
                return True
            if state.settled and not state.cancelling:
                state.retry_requested = True
                self._dispatch_retry_or_fail(state, time.perf_counter())
                return True
            if not state.settled and not state.cancelling:
                state.retry_requested = True
                self.cancel(state, "peer rank WRITE retry")
                return True
            return False

    def finished(self, rid, failed):
        with self._lock:
            self._prestart_retry_epochs.pop(rid, None)
            epoch = self.active.pop(rid, None)
            self._abandon_early(rid)
            self._deadlines.pop(rid, None)
            if epoch is None:
                return
            scoped, aborted, unpublished = self._clear_epoch_aux_locked(rid, epoch)
            self._legacy_waiting.pop(rid, None)
            state = self.pending.get(rid)
            now = time.perf_counter()
            if state is None or state.epoch != epoch:
                old_state = self.pending.pop(rid, None) if state is not None else None
                if old_state is not None:
                    if old_state.settled:
                        self._record_settled_epoch(rid, old_state.epoch, now)
                        self._retire_legacy(old_state)
                    elif failed:
                        logger.error(
                            "PUSH_REG isolate superseded pending DMA %s",
                            old_state.snapshot(),
                        )
                        self.safety.put((rid, old_state.epoch, False))
                        self._record_isolated_epoch(rid, old_state.epoch, now)
                        old_state.detached = True
                        self.draining[rid, old_state.epoch] = old_state
                        self.next_tick = min(self.next_tick, now)
                        self.w._push_writer_wake.set()
                    else:
                        self._retire_legacy(old_state)
                if unpublished:
                    self._record_settled_epoch(rid, epoch, now)
                elif failed:
                    self.safety.put((rid, epoch, False))
                    self._record_isolated_epoch(rid, epoch, now)
                if (
                    failed
                    and state is None
                    and scoped
                    and not aborted
                    and getattr(self.w, "_write_recovery_enabled", False)
                    and self.limit > 0
                    and self._expected_d_ranks() > 1
                    and (rid, epoch) not in self._rejected_retries
                ):
                    rank = int(getattr(self.w, "_worker_global_rank", 0) or 0)
                    self.recv_failed.put((rid, epoch, rank))
                return
            self.pending.pop(rid)
            if (
                failed
                and not aborted
                and self._multi_d_gen0_sync_required(state)
                and not state.terminal_queued
                and not state.retry_rejected
            ):
                rank = int(getattr(self.w, "_worker_global_rank", 0) or 0)
                self.recv_failed.put((rid, epoch, rank))
            if unpublished:
                self._record_settled_epoch(rid, epoch, now)
                self._unbind_legacy(state)
            elif failed and not state.settled:
                logger.error("PUSH_REG isolate pending DMA %s", state.snapshot())
                self.safety.put((rid, epoch, False))
                self._record_isolated_epoch(rid, epoch, now)
                state.detached = True
                self.draining[rid, epoch] = state
                self.next_tick = min(self.next_tick, time.perf_counter())
                self.w._push_writer_wake.set()
            else:
                if state.settled:
                    self._record_settled_epoch(rid, epoch, now)
                self._retire_legacy(state)

    def _legacy_full(self):
        return self._legacy_inflight + len(self._legacy_expiry) >= MAX_RECORDS

    def _expire_legacy_receipts(self, now):
        while self._legacy_expiry and self._legacy_expiry[0][0] <= now:
            _, keys = self._legacy_expiry.popleft()
            self._legacy_retired.difference_update(keys)

    def _unbind_legacy(self, state):
        if state.tagged_results or not state.writers:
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
                if (parsed.req_id, source) not in self._legacy_receives:
                    self._remember_early(parsed, notif, source)
                return self._consume_legacy(parsed, source)
            if not isinstance(epoch, str) or not isinstance(eid, str):
                return True
            state = self.pending.get(rid)
            if state is None or state.epoch != epoch:
                state = self.draining.get((rid, epoch))
            if tagged_result and state is None:
                if rid in self.active:
                    self._remember_early(parsed, notif, source, epoch=epoch, engine=eid)
                else:
                    self._quarantine_tagged(parsed, notif, source, epoch, eid)
                return True
            if (
                state is None
                or state.settled
                or state.data["remote_engine_id"] != eid
                or not self._original_session(state)
            ):
                logger.debug(
                    "PUSH_REG late/settled result dropped req=%s epoch=%s eid=%s "
                    "kind=%s state=%s settled=%s",
                    rid,
                    epoch,
                    eid,
                    "ack" if tagged_ack else "result",
                    "missing" if state is None else "present",
                    state.settled if state is not None else "",
                )
                return True
            if tagged_ack:
                if (
                    state.reliable
                    and not state.cancelling
                    and rank in state.targets
                    and _agent_key(state.targets[rank]) == source
                    and rank not in state.acked
                ):
                    state.acked.add(rank)
                    self.w._push_obs_stats().registration_acks += 1
                return True
            if not state.tagged_results:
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
            logger.debug(
                "PUSH_REG late legacy result dropped req=%s epoch=%s settled=%s",
                parsed.req_id,
                state.epoch,
                state.settled,
            )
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

    def _multi_d_gen0_sync_required(self, state) -> bool:
        if not (
            state.write_recovery_enabled
            and state.has_recovery_scope
            and state.tagged_results
            and state.write_generation == 0
        ):
            return False
        return self._expected_d_ranks() > 1

    def _queue_terminal(self, state, failed):
        if not state.detached and not state.terminal_queued:
            state.terminal_queued = True
            self.terminals.put((state, failed))
            rid = state.data["request_id"]
            if (
                failed
                and self._aborted_epochs.get(rid) != state.epoch
                and self._multi_d_gen0_sync_required(state)
            ):
                rank = int(getattr(self.w, "_worker_global_rank", 0) or 0)
                self.recv_failed.put((rid, state.epoch, rank))

    def _consume_result(self, state, rank, parsed):
        if rank not in state.writers:
            self.w._push_obs_stats().duplicate_notifs_ignored += 1
            return
        rid, epoch = state.data["request_id"], state.epoch
        status, reason = split_typed_status(parsed.status)
        if not state.cancelling and time.perf_counter() >= state.deadline:
            self.cancel(state, "receive deadline")
        if status == "ERR":
            state.failed_reason = reason
            if reason and reason != WRITE_RETRY_REASON and state.write_recovery_enabled:
                self.retry_failures.put((rid, epoch, reason))
            retryable = (
                reason == WRITE_RETRY_REASON
                and state.write_recovery_enabled
                and state.write_generation == 0
                and not state.cancelling
                and not state.settled
                and not state.detached
                and time.perf_counter() < state.deadline
            )
            logger.warning(
                "PUSH_REG WRITE error req=%s epoch=%s rank=%d status=%s "
                "reason=%s retryable=%s write_generation=%s",
                rid,
                epoch,
                rank,
                parsed.status,
                reason,
                retryable,
                state.write_generation,
            )
            if retryable:
                state.retry_requested = True
            self.cancel(state, "WRITE error")
            if not state.tagged_results:
                self._queue_terminal(state, True)
            return
        tp = int(state.data["remote_tp_size"])
        if state.expected_writers is not None:
            expected_pp_count = len({r // tp for r in state.expected_writers})
            topology_ok = (
                parsed.tp_size == tp and parsed.pp_producers == expected_pp_count
            )
        else:
            topology_ok = parsed.tp_size == tp and parsed.pp_producers * max(
                tp // self.w.world_size, 1
            ) == len(state.writers)
        if status == "CANCEL" and not state.cancelling:
            if topology_ok:
                self.cancel(state, "producer aborted", skip=(rank,))
            else:
                self.cancel(state, "producer topology mismatch")
                return
        if state.settled or status != ("CANCEL" if state.cancelling else "OK"):
            logger.debug(
                "PUSH_REG late result dropped req=%s epoch=%s rank=%d "
                "status=%s settled=%s cancelling=%s",
                rid,
                epoch,
                rank,
                parsed.status,
                state.settled,
                state.cancelling,
            )
            return
        if not topology_ok:
            self.cancel(state, "producer topology mismatch")
            return
        seen = state.cancelled if state.cancelling else state.completed
        if rank in seen:
            self.w._push_obs_stats().duplicate_notifs_ignored += 1
            return
        seen.add(rank)
        logger.debug("PUSH_REG %s req=%s epoch=%s rank=%d", status, rid, epoch, rank)
        if seen == state.writers:
            state.settled = True
            now = time.perf_counter()
            self._record_settled_epoch(rid, epoch, now)
            if state.detached:
                self.draining.pop((rid, epoch), None)
                self._retire_legacy(state)
                self.safety.put((rid, epoch, True))
            elif state.retry_requested:
                self._dispatch_retry_or_fail(state, time.perf_counter())
            elif not state.cancelling and self._multi_d_gen0_sync_required(state):
                rank = int(getattr(self.w, "_worker_global_rank", 0) or 0)
                self.recv_settled.put((rid, epoch, rank))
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
