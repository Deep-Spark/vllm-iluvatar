# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""O(1) base-request-ID indexing and non-blocking chunked-bulk state tracker."""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections import OrderedDict, defaultdict
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
    NixlConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    get_base_request_id,
)
from vllm.logger import init_logger

from ..ilu_nixl_common.types import decode_push_reg_wire
from .metadata import ChunkPushPlan, ChunkPushReqMeta

logger = init_logger(__name__)

_CHUNK_PROGRESS_PREFIX = "__ilu_chunk_progress__:"
RegistrationKey = tuple[str, str, str | None]


def registration_key(data: dict[str, Any]) -> RegistrationKey:
    rid = data["request_id"]
    if rid.startswith(_CHUNK_PROGRESS_PREFIX):
        rid = rid[len(_CHUNK_PROGRESS_PREFIX) :].split(":", 1)[-1]
    return str(data.get("decode_engine_id") or ""), rid, data.get("reg_epoch")


def canonical_base_req_id(request_id: str) -> str:
    """Canonical base request ID stripping random suffix and optional ``chatcmpl-``."""
    base = get_base_request_id(request_id)
    if base.startswith("chatcmpl-"):
        return base[len("chatcmpl-") :]
    return base


def request_id_match_keys(request_id: str) -> tuple[str, ...]:
    """Canonical match keys (exact + base + stripped ``chatcmpl-``) in O(1)."""
    base = get_base_request_id(request_id)
    if request_id.startswith("chatcmpl-"):
        bare = request_id[len("chatcmpl-") :]
        bare_base = get_base_request_id(bare)
        return tuple(dict.fromkeys((request_id, base, bare, bare_base)))
    return (request_id, base) if base != request_id else (request_id,)


class BaseReqIndex:
    """O(1) bidirectional ``match_key -> set[req_id]`` index replacing O(N) scans."""

    __slots__ = ("_key_to_ids", "_id_to_keys")

    def __init__(self) -> None:
        self._key_to_ids: dict[str, set[str]] = defaultdict(set)
        self._id_to_keys: dict[str, tuple[str, ...]] = {}

    def add(self, req_id: str) -> None:
        if req_id in self._id_to_keys:
            return
        keys = request_id_match_keys(req_id)
        self._id_to_keys[req_id] = keys
        for k in keys:
            self._key_to_ids[k].add(req_id)

    def discard(self, req_id: str) -> None:
        keys = self._id_to_keys.pop(req_id, None)
        if keys is None:
            return
        for k in keys:
            bucket = self._key_to_ids.get(k)
            if bucket is not None:
                bucket.discard(req_id)
                if not bucket:
                    del self._key_to_ids[k]

    def match_first(
        self, query_id: str, valid_container: dict[str, Any] | set[str] | None = None
    ) -> str | None:
        if valid_container is not None and query_id in valid_container:
            return query_id
        for k in request_id_match_keys(query_id):
            bucket = self._key_to_ids.get(k)
            if not bucket:
                continue
            for candidate in list(bucket):
                if valid_container is None or candidate in valid_container:
                    return candidate
                self.discard(candidate)
        return None

    def match_all(self, query_id: str) -> set[str]:
        matched: set[str] = set()
        for k in request_id_match_keys(query_id):
            if bucket := self._key_to_ids.get(k):
                matched.update(bucket)
        return matched


class _ChunkBulkTask:
    """One whole-chunk WRITE fenced after the complete forward."""

    __slots__ = (
        "request_id",
        "chunk_index",
        "layer_name",
        "event",
        "enqueued_at",
        "generation",
    )

    def __init__(
        self,
        request_id: str,
        chunk_index: int,
        layer_name: str,
        event: Any,
        *,
        generation: int = 0,
    ) -> None:
        self.request_id = request_id
        self.chunk_index = chunk_index
        self.layer_name = layer_name
        self.event = event
        self.enqueued_at = time.perf_counter()
        self.generation = generation

    @property
    def plan_key(self) -> tuple[str, int]:
        return self.request_id, self.chunk_index


class ChunkTrackerMixin:
    """Chunked-bulk state machine with O(1) lookup, zero-copy reg, and async handshake."""

    def _ensure_req_indices(self) -> None:
        if not hasattr(self, "_chunk_lock"):
            self._chunk_lock = threading.Lock()
        if not hasattr(self, "_chunk_draining_reqs"):
            self._chunk_draining_reqs: set[str] = set()
        if not hasattr(self, "_staging_counts_lock"):
            self._staging_counts_lock = threading.Lock()
        if not hasattr(self, "_pending_reg_index"):
            self._pending_reg_index = BaseReqIndex()
        if not hasattr(self, "_finished_blocks_index"):
            self._finished_blocks_index = BaseReqIndex()
        if not hasattr(self, "_recv_meta_index"):
            self._recv_meta_index = BaseReqIndex()
        if not hasattr(self, "_chunk_live_counts"):
            self._chunk_live_counts: dict[str, int] = defaultdict(int)
            self._chunk_live_index = BaseReqIndex()
        if not hasattr(self, "_chunk_pending_counts"):
            self._chunk_pending_counts: dict[str, int] = defaultdict(int)
            self._chunk_pending_index = BaseReqIndex()
        if not hasattr(self, "_chunk_open_index"):
            self._chunk_open_index = BaseReqIndex()
        if not hasattr(self, "_producer_regs"):
            self._producer_regs: dict[str, dict[str, Any]] = {}
            self._producer_ids: dict[RegistrationKey, str] = {}
            self._producer_peers: dict[str, str] = {}
            self._producer_peer_index = BaseReqIndex()
            self._stopped_producers: OrderedDict[str, float] = OrderedDict()
            self._stopped_producer_index = BaseReqIndex()
            self._retired_regs: OrderedDict[RegistrationKey, float] = OrderedDict()

    def _inc_stage_active(self, req_id: str) -> None:
        self._ensure_req_indices()
        lock = getattr(self, "_staging_counts_lock", None)
        with lock or contextlib.nullcontext():
            table = getattr(self, "_stage_active", None)
            if not isinstance(table, dict):
                table = {}
                self._stage_active = table
            table[req_id] = table.get(req_id, 0) + 1

    def _dec_stage_active(self, req_id: str) -> None:
        self._ensure_req_indices()
        lock = getattr(self, "_staging_counts_lock", None)
        reached_zero = False
        with lock or contextlib.nullcontext():
            table = getattr(self, "_stage_active", None)
            if not isinstance(table, dict):
                return
            cnt = table.get(req_id, 0)
            if cnt <= 1:
                table.pop(req_id, None)
                reached_zero = True
            else:
                table[req_id] = cnt - 1
        if reached_zero:
            wake = getattr(self, "_push_writer_wake", None)
            if wake is not None:
                wake.set()

    def _inc_chunk_queued(self, req_id: str) -> None:
        self._ensure_req_indices()
        lock = getattr(self, "_staging_counts_lock", None)
        with lock or contextlib.nullcontext():
            table = getattr(self, "_chunk_queued", None)
            if not isinstance(table, dict):
                table = {}
                self._chunk_queued = table
            table[req_id] = table.get(req_id, 0) + 1

    def _dec_chunk_queued(self, req_id: str) -> None:
        self._ensure_req_indices()
        lock = getattr(self, "_staging_counts_lock", None)
        with lock or contextlib.nullcontext():
            table = getattr(self, "_chunk_queued", None)
            if not isinstance(table, dict):
                return
            cnt = table.get(req_id, 0)
            if cnt <= 1:
                table.pop(req_id, None)
            else:
                table[req_id] = cnt - 1

    def _staging_counts_for(self, req_id: str) -> tuple[int, int]:
        self._ensure_req_indices()
        lock = getattr(self, "_staging_counts_lock", None)
        with lock or contextlib.nullcontext():
            stage = getattr(self, "_stage_active", None)
            queued = getattr(self, "_chunk_queued", None)
            return (
                int(stage.get(req_id, 0)) if isinstance(stage, dict) else 0,
                int(queued.get(req_id, 0)) if isinstance(queued, dict) else 0,
            )

    def _clear_staging_counts(
        self,
        req_id: str,
        *,
        include_stage: bool = True,
        include_queued: bool = True,
    ) -> None:
        self._ensure_req_indices()
        lock = getattr(self, "_staging_counts_lock", None)
        with lock or contextlib.nullcontext():
            if include_stage:
                table = getattr(self, "_stage_active", None)
                if isinstance(table, dict):
                    table.pop(req_id, None)
            if include_queued:
                table = getattr(self, "_chunk_queued", None)
                if isinstance(table, dict):
                    table.pop(req_id, None)

    def _bind_producer_locked(self, req_id: str, reg: dict[str, Any]) -> bool:
        """A producer may use only one decode allocation, including across chunks."""
        key = registration_key(reg)
        current = self._producer_regs.get(req_id)
        existing = self._producer_ids.get(key)
        if (
            req_id in self._stopped_producers
            or key in self._retired_regs
            or (current is not None and registration_key(current) != key)
            or (existing is not None and existing != req_id)
            or not self._registration_targets_producer(reg, req_id)
        ):
            return False
        self._producer_ids[key] = req_id
        if current is None:
            self._producer_regs[req_id] = reg
        if key[0]:
            if not hasattr(self, "_req_peer_targets"):
                self._req_peer_targets = {}
            self._req_peer_targets[req_id] = key[:2]
        return True

    def _registration_targets_producer(self, reg: dict[str, Any], req_id: str) -> bool:
        key = registration_key(reg)
        bound = self._producer_regs.get(req_id)
        if bound is not None:
            return registration_key(bound) == key
        if key in self._producer_ids or req_id in self._stopped_producers:
            return False
        expected = self._producer_peers.get(req_id)
        if expected is not None and expected != key[0]:
            return False
        hint = reg.get("producer_request_id")
        if hint and hint != req_id and get_base_request_id(hint) != hint:
            return False
        if hint == req_id or key[1] == req_id:
            return True
        # A basename alone is not an allocation identity. Epoch-aware
        # aliases require an explicit producer hint and a cancel must never
        # create that binding. Legacy senders can abort an already armed
        # first chunk before registration, but not claim a finished request.
        if key[2] is not None and (not hint or reg.get("cancel_active_recv")):
            return False
        if reg.get("cancel_active_recv"):
            first = self._chunk_pending.get((req_id, 0))
            if first is None or first.decode_engine_id != key[0]:
                return False
        alias = hint or key[1]
        # An alias can acquire a binding only through local scheduling metadata
        # that confirms the destination and a unique, unused producer identity.
        if expected != key[0] or not expected:
            return False
        if self._stopped_producer_index.match_all(alias):
            return False
        candidates = self._producer_peer_index.match_all(alias)
        return {
            rid for rid in candidates if self._producer_peers.get(rid) == expected
        } == {req_id}

    def _stop_producer_locked(self, req_id: str) -> None:
        now = time.perf_counter()
        self._stopped_producers[req_id] = now
        self._stopped_producer_index.add(req_id)
        self._stopped_producers.move_to_end(req_id)
        cutoff = now - max(
            getattr(self, "_kv_lease_duration_cfg", 0),
            getattr(self, "_max_lease_duration", 0),
            getattr(self, "_push_registration_timeout", 0),
            480,
        )
        while (
            self._stopped_producers
            and next(iter(self._stopped_producers.values())) < cutoff
        ):
            previous, _ = self._stopped_producers.popitem(last=False)
            self._stopped_producer_index.discard(previous)
            discard_fence = getattr(self, "_discard_store_recovery_fence_locked", None)
            if discard_fence is not None:
                discard_fence(previous)
        while self._retired_regs and next(iter(self._retired_regs.values())) < cutoff:
            self._retired_regs.popitem(last=False)

    def _known_no_write_rank(self) -> bool:
        return bool(
            getattr(self, "_empty_producer_rank", False)
            and self._is_predictable_empty_producer()
        )

    def _drop_pending_registration_locked(self, reg: dict[str, Any]) -> None:
        _, rid, _ = registration_key(reg)
        lookup = reg.get("producer_request_id") or rid
        current = self._pending_d_registrations.get(lookup)
        if current is not None and registration_key(current) == registration_key(reg):
            self._pending_d_registrations.pop(lookup)
            self._pending_reg_index.discard(lookup)
            self._forget_pending_reg_received_at(lookup)

    def _forget_pending_reg_received_at(self, *keys: str | None) -> None:
        received = getattr(self, "_pending_d_reg_received_at", None)
        if isinstance(received, dict):
            for key in keys:
                if key is not None:
                    received.pop(key, None)

    def _forget_chunk_reg_received_at(self, req_id: str) -> None:
        received = getattr(self, "_chunk_reg_received_at", None)
        if isinstance(received, dict):
            received.pop(req_id, None)

    def _chunk_inc_pending_locked(self, req_id: str) -> None:
        self._ensure_req_indices()
        if self._chunk_pending_counts[req_id] == 0:
            self._chunk_pending_index.add(req_id)
        self._chunk_pending_counts[req_id] += 1
        if self._chunk_live_counts[req_id] == 0:
            self._chunk_live_index.add(req_id)
        self._chunk_live_counts[req_id] += 1

    def _chunk_dec_pending_locked(self, req_id: str) -> None:
        self._ensure_req_indices()
        cnt = self._chunk_pending_counts.get(req_id, 0)
        if cnt <= 1:
            self._chunk_pending_counts.pop(req_id, None)
            self._chunk_pending_index.discard(req_id)
        else:
            self._chunk_pending_counts[req_id] = cnt - 1
        self._chunk_dec_live_locked(req_id)

    def _chunk_inc_plan_locked(self, req_id: str) -> None:
        self._ensure_req_indices()
        if self._chunk_live_counts[req_id] == 0:
            self._chunk_live_index.add(req_id)
        self._chunk_live_counts[req_id] += 1

    def _chunk_dec_live_locked(self, req_id: str) -> None:
        cnt = self._chunk_live_counts.get(req_id, 0)
        if cnt <= 1:
            self._chunk_live_counts.pop(req_id, None)
            self._chunk_live_index.discard(req_id)
        else:
            self._chunk_live_counts[req_id] = cnt - 1

    def _mark_chunk_open_locked(self, req_id: str) -> None:
        self._ensure_req_indices()
        self._chunk_open.add(req_id)
        self._chunk_open_index.add(req_id)

    def _unmark_chunk_open_locked(self, req_id: str) -> None:
        self._ensure_req_indices()
        self._chunk_open.discard(req_id)
        self._chunk_open_index.discard(req_id)

    def _chunk_matches_any(self, request_id: str, live: set[str]) -> bool:
        if request_id in live:
            return True
        base_id = get_base_request_id(request_id)
        return any(get_base_request_id(rid) == base_id for rid in live)

    def _chunk_matches_send_locked(self, request_id: str) -> bool:
        self._ensure_req_indices()
        if self._chunk_live_index.match_first(request_id) is not None:
            return True
        if self._chunk_pending or self._chunk_plans:
            live = {k[0] for k in self._chunk_pending} | {
                k[0] for k in self._chunk_plans
            }
            return self._chunk_matches_any(request_id, live)
        return False

    def _chunk_should_retain(self, request_id: str) -> bool:
        self._ensure_req_indices()
        wr = getattr(self, "_wr", None)
        if wr is not None and (
            wr.holds_request(request_id) or wr.is_staging_drain_unconfirmed(request_id)
        ):
            return True
        stage_active_cnt, _queued_cnt = self._staging_counts_for(request_id)
        if stage_active_cnt > 0:
            return True
        with self._chunk_lock:
            if self._chunk_pending_counts.get(request_id):
                return True
            if any(key[0] == request_id for key in self._chunk_pending):
                return True
        with self._sending_transfers_lock:
            return request_id in self._chunk_open

    def _find_matching_registration(
        self, request_id: str
    ) -> tuple[str, dict[str, Any]] | None:
        self._ensure_req_indices()
        chunk_regs = getattr(self, "_chunk_registrations", None)
        if chunk_regs and request_id in chunk_regs:
            return request_id, chunk_regs[request_id]
        pending = self._pending_d_registrations
        if not pending:
            return None
        exact = pending.get(request_id)
        if exact is not None and self._registration_targets_producer(exact, request_id):
            return request_id, exact
        aliases = self._pending_reg_index.match_all(request_id)
        matches = [
            (reg_id, pending[reg_id])
            for reg_id in aliases & pending.keys()
            if self._registration_targets_producer(pending[reg_id], request_id)
        ]
        return matches[0] if len(matches) == 1 else None

    def _pop_matching_registration(self, request_id: str) -> dict[str, Any] | None:
        self._ensure_req_indices()
        with self._chunk_lock:
            if self._chunk_live_counts.get(request_id):
                return None
            match = self._find_matching_registration(request_id)
            if match is None:
                return None
            matched_id, data = match
            if matched_id not in self._pending_d_registrations or not (
                self._bind_producer_locked(request_id, data)
            ):
                return None
            self._pending_d_registrations.pop(matched_id)
            self._pending_reg_index.discard(matched_id)
            self._forget_pending_reg_received_at(matched_id)
            return data

    @staticmethod
    def _ambiguous_registration(index, container, rid):
        candidates = index.match_all(rid).intersection(container)
        if len(candidates) > 1:
            logger.error(
                "PUSH_REG ambiguous match req=%s candidates=%s", rid, sorted(candidates)
            )
            return True
        return False

    def _pop_matching_finished_blocks(self, request_id: str, registration):
        self._ensure_req_indices()
        fin_map = self._push_finished_blocks
        if not fin_map:
            return None
        candidates = self._finished_blocks_index.match_all(request_id) & fin_map.keys()
        if request_id in fin_map:
            candidates.add(request_id)
        matches = [
            rid
            for rid in candidates
            if self._registration_targets_producer(registration, rid)
        ]
        if request_id in matches:
            matched_id = request_id
        elif len(matches) == 1:
            matched_id = matches[0]
        else:
            return None
        self._finished_blocks_index.discard(matched_id)
        return matched_id, fin_map.pop(matched_id)

    def _record_inbound_notif_agent(
        self, engine_id: str | None, remote_agent_name: str | None
    ) -> None:
        if not engine_id or not remote_agent_name:
            return
        eid = str(engine_id)
        with getattr(self, "_handshake_lock", None) or contextlib.nullcontext():
            inbound = getattr(self, "_inbound_notif_agents", None)
            if not isinstance(inbound, dict):
                inbound = {}
                self._inbound_notif_agents = inbound
            inbound.setdefault(eid, set()).add(remote_agent_name)
            known = getattr(self, "_known_inbound_agents", None)
            if not isinstance(known, set):
                known = set()
                self._known_inbound_agents = known
            known.add(remote_agent_name)
            history = getattr(self, "_agent_engine_history", None)
            if not isinstance(history, dict):
                history = {}
                self._agent_engine_history = history
            history[remote_agent_name] = eid
            if len(history) > 4096:
                history.pop(next(iter(history)))
            unmapped = getattr(self, "_unmapped_inbound_agents", None)
            if isinstance(unmapped, set):
                unmapped.discard(remote_agent_name)

    def _handle_push_reg_notif(
        self, notif: bytes, remote_agent_name: str | None = None
    ) -> None:
        self._ensure_req_indices()
        logger.debug("PUSH_REG raw bytes=%d", len(notif))
        try:
            reg_data = decode_push_reg_wire(notif[len(PUSH_REG_NOTIF_PREFIX) :])
        except Exception:
            logger.exception("Failed to decode PUSH_REG notification payload")
            return
        rid = reg_data.get("request_id") if isinstance(reg_data, dict) else None
        if not isinstance(rid, str):
            logger.warning("PUSH_REG notif missing request_id; dropping")
            return

        decode_eid = reg_data.get("decode_engine_id")
        if decode_eid:
            self._record_inbound_notif_agent(str(decode_eid), remote_agent_name)
        recovery = getattr(self, "_recovery", None)
        reliable = "reg_epoch" in reg_data
        if reliable and (recovery is None or not recovery.limit):
            return
        if (
            reliable
            and reg_data.get("notify_release_only")
            and not (reg_data.get("cancel_active_recv"))
        ):
            return
        hint = reg_data.get("producer_request_id")
        if hint and not isinstance(hint, str):
            return
        key = registration_key(reg_data)
        lookup = hint or rid
        logger.debug(
            "PUSH_REG decoded req=%s epoch=%s bytes=%d",
            rid,
            reg_data.get("reg_epoch"),
            len(notif),
        )
        if reg_data.get("cancel_active_recv"):
            receipt = recovery.accept(reg_data, notif) if reliable else None
            if reliable and receipt is None:
                return
            cancel_fn = getattr(self, "_handle_d_cancel_active_recv_on_writer", None)
            if callable(cancel_fn):
                cancel_fn(rid, reg_data, receipt=receipt)
            return
        if not reg_data.get("notify_release_only"):
            cancelled_fn = getattr(self, "_is_cancelled_d_reg", None)
            if callable(cancelled_fn) and cancelled_fn(key):
                self._push_obs_stats().skipped_redundant_push_regs += 1
                return
            if reliable and recovery.accept(reg_data, notif) is None:
                return
            wr = getattr(self, "_wr", None)
            if reliable and wr is not None and wr.enabled:
                wr.record_registration(lookup, reg_data)
            if (
                wr is not None
                and wr.enabled
                and int(reg_data.get("write_generation", 0) or 0) > 0
                and wr.handle_new_generation(lookup, reg_data, recovery)
            ):
                if reliable:
                    recovery.acknowledge(reg_data)
                return
            tombstone_fn = getattr(self, "_consume_aborted_req_tombstone", None)
            if callable(tombstone_fn):
                is_base_alias = bool(hint and get_base_request_id(hint) == hint)
                use_exact = True
                if is_base_alias:
                    with self._chunk_lock:
                        has_live_producer = bool(
                            (
                                self._producer_peer_index.match_all(lookup)
                                - self._stopped_producers.keys()
                            )
                            or self._chunk_live_index.match_all(lookup)
                            or self._finished_blocks_index.match_all(lookup)
                        )
                    use_exact = has_live_producer
                try:
                    tombstone_res = tombstone_fn(
                        lookup,
                        exact=use_exact,
                        decode_engine_id=reg_data.get("decode_engine_id"),
                    )
                except TypeError:
                    tombstone_res = tombstone_fn(lookup, exact=use_exact)
                if len(tombstone_res) == 3:
                    hit, should_notify, use_cancel_quorum = tombstone_res
                else:
                    hit, should_notify = tombstone_res
                    use_cancel_quorum = False
                if hit:
                    if should_notify:
                        if use_cancel_quorum and callable(
                            getattr(self, "_emit_cancel_ack_on_writer", None)
                        ):
                            self._emit_cancel_ack_on_writer(rid, reg=reg_data)
                        else:
                            self._emit_abort_err_on_writer(rid, reg=reg_data)
                    else:
                        self._push_obs_stats().skipped_redundant_push_regs += 1
                    return
        if self._known_no_write_rank():
            if reliable and not reg_data.get("notify_release_only"):
                recovery.acknowledge(reg_data)
            elif not reliable:
                wr = getattr(self, "_wr", None)
                notify_done = False
                if wr is not None and wr.enabled:
                    with wr.state_lock:
                        if len(wr.legacy_regs) >= 4096 and lookup not in wr.legacy_regs:
                            wr.legacy_regs.pop()
                        wr.legacy_regs.add(lookup)
                        if wr.done_pending_epoch.pop(lookup, None) is not None:
                            notify_done = True
                if notify_done:
                    self._writer_done_sending.put((lookup, False))
            return
        with self._chunk_lock:
            if (
                key in self._producer_ids
                or key in self._retired_regs
                or (hint and lookup in self._stopped_producers)
            ):
                self._push_obs_stats().skipped_redundant_push_regs += 1
                return
            existing = self._pending_d_registrations.get(lookup)
            if existing is not None:
                self._push_obs_stats().skipped_redundant_push_regs += 1
                return
            match = None
            if not self._chunk_matches_send_locked(lookup):
                match = self._pop_matching_finished_blocks(lookup, reg_data)
            if match is None:
                self._pending_d_registrations[lookup] = reg_data
                self._pending_reg_index.add(lookup)
                received = getattr(self, "_pending_d_reg_received_at", None)
                if not isinstance(received, dict):
                    received = {}
                    self._pending_d_reg_received_at = received
                received[lookup] = time.perf_counter()
            elif not self._bind_producer_locked(match[0], reg_data):
                fin_id, blocks = match
                self._push_finished_blocks[fin_id] = blocks
                self._finished_blocks_index.add(fin_id)
                return

        if reliable:
            recovery.acknowledge(reg_data)
        if match is not None:
            fin_id, blocks = match
            self._do_start_push_kv(fin_id, blocks, reg_data)

    @staticmethod
    def _normalize_immutable_remote_groups(
        raw_groups: Any,
    ) -> tuple[tuple[int, ...], ...]:
        if not raw_groups:
            return ()
        if not isinstance(raw_groups[0], (list, tuple)):
            return (tuple(int(x) for x in raw_groups),)
        return tuple(tuple(int(x) for x in grp) for grp in raw_groups)

    def _arm_chunk_requests(self, metadata: NixlConnectorMetadata) -> None:
        reqs = getattr(metadata, "reqs_to_send_chunked", None)
        if not reqs:
            return
        for req_id, chunk_meta in reqs.items():
            self._arm_one_chunk_request(req_id, chunk_meta)

    def _arm_one_chunk_request(self, req_id: str, chunk_meta: ChunkPushReqMeta) -> None:
        self._ensure_req_indices()
        wr = getattr(self, "_wr", None)
        if self._known_no_write_rank():
            if chunk_meta.chunk_index == 0 and req_id in getattr(
                self, "_store_recovery_reqs", ()
            ):
                self._record_store_recovery_no_write(req_id)
            if chunk_meta.is_last_chunk and not (
                wr is not None and wr.track_result(req_id, True)
            ):
                self._writer_done_sending.put((req_id, False))
            return
        ordered_layers = tuple(self._ordered_local_layers())
        plan_key = (req_id, chunk_meta.chunk_index)
        now = time.perf_counter()
        with self._chunk_lock:
            if req_id in self._stopped_producers:
                return
            self._chunk_current.add(plan_key)
            self._chunk_expected_layers[plan_key] = ordered_layers
            if not hasattr(self, "_chunk_armed_at"):
                self._chunk_armed_at = {}
            self._chunk_armed_at[plan_key] = now
            if self._host_staging_producer:
                self._chunk_meta[plan_key] = chunk_meta
            if chunk_meta.decode_engine_id:
                self._producer_peers.setdefault(req_id, chunk_meta.decode_engine_id)
                self._producer_peer_index.add(req_id)
            with self._sending_transfers_lock:
                self._mark_chunk_open_locked(req_id)
            self._chunk_pending[plan_key] = chunk_meta
            self._chunk_inc_pending_locked(req_id)
            match = self._find_matching_registration(req_id)
            if match is not None and not self._bind_producer_locked(req_id, match[1]):
                match = None
            if match is not None and self._recovery_chunk_guard_expired(req_id, match):
                self._abort_expired_recovery_chunk_locked(req_id, match)
                self._chunk_current.discard(plan_key)
                self._chunk_expected_layers.pop(plan_key, None)
                self._chunk_armed_at.pop(plan_key, None)
                self._chunk_meta.pop(plan_key, None)
                return
            release_only = bool(
                match is not None and match[1].get("notify_release_only")
            )
            empty_skip = bool(
                getattr(self, "_empty_producer_rank", False)
                and self._is_predictable_empty_producer()
            )
            decode_engine_id = (
                match[1].get("decode_engine_id") if match is not None else None
            )
            handshake_ready = (
                release_only
                or empty_skip
                or (
                    decode_engine_id is not None
                    and decode_engine_id in self._remote_agents
                )
            )
            if match is not None and handshake_ready:
                self._commit_chunk_plan_locked(plan_key, chunk_meta, match)
                return

        self._push_writer_wake.set()

    def _recovery_chunk_guard_expired(
        self,
        req_id: str,
        match: tuple[str, dict[str, Any]],
    ) -> bool:
        """Fail closed when a recovered request's D registration outlived its deadline.

        Only requests the scheduler marked as Store-recovered (through the
        ``store_recovered_reqs`` metadata snapshot) are guarded; normal
        hits and normal NIXL push requests keep the baseline behaviour. The
        P worker only compares its local receipt time with the local
        ``push_registration_timeout``; the D-side block isolation and cancel /
        drain protocol remain the authoritative protection. This guard is a
        fast local defense so a recovered chunk is never armed or committed
        while the P receipt is still cached in the ``timeout .. timeout + lease``
        window.
        """
        recovered = getattr(self, "_store_recovery_reqs", None)
        if not isinstance(recovered, (set, frozenset)) or req_id not in recovered:
            return False
        received_at = None
        pending_received = getattr(self, "_pending_d_reg_received_at", None)
        if isinstance(pending_received, dict):
            received_at = pending_received.get(match[0])
        if received_at is None:
            chunk_received = getattr(self, "_chunk_reg_received_at", None)
            if isinstance(chunk_received, dict):
                received_at = chunk_received.get(req_id)
        if received_at is None:
            return False
        timeout = float(getattr(self, "_push_registration_timeout", 480.0))
        if timeout <= 0.0:
            return True
        lease = float(getattr(self, "_kv_lease_duration_cfg", 30) or 0.0)
        margin = max(60.0, min(lease, timeout * 0.5))
        return time.perf_counter() + margin >= float(received_at) + timeout

    def _abort_expired_recovery_chunk_locked(
        self,
        req_id: str,
        match: tuple[str, dict[str, Any]] | None,
    ) -> None:
        """Fence a producer whose D registration is no longer writable.

        Caller must hold ``_chunk_lock``. Drops the pending registration, all
        uncommitted chunk state for the request, stops the producer and reports
        the expiry through the existing worker metadata channel.
        """
        reg_id = match[0] if match is not None else req_id
        self._forget_pending_reg_received_at(reg_id, req_id)
        if isinstance(getattr(self, "_pending_d_registrations", None), dict):
            self._pending_d_registrations.pop(reg_id, None)
            self._pending_reg_index.discard(reg_id)
        self._forget_chunk_reg_received_at(req_id)
        if isinstance(getattr(self, "_chunk_registrations", None), dict):
            self._chunk_registrations.pop(req_id, None)
        self._stop_producer_locked(req_id)
        chunk_meta_map = getattr(self, "_chunk_meta", None)
        armed_map = getattr(self, "_chunk_armed_at", None)
        for plan_key in [
            key
            for key in (
                set(self._chunk_pending)
                | set(self._chunk_plans)
                | set(self._chunk_expected_layers)
            )
            if key[0] == req_id
        ]:
            if self._chunk_pending.pop(plan_key, None) is not None:
                self._chunk_dec_pending_locked(req_id)
            if self._chunk_plans.pop(plan_key, None) is not None:
                self._chunk_dec_live_locked(req_id)
            self._chunk_expected_layers.pop(plan_key, None)
            if isinstance(chunk_meta_map, dict):
                chunk_meta_map.pop(plan_key, None)
            if isinstance(armed_map, dict):
                armed_map.pop(plan_key, None)
        if hasattr(self, "_tail_chunk_ready_at"):
            self._tail_chunk_ready_at.pop(req_id, None)
        with self._sending_transfers_lock:
            has_inflight = bool(self._sending_transfers.get(req_id))
            self._unmark_chunk_open_locked(req_id)
        submitted = getattr(self, "_write_submitted_reqs", None)
        ever_submitted = isinstance(submitted, set) and req_id in submitted
        self._fence_store_recovery_producer_locked(
            req_id, no_write=not ever_submitted and not has_inflight
        )
        recorder = getattr(self, "_record_store_recovery_expired", None)
        if callable(recorder):
            recorder(req_id, reg_id)

    def _commit_chunk_plan_locked(
        self,
        plan_key: tuple[str, int],
        chunk_meta: ChunkPushReqMeta,
        match: tuple[str, dict[str, Any]],
    ) -> bool:
        self._ensure_req_indices()
        req_id, chunk_index = plan_key
        reg_id, reg = match
        if not self._bind_producer_locked(req_id, reg):
            return False
        if self._recovery_chunk_guard_expired(req_id, match):
            self._abort_expired_recovery_chunk_locked(req_id, match)
            return False
        if not hasattr(self, "_chunk_registrations"):
            self._chunk_registrations = {}
        if reg_id in self._pending_d_registrations:
            self._pending_d_registrations.pop(reg_id, None)
            self._pending_reg_index.discard(reg_id)
            pending_received = getattr(self, "_pending_d_reg_received_at", None)
            if isinstance(pending_received, dict):
                received_at = pending_received.pop(reg_id, None)
                if received_at is not None:
                    chunk_received = getattr(self, "_chunk_reg_received_at", None)
                    if not isinstance(chunk_received, dict):
                        chunk_received = {}
                        self._chunk_reg_received_at = chunk_received
                    chunk_received[req_id] = received_at
            cached_reg = dict(reg)
            cached_reg["local_block_ids"] = self._normalize_immutable_remote_groups(
                cached_reg.get("local_block_ids", ())
            )
            self._chunk_registrations[req_id] = cached_reg
            reg = cached_reg
        else:
            reg = self._chunk_registrations.get(req_id, reg)

        if plan_key in self._chunk_pending:
            self._chunk_pending.pop(plan_key, None)
            self._chunk_dec_pending_locked(req_id)

        armed_at = getattr(self, "_chunk_armed_at", {}).pop(plan_key, None)
        if armed_at is not None and chunk_index == 0:
            self._push_obs_stats().record_wait_push_reg(
                (time.perf_counter() - armed_at) * 1000.0
            )

        with self._sending_transfers_lock:
            self._mark_chunk_open_locked(req_id)

        start, end = self._pp_local_layer_range()
        ordered_layers = list(
            self._chunk_expected_layers.get(
                plan_key, tuple(self._ordered_local_layers())
            )
        )
        remote_groups = self._normalize_immutable_remote_groups(
            reg.get("local_block_ids", ())
        )
        remote_block_starts = reg.get("remote_block_starts")
        release_only = bool(reg.get("notify_release_only"))
        has_tail_only_offset = any(off < 0 for off in chunk_meta.block_offsets)
        has_hetero_pairings = bool(
            getattr(self, "region_pairings", {}).get(reg["decode_engine_id"])
            or getattr(self, "_mamba_hma_routes", {}).get(reg["decode_engine_id"])
            or getattr(self, "_inactive_remote_keys", {}).get(reg["decode_engine_id"])
            or getattr(self, "_empty_producer_rank", False)
            or has_tail_only_offset
        )

        # P2 Zero-copy chunk_reg: share immutable tuple ``remote_groups`` directly!
        chunk_reg = dict(reg)
        if (
            release_only
            or not any(remote_groups)
            or not any(chunk_meta.local_block_ids)
        ):
            chunk_reg["local_block_ids"] = tuple(() for _ in chunk_meta.local_block_ids)
        elif remote_block_starts is not None or has_hetero_pairings:
            for group_idx, offset in enumerate(chunk_meta.block_offsets):
                if offset < -1:
                    raise RuntimeError(
                        "invalid decode block offset for chunked push transfer "
                        f"{req_id} group={group_idx}: offset={offset}"
                    )
            chunk_reg["local_block_ids"] = remote_groups
            chunk_reg["chunk_block_offsets"] = chunk_meta.block_offsets
        else:
            if len(remote_groups) < len(chunk_meta.local_block_ids):
                raise RuntimeError(
                    "decode PUSH_REG has fewer KV groups than the chunked push "
                    f"transfer for {req_id}: remote={len(remote_groups)}, "
                    f"local={len(chunk_meta.local_block_ids)}"
                )
            sliced_remote: list[tuple[int, ...]] = []
            for group_idx, local_group in enumerate(chunk_meta.local_block_ids):
                offset = (
                    chunk_meta.block_offsets[group_idx]
                    if group_idx < len(chunk_meta.block_offsets)
                    else 0
                )
                if offset < 0:
                    raise RuntimeError(
                        "negative decode block offset for chunked push transfer "
                        f"{req_id} group={group_idx}: offset={offset}"
                    )
                remote_group = (
                    remote_groups[group_idx] if group_idx < len(remote_groups) else ()
                )
                selected_remote = remote_group[offset : offset + len(local_group)]
                if len(selected_remote) != len(local_group):
                    raise RuntimeError(
                        "decode PUSH_REG does not cover the complete chunked "
                        f"block range for {req_id} group={group_idx}: "
                        f"offset={offset}, requested={len(local_group)}, "
                        f"registered={len(remote_group)}, selected={len(selected_remote)}"
                    )
                sliced_remote.append(selected_remote)
            chunk_reg["local_block_ids"] = tuple(sliced_remote)
            # Preserve per-group offsets for Gen 1 replay without setting
            # chunk_block_offsets (which would double-slice on Gen 0).
            if chunk_meta.block_offsets:
                chunk_reg["_wr_chunk_block_offsets"] = tuple(chunk_meta.block_offsets)

        chunk_reg["_wr_prefill_chunk_index"] = int(chunk_index)
        if not chunk_meta.is_last_chunk:
            chunk_reg["request_id"] = (
                f"{_CHUNK_PROGRESS_PREFIX}{chunk_index}:{reg['request_id']}"
            )
        plan = ChunkPushPlan(
            request_id=req_id,
            local_block_ids=[list(group) for group in chunk_meta.local_block_ids],
            decode_engine_id=reg["decode_engine_id"],
            remote_request_id=chunk_reg["request_id"],
            prefill_tokens=chunk_meta.prefill_tokens,
            layer_start=start,
            layer_end=end,
            prefill_chunk_index=chunk_index,
            is_last_chunk=chunk_meta.is_last_chunk,
            block_offsets=chunk_meta.block_offsets,
            registration=chunk_reg,
            ordered_layers=ordered_layers,
            armed_at=armed_at or 0.0,
        )
        self._chunk_plans[plan_key] = plan
        self._chunk_inc_plan_locked(req_id)
        return True

    def _fail_pending_chunk_handshake(
        self, plan_key, chunk_meta, key: RegistrationKey, error: BaseException
    ) -> None:
        req_id = plan_key[0]
        with self._chunk_lock:
            current = self._producer_regs.get(req_id)
            if (
                self._chunk_pending.get(plan_key) is not chunk_meta
                or current is None
                or registration_key(current) != key
                or req_id in self._stopped_producers
            ):
                return
            self._chunk_pending.pop(plan_key)
            self._chunk_dec_pending_locked(req_id)
            self._chunk_expected_layers.pop(plan_key, None)
            with self._sending_transfers_lock:
                self._send_failures.add(req_id)
        self._log_failure(
            failure_type="chunk_push_handshake_failed",
            req_id=req_id,
            error=error,
            remote_engine_id=key[0],
        )

    def _activate_pending_chunks(self) -> None:
        """P0-1 Non-blocking chunk promotion: NEVER calls ``fut.result()`` on writer!"""
        with self._chunk_lock:
            if not self._chunk_pending:
                return
            pending_keys = list(self._chunk_pending)

        if not hasattr(self, "_chunk_handshake_watched"):
            self._chunk_handshake_watched: set[
                tuple[tuple[str, int], RegistrationKey]
            ] = set()

        for plan_key in pending_keys:
            req_id = plan_key[0]
            is_aborted_fn = getattr(self, "_is_aborted_req_tombstone", None)
            if callable(is_aborted_fn) and is_aborted_fn(req_id):
                self._clear_aborted_chunk_pending_state(req_id)
                with self._sending_transfers_lock:
                    has_inflight = bool(self._sending_transfers.get(req_id))
                if not has_inflight and hasattr(self, "_writer_done_sending"):
                    self._writer_done_sending.put((req_id, False))
                continue
            with self._chunk_lock:
                chunk_meta = self._chunk_pending.get(plan_key)
                match = self._find_matching_registration(req_id)
                if chunk_meta is None or match is None:
                    continue
                reg = match[1]
                if not self._bind_producer_locked(req_id, reg):
                    continue
                if self._recovery_chunk_guard_expired(req_id, match):
                    self._abort_expired_recovery_chunk_locked(req_id, match)
                    continue
                key = registration_key(reg)
                decode_engine_id = reg.get("decode_engine_id")
                empty_skip = bool(
                    getattr(self, "_empty_producer_rank", False)
                    and self._is_predictable_empty_producer()
                )
                handshake_ready = (
                    bool(reg.get("notify_release_only"))
                    or empty_skip
                    or (
                        decode_engine_id is not None
                        and decode_engine_id in self._remote_agents
                    )
                )
                if handshake_ready:
                    self._commit_chunk_plan_locked(plan_key, chunk_meta, match)
                    continue

            if decode_engine_id is None:
                continue
            session_check = getattr(self, "_session_accepts_work", None)
            if callable(session_check) and not session_check(decode_engine_id):
                abort_fn = getattr(self, "_abort_pending_sends_for_engine", None)
                if callable(abort_fn):
                    abort_fn(decode_engine_id)
                continue
            fut = self._ensure_handshake(
                decode_engine_id,
                reg["decode_host"],
                int(reg["decode_port"]),
                int(reg["decode_tp_size"]),
                int(reg.get("decode_pp_size", 1)),
                reg.get("decode_pp_split", "") or "",
            )
            if fut is None:
                with self._chunk_lock:
                    chunk_meta = self._chunk_pending.get(plan_key)
                    match = self._find_matching_registration(req_id)
                    if (
                        chunk_meta is not None
                        and match is not None
                        and registration_key(match[1]) == key
                    ):
                        self._commit_chunk_plan_locked(plan_key, chunk_meta, match)
                continue

            watch = (plan_key, key)
            if watch not in self._chunk_handshake_watched:
                self._chunk_handshake_watched.add(watch)

                def _on_chunk_hs_done(f, watched=watch, pending=chunk_meta) -> None:
                    self._chunk_handshake_watched.discard(watched)
                    if not f.cancelled() and (err := f.exception()) is not None:
                        self._fail_pending_chunk_handshake(
                            watched[0], pending, watched[1], err
                        )
                    self._push_writer_wake.set()

                fut.add_done_callback(_on_chunk_hs_done)

    def finish_chunked_bulk_forward(self) -> None:
        """Queue one whole-chunk WRITE after the full forward is enqueued."""
        if not self._chunk_current:
            return
        wr = getattr(self, "_wr", None)
        check_wr = wr is not None and (wr.enabled or self._host_staging_producer)
        event = self._record_chunk_event()
        for req_id, chunk_index in self._chunk_current:
            expected = self._chunk_expected_layers.get((req_id, chunk_index), ())
            if check_wr and wr.is_stage_fenced_or_blocked(req_id):
                continue
            if wr is not None and wr.enabled:
                wr.note_started(req_id)
            if self._host_staging_producer:
                self._enqueue_stage_task(req_id, chunk_index, expected, event)
                continue
            self._inc_chunk_queued(req_id)
            self._chunk_inbox.put(
                _ChunkBulkTask(
                    req_id,
                    chunk_index,
                    expected[-1] if expected else "",
                    event,
                    generation=wr.stage_gen(req_id) if check_wr else 0,
                )
            )
        self._push_writer_wake.set()

    def _enqueue_stage_task(
        self,
        req_id: str,
        chunk_index: int,
        layer_names: tuple[str, ...],
        event: Any,
    ) -> None:
        from ..ilu_nixl_common.fp8_hetero.stager import StageTask

        chunk_meta = self._chunk_meta.get((req_id, chunk_index))
        if chunk_meta is None:
            return
        if not layer_names:
            self._inc_chunk_queued(req_id)
            self._chunk_inbox.put(_ChunkBulkTask(req_id, chunk_index, "", event))
            return
        wr = getattr(self, "_wr", None)
        generation = wr.stage_gen(req_id) if wr is not None else 0

        def _make_writer_task():
            if wr is not None and (
                wr.is_stage_fenced_or_blocked(req_id)
                or wr.stage_gen(req_id) != generation
            ):
                return None
            self._inc_chunk_queued(req_id)
            return _ChunkBulkTask(
                req_id, chunk_index, layer_names[-1], None, generation=generation
            )

        def _release_stage():
            self._dec_stage_active(req_id)

        def _mark_drain_unconfirmed(reason: str) -> None:
            if wr is not None:
                wr.mark_staging_drain_unconfirmed(req_id, reason)

        def _mark_stage_failed(reason: str) -> None:
            if wr is not None and wr.enabled:
                wr.mark_staging_chunk_failed(
                    req_id, chunk_index, reason, stage_gen=generation
                )
                self._push_writer_wake.set()

        self._inc_stage_active(req_id)
        self._stage_inbox.put(
            StageTask(
                request_id=req_id,
                chunk_index=chunk_index,
                layer_names=tuple(layer_names),
                ready_event=event,
                quant_block_ids=chunk_meta.quant_block_ids,
                quant_first_pages=chunk_meta.quant_first_pages,
                num_valid_tokens=chunk_meta.num_valid_tokens,
                requantize_block_ids=chunk_meta.requantize_block_ids,
                is_last_chunk=chunk_meta.is_last_chunk,
                make_writer_task=_make_writer_task,
                on_finished=_release_stage,
                on_drain_unconfirmed=_mark_drain_unconfirmed,
                on_stage_failed=_mark_stage_failed,
            )
        )

    def _drain_chunk_inbox(self) -> None:
        wr = getattr(self, "_wr", None)
        check_wr = wr is not None and (wr.enabled or self._host_staging_producer)
        while True:
            try:
                task = self._chunk_inbox.get_nowait()
            except queue.Empty:
                break
            self._dec_chunk_queued(task.request_id)
            with self._chunk_lock:
                if check_wr and (
                    wr.is_stage_fenced_or_blocked(task.request_id)
                    or task.generation != wr.stage_gen(task.request_id)
                ):
                    continue
                self._chunk_deferred.append(task)
        with self._chunk_lock:
            deferred = list(self._chunk_deferred)
            self._chunk_deferred = []
            self._chunk_draining_reqs = {t.request_id for t in deferred}
            if not deferred:
                return
        still_deferred: list[_ChunkBulkTask] = []
        blocked_requests: set[str] = set()
        try:
            for task in deferred:
                plan_key = task.plan_key
                if task.request_id in blocked_requests:
                    still_deferred.append(task)
                    continue
                if check_wr and (
                    wr.is_stage_fenced_or_blocked(task.request_id)
                    or task.generation != wr.stage_gen(task.request_id)
                ):
                    continue
                with self._chunk_lock:
                    peek_plan = self._chunk_plans.get(plan_key)
                plan_epoch = (
                    peek_plan.registration.get("reg_epoch")
                    if peek_plan is not None
                    else None
                )
                with self._sending_transfers_lock:
                    checker = getattr(
                        self, "_is_current_generation_send_failed_locked", None
                    )
                    already_failed = (
                        bool(checker(task.request_id, plan_epoch))
                        if callable(checker)
                        else task.request_id in self._send_failures
                    )
                if already_failed:
                    # Reject subsequent chunks after an earlier chunk WRITE
                    # failed in this generation so the tail chunk cannot send
                    # OK with missing KV.
                    with self._chunk_lock:
                        if self._chunk_plans.pop(plan_key, None) is not None:
                            self._chunk_dec_live_locked(task.request_id)
                        self._chunk_expected_layers.pop(plan_key, None)
                    continue
                if not self._event_ready(task.event):
                    still_deferred.append(task)
                    blocked_requests.add(task.request_id)
                    continue
                with self._chunk_lock:
                    plan = self._chunk_plans.get(plan_key)
                    still_pending = plan is None and plan_key in self._chunk_pending
                if plan is None:
                    if still_pending:
                        still_deferred.append(task)
                        blocked_requests.add(task.request_id)
                    continue
                with self._chunk_lock:
                    expired = self._recovery_chunk_guard_expired(
                        plan.request_id, (plan.request_id, plan.registration)
                    )
                    if expired:
                        self._abort_expired_recovery_chunk_locked(plan.request_id, None)
                if expired:
                    blocked_requests.add(task.request_id)
                    continue
                # Single-step fast path (chunk_index == 0 and is_last_chunk) has no
                # earlier chunks, so only check _sending_transfers when chunk_index > 0.
                if plan.is_last_chunk and plan.prefill_chunk_index > 0:
                    if wr is not None and wr.enabled:
                        tail_gate = wr.tail_chunk_submission_gate(
                            plan.request_id,
                            plan.prefill_chunk_index,
                            plan.registration,
                        )
                        if tail_gate == "unavailable":
                            with self._chunk_lock:
                                if self._chunk_plans.pop(plan_key, None) is not None:
                                    self._chunk_dec_live_locked(task.request_id)
                                self._chunk_expected_layers.pop(plan_key, None)
                            blocked_requests.add(task.request_id)
                            wr.abort_incomplete_tail_chunk(
                                plan.request_id, plan.registration
                            )
                            continue
                        if tail_gate == "defer":
                            # Do NOT add request_id to blocked_requests so an
                            # earlier healthy chunk later in this same batch can
                            # still submit and unblock this tail chunk.
                            still_deferred.append(task)
                            continue
                    replay_active = wr is not None and wr.is_replay_active(
                        task.request_id
                    )
                    with self._sending_transfers_lock:
                        earlier_in_flight = replay_active or bool(
                            self._sending_transfers.get(task.request_id)
                        )
                    if earlier_in_flight:
                        still_deferred.append(task)
                        blocked_requests.add(task.request_id)
                        continue
                try:
                    if plan.is_last_chunk:
                        if not hasattr(self, "_tail_chunk_ready_at"):
                            self._tail_chunk_ready_at = {}
                        self._tail_chunk_ready_at[plan.request_id] = time.perf_counter()
                    if "_wr_prefill_chunk_index" not in plan.registration:
                        plan.registration["_wr_prefill_chunk_index"] = int(
                            plan.prefill_chunk_index
                        )
                    self._do_start_push_kv(
                        plan.request_id,
                        plan.local_block_ids,
                        plan.registration,
                    )
                    if wr is not None and wr.enabled:
                        with self._sending_transfers_lock:
                            checker = getattr(
                                self, "_is_current_generation_send_failed_locked", None
                            )
                            submit_failed = (
                                bool(
                                    checker(
                                        plan.request_id,
                                        plan.registration.get("reg_epoch"),
                                    )
                                )
                                if callable(checker)
                                else plan.request_id in self._send_failures
                            )
                        if not submit_failed:
                            wr.note_chunk_submitted(
                                plan.request_id,
                                plan.registration,
                                chunk_index=plan.prefill_chunk_index,
                            )
                    with self._chunk_lock:
                        if self._chunk_plans.pop(plan_key, None) is not None:
                            self._chunk_dec_live_locked(task.request_id)
                        self._chunk_expected_layers.pop(plan_key, None)
                    if plan.is_last_chunk:
                        with self._sending_transfers_lock:
                            self._unmark_chunk_open_locked(plan.request_id)
                except Exception as e:
                    with self._chunk_lock:
                        if self._chunk_plans.pop(plan_key, None) is not None:
                            self._chunk_dec_live_locked(task.request_id)
                    blocked_requests.add(task.request_id)
                    self._log_failure(
                        failure_type="chunk_push_xfer_failed",
                        req_id=task.request_id,
                        msg="chunked-bulk WRITE failed; failing closed",
                        error=e,
                    )
                    self._send_fast_err_notif_from_registration(
                        task.request_id, plan.registration
                    )
        finally:
            with self._chunk_lock:
                if still_deferred:
                    for task in still_deferred:
                        if check_wr and (
                            wr.is_stage_fenced_or_blocked(task.request_id)
                            or task.generation != wr.stage_gen(task.request_id)
                        ):
                            continue
                        self._chunk_deferred.append(task)
                self._chunk_draining_reqs = set()

    def _clear_aborted_chunk_pending_state(self, rid: str) -> None:
        """Drop unstarted chunk plans and unmark ``_chunk_open`` for an aborted send.

        Leaves ``_sending_transfers`` and ``_inflight_send_targets`` intact so
        in-flight RDMA WRITE handles can drain cleanly and emit fast ``:ERR`` on
        completion.
        """
        self._ensure_req_indices()
        with self._chunk_lock:
            self._stop_producer_locked(rid)
            all_plan_keys = (
                set(self._chunk_pending)
                | set(self._chunk_plans)
                | set(self._chunk_expected_layers)
            )
            for plan_key in [key for key in all_plan_keys if key[0] == rid]:
                if self._chunk_pending.pop(plan_key, None) is not None:
                    self._chunk_dec_pending_locked(plan_key[0])
                if self._chunk_plans.pop(plan_key, None) is not None:
                    self._chunk_dec_live_locked(plan_key[0])
                self._chunk_expected_layers.pop(plan_key, None)
                self._chunk_meta.pop(plan_key, None)
                if hasattr(self, "_chunk_armed_at"):
                    self._chunk_armed_at.pop(plan_key, None)
            self._chunk_registrations.pop(rid, None)
            self._forget_chunk_reg_received_at(rid)
            self._chunk_deferred = [
                task for task in self._chunk_deferred if task.request_id != rid
            ]
        if hasattr(self, "_tail_chunk_ready_at"):
            self._tail_chunk_ready_at.pop(rid, None)
        with self._sending_transfers_lock:
            self._unmark_chunk_open_locked(rid)

    def _evict_finished_request(self, rid: str) -> None:
        self._ensure_req_indices()
        pending_lock = getattr(self, "_send_done_pending_lock", None)
        if pending_lock is not None:
            with pending_lock:
                self._send_done_pending.pop(rid, None)
        if self._push_finished_blocks.pop(rid, None) is not None:
            self._finished_blocks_index.discard(rid)
        with self._chunk_lock:
            self._stop_producer_locked(rid)
            with self._sending_transfers_lock:
                has_inflight = bool(self._sending_transfers.get(rid))
            reg = None if has_inflight else self._producer_regs.pop(rid, None)
            self._producer_peers.pop(rid, None)
            self._producer_peer_index.discard(rid)
            self._forget_pending_reg_received_at(rid)
            if reg is not None:
                key = registration_key(reg)
                self._producer_ids.pop(key, None)
                self._retired_regs[key] = time.perf_counter()
                self._retired_regs.move_to_end(key)
                self._drop_pending_registration_locked(reg)
            elif not has_inflight:
                pending = self._pending_d_registrations.get(rid)
                if pending is not None and not pending.get("reg_epoch"):
                    key = registration_key(pending)
                    self._retired_regs[key] = time.perf_counter()
                    self._retired_regs.move_to_end(key)
                    self._drop_pending_registration_locked(pending)

        peer_targets = getattr(self, "_req_peer_targets", None)
        if isinstance(peer_targets, dict):
            peer_targets.pop(rid, None)
            if len(peer_targets) > 4096:
                # Drop oldest entries while keeping map bounded.
                for stale_k in list(peer_targets)[: len(peer_targets) - 2048]:
                    peer_targets.pop(stale_k, None)

        forget_recovery = getattr(self, "_forget_store_recovery_request_state", None)
        if callable(forget_recovery):
            forget_recovery(rid)
        wr = getattr(self, "_wr", None)
        if wr is not None:
            wr.clear_request(rid)
        source_draining = getattr(self, "_source_draining", None)
        if isinstance(source_draining, dict):
            source_draining.pop(rid, None)
        source_retire_req = getattr(self, "_source_retirement_requested", None)
        if isinstance(source_retire_req, set):
            source_retire_req.discard(rid)
        self._clear_aborted_chunk_pending_state(rid)
        # Never force-pop active PROC handles from _sending_transfers here:
        # _pop_done_transfers owns handle polling & release, and disconnect
        # draining relies on _inflight_send_engines staying accurate until all
        # PROC handles leave the NIC/UCX layer.
        with self._sending_transfers_lock:
            if not self._sending_transfers.get(rid):
                if hasattr(self, "_inflight_send_engines"):
                    self._inflight_send_engines.pop(rid, None)
                if hasattr(self, "_inflight_send_targets"):
                    self._inflight_send_targets.pop(rid, None)
                failed_epochs = getattr(self, "_failed_send_epochs", None)
                if isinstance(failed_epochs, dict):
                    failed_epochs.pop(rid, None)
