# SPDX-License-Identifier: Apache-2.0
"""Worker-side controller for bounded pre-output WRITE recovery & staging probes.

Isolates all ``_wr_*`` state, lock ordering, retry replay, failed-epoch fencing,
and Host-Staging probe logic from ``IluNixlPushConnectorWorkerMixin``.

Lock hierarchy (strict, never inverted):
    ``worker._chunk_lock`` -> ``worker._sending_transfers_lock``
        -> ``self.state_lock`` | ``self.failed_epochs_lock``

Both ``self.state_lock`` and ``self.failed_epochs_lock`` are **leaf locks**:
code holding either lock must NEVER acquire any other lock or call back into
worker methods that acquire locks.
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    get_base_request_id,
)
from vllm.logger import init_logger

from .chunk_tracker import _CHUNK_PROGRESS_PREFIX, registration_key
from .metadata import ChunkPushPlan, ChunkPushReqMeta
from .write_recovery import (
    WRITE_RETRY_STATUS,
    PermitDecision,
    RecoveryScope,
    RouterRecoveryAuthorizer,
    WriteFailure,
    WriteFailureReason,
    normalize_authorizer,
    recovery_router_url,
    typed_error_status,
)

logger = init_logger(__name__)

_MAX_ENTRIES = 4096


class WriteRecoveryWorkerController:
    """Worker-side WRITE recovery and Host-Staging drain probe controller."""

    def __init__(self, worker: Any, *, enabled: bool = False) -> None:
        self._w = worker
        self.enabled: bool = bool(enabled)

        # Leaf locks: never acquire any other lock while holding either lock.
        self.state_lock = threading.Lock()
        self.failed_epochs_lock = threading.Lock()

        self.inbox: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self.results: queue.SimpleQueue[tuple[str, str, int, int, bool]] = (
            queue.SimpleQueue()
        )

        # Guarded by self.state_lock:
        self.scopes: dict[str, dict[str, Any]] = {}
        self.scoped_reqs: set[str] = set()
        self.pending: dict[str, dict[str, Any]] = {}
        self.active: set[str] = set()
        self.retry_used: set[str] = set()
        self.proven_handles: set[int] = set()
        self.handle_owner: dict[int, tuple[Any, str, str]] = {}
        self.generation_plans: dict[str, list[ChunkPushPlan]] = {}
        self.generation_info: dict[str, dict[str, Any]] = {}
        self.replay: dict[str, list[ChunkPushPlan]] = {}
        self.replay_active: set[str] = set()
        self.retry_drain: dict[str, Any] = {}
        self.retry_drained: set[tuple[str, str]] = set()
        self.suppressed_report: set[str] = set()
        self.started_reqs: set[str] = set()
        self.fenced_stage_reqs: set[str] = set()
        self.any_write_submitted: set[str] = set()
        self.blocked_reqs: set[str] = set()
        self.stage_generation: dict[str, int] = {}
        self.latest_reg: dict[str, tuple[str, int]] = {}
        self.alias_to_rid: dict[str, str] = {}
        self.done_pending_epoch: dict[str, bool] = {}
        self.legacy_regs: set[str] = set()
        self.probe_fence: dict[str, int] = {}
        self.epoch_submitted_chunks: dict[tuple[str, str], set[int]] = {}

        # Guarded by self.failed_epochs_lock:
        self.failed_epochs: dict[str, dict[str, Any]] = {}
        self.unproven: set[tuple[str, str]] = set()
        self.unproven_expiry: dict[tuple[str, str], float] = {}
        self.unproven_overflow_until: float = 0.0
        self.fenced_epochs: dict[tuple[str, str], float] = {}
        self.staging_drain_unconfirmed: dict[str, str] = {}
        self.staging_drain_unconfirmed_overflow: bool = False
        self.staging_failed_chunks: dict[str, dict[tuple[int, int], str]] = {}

        self.authorizer: Any = None
        self.executor: ThreadPoolExecutor | None = None

    def shutdown(self) -> None:
        executor = self.executor
        if executor is not None:
            self.executor = None
            executor.shutdown(wait=False, cancel_futures=True)

    # --- Scope & capability helpers --- #

    def remember_scopes(self, scopes: dict[str, Any]) -> None:
        if not scopes:
            return
        with self.state_lock:
            for rid, raw in scopes.items():
                if not isinstance(rid, str) or not rid or not isinstance(raw, dict):
                    continue
                if len(self.scopes) >= _MAX_ENTRIES and rid not in self.scopes:
                    self.scopes.pop(next(iter(self.scopes)))
                self.scopes[rid] = dict(raw)
                self.scoped_reqs.add(rid)

    def remember_scoped_reqs(self, req_ids: Any) -> None:
        if not req_ids:
            return
        with self.state_lock:
            for rid in req_ids:
                if not isinstance(rid, str) or not rid:
                    continue
                if (
                    len(self.scoped_reqs) >= _MAX_ENTRIES
                    and rid not in self.scoped_reqs
                ):
                    self.scoped_reqs.discard(next(iter(self.scoped_reqs)))
                self.scoped_reqs.add(rid)

    def has_scope(self, rid: str) -> bool:
        with self.state_lock:
            return rid in self.scoped_reqs or rid in self.scopes

    def scope(self, rid: str) -> RecoveryScope | None:
        with self.state_lock:
            raw = self.scopes.get(rid)
            raw_copy = dict(raw) if isinstance(raw, dict) else None
        if raw_copy is None:
            return None
        authorizer_url = recovery_router_url(
            getattr(self._w, "kv_transfer_config", None)
        )
        try:
            return RecoveryScope(
                logical_request_id=str(raw_copy.get("logical_request_id") or ""),
                route_attempt_id=str(raw_copy.get("route_attempt_id") or ""),
                action_id=str(raw_copy.get("action_id") or "nixl_write_retry"),
                authorizer_url=authorizer_url,
                credential=str(
                    raw_copy.get("recovery_credential")
                    or raw_copy.get("credential")
                    or ""
                ),
            )
        except ValueError:
            return None

    def get_authorizer(self) -> Any:
        if self.authorizer is None:
            self.authorizer = RouterRecoveryAuthorizer()
        return normalize_authorizer(self.authorizer)

    def capable(self, rid: str, reg_data: dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        if not isinstance(reg_data, dict) or not reg_data.get("reg_epoch"):
            return False
        if int(reg_data.get("write_generation", 0) or 0) != 0:
            return False
        engine = reg_data.get("decode_engine_id") or reg_data.get("remote_engine_id")
        recovery = getattr(self._w, "_recovery", None)
        peer_check = getattr(recovery, "peer_supports_write_recovery", None)
        if not callable(peer_check) or not peer_check(str(engine)):
            return False
        return self.scope(rid) is not None

    def holds_request(self, rid: str) -> bool:
        if not self.enabled:
            return False
        with self.state_lock:
            return rid in self.pending or rid in self.active or rid in self.replay

    def is_stage_fenced_or_blocked(self, rid: str) -> bool:
        with self.state_lock:
            return rid in self.fenced_stage_reqs or rid in self.blocked_reqs

    def stage_gen(self, rid: str) -> int:
        with self.state_lock:
            return self.stage_generation.get(rid, 0)

    def note_started(self, rid: str) -> None:
        with self.state_lock:
            self.started_reqs.add(rid)

    def is_replay_active(self, rid: str) -> bool:
        if not self.enabled:
            return False
        with self.state_lock:
            return rid in self.replay_active

    def note_legacy_reg(self, rid: str) -> None:
        if not self.enabled:
            return
        with self.state_lock:
            self.legacy_regs.add(rid)

    def clear_latest_reg(self, rid: str) -> None:
        if not self.enabled:
            return
        with self.state_lock:
            self.latest_reg.pop(rid, None)

    # --- Source availability & plan recording --- #

    def source_available(self, rid: str, *, allow_pending_tail: bool = False) -> bool:
        w = self._w
        with self.state_lock:
            plans = list(self.generation_plans.get(rid) or ())
            info = self.generation_info.get(rid)
            expected_epoch = str((info or {}).get("epoch") or "")
        if not plans:
            return False
        if self.has_staging_failed_chunk(rid):
            return False
        if expected_epoch:
            for plan in plans:
                plan_epoch = str(plan.registration.get("reg_epoch") or "")
                if plan_epoch and plan_epoch != expected_epoch:
                    return False
        tail_plans = [plan for plan in plans if getattr(plan, "is_last_chunk", False)]
        has_tail = bool(tail_plans)
        if len(tail_plans) > 1:
            return False
        if not has_tail and not allow_pending_tail:
            return False
        if w._is_aborted_req_tombstone(rid):
            return False
        if rid in w._source_draining or rid in w._source_retirement_requested:
            return False
        raw_indices = [
            int(getattr(plan, "prefill_chunk_index", 0) or 0) for plan in plans
        ]
        if len(raw_indices) != len(set(raw_indices)) or any(
            idx < 0 for idx in raw_indices
        ):
            return False
        planned_chunks = set(raw_indices)
        # Recorded chunks must form a contiguous 0..len(plans)-1 prefix whether
        # or not the tail chunk has arrived; a missing earlier chunk (e.g.
        # planned_chunks={1} or {0, 2}) is never complete.
        if planned_chunks != set(range(len(plans))):
            return False
        if (
            has_tail
            and int(getattr(tail_plans[0], "prefill_chunk_index", 0) or 0)
            != len(plans) - 1
        ):
            return False
        with w._chunk_lock:
            live_uncommitted = {
                int(key[1])
                for key in (set(w._chunk_pending) | set(w._chunk_plans))
                if key[0] == rid
            }
            seen_uncommitted = (
                live_uncommitted
                | {
                    int(key[1])
                    for key in (set(w._chunk_expected_layers) | set(w._chunk_current))
                    if key[0] == rid
                }
                | {
                    int(task.chunk_index)
                    for task in w._chunk_deferred
                    if task.request_id == rid
                }
            )
        if any(idx < 0 for idx in seen_uncommitted):
            return False
        if has_tail:
            if not seen_uncommitted.issubset(planned_chunks):
                return False
        else:
            # Reject zombie chunks dropped from _chunk_plans/_chunk_pending
            # that still linger in expected_layers/current/deferred, and
            # require recorded + live uncommitted chunks to form a contiguous
            # 0..N-1 prefix with no middle gap (e.g. {0} + {2}).
            if not (seen_uncommitted - planned_chunks).issubset(live_uncommitted):
                return False
            combined = planned_chunks | live_uncommitted
            if combined != set(range(len(combined))):
                return False
        return True

    @staticmethod
    def _resolve_plan_chunk_index(
        registration_data: dict[str, Any],
        remote_request_id: str,
        existing_plans: list[ChunkPushPlan],
        *,
        chunk_index: int | None = None,
    ) -> int:
        if chunk_index is not None:
            return int(chunk_index)
        raw_idx = registration_data.get("_wr_prefill_chunk_index")
        if raw_idx is not None:
            return int(raw_idx)
        if remote_request_id.startswith(_CHUNK_PROGRESS_PREFIX):
            rest = remote_request_id[len(_CHUNK_PROGRESS_PREFIX) :]
            idx_str, sep, _ = rest.partition(":")
            if sep and idx_str.isdigit():
                return int(idx_str)
        if existing_plans:
            return (
                max(
                    int(getattr(p, "prefill_chunk_index", 0) or 0)
                    for p in existing_plans
                )
                + 1
            )
        return 0

    def record_plan(
        self,
        request_id: str,
        local_block_ids: Any,
        registration_data: dict[str, Any],
        *,
        chunk_index: int | None = None,
    ) -> None:
        if not self.enabled:
            return
        if not isinstance(registration_data, dict) or not registration_data.get(
            "reg_epoch"
        ):
            return
        epoch = str(registration_data.get("reg_epoch") or "")
        generation = int(registration_data.get("write_generation", 0) or 0)
        remote_request_id = str(registration_data.get("request_id") or "")
        grouped = (
            self._w._as_grouped_block_ids(local_block_ids) if generation == 0 else ()
        )
        offsets = registration_data.get("chunk_block_offsets")
        if offsets is None:
            offsets = registration_data.get("_wr_chunk_block_offsets")
        with self.state_lock:
            if request_id in self.replay_active:
                return
            existing_info = self.generation_info.get(request_id)
            if (
                generation == 0
                and isinstance(existing_info, dict)
                and str(existing_info.get("epoch") or "")
                and str(existing_info.get("epoch") or "") != epoch
            ):
                return
            if generation == 0:
                plans = self.generation_plans.setdefault(request_id, [])
                resolved_idx = self._resolve_plan_chunk_index(
                    registration_data,
                    remote_request_id,
                    plans,
                    chunk_index=chunk_index,
                )
                if not any(
                    plan.remote_request_id == remote_request_id
                    or plan.prefill_chunk_index == resolved_idx
                    for plan in plans
                ):
                    plans.append(
                        ChunkPushPlan(
                            request_id=request_id,
                            local_block_ids=[list(group) for group in grouped],
                            decode_engine_id=str(
                                registration_data.get("decode_engine_id") or ""
                            ),
                            remote_request_id=remote_request_id,
                            prefill_tokens=0,
                            layer_start=0,
                            layer_end=0,
                            prefill_chunk_index=resolved_idx,
                            is_last_chunk=not remote_request_id.startswith(
                                _CHUNK_PROGRESS_PREFIX
                            ),
                            block_offsets=tuple(offsets or ()),
                            registration=dict(registration_data),
                            ordered_layers=[],
                            armed_at=0.0,
                        )
                    )
                    plans.sort(key=lambda p: p.prefill_chunk_index)
            self.generation_info.setdefault(
                request_id,
                {
                    "epoch": str(registration_data.get("reg_epoch") or ""),
                    "reg_seq": registration_data.get("reg_seq"),
                    "engine": str(registration_data.get("decode_engine_id") or ""),
                    "remote_request_id": remote_request_id,
                    "generation": generation,
                    "submitted": False,
                    "submit_ambiguous": False,
                    "registration": dict(registration_data),
                },
            )

    def record_registration(self, rid: str, reg_data: dict[str, Any]) -> None:
        if not self.enabled:
            return
        epoch = reg_data.get("reg_epoch")
        if not isinstance(epoch, str) or not epoch:
            return
        w = self._w
        reg_seq = int(reg_data.get("reg_seq") or 0)
        known_no_write = w._known_no_write_rank()
        pending_rid = rid
        is_base_alias = get_base_request_id(rid) == rid
        alias_rid = None
        with self.state_lock:
            if len(self.latest_reg) >= _MAX_ENTRIES and rid not in self.latest_reg:
                self.latest_reg.pop(next(iter(self.latest_reg)))
            self.latest_reg[rid] = (epoch, reg_seq)
            pending = self.done_pending_epoch.pop(rid, None) if known_no_write else None
            if (
                pending is None
                and known_no_write
                and is_base_alias
                and self.done_pending_epoch
            ):
                alias_matches = [
                    cand
                    for cand in self.done_pending_epoch
                    if get_base_request_id(cand) == rid
                ]
                if len(alias_matches) == 1:
                    pending_rid = alias_matches[0]
                    pending = self.done_pending_epoch.pop(pending_rid, None)
                    if (
                        len(self.alias_to_rid) >= _MAX_ENTRIES
                        and rid not in self.alias_to_rid
                    ):
                        self.alias_to_rid.pop(next(iter(self.alias_to_rid)))
                    self.alias_to_rid[rid] = pending_rid
            if known_no_write and is_base_alias:
                alias_rid = self.alias_to_rid.get(rid)
        if pending is not None:
            self.emit_result(pending_rid, epoch, reg_seq, bool(pending))
        elif known_no_write and int(reg_data.get("write_generation", 0) or 0) > 0:
            emit_rid = alias_rid or rid
            if emit_rid == rid and is_base_alias:
                decode_eid = reg_data.get("decode_engine_id")
                with w._chunk_lock:
                    candidates = w._producer_peer_index.match_all(rid)
                    matched = [
                        cand
                        for cand in candidates
                        if not decode_eid or w._producer_peers.get(cand) == decode_eid
                    ]
                if len(matched) == 1:
                    emit_rid = matched[0]
            self.emit_result(emit_rid, epoch, reg_seq, True)

    def emit_result(self, rid: str, epoch: str, reg_seq: int, success: bool) -> None:
        rank = int(getattr(self._w, "_worker_global_rank", 0) or 0)
        self.results.put((rid, epoch, reg_seq, rank, bool(success)))

    def track_result(self, rid: str, success: bool) -> bool:
        if not self.enabled:
            return False
        w = self._w
        base_rid = get_base_request_id(rid)
        with self.state_lock:
            raw_info = self.generation_info.get(rid)
            info = dict(raw_info) if isinstance(raw_info, dict) else None
            latest = self.latest_reg.get(rid)
            if latest is None and base_rid != rid:
                latest = self.latest_reg.get(base_rid)
            if base_rid != rid and (latest is not None or w._known_no_write_rank()):
                if (
                    len(self.alias_to_rid) >= _MAX_ENTRIES
                    and base_rid not in self.alias_to_rid
                ):
                    self.alias_to_rid.pop(next(iter(self.alias_to_rid)))
                self.alias_to_rid[base_rid] = rid
        if info is not None:
            epoch = str(info.get("epoch") or "")
            reg_seq = int(info.get("reg_seq") or 0)
            if epoch:
                self.emit_result(rid, epoch, reg_seq, success)
                return True
        if latest is not None:
            self.emit_result(rid, latest[0], int(latest[1]), success)
            return True
        if (
            w._known_no_write_rank()
            and int(getattr(getattr(w, "_recovery", None), "limit", 0) or 0) > 0
        ):
            with self.state_lock:
                legacy = rid in self.legacy_regs
                if not legacy:
                    self.done_pending_epoch[rid] = bool(success)
            if not legacy:
                return True
        return False

    # --- Handle submission, unproven tracking & drain proof --- #

    def note_submit(self, request_id: str, handle: Any) -> None:
        if not self.enabled:
            return
        with self.state_lock:
            info = self.generation_info.get(request_id)
            if info is None:
                return
            info["submitted"] = True
            self.started_reqs.add(request_id)
            self.any_write_submitted.add(request_id)
            if handle is not None:
                self.handle_owner[id(handle)] = (handle, request_id, info["epoch"])

    def unproven_window(self) -> float:
        w = self._w
        return max(
            float(getattr(w, "_kv_lease_duration_cfg", 0) or 0),
            float(getattr(w, "_max_lease_duration", 0) or 0),
            float(getattr(w, "_push_registration_timeout", 480.0) or 480.0),
            480.0,
        )

    def mark_unproven(self, rid: str, epoch: str) -> None:
        key = (str(rid), str(epoch or ""))
        now = time.perf_counter()
        window = self.unproven_window()
        with self.failed_epochs_lock:
            for stale, exp in list(self.unproven_expiry.items()):
                if exp <= now:
                    self.unproven.discard(stale)
                    self.unproven_expiry.pop(stale, None)
            self.unproven.add(key)
            self.unproven_expiry[key] = now + window
            prev_until = self.unproven_overflow_until
            overflow_until = prev_until
            while len(self.unproven) > _MAX_ENTRIES and self.unproven_expiry:
                stale = min(self.unproven_expiry, key=self.unproven_expiry.get)  # type: ignore[arg-type]
                stale_exp = float(self.unproven_expiry.pop(stale, 0.0) or 0.0)
                self.unproven.discard(stale)
                if stale_exp > now and stale_exp > overflow_until:
                    overflow_until = stale_exp
            if overflow_until > prev_until:
                self.unproven_overflow_until = overflow_until
                if prev_until <= now:
                    logger.error(
                        "WRITE recovery unproven table overflow (cap=%d); "
                        "failing closed on drain/terminated proofs for %.1fs",
                        _MAX_ENTRIES,
                        max(0.0, overflow_until - now),
                    )

    def is_unproven(
        self, rid: str, epoch: str | None = None, *, any_epoch: bool = False
    ) -> bool:
        now = time.perf_counter()
        with self.failed_epochs_lock:
            if (
                self.staging_drain_unconfirmed_overflow
                or rid in self.staging_drain_unconfirmed
            ):
                return True
            if now < self.unproven_overflow_until:
                return True
            if any_epoch:
                found = False
                for key in list(self.unproven):
                    if key[0] != rid:
                        continue
                    exp = self.unproven_expiry.get(key)
                    if exp is not None and exp <= now:
                        self.unproven.discard(key)
                        self.unproven_expiry.pop(key, None)
                        continue
                    found = True
                return found
            target = (str(rid), str(epoch or ""))
            if target not in self.unproven:
                return False
            exp = self.unproven_expiry.get(target)
            if exp is not None and exp <= now:
                self.unproven.discard(target)
                self.unproven_expiry.pop(target, None)
                return False
            return True

    def note_unproven(self, request_id: str, handle: Any = None) -> None:
        if not self.enabled:
            return
        with self.state_lock:
            info = self.generation_info.get(request_id)
            if info is None:
                return
            info["submit_ambiguous"] = True
            epoch = info["epoch"]
            if handle is not None:
                self.handle_owner.setdefault(id(handle), (handle, request_id, epoch))
        self.mark_unproven(request_id, epoch)

    def note_handle_terminal(self, handle: Any, proven: bool) -> None:
        if not self.enabled:
            return
        with self.state_lock:
            owner = self.handle_owner.get(id(handle))
            if owner is None:
                return
            _, rid, epoch = owner
            if proven:
                self.proven_handles.add(id(handle))
        if not proven:
            self.mark_unproven(rid, epoch)

    def mark_staging_drain_unconfirmed(self, req_id: str, reason: str = "") -> None:
        """Sticky per-request isolation when Host-Staging GPU drain cannot be proven.

        Called on the stager thread strictly before ``_dec_stage_active`` so
        there is no window where ``stage_active == 0`` and ``safe == True``.
        Not cleared by ``clear_request`` or ``reset_store_recovery``: source
        GPU blocks stay isolated until confirmed safe or process exit.
        """
        if not isinstance(req_id, str) or not req_id:
            return
        reason_str = str(reason or "staging_drain_unconfirmed")
        with self.failed_epochs_lock:
            if (
                len(self.staging_drain_unconfirmed) >= _MAX_ENTRIES
                and req_id not in self.staging_drain_unconfirmed
            ):
                if not self.staging_drain_unconfirmed_overflow:
                    logger.error(
                        "Host wire staging drain-unconfirmed table overflow "
                        "(cap=%d); failing closed on staging safety proofs",
                        _MAX_ENTRIES,
                    )
                self.staging_drain_unconfirmed_overflow = True
            else:
                self.staging_drain_unconfirmed[req_id] = reason_str
        with self.state_lock:
            info = self.generation_info.get(req_id)
            epoch = str((info or {}).get("epoch") or "")
        self.mark_unproven(req_id, epoch)
        logger.error(
            "Host wire staging drain unconfirmed req_id=%s reason=%s; "
            "isolating source blocks from reuse",
            req_id,
            reason_str,
        )

    def is_staging_drain_unconfirmed(self, req_id: str) -> bool:
        with self.failed_epochs_lock:
            return (
                self.staging_drain_unconfirmed_overflow
                or req_id in self.staging_drain_unconfirmed
            )

    def mark_staging_chunk_failed(
        self,
        req_id: str,
        chunk_index: int,
        reason: str = "",
        *,
        stage_gen: int | None = None,
    ) -> None:
        """Record a failed Host-Staging chunk for WRITE recovery completeness.

        Distinct from ``staging_drain_unconfirmed``: even when GPU streams
        drained cleanly (so source blocks do not need permanent isolation), the
        failed chunk never produced a writer task and its ghost plan must not
        be treated as available for Gen 1 retry or tail-chunk submission.
        Called strictly before ``_dec_stage_active``; uses leaf locks only.
        """
        if not self.enabled or not isinstance(req_id, str) or not req_id:
            return
        cur_gen = self.stage_gen(req_id) if stage_gen is None else int(stage_gen)
        idx = int(chunk_index)
        reason_str = str(reason or "staging_failed")
        with self.failed_epochs_lock:
            if (
                len(self.staging_failed_chunks) >= _MAX_ENTRIES
                and req_id not in self.staging_failed_chunks
            ):
                self.staging_failed_chunks.pop(next(iter(self.staging_failed_chunks)))
            bucket = self.staging_failed_chunks.setdefault(req_id, {})
            bucket[(cur_gen, idx)] = reason_str
        logger.warning(
            "Host wire staging chunk failed req_id=%s chunk_index=%d "
            "stage_gen=%d reason=%s; blocking WRITE recovery for this attempt",
            req_id,
            idx,
            cur_gen,
            reason_str,
        )

    def has_staging_failed_chunk(
        self,
        req_id: str,
        *,
        stage_gen: int | None = None,
        up_to_chunk: int | None = None,
    ) -> bool:
        if not self.enabled or not isinstance(req_id, str) or not req_id:
            return False
        cur_gen = self.stage_gen(req_id) if stage_gen is None else int(stage_gen)
        with self.failed_epochs_lock:
            bucket = self.staging_failed_chunks.get(req_id)
            if not bucket:
                return False
            for gen, idx in bucket:
                if gen != cur_gen:
                    continue
                if up_to_chunk is None or idx <= up_to_chunk:
                    return True
            return False

    def note_chunk_submitted(
        self,
        req_id: str,
        registration_data: dict[str, Any],
        *,
        chunk_index: int | None = None,
    ) -> None:
        if not self.enabled or not isinstance(registration_data, dict):
            return
        epoch = str(registration_data.get("reg_epoch") or "")
        if not epoch:
            return
        remote_request_id = str(registration_data.get("request_id") or "")
        with self.state_lock:
            resolved_idx = self._resolve_plan_chunk_index(
                registration_data,
                remote_request_id,
                [],
                chunk_index=chunk_index,
            )
            key = (req_id, epoch)
            if (
                len(self.epoch_submitted_chunks) >= _MAX_ENTRIES
                and key not in self.epoch_submitted_chunks
            ):
                self.epoch_submitted_chunks.pop(next(iter(self.epoch_submitted_chunks)))
            self.epoch_submitted_chunks.setdefault(key, set()).add(resolved_idx)

    def tail_chunk_submission_gate(
        self,
        rid: str,
        tail_chunk_index: int,
        registration_data: dict[str, Any],
    ) -> str:
        """Verify all earlier chunks 0..tail-1 are accounted for in this epoch.

        Returns ``"ready"`` when safe to submit the tail chunk, ``"defer"``
        when earlier chunks are still legitimately pending/in-staging, or
        ``"unavailable"`` when an earlier chunk failed staging or disappeared.
        """
        if not self.enabled or tail_chunk_index <= 0:
            return "ready"
        if self.is_staging_drain_unconfirmed(rid) or self.has_staging_failed_chunk(
            rid, up_to_chunk=tail_chunk_index
        ):
            return "unavailable"
        epoch = (
            str(registration_data.get("reg_epoch") or "")
            if isinstance(registration_data, dict)
            else ""
        )
        if not epoch:
            return "ready"
        with self.state_lock:
            if (
                rid in self.pending
                or rid in self.retry_drain
                or rid in self.replay_active
            ):
                return "defer"
            submitted = set(self.epoch_submitted_chunks.get((rid, epoch), ()))
            replay_chunks = {
                int(getattr(plan, "prefill_chunk_index", 0) or 0)
                for plan in (self.replay.get(rid) or ())
                if str(plan.registration.get("reg_epoch") or "") == epoch
            }
        missing = [idx for idx in range(tail_chunk_index) if idx not in submitted]
        if not missing:
            return "ready"
        w = self._w
        with w._chunk_lock:
            live_keys = {
                int(key[1])
                for key in (set(w._chunk_pending) | set(w._chunk_plans))
                if key[0] == rid
            }
        still_runnable = live_keys | replay_chunks
        # Any missing earlier chunk that is no longer in pending/plans/replay
        # cannot be delivered in this epoch -> fail closed instead of sending
        # tail OK.
        if any(idx not in still_runnable for idx in missing):
            return "unavailable"
        return "defer"

    def abort_incomplete_tail_chunk(
        self, rid: str, registration_data: dict[str, Any]
    ) -> None:
        """Fail closed when tail chunk cannot submit due to missing/failed earlier chunk."""
        reason = WriteFailureReason.SOURCE_KV_UNAVAILABLE
        epoch = (
            str(registration_data.get("reg_epoch") or "")
            if isinstance(registration_data, dict)
            else ""
        )
        with self.state_lock:
            raw_info = self.generation_info.get(rid)
            info = dict(raw_info) if isinstance(raw_info, dict) else {}
        if not info or (epoch and str(info.get("epoch") or "") != epoch):
            info = {
                "epoch": epoch,
                "reg_seq": registration_data.get("reg_seq")
                if isinstance(registration_data, dict)
                else None,
                "engine": str((registration_data or {}).get("decode_engine_id") or ""),
                "remote_request_id": str(
                    (registration_data or {}).get("request_id") or rid
                ),
                "generation": int(
                    (registration_data or {}).get("write_generation", 0) or 0
                ),
                "registration": dict(registration_data or {}),
            }
        logger.warning(
            "Rejecting tail chunk submission req_id=%s epoch=%s generation=%s "
            "reason=%s (missing or staging-failed earlier chunk)",
            rid,
            info.get("epoch"),
            info.get("generation"),
            reason.value,
        )
        self.report_failure(rid, info, reason)
        self._emit_typed_error(rid, info, None, reason)
        self.finalize_local_failure(rid)

    def handle_drain_proven(self, rid: str, epoch: str) -> bool:
        if self.is_staging_drain_unconfirmed(rid):
            return False
        if self.is_unproven(rid, epoch):
            return False
        with self._w._sending_transfers_lock:
            if self._w._sending_transfers.get(rid):
                return False
        with self.state_lock:
            for key, owner in self.handle_owner.items():
                if owner[1:] == (rid, epoch) and key not in self.proven_handles:
                    return False
        return True

    # --- Failed epoch fencing & drain evidence --- #

    def record_fenced_epoch(self, rid: str, epoch: str) -> None:
        if not rid or not epoch:
            return
        with self.failed_epochs_lock:
            key = (str(rid), str(epoch))
            self.fenced_epochs.pop(key, None)
            self.fenced_epochs[key] = time.perf_counter()
            while len(self.fenced_epochs) > _MAX_ENTRIES:
                self.fenced_epochs.pop(next(iter(self.fenced_epochs)))

    def is_fenced_epoch(self, rid: str, epoch: str) -> bool:
        with self.failed_epochs_lock:
            return (str(rid), str(epoch)) in self.fenced_epochs

    def fence_failed_request(self, rid: str, epoch: str) -> None:
        """Fence this rank so a probed request cannot arm or submit later."""
        if not isinstance(rid, str) or not rid:
            return
        w = self._w
        already_fenced = bool(epoch and self.is_fenced_epoch(rid, epoch))
        base_rid = get_base_request_id(rid)
        with w._chunk_lock:
            w._stop_producer_locked(rid)
            pending_regs = w._pending_d_registrations
            stale_keys: list[str] = []
            for key, reg in pending_regs.items():
                if key == rid or (
                    isinstance(reg, dict)
                    and (
                        reg.get("request_id") == rid
                        or reg.get("producer_request_id") == rid
                    )
                ):
                    stale_keys.append(key)
                    continue
                if base_rid != rid and isinstance(reg, dict):
                    hint = reg.get("producer_request_id")
                    if key == base_rid or hint == base_rid:
                        reg_epoch = str(
                            reg.get("reg_epoch") or reg.get("allocation_epoch") or ""
                        )
                        if epoch and reg_epoch:
                            if reg_epoch == epoch:
                                stale_keys.append(key)
                        else:
                            decode_eid = reg.get("decode_engine_id")
                            other_live = {
                                cand
                                for cand in (
                                    (
                                        w._producer_peer_index.match_all(base_rid)
                                        - w._stopped_producers.keys()
                                    )
                                    | w._chunk_live_index.match_all(base_rid)
                                    | w._finished_blocks_index.match_all(base_rid)
                                )
                                if cand != rid
                                and (
                                    not decode_eid
                                    or w._producer_peers.get(cand) == decode_eid
                                )
                            }
                            if not other_live:
                                stale_keys.append(key)
            for key in stale_keys:
                pending_regs.pop(key, None)
                w._pending_reg_index.discard(key)
                w._forget_pending_reg_received_at(key)
            armed_map = getattr(w, "_chunk_armed_at", None)
            plan_keys = [
                key
                for key in (
                    set(w._chunk_pending)
                    | set(w._chunk_plans)
                    | set(w._chunk_expected_layers)
                )
                if key[0] == rid
            ]
            for plan_key in plan_keys:
                if w._chunk_pending.pop(plan_key, None) is not None:
                    w._chunk_dec_pending_locked(rid)
                if w._chunk_plans.pop(plan_key, None) is not None:
                    w._chunk_dec_live_locked(rid)
                w._chunk_expected_layers.pop(plan_key, None)
                w._chunk_meta.pop(plan_key, None)
                if isinstance(armed_map, dict):
                    armed_map.pop(plan_key, None)
            w._chunk_current = {key for key in w._chunk_current if key[0] != rid}
            w._chunk_registrations.pop(rid, None)
            w._forget_chunk_reg_received_at(rid)
            w._chunk_deferred = [
                task for task in w._chunk_deferred if task.request_id != rid
            ]
            with w._sending_transfers_lock:
                w._send_failures.discard(rid)
                failed_epochs = getattr(w, "_failed_send_epochs", None)
                if isinstance(failed_epochs, dict):
                    failed_epochs.pop(rid, None)
                w._unmark_chunk_open_locked(rid)
            # Clear recovery-holding state so sibling P ranks never stay
            # permanently unproven due to stale _wr_active/_wr_pending/_wr_replay.
            with self.state_lock:
                self.blocked_reqs.add(rid)
                self.active.discard(rid)
                self.pending.pop(rid, None)
                self.replay.pop(rid, None)
                self.replay_active.discard(rid)
        if epoch:
            self.record_fenced_epoch(rid, epoch)
        if not already_fenced:
            rank = int(getattr(w, "_worker_global_rank", 0) or 0)
            logger.info(
                "WRITE recovery fence request req_id=%s write_epoch=%s rank=%s",
                rid,
                epoch,
                rank,
            )

    def mark_failed_epoch_converged(self, rid: str, epoch: str) -> None:
        with self.failed_epochs_lock:
            entry = self.failed_epochs.get(rid)
            if isinstance(entry, dict) and str(entry.get("epoch") or "") == str(
                epoch or ""
            ):
                entry.setdefault("converged_at", time.perf_counter())

    def note_failed_epoch(self, rid: str, epoch: str, reason: str) -> None:
        if not isinstance(rid, str) or not rid:
            return
        epoch = str(epoch or "")
        if not self._w._is_consumer_role:
            self.fence_failed_request(rid, epoch)
        with self.failed_epochs_lock:
            if (
                len(self.failed_epochs) >= _MAX_ENTRIES
                and rid not in self.failed_epochs
            ):
                self.failed_epochs.pop(next(iter(self.failed_epochs)))
            self.failed_epochs[rid] = {
                "epoch": epoch,
                "reason": str(reason or ""),
                "rank": int(getattr(self._w, "_worker_global_rank", 0) or 0),
                "expires": time.perf_counter() + self.unproven_window(),
            }

    def report_failure(self, rid: str, info: dict[str, Any], reason: Any) -> None:
        reason_value = (
            reason.value if isinstance(reason, WriteFailureReason) else str(reason)
        )
        self.note_failed_epoch(rid, str(info.get("epoch") or ""), reason_value)

    def probe_failed_epoch(self, rid: str, epoch: str) -> None:
        if not isinstance(rid, str) or not rid:
            return
        epoch = str(epoch or "")
        if not epoch:
            return
        if not self._w._is_consumer_role:
            self.fence_failed_request(rid, epoch)
        else:
            recovery = getattr(self._w, "_recovery", None)
            fence_fn = getattr(recovery, "fence_unpublished", None)
            if callable(fence_fn):
                fence_fn(rid, epoch)
        with self.failed_epochs_lock:
            existing = self.failed_epochs.get(rid)
            if existing is None:
                if len(self.failed_epochs) >= _MAX_ENTRIES:
                    self.failed_epochs.pop(next(iter(self.failed_epochs)))
                self.failed_epochs[rid] = {
                    "epoch": epoch,
                    "reason": "",
                    "rank": int(getattr(self._w, "_worker_global_rank", 0) or 0),
                    "expires": time.perf_counter() + self.unproven_window(),
                }
                return
            if isinstance(existing, dict):
                if str(existing.get("epoch") or "") != epoch:
                    existing["reason"] = ""
                existing["epoch"] = epoch
                existing["expires"] = time.perf_counter() + self.unproven_window()
                existing.pop("converged_at", None)

    def failed_epochs_snapshot(self) -> list[tuple[str, str, str]]:
        if not self.failed_epochs:
            return []
        with self.failed_epochs_lock:
            now = time.perf_counter()
            for rid in list(self.failed_epochs):
                entry = self.failed_epochs[rid]
                if not isinstance(entry, dict):
                    continue
                if entry.get("converged_at") is not None:
                    self.failed_epochs.pop(rid, None)
                    continue
                expires = entry.get("expires")
                if isinstance(expires, (int, float)) and expires <= now:
                    self.failed_epochs.pop(rid, None)
            return [
                (
                    rid,
                    str(entry.get("epoch") or ""),
                    str(entry.get("reason") or ""),
                )
                for rid, entry in self.failed_epochs.items()
                if isinstance(entry, dict)
            ]

    def failed_epoch_state(self, rid: str, epoch: str) -> str:
        """Per-rank local proof state: ``terminated`` / ``isolated`` / ``unproven``."""
        raw = self.failed_epoch_drain_evidence(rid, epoch)
        return "unproven" if raw == "unproven_terminal" else raw

    def failed_epoch_drain_evidence(self, rid: str, epoch: str) -> str:
        """Return drain evidence distinguishing permanent ``unproven_terminal``."""
        epoch = str(epoch or "")
        if not epoch:
            return "unproven"
        w = self._w
        if w._is_consumer_role:
            recovery = getattr(w, "_recovery", None)
            checker = getattr(recovery, "write_drain_state", None)
            if callable(checker):
                state = str(checker(rid, epoch))
                if state in ("terminated", "isolated"):
                    self.mark_failed_epoch_converged(rid, epoch)
                    return state
                is_term = getattr(recovery, "is_drain_unproven_terminal", None)
                if callable(is_term) and is_term(rid, epoch):
                    self.mark_failed_epoch_converged(rid, epoch)
                    return "unproven_terminal"
                return state
            return "unproven"
        if self.is_unproven(rid, epoch, any_epoch=True):
            return "unproven_terminal"
        if not self.handle_drain_proven(rid, epoch):
            with w._sending_transfers_lock:
                still_inflight = bool(w._sending_transfers.get(rid))
            return "unproven" if still_inflight else "unproven_terminal"
        if not self.is_fenced_epoch(rid, epoch):
            return "unproven"
        with self.state_lock:
            has_unproven_handle = any(
                owner[1] == rid and key not in self.proven_handles
                for key, owner in self.handle_owner.items()
            )
            info = self.generation_info.get(rid)
            current_epoch = str((info or {}).get("epoch") or "")
        if has_unproven_handle:
            with w._sending_transfers_lock:
                still_inflight = bool(w._sending_transfers.get(rid))
            return "unproven" if still_inflight else "unproven_terminal"
        if current_epoch and current_epoch != epoch:
            return "unproven"
        state = self.request_staging_safe_state(rid)
        if state["unproven"]:
            return "unproven_terminal"
        if not state["safe"]:
            return "unproven"
        self.mark_failed_epoch_converged(rid, epoch)
        return "terminated"

    # --- Router authorization & decision application --- #

    @staticmethod
    def call_authorize(
        authorizer: Any, scope: Any, failure: WriteFailure
    ) -> PermitDecision:
        if authorizer is None:
            return PermitDecision.DENY
        try:
            decision = authorizer.authorize(scope, failure)
        except Exception:
            return PermitDecision.DENY
        if isinstance(decision, PermitDecision):
            return decision
        if isinstance(decision, bool):
            return PermitDecision.GRANT_RETRY if decision else PermitDecision.DENY
        try:
            return PermitDecision(str(decision))
        except ValueError:
            return PermitDecision.DENY

    def _get_executor(self, authorizer: Any) -> ThreadPoolExecutor | None:
        if not self.enabled:
            return None
        if self.executor is not None:
            return self.executor
        if isinstance(authorizer, RouterRecoveryAuthorizer):
            self.executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="nixl-write-recovery"
            )
        return self.executor

    def _emit_typed_error(
        self, rid: str, info: dict[str, Any], target: Any, reason: Any
    ) -> None:
        w = self._w
        if target is not None:
            engine, remote_req, rkeys = target
        else:
            engine = str(info.get("engine") or "")
            remote_req = str(info.get("remote_request_id") or rid)
            rkeys = sorted(w._remote_agents.get(engine, ()))
        for rkey in rkeys:
            w._emit_registration_error(
                rid,
                remote_req,
                engine,
                rkey,
                reason=reason,
                epoch=info.get("epoch"),
            )

    def _authorize(
        self, rid: str, info: dict[str, Any], reason: WriteFailureReason, target: Any
    ) -> None:
        scope = self.scope(rid)
        failure = WriteFailure(
            reason=reason,
            request_id=rid,
            epoch=str(info.get("epoch") or ""),
            rank=int(getattr(self._w, "_worker_global_rank", 0) or 0),
        )
        if scope is None:
            self.apply_decision(rid, info, reason, target, PermitDecision.DENY)
            return
        authorizer = self.get_authorizer()
        executor = self._get_executor(authorizer)
        if authorizer is None or executor is None:
            decision = self.call_authorize(authorizer, scope, failure)
            self.apply_decision(rid, info, reason, target, decision)
            return
        try:
            fut = executor.submit(self.call_authorize, authorizer, scope, failure)
        except RuntimeError:
            self.apply_decision(rid, info, reason, target, PermitDecision.DENY)
            return

        def _on_decision(f: Any) -> None:
            try:
                decision = (
                    f.result()
                    if not f.cancelled() and f.exception() is None
                    else PermitDecision.DENY
                )
            except Exception:
                decision = PermitDecision.DENY
            self.inbox.put((rid, info, reason, target, decision))
            wake = getattr(self._w, "_push_writer_wake", None)
            if wake is not None:
                wake.set()

        fut.add_done_callback(_on_decision)

    def apply_decision(
        self,
        rid: str,
        info: dict[str, Any],
        reason: Any,
        target: Any,
        decision: PermitDecision,
    ) -> None:
        w = self._w
        epoch = str(info.get("epoch") or "")
        rank = int(getattr(w, "_worker_global_rank", 0) or 0)
        reason_value = (
            reason.value if isinstance(reason, WriteFailureReason) else str(reason)
        )
        decision_value = (
            decision.value if isinstance(decision, PermitDecision) else str(decision)
        )
        with self.state_lock:
            current = self.generation_info.get(rid)
            same_epoch = current is not None and current.get("epoch") == info.get(
                "epoch"
            )
            self.pending.pop(rid, None)
            if same_epoch and (
                decision is PermitDecision.GRANT_RETRY
                and reason is WriteFailureReason.WRITE_FAILED
            ):
                self.active.add(rid)
                self.retry_used.add(rid)
                granted = True
            else:
                granted = False
        if not same_epoch:
            logger.info(
                "WRITE recovery decision req_id=%s epoch=%s rank=%s reason=%s "
                "decision=%s emitted_status=%s",
                rid,
                epoch,
                rank,
                reason_value,
                decision_value,
                "",
            )
            return
        if granted:
            self._emit_typed_error(rid, info, target, WRITE_RETRY_STATUS)
            logger.info(
                "WRITE recovery decision req_id=%s epoch=%s rank=%s reason=%s "
                "decision=%s emitted_status=%s",
                rid,
                epoch,
                rank,
                reason_value,
                decision_value,
                WRITE_RETRY_STATUS,
            )
            return
        if decision is PermitDecision.RERUN_PREFILL:
            final = (
                reason
                if reason is not WriteFailureReason.WRITE_FAILED
                else WriteFailureReason.SOURCE_KV_UNAVAILABLE
            )
        else:
            final = (
                reason
                if reason is not WriteFailureReason.WRITE_FAILED
                else WriteFailureReason.BUDGET_DENIED
            )
        self.report_failure(rid, info, final)
        self._emit_typed_error(rid, info, target, final)
        emitted_status = typed_error_status(final)
        log_fn = (
            logger.info if decision is PermitDecision.RERUN_PREFILL else logger.warning
        )
        log_fn(
            "WRITE recovery decision req_id=%s epoch=%s rank=%s reason=%s "
            "decision=%s emitted_status=%s",
            rid,
            epoch,
            rank,
            reason_value,
            decision_value,
            emitted_status,
        )
        with self.state_lock:
            self.active.discard(rid)
            was_suppressed = rid in self.suppressed_report
        if was_suppressed:
            with w._sending_transfers_lock:
                inflight = bool(w._sending_transfers.get(rid))
            if not inflight:
                with self.state_lock:
                    self.suppressed_report.discard(rid)
                w._report_source_write(rid, True)

    def drain_inbox(self) -> None:
        if not self.enabled:
            return
        while True:
            try:
                rid, info, reason, target, decision = self.inbox.get_nowait()
            except queue.Empty:
                break
            self.apply_decision(rid, info, reason, target, decision)

    def handle_write_failure(self, rid: str, target: Any) -> bool:
        if not self.enabled:
            return False
        w = self._w
        with self.state_lock:
            raw_info = self.generation_info.get(rid)
            info = dict(raw_info) if isinstance(raw_info, dict) else None
            already_used = rid in self.retry_used
            already_pending = rid in self.pending or rid in self.active
        if info is None or not (info.get("submitted") or info.get("submit_ambiguous")):
            return False
        scope = self.scope(rid)
        logical_id = scope.logical_request_id if scope is not None else ""
        attempt_id = scope.route_attempt_id if scope is not None else ""
        rank = int(getattr(w, "_worker_global_rank", 0) or 0)
        generation = int(info.get("generation", 0) or 0)
        epoch = str(info.get("epoch") or "")

        def _log_failure(reason: Any, decision: str) -> None:
            logger.warning(
                "WRITE recovery failure req_id=%s logical_request_id=%s "
                "route_attempt_id=%s epoch=%s generation=%s rank=%s "
                "reason=%s decision=%s",
                rid,
                logical_id,
                attempt_id,
                epoch,
                generation,
                rank,
                reason.value if isinstance(reason, WriteFailureReason) else str(reason),
                decision,
            )

        if already_used or generation > 0:
            reason = (
                WriteFailureReason.DRAIN_UNPROVEN
                if self.is_unproven(rid, info["epoch"])
                else WriteFailureReason.WRITE_FAILED
            )
            _log_failure(reason, "fail_no_more_retry")
            self.report_failure(rid, info, reason)
            self._emit_typed_error(rid, info, target, reason)
            self.finalize_local_failure(rid)
            return True
        if already_pending:
            _log_failure(WriteFailureReason.WRITE_FAILED, "already_pending")
            return True
        reg = info.get("registration") or {}
        if not self.capable(rid, reg):
            _log_failure(WriteFailureReason.RELIABLE_UNSUPPORTED, "not_capable")
            return False
        if not self.source_available(rid):
            reason = WriteFailureReason.SOURCE_KV_UNAVAILABLE
        elif self.is_unproven(rid, info["epoch"]):
            reason = WriteFailureReason.DRAIN_UNPROVEN
        else:
            reason = WriteFailureReason.WRITE_FAILED
        if reason is not WriteFailureReason.WRITE_FAILED:
            _log_failure(reason, "fail_local")
            self.report_failure(rid, info, reason)
            self._emit_typed_error(rid, info, target, reason)
            self.finalize_local_failure(rid)
            return True
        _log_failure(reason, "authorize")
        with self.state_lock:
            self.pending[rid] = {"info": info, "reason": reason, "target": target}
        self._authorize(rid, info, reason, target)
        return True

    # --- Generation retirement, replay & retry drain --- #

    def _old_generation_retired(self, info: dict[str, Any], old_epoch: str) -> bool:
        old_reg = info.get("registration") or {}
        if not old_reg:
            return False
        return registration_key(old_reg) in self._w._retired_regs

    def retire_producer_locked(self, rid: str, old_epoch: str) -> None:
        w = self._w
        current = w._producer_regs.get(rid)
        if current is None:
            return
        key = registration_key(current)
        if key[2] is not None and old_epoch and key[2] != old_epoch:
            return
        w._producer_regs.pop(rid, None)
        w._producer_ids.pop(key, None)
        w._retired_regs[key] = time.perf_counter()
        w._retired_regs.move_to_end(key)
        w._drop_pending_registration_locked(current)

    def finalize_local_failure(self, rid: str) -> None:
        w = self._w
        with self.state_lock:
            self.active.discard(rid)
            self.pending.pop(rid, None)
            info = self.generation_info.pop(rid, None) or {}
            epoch = str(info.get("epoch") or "")
            self.replay.pop(rid, None)
            self.replay_active.discard(rid)
            self.generation_plans.pop(rid, None)
            self.latest_reg.pop(rid, None)
            for key in [k for k in self.epoch_submitted_chunks if k[0] == rid]:
                self.epoch_submitted_chunks.pop(key, None)
            self.blocked_reqs.add(rid)
            self.suppressed_report.discard(rid)
        if epoch and not w._is_consumer_role:
            self.record_fenced_epoch(rid, epoch)
        with w._chunk_lock:
            w._stop_producer_locked(rid)
            with w._sending_transfers_lock:
                w._send_failures.discard(rid)
                failed_epochs = getattr(w, "_failed_send_epochs", None)
                if isinstance(failed_epochs, dict):
                    failed_epochs.pop(rid, None)
                w._unmark_chunk_open_locked(rid)
                has_inflight = bool(w._sending_transfers.get(rid))
        if not has_inflight:
            w._report_source_write(rid, True)

    def progress_replay(self, rid: str | None = None) -> None:
        if not self.enabled:
            return
        w = self._w
        with self.state_lock:
            if not self.replay:
                return
            rids = [rid] if rid is not None else list(self.replay)
        for req_id in rids:
            while True:
                with self.state_lock:
                    plans = self.replay.get(req_id)
                    if not plans:
                        self.replay.pop(req_id, None)
                        self.replay_active.discard(req_id)
                        break
                    plan = plans[0]
                if plan.is_last_chunk and plan.prefill_chunk_index > 0:
                    with w._sending_transfers_lock:
                        earlier = bool(w._sending_transfers.get(req_id))
                    if earlier:
                        break
                with self.state_lock:
                    plans = self.replay.get(req_id)
                    if not plans or plans[0] is not plan:
                        if not plans:
                            self.replay.pop(req_id, None)
                            self.replay_active.discard(req_id)
                        break
                    plans.pop(0)
                try:
                    w._do_start_push_kv(req_id, plan.local_block_ids, plan.registration)
                except Exception:
                    logger.exception("write recovery replay failed req=%s", req_id)
                    with self.state_lock:
                        self.replay.pop(req_id, None)
                        self.replay_active.discard(req_id)
                    self.finalize_local_failure(req_id)
                    break
                with w._sending_transfers_lock:
                    checker = getattr(
                        w, "_is_current_generation_send_failed_locked", None
                    )
                    replay_failed = (
                        bool(checker(req_id, plan.registration.get("reg_epoch")))
                        if callable(checker)
                        else req_id in w._send_failures
                    )
                if not replay_failed:
                    self.note_chunk_submitted(
                        req_id,
                        plan.registration,
                        chunk_index=plan.prefill_chunk_index,
                    )
                if plan.is_last_chunk:
                    with w._sending_transfers_lock:
                        w._unmark_chunk_open_locked(req_id)
            with self.state_lock:
                if not self.replay.get(req_id):
                    self.replay.pop(req_id, None)
                    self.replay_active.discard(req_id)

    @staticmethod
    def _slice_remote_groups_for_replay(
        plan: ChunkPushPlan, remote_groups: tuple[tuple[int, ...], ...]
    ) -> tuple[tuple[int, ...], ...] | None:
        """Apply presliced chunk offsets to a new generation's remote blocks."""
        if len(remote_groups) < len(plan.local_block_ids):
            return None
        sliced: list[tuple[int, ...]] = []
        for group_idx, local_group in enumerate(plan.local_block_ids):
            offset = (
                plan.block_offsets[group_idx]
                if group_idx < len(plan.block_offsets)
                else 0
            )
            if offset < 0:
                return None
            remote_group = (
                remote_groups[group_idx] if group_idx < len(remote_groups) else ()
            )
            selected = remote_group[offset : offset + len(local_group)]
            if len(selected) != len(local_group):
                return None
            sliced.append(selected)
        return tuple(sliced)

    def handle_new_generation(
        self, rid: str, reg_data: dict[str, Any], recovery: Any
    ) -> bool:
        if not self.enabled:
            return False
        if int(reg_data.get("write_generation", 0) or 0) <= 0:
            return False
        w = self._w
        new_epoch = str(reg_data.get("reg_epoch") or "")
        with self.state_lock:
            info = self.generation_info.get(rid)
            if info is None and new_epoch and get_base_request_id(rid) == rid:
                decode_eid = reg_data.get("decode_engine_id")
                matches = [
                    cand
                    for cand, cand_info in self.generation_info.items()
                    if isinstance(cand_info, dict)
                    and get_base_request_id(cand) == rid
                    and (not decode_eid or cand_info.get("engine") == decode_eid)
                ]
                if len(matches) == 1:
                    rid = matches[0]
                    info = self.generation_info.get(rid)
            if info is None or not new_epoch:
                return False
            new_info = dict(info, epoch=new_epoch)
            old_epoch = str(info.get("epoch") or "")
            current_generation = int(info.get("generation", 0) or 0)
            retry_drained = (rid, old_epoch) in self.retry_drained
            plans = list(self.generation_plans.get(rid, ()) or ())
        rank = int(getattr(w, "_worker_global_rank", 0) or 0)

        def _log_new_generation(
            ok: bool, generation: int, num_plans: int, reject_reason: str
        ) -> None:
            message = (
                "WRITE recovery new generation req_id=%s epoch=%s->%s "
                "reg_seq=%s generation=%s num_plans=%d reject_reason=%s rank=%s"
            )
            args = (
                rid,
                old_epoch,
                new_epoch,
                reg_data.get("reg_seq"),
                generation,
                num_plans,
                reject_reason,
                rank,
            )
            if ok:
                logger.info(message, *args)
            else:
                logger.warning(message, *args)

        if not self.source_available(rid, allow_pending_tail=True):
            reason = WriteFailureReason.SOURCE_KV_UNAVAILABLE
            _log_new_generation(False, current_generation, len(plans), reason.value)
            self.report_failure(rid, new_info, reason)
            self._emit_typed_error(rid, new_info, None, reason)
            self.finalize_local_failure(rid)
            return True
        if (
            not retry_drained and not self._old_generation_retired(info, old_epoch)
        ) or not self.handle_drain_proven(rid, old_epoch):
            reason = WriteFailureReason.DRAIN_UNPROVEN
            _log_new_generation(False, current_generation, len(plans), reason.value)
            self.report_failure(rid, new_info, reason)
            self._emit_typed_error(rid, new_info, None, reason)
            self.finalize_local_failure(rid)
            return True

        with w._chunk_lock:
            self.retire_producer_locked(rid, old_epoch)
            self.demote_unstarted_chunk_plans_locked(rid)
            if rid in w._stopped_producers:
                w._stopped_producers.pop(rid, None)
                w._stopped_producer_index.discard(rid)
            bound = w._bind_producer_locked(rid, reg_data)
        if not bound:
            reason = WriteFailureReason.SOURCE_KV_UNAVAILABLE
            _log_new_generation(False, current_generation, len(plans), reason.value)
            self.report_failure(rid, new_info, reason)
            self._emit_typed_error(rid, new_info, None, reason)
            self.finalize_local_failure(rid)
            return True

        new_reg = dict(reg_data)
        new_reg["local_block_ids"] = w._normalize_immutable_remote_groups(
            reg_data.get("local_block_ids", ())
        )
        replayed: list[ChunkPushPlan] = []
        slice_failed = False
        with w._chunk_lock:
            with self.state_lock:
                stored_plans = sorted(
                    self.generation_plans.get(rid, ()),
                    key=lambda p: int(getattr(p, "prefill_chunk_index", 0) or 0),
                )
            for plan in stored_plans:
                reg_copy = dict(plan.registration)
                was_presliced = (
                    plan.block_offsets
                    and reg_copy.get("chunk_block_offsets") is None
                    and reg_data.get("remote_block_starts") is None
                    and any(plan.local_block_ids)
                )
                if was_presliced:
                    replay_remote_blocks = self._slice_remote_groups_for_replay(
                        plan, new_reg["local_block_ids"]
                    )
                    if replay_remote_blocks is None:
                        slice_failed = True
                        break
                else:
                    replay_remote_blocks = new_reg["local_block_ids"]
                reg_copy.update(
                    allocation_epoch=new_epoch,
                    reg_epoch=new_epoch,
                    reg_seq=reg_data.get("reg_seq"),
                    write_generation=int(reg_data.get("write_generation", 0) or 0),
                    producer_request_id=reg_data.get("producer_request_id"),
                    local_block_ids=replay_remote_blocks,
                    decode_host=reg_data.get("decode_host"),
                    decode_port=reg_data.get("decode_port"),
                    decode_tp_size=reg_data.get("decode_tp_size"),
                    decode_pp_size=reg_data.get("decode_pp_size"),
                    decode_pp_split=reg_data.get("decode_pp_split"),
                    remote_engine_id=reg_data.get("remote_engine_id"),
                    remote_host=reg_data.get("remote_host"),
                    remote_port=reg_data.get("remote_port"),
                    remote_tp_size=reg_data.get("remote_tp_size"),
                    remote_pp_size=reg_data.get("remote_pp_size"),
                    remote_pp_split=reg_data.get("remote_pp_split"),
                    remote_block_starts=reg_data.get("remote_block_starts"),
                )
                replayed.append(
                    ChunkPushPlan(
                        request_id=plan.request_id,
                        local_block_ids=plan.local_block_ids,
                        decode_engine_id=plan.decode_engine_id,
                        remote_request_id=plan.remote_request_id,
                        prefill_tokens=plan.prefill_tokens,
                        layer_start=plan.layer_start,
                        layer_end=plan.layer_end,
                        prefill_chunk_index=plan.prefill_chunk_index,
                        is_last_chunk=plan.is_last_chunk,
                        block_offsets=plan.block_offsets,
                        registration=reg_copy,
                        ordered_layers=plan.ordered_layers,
                        armed_at=plan.armed_at,
                    )
                )
            if not slice_failed:
                w._chunk_registrations[rid] = new_reg
                w._producer_regs[rid] = new_reg
                with self.state_lock:
                    self.replay_active.add(rid)
                    self.replay[rid] = replayed
                    info_live = self.generation_info.get(rid)
                    if info_live is not None:
                        info_live.update(
                            epoch=new_epoch,
                            reg_seq=reg_data.get("reg_seq"),
                            generation=int(info_live.get("generation", 0) or 0) + 1,
                            submitted=False,
                            submit_ambiguous=False,
                            registration=new_reg,
                        )
                        new_generation = int(info_live.get("generation", 0) or 0)
                    else:
                        new_generation = current_generation + 1
                    for key, owner in list(self.handle_owner.items()):
                        if owner[1] == rid:
                            self.handle_owner.pop(key, None)
                            self.proven_handles.discard(key)
                with w._sending_transfers_lock:
                    w._send_failures.discard(rid)
                    failed_epochs = getattr(w, "_failed_send_epochs", None)
                    if isinstance(failed_epochs, dict):
                        failed_epochs.pop(rid, None)
                    w._mark_chunk_open_locked(rid)
                with self.failed_epochs_lock:
                    for key in [k for k in self.unproven if k[0] == rid]:
                        self.unproven.discard(key)
                    for key in [k for k in self.unproven_expiry if k[0] == rid]:
                        self.unproven_expiry.pop(key, None)
        if slice_failed:
            reason = WriteFailureReason.SOURCE_KV_UNAVAILABLE
            _log_new_generation(False, current_generation, len(plans), reason.value)
            self.report_failure(rid, new_info, reason)
            self._emit_typed_error(rid, new_info, None, reason)
            self.finalize_local_failure(rid)
            return True
        _log_new_generation(True, new_generation, len(replayed), "")
        self.progress_replay(rid)
        return True

    def demote_unstarted_chunk_plans_locked(self, producer: str) -> bool:
        """Demote unstarted old-epoch ``_chunk_plans`` back to ``_chunk_pending``.

        Caller must hold ``worker._chunk_lock``.
        """
        w = self._w
        demoted_any = False
        for plan_key in [key for key in list(w._chunk_plans) if key[0] == producer]:
            plan = w._chunk_plans.pop(plan_key, None)
            if plan is None:
                continue
            w._chunk_dec_live_locked(producer)
            chunk_meta = w._chunk_meta.get(plan_key)
            if chunk_meta is None:
                chunk_meta = ChunkPushReqMeta(
                    local_block_ids=tuple(
                        tuple(group) for group in plan.local_block_ids
                    ),
                    decode_engine_id=plan.decode_engine_id,
                    prefill_tokens=plan.prefill_tokens,
                    block_offsets=tuple(plan.block_offsets),
                    chunk_index=plan.prefill_chunk_index,
                    is_last_chunk=plan.is_last_chunk,
                )
            if plan_key not in w._chunk_pending:
                w._chunk_pending[plan_key] = chunk_meta
                w._chunk_inc_pending_locked(producer)
            demoted_any = True
        return demoted_any or any(key[0] == producer for key in w._chunk_pending)

    def begin_retry_drain(
        self, producer: str, reg_data: dict[str, Any], record: Any
    ) -> None:
        w = self._w
        old_epoch = str(
            reg_data.get("reg_epoch") or reg_data.get("allocation_epoch") or ""
        )
        record.retry_generation = True
        record.producer = producer
        with w._chunk_lock:
            self.retire_producer_locked(producer, old_epoch)
            has_unstarted = self.demote_unstarted_chunk_plans_locked(producer)
            with self.state_lock:
                gen_plans = list(self.generation_plans.get(producer) or ())
            has_incomplete_prefix = bool(gen_plans) and not any(
                getattr(plan, "is_last_chunk", False) for plan in gen_plans
            )
            w._chunk_registrations.pop(producer, None)
            w._forget_chunk_reg_received_at(producer)
            with w._sending_transfers_lock:
                if not (has_unstarted or has_incomplete_prefix):
                    w._unmark_chunk_open_locked(producer)
                has_inflight = bool(w._sending_transfers.get(producer))
        w._draining_d_cancels[producer] = record
        with self.state_lock:
            self.retry_drain[producer] = record
        record.draining = True
        rank = int(getattr(w, "_worker_global_rank", 0) or 0)
        logger.info(
            "WRITE recovery retry drain begin req_id=%s epoch=%s inflight=%s "
            "drained=%s rank=%s",
            producer,
            old_epoch,
            has_inflight,
            False,
            rank,
        )
        has_stage = w._staging_counts_for(producer)[0] > 0
        if not has_inflight and not has_stage:
            if self.handle_drain_proven(producer, old_epoch):
                self.finish_retry_drain_cancellation(record)
            else:
                # No handles remain in flight, but drain cannot be proven.
                # Never ACK CANCEL, yet end draining and retain the fence with
                # normal TTL so _draining_d_cancels/_cancelled_d_regs do not leak.
                record.draining = False
                w._draining_d_cancels.pop(producer, None)
                with self.state_lock:
                    self.retry_drain.pop(producer, None)
                cancelled_regs = getattr(w, "_cancelled_d_regs", None)
                if not isinstance(cancelled_regs, dict):
                    cancelled_regs = {}
                    w._cancelled_d_regs = cancelled_regs
                cancelled_regs.setdefault(registration_key(record.registration), record)
                w._retain_d_cancellation(record)
                logger.warning(
                    "WRITE recovery retry drain unproven req_id=%s epoch=%s "
                    "inflight=%s drained=%s rank=%s",
                    producer,
                    old_epoch,
                    has_inflight,
                    False,
                    rank,
                )
            return
        w._cancel_ack_inflight_sends.add(producer)

    def finish_retry_drain_cancellation(self, record: Any) -> None:
        w = self._w
        producer = record.producer
        old_epoch = str(
            record.registration.get("reg_epoch")
            or record.registration.get("allocation_epoch")
            or ""
        )
        record.draining = False
        record.drained = True
        w._retain_d_cancellation(record)
        if producer is not None:
            w._draining_d_cancels.pop(producer, None)
            with self.state_lock:
                self.retry_drain.pop(producer, None)
                self.retry_drained.add((producer, old_epoch))
            w._cancel_ack_inflight_sends.discard(producer)
        logger.info(
            "WRITE recovery retry drain complete req_id=%s epoch=%s "
            "inflight=false drained=true rank=%s",
            producer,
            old_epoch,
            int(getattr(w, "_worker_global_rank", 0) or 0),
        )
        w._emit_cancel_ack_on_writer(
            record.registration["request_id"], reg=record.registration
        )

    def finish_unproven_retry_drain(self, producer: str, record: Any) -> None:
        """Retire a drained-but-unproven retry cancel without sending CANCEL ACK."""
        w = self._w
        record.draining = False
        w._draining_d_cancels.pop(producer, None)
        with self.state_lock:
            self.retry_drain.pop(producer, None)
        w._cancel_ack_inflight_sends.discard(producer)
        cancelled_regs = getattr(w, "_cancelled_d_regs", None)
        if not isinstance(cancelled_regs, dict):
            cancelled_regs = {}
            w._cancelled_d_regs = cancelled_regs
        cancelled_regs.setdefault(registration_key(record.registration), record)
        w._retain_d_cancellation(record)

    # --- Host Staging safe-state & store recovery probes --- #

    def request_staging_safe_state(self, req_id: str) -> dict[str, Any]:
        """Read-only Host Staging ownership/safe-completion query for PREFILL."""
        w = self._w
        stage_active_cnt, queued_cnt = w._staging_counts_for(req_id)
        with w._chunk_lock:
            pending_chunks = any(key[0] == req_id for key in w._chunk_pending)
            planned_chunks = any(key[0] == req_id for key in w._chunk_plans)
            expected_layers = any(key[0] == req_id for key in w._chunk_expected_layers)
            deferred = any(task.request_id == req_id for task in w._chunk_deferred)
            draining = req_id in w._chunk_draining_reqs
            queued = bool(queued_cnt)
            stage_active = bool(stage_active_cnt)
            pool_blocks: set[int] = set()
            for key, chunk_meta in w._chunk_meta.items():
                if key[0] != req_id:
                    continue
                for group in getattr(chunk_meta, "quant_block_ids", ()) or ():
                    pool_blocks.update(int(b) for b in group)
                for group in getattr(chunk_meta, "requantize_block_ids", ()) or ():
                    pool_blocks.update(int(b) for b in group)
        with w._sending_transfers_lock:
            inflight = bool(w._sending_transfers.get(req_id))
            open_chunk = req_id in w._chunk_open
        with self.state_lock:
            info = dict(self.generation_info.get(req_id) or {})
        epoch = str(info.get("epoch") or "")
        staging_unconfirmed = self.is_staging_drain_unconfirmed(req_id)
        drain_proven = (
            False
            if staging_unconfirmed
            else (self.handle_drain_proven(req_id, epoch) if epoch else not inflight)
        )
        unproven = (
            self.is_unproven(req_id, epoch, any_epoch=True) or staging_unconfirmed
        )
        staging_busy = bool(
            stage_active
            or queued
            or pending_chunks
            or planned_chunks
            or expected_layers
            or deferred
            or draining
        )
        write_busy = bool(
            inflight
            or open_chunk
            or self.holds_request(req_id)
            or req_id in w._source_draining
        )
        safe = not staging_busy and not write_busy and not unproven
        return {
            "request_id": req_id,
            "safe": safe,
            "staging_busy": staging_busy,
            "write_busy": write_busy,
            "inflight": inflight,
            "drain_proven": bool(drain_proven),
            "unproven": unproven,
            "generation": int(info.get("generation", 0) or 0),
            "pool_block_ids": sorted(pool_blocks),
        }

    def _source_pages_drained_for_blocked_req(self, rid: str) -> bool:
        """True when a blocked/stopped request has zero active D2H or WRITE reads."""
        w = self._w
        stage_active_cnt, queued_cnt = w._staging_counts_for(rid)
        if stage_active_cnt or queued_cnt:
            return False
        if rid in w._source_draining:
            return False
        with w._chunk_lock:
            if any(task.request_id == rid for task in w._chunk_deferred):
                return False
            if rid in w._chunk_draining_reqs:
                return False
        with w._sending_transfers_lock:
            if w._sending_transfers.get(rid):
                return False
        with self.state_lock:
            info = dict(self.generation_info.get(rid) or {})
        epoch = str(info.get("epoch") or "")
        if self.is_staging_drain_unconfirmed(rid):
            return False
        if self.is_unproven(rid, epoch, any_epoch=True):
            return False
        return not (epoch and not self.handle_drain_proven(rid, epoch))

    def store_recovery_gate_state(self, rid: str) -> str:
        w = self._w
        is_aborted = w._is_aborted_req_tombstone(rid)
        with self.state_lock:
            is_blocked = rid in self.blocked_reqs
            is_started = rid in self.started_reqs
            is_fenced = rid in self.fenced_stage_reqs
            info = dict(self.generation_info.get(rid) or {})
            any_submitted = rid in self.any_write_submitted
        if is_aborted or is_blocked or rid in w._stopped_producers:
            return (
                "blocked_drained"
                if self._source_pages_drained_for_blocked_req(rid)
                else "blocked"
            )
        if rid in w._source_draining:
            return "pending"
        state = self.request_staging_safe_state(rid)
        if state["unproven"]:
            return (
                "pending" if (state["inflight"] or state["staging_busy"]) else "blocked"
            )
        submitted = bool(any_submitted or info.get("submitted"))
        if submitted:
            if state["unproven"]:
                return "pending" if state["inflight"] else "blocked"
            if state["inflight"] or state["staging_busy"] or state["write_busy"]:
                return "pending"
            return "drained" if state["drain_proven"] else "blocked"
        if not is_started:
            if state["staging_busy"] or state["write_busy"] or state["inflight"]:
                return "pending"
            return "safe"
        if is_fenced:
            stage_active_cnt, queued_cnt = w._staging_counts_for(rid)
            with w._chunk_lock:
                deferred = any(task.request_id == rid for task in w._chunk_deferred)
                draining = rid in w._chunk_draining_reqs
            busy = bool(stage_active_cnt or queued_cnt or deferred or draining)
        else:
            busy = bool(state["staging_busy"] or state["write_busy"])
        return "pending" if busy else "drained"

    def probe_store_recovery(self, rid: str, fence: int = 0) -> None:
        if isinstance(fence, bool):
            fence = 0
        try:
            fence = int(fence)
        except (TypeError, ValueError):
            fence = 0
        with self.state_lock:
            last = int(self.probe_fence.get(rid, -1))
            if fence < last:
                return
            self.probe_fence[rid] = fence
        with self._w._chunk_lock, self.state_lock:
            self.fenced_stage_reqs.add(rid)
        state = self.store_recovery_gate_state(rid)
        recovery = getattr(self._w, "_recovery", None)
        queue_obj = getattr(recovery, "staging_states", None)
        if queue_obj is not None:
            queue_obj.put((rid, state, fence))

    def mark_store_recovery_blocked(self, rid: str) -> None:
        with self.state_lock:
            self.blocked_reqs.add(rid)
            self.fenced_stage_reqs.add(rid)
        self._w._clear_aborted_chunk_pending_state(rid)

    def reset_store_recovery(self, rid: str) -> None:
        w = self._w
        with self.state_lock:
            if (
                len(self.stage_generation) >= _MAX_ENTRIES
                and rid not in self.stage_generation
            ):
                self.stage_generation.pop(next(iter(self.stage_generation)))
            self.stage_generation[rid] = int(self.stage_generation.get(rid, 0) or 0) + 1
        with w._chunk_lock:
            plan_keys = [
                key
                for key in (
                    set(w._chunk_pending)
                    | set(w._chunk_plans)
                    | set(w._chunk_expected_layers)
                )
                if key[0] == rid
            ]
            armed_map = getattr(w, "_chunk_armed_at", None)
            for plan_key in plan_keys:
                if w._chunk_pending.pop(plan_key, None) is not None:
                    w._chunk_dec_pending_locked(rid)
                if w._chunk_plans.pop(plan_key, None) is not None:
                    w._chunk_dec_live_locked(rid)
                w._chunk_expected_layers.pop(plan_key, None)
                w._chunk_meta.pop(plan_key, None)
                if isinstance(armed_map, dict):
                    armed_map.pop(plan_key, None)
            w._chunk_deferred = [
                task for task in w._chunk_deferred if task.request_id != rid
            ]
            w._chunk_registrations.pop(rid, None)
            w._forget_chunk_reg_received_at(rid)
            self.retire_producer_locked(rid, "")
            if rid in w._stopped_producers:
                w._stopped_producers.pop(rid, None)
                w._stopped_producer_index.discard(rid)
            with w._sending_transfers_lock:
                w._send_failures.discard(rid)
                failed_epochs = getattr(w, "_failed_send_epochs", None)
                if isinstance(failed_epochs, dict):
                    failed_epochs.pop(rid, None)
                w._unmark_chunk_open_locked(rid)
        with self.state_lock:
            self.replay.pop(rid, None)
            self.replay_active.discard(rid)
            self.generation_plans.pop(rid, None)
            self.generation_info.pop(rid, None)
            for key in [k for k in self.epoch_submitted_chunks if k[0] == rid]:
                self.epoch_submitted_chunks.pop(key, None)
            self.retry_drained.difference_update(
                [key for key in self.retry_drained if key[0] == rid]
            )
            self.started_reqs.discard(rid)
            self.any_write_submitted.discard(rid)
            self.blocked_reqs.discard(rid)
            self.fenced_stage_reqs.discard(rid)
        with self.failed_epochs_lock:
            self.staging_failed_chunks.pop(rid, None)
        # Do NOT zero _chunk_queued here: stale tasks still sitting in
        # _chunk_inbox will decrement _chunk_queued when drained, so zeroing
        # it now would undercount tasks enqueued by the new generation.

    def clear_request(self, rid: str) -> None:
        if not self.enabled and not self.failed_epochs and not self.fenced_stage_reqs:
            return
        w = self._w
        base_rid = get_base_request_id(rid)
        with self.state_lock:
            self.pending.pop(rid, None)
            self.active.discard(rid)
            self.retry_used.discard(rid)
            self.replay.pop(rid, None)
            self.replay_active.discard(rid)
            self.generation_plans.pop(rid, None)
            self.generation_info.pop(rid, None)
            for key in [k for k in self.epoch_submitted_chunks if k[0] == rid]:
                self.epoch_submitted_chunks.pop(key, None)
            for key, owner in list(self.handle_owner.items()):
                if owner[1] == rid:
                    self.handle_owner.pop(key, None)
                    self.proven_handles.discard(key)
            self.retry_drained.difference_update(
                [key for key in self.retry_drained if key[0] == rid]
            )
            self.latest_reg.pop(rid, None)
            if self.alias_to_rid.get(base_rid) == rid:
                self.alias_to_rid.pop(base_rid, None)
                if base_rid != rid:
                    self.latest_reg.pop(base_rid, None)
            self.done_pending_epoch.pop(rid, None)
            self.legacy_regs.discard(rid)
            self.scopes.pop(rid, None)
            self.scoped_reqs.discard(rid)
            self.suppressed_report.discard(rid)
            self.retry_drain.pop(rid, None)
            self.probe_fence.pop(rid, None)
            self.started_reqs.discard(rid)
            self.fenced_stage_reqs.discard(rid)
            self.any_write_submitted.discard(rid)
            self.blocked_reqs.discard(rid)
            self.stage_generation.pop(rid, None)
        w._draining_d_cancels.pop(rid, None)
        keep_unproven = self.is_unproven(rid, any_epoch=True)
        with self.failed_epochs_lock:
            self.staging_failed_chunks.pop(rid, None)
            if not keep_unproven:
                entry = self.failed_epochs.get(rid)
                if not isinstance(entry, dict) or entry.get("converged_at") is not None:
                    self.failed_epochs.pop(rid, None)
        w._clear_staging_counts(rid)
