# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side controller for bounded pre-output WRITE recovery.

Isolates WRITE recovery scope tracking, retry generation minting, all-rank
safety evidence convergence, and async Router ``/failure`` reporting from the
``IluNixlPushConnectorScheduler`` data plane. When ``enabled=False`` (default),
every entry point short-circuits in O(1).
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from vllm.logger import init_logger

from .write_recovery import (
    FailureLegEvidence,
    RecoveryLeg,
    RecoveryLegState,
    RouterRecoveryAuthorizer,
    WriteFailure,
    WriteFailureReason,
    normalize_authorizer,
    parse_recovery_scope,
    recovery_router_url,
    write_recovery_topology_supported,
)

logger = init_logger(__name__)

_MAX_ENTRIES = 4096
_DRAIN_EVIDENCE_RANK = {"unproven": 0, "isolated": 1, "terminated": 2}


def _normalize_drain_state(value: Any) -> tuple[str, bool]:
    """Return ``(normalized_state, is_unproven_terminal)``."""
    raw = str(value or "unproven").strip().lower()
    if raw == "unproven_terminal":
        return "unproven", True
    if raw in _DRAIN_EVIDENCE_RANK:
        return raw, False
    return "unproven", False


class WriteRecoverySchedulerController:
    """Scheduler-side coordinator for bounded pre-output WRITE recovery."""

    def __init__(self, scheduler: Any, *, enabled: bool = False) -> None:
        self._sched = scheduler
        self.enabled: bool = bool(enabled)

        self.reg_allocations_by_epoch: dict[tuple[str, str], tuple[Any, ...]] = {}
        self.reg_registration_templates: dict[str, dict[str, Any]] = {}

        self.retry_used: set[str] = set()
        self.retry_rejections: list[tuple[str, str, str]] = []
        self.retry_pending: dict[tuple[str, str], set[int]] = {}
        self.recv_settled: dict[tuple[str, str], set[int]] = {}
        self.retry_sync_pending: list[tuple[str, str]] = []
        self.retry_sync_sent: set[tuple[str, str]] = set()
        self.recv_commit_pending: list[tuple[str, str]] = []
        self.generation_results: dict[str, dict[tuple[str, int], dict[int, bool]]] = {}
        self.generation_released: dict[str, tuple[str, int]] = {}
        self.release_pending: list[str] = []

        self.scopes: dict[str, dict[str, Any]] = {}
        self.scope_pending: dict[str, dict[str, Any]] = {}
        self.scoped_req_pending: set[str] = set()
        self.failures: dict[str, str] = {}
        self.failure_epochs: dict[str, str] = {}

        self.report_scopes: dict[str, dict[str, Any]] = {}
        self.inflight_sends: dict[str, float] = {}
        self.report_reasons: dict[str, tuple[str, str]] = {}
        self.report_evidence: dict[tuple[str, str], dict[int, str]] = {}
        self.unproven_terminal_ranks: dict[tuple[str, str], set[int]] = {}
        self.evidence_lock = threading.Lock()
        self.attempt_gens: dict[str, int] = {}
        self.evidence_reported: dict[
            tuple[str, str], tuple[str, str, tuple[str, ...]]
        ] = {}
        self.evidence_inflight: dict[
            tuple[str, str], tuple[str, str, tuple[str, ...]]
        ] = {}
        self.evidence_retries: dict[tuple[str, str], tuple[str, int, float, str]] = {}
        self.evidence_permanent: dict[tuple[str, str], str] = {}
        self.evidence_expired: dict[tuple[str, str], str] = {}
        self.evidence_probe_cursor: int = 0
        self.evidence_deadlines: dict[str, float] = {}
        self.evidence_epochs: dict[str, str] = {}
        self.evidence_max_retries: int = 4
        self.evidence_retry_backoffs: tuple[float, ...] = (0.1, 0.2, 0.4)

        self.authorizer: Any = None
        self.executor: ThreadPoolExecutor | None = None

    def shutdown(self) -> None:
        executor = self.executor
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            self.executor = None

    def _now(self) -> float:
        now_fn = getattr(self._sched, "_now", None)
        if callable(now_fn):
            return float(now_fn())
        return time.perf_counter()

    def expected_ranks(self) -> int:
        vllm_config = getattr(self._sched, "vllm_config", None)
        if not write_recovery_topology_supported(vllm_config):
            return 0
        parallel = getattr(vllm_config, "parallel_config", None)
        tp = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
        pp = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
        return max(1, tp * pp)

    def _report_leg(self) -> RecoveryLeg:
        vllm_config = getattr(self._sched, "vllm_config", None)
        kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
        if getattr(kv_cfg, "kv_role", None) == "kv_consumer":
            return RecoveryLeg.DECODE
        return RecoveryLeg.PREFILL

    def _evidence_window(self) -> float:
        lease = float(getattr(self._sched, "_kv_lease_duration", 30) or 30)
        timeout = float(
            getattr(self._sched, "_push_registration_timeout", 480.0) or 480.0
        )
        return min(timeout, max(lease, 60.0))

    # --- Scope & allocation bookkeeping --- #

    def record_allocation_epoch(
        self, rid: str, allocation_epoch: str, blocks: tuple[Any, ...]
    ) -> None:
        self.reg_allocations_by_epoch[(rid, allocation_epoch)] = blocks

    def remember_registration_template(self, rid: str, pending: dict[str, Any]) -> None:
        if not self.enabled or not pending.get("reg_epoch"):
            return
        if len(self.reg_registration_templates) >= _MAX_ENTRIES:
            self.reg_registration_templates.pop(
                next(iter(self.reg_registration_templates))
            )
        self.reg_registration_templates[rid] = dict(pending)

    def parse_and_remember_scope(self, rid: str, params: dict[str, Any] | None) -> bool:
        if not self.enabled or not params:
            return False
        vllm_config = getattr(self._sched, "vllm_config", None)
        kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
        scope = parse_recovery_scope(params, router_url=recovery_router_url(kv_cfg))
        if scope is None:
            return False
        self.remember_scope(rid, scope)
        return True

    def remember_scope(self, rid: str, scope: Any) -> None:
        wire = scope.to_wire()
        previous = self.report_scopes.get(rid)
        if isinstance(previous, dict) and previous.get("route_attempt_id") != wire.get(
            "route_attempt_id"
        ):
            self.report_reasons.pop(rid, None)
            for key in [k for k in self.report_evidence if k[0] == rid]:
                self.report_evidence.pop(key, None)
            for key in [k for k in self.unproven_terminal_ranks if k[0] == rid]:
                self.unproven_terminal_ranks.pop(key, None)
            with self.evidence_lock:
                self.attempt_gens[rid] = self.attempt_gens.get(rid, 0) + 1
                for mapping in (
                    self.evidence_reported,
                    self.evidence_inflight,
                    self.evidence_retries,
                    self.evidence_permanent,
                    self.evidence_expired,
                ):
                    for key in [k for k in mapping if k[0] == rid]:
                        mapping.pop(key, None)
            self.evidence_deadlines.pop(rid, None)
            self.evidence_epochs.pop(rid, None)
            self.failures.pop(rid, None)
            self.failure_epochs.pop(rid, None)

        previous_wire = self.scopes.get(rid)
        if len(self.scopes) >= _MAX_ENTRIES and rid not in self.scopes:
            self.scopes.pop(next(iter(self.scopes)))
        self.scopes[rid] = wire

        if len(self.report_scopes) >= _MAX_ENTRIES and rid not in self.report_scopes:
            now = self._now()
            evict_key = None
            for candidate in self.report_scopes:
                if not self._scope_is_protected(candidate, now):
                    evict_key = candidate
                    break
            if evict_key is None:
                evict_key = next(iter(self.report_scopes))
            self.report_scopes.pop(evict_key, None)
        self.report_scopes[rid] = wire

        if previous_wire != wire:
            if (
                len(self.scope_pending) >= _MAX_ENTRIES
                and rid not in self.scope_pending
            ):
                self.scope_pending.pop(next(iter(self.scope_pending)))
            self.scope_pending[rid] = wire
            self.scoped_req_pending.add(rid)

    def _scope_is_active_request(self, rid: str, now: float | None = None) -> bool:
        if rid in self.scopes:
            return True
        sched = self._sched
        if sched.has_active_request_state(rid):
            return True
        if rid in sched._aborted_chunk_send_inflight:
            return True
        if rid in self.inflight_sends:
            if now is None:
                now = self._now()
            if now < self.inflight_sends[rid]:
                return True
            self.inflight_sends.pop(rid, None)
        return False

    def _scope_is_protected(self, rid: str, now: float) -> bool:
        if self._scope_is_active_request(rid, now):
            return True
        entry = self.report_reasons.get(rid)
        if entry is None:
            return False
        deadline = self.evidence_deadlines.get(rid)
        if deadline is not None and now >= deadline:
            return False
        _raw_reason, epoch = entry
        return not self._is_evidence_finalized(rid, str(epoch or ""))

    def _is_evidence_finalized(
        self, rid: str, epoch: str, *, lock_held: bool = False
    ) -> bool:
        ep = str(epoch or "")
        leg = self._report_leg().value
        key = (rid, leg)

        def _check() -> bool:
            if key in self.evidence_expired and (
                not ep or self.evidence_expired[key] == ep
            ):
                return True
            if key in self.evidence_permanent and (
                not ep or self.evidence_permanent[key] == ep
            ):
                return True
            prev = self.evidence_reported.get(key)
            return (
                prev is not None
                and prev[1] == "terminated"
                and (not ep or prev[0] == ep)
            )

        if lock_held:
            return _check()
        with self.evidence_lock:
            return _check()

    def _is_unproven_terminal(
        self, rid: str, ep_str: str, expected_set: set[int]
    ) -> bool:
        if not expected_set or not ep_str:
            return False
        ranks_map = self.report_evidence.get((rid, ep_str))
        if not ranks_map or not expected_set <= ranks_map.keys():
            return False
        terminal_ranks = self.unproven_terminal_ranks.get((rid, ep_str))
        return bool(terminal_ranks and (terminal_ranks & expected_set))

    def _retire_evidence_entry(
        self,
        rid: str,
        leg: str,
        epoch: str,
        *,
        mark_expired: bool,
        lock_held: bool = False,
    ) -> None:
        ep = str(epoch or "")
        current = self.report_reasons.get(rid)
        if current is not None and str(current[1] or "") == ep:
            self.report_reasons.pop(rid, None)
        if rid not in self.report_reasons:
            self.evidence_deadlines.pop(rid, None)
        if self.evidence_epochs.get(rid) == ep:
            self.evidence_epochs.pop(rid, None)
        self.report_evidence.pop((rid, ep), None)
        self.unproven_terminal_ranks.pop((rid, ep), None)
        if (
            rid in self.report_scopes
            and rid not in self.report_reasons
            and not self._scope_is_active_request(rid)
        ):
            self.report_scopes.pop(rid, None)
        key = (rid, leg)

        def _update_locked() -> None:
            retry_info = self.evidence_retries.get(key)
            if retry_info is not None and retry_info[0] == ep:
                self.evidence_retries.pop(key, None)
            if mark_expired:
                if (
                    len(self.evidence_expired) >= _MAX_ENTRIES
                    and key not in self.evidence_expired
                ):
                    self.evidence_expired.pop(next(iter(self.evidence_expired)))
                self.evidence_expired[key] = ep

        if lock_held:
            _update_locked()
        else:
            with self.evidence_lock:
                _update_locked()

    # --- Retry minting & rejection --- #

    def reject_write_retry(self, rid: str, old_epoch: str, reason: str) -> None:
        self.retry_rejections.append((rid, old_epoch, reason))
        self.failures[rid] = reason
        logger.warning(
            "PUSH_REG reject write retry req=%s epoch=%s reason=%s",
            rid,
            old_epoch,
            reason,
        )

    def maybe_mint_write_retry(self, rid: str, old_epoch: str) -> bool:
        if not self.enabled:
            return False
        if self.expected_ranks() <= 0:
            self.reject_write_retry(
                rid, old_epoch, WriteFailureReason.RELIABLE_UNSUPPORTED.value
            )
            return False
        sched = self._sched
        now = self._now()
        deadline = sched._push_registration_deadlines.get(rid)
        template = self.reg_registration_templates.get(rid)
        alloc = sched._reg_allocations.get(rid)
        reason = None
        if template is None or not template.get("reg_epoch") or sched._reg_retries <= 0:
            reason = WriteFailureReason.RELIABLE_UNSUPPORTED.value
        elif (
            alloc is None
            or alloc[0] != old_epoch
            or rid in self.retry_used
            or deadline is None
            or now >= deadline
        ):
            reason = WriteFailureReason.RETRY_EXHAUSTED.value
        if reason is not None:
            self.reject_write_retry(rid, old_epoch, reason)
            return False
        blocks = alloc[1]
        new_epoch = uuid.uuid4().hex
        sched._reg_seq += 1
        new_reg = dict(template)
        new_reg["allocation_epoch"] = new_epoch
        new_reg["reg_epoch"] = new_epoch
        new_reg["reg_seq"] = sched._reg_seq
        new_reg["write_generation"] = int(template.get("write_generation", 0) or 0) + 1
        new_reg.pop("cancel_active_recv", None)
        new_reg.pop("notify_release_only", None)
        self.reg_allocations_by_epoch[(rid, old_epoch)] = blocks
        self.reg_allocations_by_epoch[(rid, new_epoch)] = blocks
        sched._reg_allocations[rid] = (new_epoch, blocks)
        self.retry_used.add(rid)
        sched._push_pending_registrations[rid] = new_reg
        staged = getattr(sched, "_pending_reg_staged_at", None)
        if not isinstance(staged, dict):
            staged = {}
            sched._pending_reg_staged_at = staged
        staged[rid] = time.monotonic()
        logger.warning(
            "PUSH_REG mint retry generation req=%s epoch=%s->%s seq=%s",
            rid,
            old_epoch,
            new_epoch,
            new_reg["reg_seq"],
        )
        return True

    # --- Failure context & evidence collection --- #

    def record_failure_context(self, meta: Any) -> None:
        failures = getattr(meta, "write_failure_reasons", None)
        failure_epochs = getattr(meta, "write_failure_epochs", None)
        if not isinstance(failures, dict):
            failures = {}
        if not isinstance(failure_epochs, dict):
            failure_epochs = {}
        if not failures and not failure_epochs:
            return
        for rid in set(failures) | set(failure_epochs):
            if not isinstance(rid, str) or not rid:
                continue
            incoming_reason = failures.get(rid)
            if not incoming_reason and rid in self.report_reasons:
                continue
            reason = incoming_reason or self.failures.get(rid) or ""
            if not reason:
                continue
            epoch = failure_epochs.get(rid) or self.failure_epochs.get(rid) or ""
            if not epoch:
                epochs = {
                    key[1] for key in self.report_evidence if key[0] == rid and key[1]
                }
                if len(epochs) == 1:
                    epoch = next(iter(epochs))
            if self._is_evidence_finalized(rid, str(epoch or "")):
                continue
            if (
                len(self.report_reasons) >= _MAX_ENTRIES
                and rid not in self.report_reasons
            ):
                self.report_reasons.pop(next(iter(self.report_reasons)))
            self.report_reasons[rid] = (str(reason), str(epoch))
            if rid not in self.evidence_deadlines or (
                epoch and self.evidence_epochs.get(rid) != str(epoch)
            ):
                if (
                    len(self.evidence_deadlines) >= _MAX_ENTRIES
                    and rid not in self.evidence_deadlines
                ):
                    self.evidence_deadlines.pop(next(iter(self.evidence_deadlines)))
                self.evidence_deadlines[rid] = (
                    time.perf_counter() + self._evidence_window()
                )
            if (
                len(self.evidence_epochs) >= _MAX_ENTRIES
                and rid not in self.evidence_epochs
            ):
                self.evidence_epochs.pop(next(iter(self.evidence_epochs)))
            self.evidence_epochs[rid] = str(epoch)

    def pending_evidence_probes(
        self, *, advance: bool = False
    ) -> tuple[tuple[str, str], ...]:
        if not self.enabled or not self.report_reasons:
            return ()
        leg = self._report_leg().value
        max_retries = self.evidence_max_retries
        expected_ranks = self.expected_ranks()
        expected_set = set(range(expected_ranks)) if expected_ranks > 0 else set()
        now = self._now()
        probes: list[tuple[str, str]] = []
        with self.evidence_lock:
            items = list(self.report_reasons.items())
            if not items:
                if advance:
                    self.evidence_probe_cursor = 0
                return ()
            total = len(items)
            start = self.evidence_probe_cursor % total
            last_idx = start
            stale: list[tuple[int, str, str, bool]] = []
            for offset in range(total):
                idx = (start + offset) % total
                rid, (reason, epoch) = items[idx]
                ep_str = str(epoch or "")
                deadline = self.evidence_deadlines.get(rid)
                if deadline is not None and now >= deadline:
                    stale.append((idx, rid, ep_str, True))
                    continue
                if not reason or not ep_str:
                    continue
                if deadline is None:
                    deadline = now + self._evidence_window()
                    self.evidence_deadlines[rid] = deadline
                key = (rid, leg)
                if self.evidence_permanent.get(key) == ep_str:
                    stale.append((idx, rid, ep_str, False))
                    continue
                previous = self.evidence_reported.get(key)
                if previous is not None and previous[0] == ep_str:
                    if previous[1] == "terminated":
                        stale.append((idx, rid, ep_str, False))
                        continue
                    if previous[1] == "isolated":
                        continue
                    if previous[1] == "unproven" and self._is_unproven_terminal(
                        rid, ep_str, expected_set
                    ):
                        # Terminal unproven already reported: stop polling idle
                        # workers (no 60s spin), but keep report_reasons alive
                        # until deadline in case a rank later upgrades.
                        continue
                retry_info = self.evidence_retries.get(key)
                if (
                    retry_info is not None
                    and retry_info[0] == ep_str
                    and retry_info[1] >= max_retries
                ):
                    if len(retry_info) >= 4 and retry_info[3] in (
                        "terminated",
                        "isolated",
                    ):
                        continue
                    if self._is_unproven_terminal(rid, ep_str, expected_set):
                        continue
                if rid not in self.report_scopes:
                    continue
                probes.append((rid, ep_str))
                last_idx = idx
                if len(probes) >= 256:
                    break
            removed_indices: list[int] = []
            for s_idx, s_rid, s_ep, mark_exp in stale:
                before = len(self.report_reasons)
                self._retire_evidence_entry(
                    s_rid, leg, s_ep, mark_expired=mark_exp, lock_held=True
                )
                if len(self.report_reasons) < before:
                    removed_indices.append(s_idx)
            new_total = total - len(removed_indices)
            if advance:
                if probes and new_total > 0:
                    shift = sum(1 for r_idx in removed_indices if r_idx < last_idx)
                    self.evidence_probe_cursor = (last_idx - shift + 1) % new_total
                else:
                    self.evidence_probe_cursor = 0
            elif removed_indices:
                if new_total <= 0:
                    self.evidence_probe_cursor = 0
                else:
                    shift = sum(1 for r_idx in removed_indices if r_idx < start)
                    self.evidence_probe_cursor = (start - shift) % new_total
        return tuple(probes)

    def record_drain_evidence(self, meta: Any) -> None:
        evidence = getattr(meta, "write_drain_evidence", None)
        if not isinstance(evidence, (set, frozenset, list, tuple)) or not evidence:
            return
        for item in evidence:
            if not (isinstance(item, tuple) and len(item) == 4):
                continue
            rid, epoch, rank, raw_state = item
            if not isinstance(rid, str) or not rid:
                continue
            if not isinstance(rank, int) or isinstance(rank, bool):
                continue
            ep_str = str(epoch or "")
            if self._is_evidence_finalized(rid, ep_str):
                continue
            state, is_terminal_unproven = _normalize_drain_state(raw_state)
            key = (rid, ep_str)
            ranks_map = self.report_evidence.get(key)
            if ranks_map is None:
                if len(self.report_evidence) >= _MAX_ENTRIES:
                    evict = next(iter(self.report_evidence))
                    self.report_evidence.pop(evict, None)
                    self.unproven_terminal_ranks.pop(evict, None)
                ranks_map = {}
                self.report_evidence[key] = ranks_map
            old = ranks_map.get(rank)
            if old is None or _DRAIN_EVIDENCE_RANK[state] >= _DRAIN_EVIDENCE_RANK[old]:
                ranks_map[rank] = state
            if is_terminal_unproven and ranks_map.get(rank) == "unproven":
                self.unproven_terminal_ranks.setdefault(key, set()).add(rank)
            elif state in ("isolated", "terminated"):
                term = self.unproven_terminal_ranks.get(key)
                if term is not None:
                    term.discard(rank)

    def _prefill_leg_evidence(
        self, valid: dict[int, str], expected: set[int]
    ) -> tuple[RecoveryLegState, set[int]]:
        if expected and expected <= valid.keys():
            states = {valid[rank] for rank in expected}
            if states == {"terminated"}:
                return RecoveryLegState.TERMINATED, set(expected)
            if states <= {"terminated", "isolated"} and "isolated" in states:
                return RecoveryLegState.ISOLATED, set(expected)
        confirmed = {
            rank for rank, state in valid.items() if state in ("terminated", "isolated")
        }
        return RecoveryLegState.UNPROVEN, confirmed

    def _decode_leg_evidence(
        self, rid: str, epoch: str, valid: dict[int, str], expected: set[int]
    ) -> tuple[RecoveryLegState, set[int]]:
        entry = self._sched._reg_isolated.get((rid, epoch))
        waiting = (
            entry[1]
            if isinstance(entry, tuple)
            and len(entry) >= 2
            and isinstance(entry[1], set)
            else set()
        )
        normalized: dict[int, str] = {}
        for rank, state in valid.items():
            if state == "isolated" and rank not in waiting:
                state = "unproven"
            normalized[rank] = state
        if expected and expected <= normalized.keys():
            states = {normalized[rank] for rank in expected}
            if states == {"terminated"}:
                return RecoveryLegState.TERMINATED, set(expected)
            if states <= {"terminated", "isolated"} and "isolated" in states:
                return RecoveryLegState.ISOLATED, set(expected)
        confirmed = {
            rank
            for rank, state in normalized.items()
            if state in ("terminated", "isolated")
        }
        return RecoveryLegState.UNPROVEN, confirmed

    def _complete_report_delivery(
        self,
        key: tuple[str, str],
        report_tuple: tuple[str, str, tuple[str, ...]],
        outcome: str,
        *,
        attempt_gen: int,
    ) -> None:
        rid = key[0]
        backoffs = self.evidence_retry_backoffs
        with self.evidence_lock:
            if self.attempt_gens.get(rid, 0) != attempt_gen:
                # Stale callback from a previous route attempt; ignore so it
                # cannot pollute the new attempt's delivery/retry state.
                return
            if self.evidence_inflight.get(key) == report_tuple:
                self.evidence_inflight.pop(key, None)
            if outcome in ("delivered", "permanent"):
                if outcome == "permanent":
                    if (
                        len(self.evidence_permanent) >= _MAX_ENTRIES
                        and key not in self.evidence_permanent
                    ):
                        self.evidence_permanent.pop(next(iter(self.evidence_permanent)))
                    self.evidence_permanent[key] = str(report_tuple[0])
                prev = self.evidence_reported.get(key)
                keep_prev = (
                    prev is not None
                    and prev[0] == report_tuple[0]
                    and (
                        prev[1] == "terminated"
                        or (prev[1] == "isolated" and report_tuple[1] != "terminated")
                    )
                )
                if not keep_prev:
                    if (
                        len(self.evidence_reported) >= _MAX_ENTRIES
                        and key not in self.evidence_reported
                    ):
                        self.evidence_reported.pop(next(iter(self.evidence_reported)))
                    self.evidence_reported[key] = report_tuple
                self.evidence_retries.pop(key, None)
                return
            prev_retry = self.evidence_retries.get(key)
            same_bucket = (
                prev_retry is not None
                and prev_retry[0] == report_tuple[0]
                and (len(prev_retry) < 4 or prev_retry[3] == report_tuple[1])
            )
            attempts = prev_retry[1] + 1 if same_bucket else 1
            delay = backoffs[min(attempts - 1, len(backoffs) - 1)] if backoffs else 0.0
            if (
                len(self.evidence_retries) >= _MAX_ENTRIES
                and key not in self.evidence_retries
            ):
                self.evidence_retries.pop(next(iter(self.evidence_retries)))
            self.evidence_retries[key] = (
                report_tuple[0],
                attempts,
                self._now() + delay,
                report_tuple[1],
            )

    def _dispatch_report(
        self,
        scope: Any,
        failure: WriteFailure,
        leg: RecoveryLeg,
        evidence: FailureLegEvidence,
        *,
        report_key: tuple[str, str],
        report_tuple: tuple[str, str, tuple[str, ...]],
        attempt_gen: int,
    ) -> None:
        authorizer = self.authorizer
        if authorizer is None:
            authorizer = RouterRecoveryAuthorizer()
            self.authorizer = authorizer
        normalized = normalize_authorizer(authorizer)
        if normalized is None:
            logger.warning(
                "PUSH_REG recovery failure report skipped logical_request_id=%s "
                "route_attempt_id=%s leg=%s state=%s error=invalid_authorizer",
                scope.logical_request_id,
                scope.route_attempt_id,
                leg.value if isinstance(leg, RecoveryLeg) else str(leg),
                getattr(getattr(evidence, "state", None), "value", ""),
            )
            self._complete_report_delivery(
                report_key, report_tuple, "permanent", attempt_gen=attempt_gen
            )
            return

        def report() -> None:
            outcome = "delivered"
            try:
                res = normalized.report_failure(
                    scope, failure, leg=leg, evidence=evidence
                )
                if res == "permanent":
                    outcome = "permanent"
                elif res is False or res == "retryable":
                    outcome = "retryable"
                else:
                    outcome = "delivered"
            except Exception as exc:
                outcome = "retryable"
                error_text = f"{type(exc).__name__}: {exc}"
                if scope.credential:
                    error_text = error_text.replace(scope.credential, "***")
                logger.warning(
                    "PUSH_REG recovery failure report failed logical_request_id=%s "
                    "route_attempt_id=%s leg=%s state=%s error=%s",
                    scope.logical_request_id,
                    scope.route_attempt_id,
                    leg.value if isinstance(leg, RecoveryLeg) else str(leg),
                    getattr(getattr(evidence, "state", None), "value", ""),
                    error_text[:256],
                )
            self._complete_report_delivery(
                report_key, report_tuple, outcome, attempt_gen=attempt_gen
            )

        executor = self.executor
        if executor is None:
            if isinstance(authorizer, RouterRecoveryAuthorizer) and self.enabled:
                executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="nixl-recovery-report"
                )
                self.executor = executor
            else:
                report()
                return
        try:
            executor.submit(report)
        except RuntimeError as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            if scope.credential:
                error_text = error_text.replace(scope.credential, "***")
            logger.warning(
                "PUSH_REG recovery failure report submit failed "
                "logical_request_id=%s route_attempt_id=%s leg=%s state=%s "
                "error=%s",
                scope.logical_request_id,
                scope.route_attempt_id,
                leg.value if isinstance(leg, RecoveryLeg) else str(leg),
                getattr(getattr(evidence, "state", None), "value", ""),
                error_text[:256],
            )
            self._complete_report_delivery(
                report_key, report_tuple, "retryable", attempt_gen=attempt_gen
            )

    def maybe_report_evidence(self) -> None:
        if not self.enabled or not self.report_reasons:
            return
        leg = self._report_leg()
        expected_ranks = self.expected_ranks()
        expected_set = set(range(expected_ranks)) if expected_ranks > 0 else set()
        max_retries = self.evidence_max_retries
        vllm_config = getattr(self._sched, "vllm_config", None)
        router_url = recovery_router_url(
            getattr(vllm_config, "kv_transfer_config", None)
        )
        now = self._now()
        state_rank = {"unproven": 0, "isolated": 1, "terminated": 2}
        for rid, (raw_reason, epoch) in list(self.report_reasons.items()):
            ep_str = str(epoch or "")
            deadline = self.evidence_deadlines.get(rid)
            if deadline is not None and now >= deadline:
                self._retire_evidence_entry(rid, leg.value, ep_str, mark_expired=True)
                continue
            key = (rid, leg.value)
            ranks_map = self.report_evidence.get((rid, ep_str)) or {}
            valid = {
                rank: state
                for rank, state in ranks_map.items()
                if isinstance(rank, int)
                and not isinstance(rank, bool)
                and rank in expected_set
            }
            if leg is RecoveryLeg.PREFILL:
                state, confirmed = self._prefill_leg_evidence(valid, expected_set)
            else:
                state, confirmed = self._decode_leg_evidence(
                    rid, ep_str, valid, expected_set
                )
            confirmed_tuple = tuple(str(rank) for rank in sorted(confirmed))
            if state.is_safe_proof() and (
                expected_ranks <= 0 or len(confirmed_tuple) != expected_ranks
            ):
                state = RecoveryLegState.UNPROVEN
                confirmed_tuple = tuple(
                    str(rank)
                    for rank, value in valid.items()
                    if value in ("terminated", "isolated")
                )
            report_tuple = (ep_str, state.value, confirmed_tuple)
            should_dispatch = False
            with self.evidence_lock:
                if self.evidence_permanent.get(key) == ep_str:
                    self._retire_evidence_entry(
                        rid, leg.value, ep_str, mark_expired=False, lock_held=True
                    )
                    continue
                previous = self.evidence_reported.get(key)
                if previous is not None and previous[0] == ep_str:
                    if previous[1] == "terminated":
                        self._retire_evidence_entry(
                            rid, leg.value, ep_str, mark_expired=False, lock_held=True
                        )
                        continue
                    if previous[1] == "isolated" and state.value != "terminated":
                        continue
                    if previous[1] == state.value and previous[2] == confirmed_tuple:
                        continue
                active = self.evidence_inflight.get(key)
                if active is not None and active[0] == ep_str:
                    if active[1] == "terminated":
                        continue
                    if active[1] == "isolated" and state.value != "terminated":
                        continue
                    if active[1] == state.value and active[2] == confirmed_tuple:
                        continue
                retry_info = self.evidence_retries.get(key)
                if retry_info is not None and retry_info[0] == ep_str:
                    prev_retry_state = retry_info[3] if len(retry_info) >= 4 else ""
                    if state_rank.get(state.value, 0) > state_rank.get(
                        prev_retry_state, 0
                    ):
                        self.evidence_retries.pop(key, None)
                    elif retry_info[1] >= max_retries or now < retry_info[2]:
                        continue
                should_dispatch = True
            if not should_dispatch:
                continue
            raw_scope = self.report_scopes.get(rid)
            if not raw_scope:
                continue
            scope = parse_recovery_scope(raw_scope, router_url=router_url)
            if scope is None:
                continue
            with self.evidence_lock:
                if self.evidence_permanent.get(key) == ep_str:
                    self._retire_evidence_entry(
                        rid, leg.value, ep_str, mark_expired=False, lock_held=True
                    )
                    continue
                previous = self.evidence_reported.get(key)
                if previous is not None and previous[0] == ep_str:
                    if previous[1] == "terminated":
                        self._retire_evidence_entry(
                            rid, leg.value, ep_str, mark_expired=False, lock_held=True
                        )
                        continue
                    if previous[1] == "isolated" and state.value != "terminated":
                        continue
                    if previous[1] == state.value and previous[2] == confirmed_tuple:
                        continue
                active = self.evidence_inflight.get(key)
                if active is not None and active[0] == ep_str:
                    if active[1] == "terminated":
                        continue
                    if active[1] == "isolated" and state.value != "terminated":
                        continue
                    if active[1] == state.value and active[2] == confirmed_tuple:
                        continue
                if (
                    len(self.evidence_inflight) >= _MAX_ENTRIES
                    and key not in self.evidence_inflight
                ):
                    self.evidence_inflight.pop(next(iter(self.evidence_inflight)))
                self.evidence_inflight[key] = report_tuple
                attempt_gen = self.attempt_gens.get(rid, 0)

            try:
                failure_reason = WriteFailureReason(str(raw_reason or ""))
            except ValueError:
                failure_reason = WriteFailureReason.WRITE_FAILED
            detail = (f"{leg.value} ranks {','.join(confirmed_tuple)} {state.value}")[
                :512
            ]
            evidence = FailureLegEvidence(
                state=state,
                ranks_total=max(0, expected_ranks),
                ranks_confirmed=confirmed_tuple,
                detail=detail,
            )
            failure = WriteFailure(
                reason=failure_reason,
                request_id=rid,
                epoch=ep_str,
                rank=(min(confirmed) if confirmed else -1),
                detail=f"leg={leg.value}",
            )
            log_message = (
                "PUSH_REG recovery evidence report req_id=%s "
                "logical_request_id=%s route_attempt_id=%s write_epoch=%s "
                "leg=%s failure_kind=%s state=%s ranks_confirmed=%d "
                "ranks_total=%d"
            )
            log_args = (
                rid,
                scope.logical_request_id,
                scope.route_attempt_id,
                ep_str,
                leg.value,
                failure_reason.value,
                state.value,
                len(confirmed_tuple),
                max(0, expected_ranks),
            )
            if state.is_safe_proof():
                logger.info(log_message, *log_args)
            else:
                logger.warning(log_message, *log_args)
            self._dispatch_report(
                scope,
                failure,
                leg,
                evidence,
                report_key=key,
                report_tuple=report_tuple,
                attempt_gen=attempt_gen,
            )
            with self.evidence_lock:
                prev_after = self.evidence_reported.get(key)
                if self.evidence_permanent.get(key) == ep_str or (
                    prev_after is not None
                    and prev_after[0] == ep_str
                    and prev_after[1] == "terminated"
                ):
                    self._retire_evidence_entry(
                        rid, leg.value, ep_str, mark_expired=False, lock_held=True
                    )

    # --- RegistrationSafety application --- #

    def apply_safety(self, output: Any, meta: Any, finished: set[str]) -> None:
        if not self.enabled:
            return
        sched = self._sched
        expected_ranks = self.expected_ranks()
        expected_set = set(range(expected_ranks)) if expected_ranks > 0 else set()
        meta_failure_reasons = getattr(meta, "write_failure_reasons", None) or {}

        failed_recv_keys: set[tuple[str, str]] = set()
        for item in getattr(meta, "write_recv_failed", ()) or ():
            if len(item) >= 2:
                f_rid, f_epoch = str(item[0]), str(item[1])
                if f_rid and f_epoch and f_rid not in finished:
                    failed_recv_keys.add((f_rid, f_epoch))
        for f_rid, f_epoch in failed_recv_keys:
            self.retry_pending.pop((f_rid, f_epoch), None)
            self.recv_settled.pop((f_rid, f_epoch), None)
            self.retry_sync_sent.discard((f_rid, f_epoch))
            reason = str(
                meta_failure_reasons.get(f_rid) or WriteFailureReason.WRITE_FAILED.value
            )
            self.reject_write_retry(f_rid, f_epoch, reason)

        for item in getattr(meta, "write_retry_requests", ()) or ():
            if len(item) >= 3:
                rid, old_epoch, rank = item[0], item[1], int(item[2])
            else:
                rid, old_epoch, rank = item[0], item[1], 0
            if rid in finished or (rid, old_epoch) in failed_recv_keys:
                continue
            self.retry_pending.setdefault((rid, old_epoch), set()).add(rank)

        for item in getattr(meta, "write_recv_settled", ()) or ():
            if len(item) >= 3:
                s_rid, s_epoch, s_rank = str(item[0]), str(item[1]), int(item[2])
                if (
                    s_rid
                    and s_epoch
                    and s_rid not in finished
                    and (s_rid, s_epoch) not in failed_recv_keys
                ):
                    self.recv_settled.setdefault((s_rid, s_epoch), set()).add(s_rank)
                    if (
                        (s_rid, s_epoch) in self.retry_pending
                        and (s_rid, s_epoch) in self.retry_sync_sent
                        and s_rank not in self.retry_pending[(s_rid, s_epoch)]
                        and (s_rid, s_epoch) not in self.retry_sync_pending
                    ):
                        self.retry_sync_pending.append((s_rid, s_epoch))

        deadlines = sched._push_registration_deadlines
        for (rid, old_epoch), ranks in list(self.retry_pending.items()):
            if rid in finished:
                self.retry_pending.pop((rid, old_epoch), None)
                self.retry_sync_sent.discard((rid, old_epoch))
                continue
            if not expected_set:
                self.retry_pending.pop((rid, old_epoch), None)
                self.retry_sync_sent.discard((rid, old_epoch))
                self.reject_write_retry(
                    rid, old_epoch, WriteFailureReason.RELIABLE_UNSUPPORTED.value
                )
                continue
            if not expected_set <= ranks:
                deadline = deadlines.get(rid)
                if deadline is not None and self._now() >= deadline:
                    self.retry_pending.pop((rid, old_epoch), None)
                    self.recv_settled.pop((rid, old_epoch), None)
                    self.retry_sync_sent.discard((rid, old_epoch))
                    self.reject_write_retry(
                        rid, old_epoch, WriteFailureReason.RETRY_EXHAUSTED.value
                    )
                    continue
                if (rid, old_epoch) not in self.retry_sync_sent:
                    self.retry_sync_sent.add((rid, old_epoch))
                    self.retry_sync_pending.append((rid, old_epoch))
                continue
            self.retry_pending.pop((rid, old_epoch), None)
            self.recv_settled.pop((rid, old_epoch), None)
            self.retry_sync_sent.discard((rid, old_epoch))
            self.maybe_mint_write_retry(rid, old_epoch)

        for (rid, epoch), settled_ranks in list(self.recv_settled.items()):
            if rid in finished:
                self.recv_settled.pop((rid, epoch), None)
                continue
            if (rid, epoch) in self.retry_pending or (
                rid,
                epoch,
            ) in self.retry_sync_sent:
                continue
            if expected_set and expected_set <= settled_ranks:
                self.recv_settled.pop((rid, epoch), None)
                self.recv_commit_pending.append((rid, epoch))

        generation_results = getattr(meta, "write_generation_results", None)
        if generation_results:
            finished_gate = sched._store_recovery_gate.finished_reqs
            for rid, epoch, reg_seq, rank, success in generation_results:
                rid_str = str(rid)
                if rid_str in finished_gate or rid_str in self.generation_released:
                    continue
                if (
                    len(self.generation_results) >= _MAX_ENTRIES
                    and rid_str not in self.generation_results
                ):
                    self.generation_results.pop(next(iter(self.generation_results)))
                entry = self.generation_results.setdefault(rid_str, {})
                key = (str(epoch), int(reg_seq))
                entry.setdefault(key, {})[int(rank)] = bool(success)
            for rid, entry in list(self.generation_results.items()):
                if rid in self.generation_released or not entry or rid in finished_gate:
                    continue
                if not expected_set:
                    continue
                max_seq = max(seq for _epoch, seq in entry)
                for epoch, seq in [k for k in entry if k[1] == max_seq]:
                    ranks_map = entry[(epoch, seq)]
                    if ranks_map.keys() >= expected_set and all(
                        ranks_map[rank] for rank in expected_set
                    ):
                        if (
                            len(self.generation_released) >= _MAX_ENTRIES
                            and rid not in self.generation_released
                        ):
                            self.generation_released.pop(
                                next(iter(self.generation_released))
                            )
                        self.generation_released[rid] = (epoch, seq)
                        self.generation_results.pop(rid, None)
                        if rid not in self.release_pending:
                            self.release_pending.append(rid)
                        logger.info(
                            "PUSH_REG final generation complete req=%s epoch=%s seq=%s",
                            rid,
                            epoch,
                            seq,
                        )
                        break

        failures = getattr(meta, "write_failure_reasons", None)
        failure_epochs = getattr(meta, "write_failure_epochs", None)
        if isinstance(failures, dict) and failures:
            for rid, reason in failures.items():
                if not isinstance(rid, str) or not rid or not reason:
                    continue
                ep_hint = (
                    str(failure_epochs.get(rid) or "")
                    if isinstance(failure_epochs, dict)
                    else ""
                )
                if self._is_evidence_finalized(rid, ep_hint):
                    continue
                if len(self.failures) >= _MAX_ENTRIES and rid not in self.failures:
                    self.failures.pop(next(iter(self.failures)))
                self.failures[rid] = reason
        if isinstance(failure_epochs, dict) and failure_epochs:
            for rid, epoch in failure_epochs.items():
                if not isinstance(rid, str) or not rid:
                    continue
                ep_str = str(epoch or "")
                if not ep_str or self._is_evidence_finalized(rid, ep_str):
                    continue
                if (
                    len(self.failure_epochs) >= _MAX_ENTRIES
                    and rid not in self.failure_epochs
                ):
                    self.failure_epochs.pop(next(iter(self.failure_epochs)))
                if rid not in self.failure_epochs or (
                    isinstance(failures, dict) and failures.get(rid)
                ):
                    self.failure_epochs[rid] = ep_str

        self.record_failure_context(meta)
        self.record_drain_evidence(meta)
        sched._store_recovery_gate.apply_staging_states(meta, expected_set)
        self.maybe_report_evidence()

    # --- Lifecycle hooks --- #

    def on_connector_output_done(
        self,
        finished_sending: set[str],
        finished_recving: set[str],
        failed_recving: set[str],
    ) -> None:
        if not self.enabled:
            return
        for req_id in finished_sending:
            self.generation_results.pop(req_id, None)
            self.generation_released.pop(req_id, None)
            self.inflight_sends.pop(req_id, None)
            if req_id not in self.report_reasons:
                self.failures.pop(req_id, None)
                self.failure_epochs.pop(req_id, None)
        for req_id in finished_sending | finished_recving:
            if (
                req_id in failed_recving
                or req_id in self.report_reasons
                or req_id in self.failures
                or req_id in self.scopes
            ):
                continue
            self.report_scopes.pop(req_id, None)
            self.evidence_deadlines.pop(req_id, None)
            self.evidence_epochs.pop(req_id, None)

    def clear_request(
        self, rid: str, *, preserve_generation_results: bool = False
    ) -> None:
        if not self.enabled and not self.reg_allocations_by_epoch:
            return
        self.reg_registration_templates.pop(rid, None)
        self.scopes.pop(rid, None)
        self.scope_pending.pop(rid, None)
        self.scoped_req_pending.discard(rid)
        if not preserve_generation_results:
            self.failures.pop(rid, None)
            self.failure_epochs.pop(rid, None)
        self.evidence_epochs.pop(rid, None)
        self.retry_used.discard(rid)
        isolated = self._sched._reg_isolated
        for key in [
            k
            for k in self.reg_allocations_by_epoch
            if k[0] == rid and k not in isolated
        ]:
            self.reg_allocations_by_epoch.pop(key, None)
        if not preserve_generation_results:
            self.generation_results.pop(rid, None)
            self.generation_released.pop(rid, None)
        for mapping in (self.retry_pending, self.recv_settled):
            for key in [k for k in mapping if k[0] == rid]:
                mapping.pop(key, None)
        for key in [k for k in self.retry_sync_sent if k[0] == rid]:
            self.retry_sync_sent.discard(key)
        self.retry_sync_pending[:] = [
            item for item in self.retry_sync_pending if item[0] != rid
        ]
        self.recv_commit_pending[:] = [
            item for item in self.recv_commit_pending if item[0] != rid
        ]

    def note_inflight_sends(self, reqs_to_send: dict[str, float] | None) -> None:
        if not self.enabled or not reqs_to_send or not self.report_scopes:
            return
        now = self._now()
        for send_rid, lease_dl in reqs_to_send.items():
            if send_rid not in self.report_scopes:
                continue
            if len(self.inflight_sends) >= _MAX_ENTRIES and (
                send_rid not in self.inflight_sends
            ):
                expired_k = next(
                    (k for k, dl in self.inflight_sends.items() if now >= dl), None
                )
                self.inflight_sends.pop(
                    expired_k
                    if expired_k is not None
                    else next(iter(self.inflight_sends)),
                    None,
                )
            self.inflight_sends[send_rid] = float(lease_dl)

    def has_pending_work(self) -> bool:
        if not self.enabled:
            return False
        return bool(
            self.release_pending
            or self.retry_sync_pending
            or self.recv_commit_pending
            or self.retry_rejections
            or self.pending_evidence_probes()
        )

    def populate_meta(self, meta: Any) -> None:
        if not self.enabled:
            return
        is_consumer = self._report_leg() is RecoveryLeg.DECODE
        if is_consumer:
            # Decode workers only need a boolean membership hint for multi-rank
            # gen=0 sync; never broadcast recovery_credential to D workers.
            if self.scoped_req_pending:
                meta.write_recovery_scoped_reqs = tuple(sorted(self.scoped_req_pending))
                self.scoped_req_pending.clear()
            self.scope_pending.clear()
        else:
            if self.scope_pending:
                meta.write_recovery_scopes = dict(self.scope_pending)
                self.scope_pending.clear()
            self.scoped_req_pending.clear()
        if self.retry_rejections:
            meta.write_retry_rejections = tuple(self.retry_rejections)
            self.retry_rejections.clear()
        if self.retry_sync_pending:
            meta.write_retry_sync_reqs = tuple(dict.fromkeys(self.retry_sync_pending))
            self.retry_sync_pending.clear()
        if self.recv_commit_pending:
            meta.write_recv_commit_reqs = tuple(dict.fromkeys(self.recv_commit_pending))
            self.recv_commit_pending.clear()
        evidence_probes = self.pending_evidence_probes(advance=True)
        if evidence_probes:
            meta.write_recovery_evidence_probes = evidence_probes
        if self.release_pending:
            meta.write_recovery_release_reqs = tuple(
                dict.fromkeys(self.release_pending)
            )
            self.release_pending.clear()
