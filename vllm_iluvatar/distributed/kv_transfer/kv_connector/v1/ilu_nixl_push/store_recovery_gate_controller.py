# SPDX-License-Identifier: Apache-2.0
"""Host-Staging & Store-load recovery gate controller (scheduler side).

Encapsulates AILFP-76 direct-buffer Store recovery and preoutput Host-Staging
drain/isolation gate state previously mixed into ``IluNixlPushConnectorScheduler``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from vllm.logger import init_logger

from .metadata import staging_state_severity

logger = init_logger(__name__)

_MAX_ENTRIES = 4096
_VALID_STAGING_STATES = frozenset(
    {"safe", "drained", "isolated", "pending", "blocked_drained", "blocked"}
)


def _normalize_staging_state(value: Any) -> str:
    state = str(value or "blocked").strip().lower()
    if state in _VALID_STAGING_STATES:
        return state
    return "blocked"


class StoreRecoveryGateController:
    """Scheduler-side state machine for Mooncake Store load recovery gating.

    Decouples two orthogonal decisions:
    1. Recompute eligibility (bounded by deadline, registration budget, and
       cancellation/blocked markers).
    2. Post-cancel DMA/D2H drain safety (continues probing worker ranks until
       every rank proves source pages are no longer read, even after recompute
       eligibility has expired).
    """

    def __init__(self, scheduler: Any) -> None:
        self._sched = scheduler
        self.probe_fence_seq: int = 0
        self.probe_fences: dict[str, int] = {}
        self.fenced: set[str] = set()
        self.gate_states: dict[str, str] = {}
        self.recompute_blocked: set[str] = set()
        self.cancel_drain_reqs: set[str] = set()
        self.probe_reqs: set[str] = set()
        self.blocked_workers: set[str] = set()
        self.reset_reqs: list[str] = []
        self.generation: dict[str, int] = {}
        self.had_chunks_reqs: set[str] = set()
        self.finished_reqs: set[str] = set()
        self.pending_cleanup: set[str] = set()
        self.blocked_reqs: set[str] = set()
        self.recovered_reqs: set[str] = set()
        self.no_write_ranks: dict[str, set[int]] = {}
        self.isolation_provider: Callable[[str], bool] | None = None

    def _now(self) -> float:
        now_fn = getattr(self._sched, "_now", None)
        if callable(now_fn):
            return float(now_fn())
        return time.perf_counter()

    # --- AILFP-76 & Store recovery markers --- #

    def note_blocked(self, req_ids: Any) -> None:
        values = {rid for rid in req_ids or () if isinstance(rid, str) and rid}
        if values:
            self.blocked_reqs.update(values)

    def note_no_write(self, ranks_by_req: Any) -> None:
        """Record worker-rank proofs that a recovered request never wrote."""
        for rid, ranks in (ranks_by_req or {}).items():
            if not isinstance(rid, str) or not rid:
                continue
            if not isinstance(ranks, (set, frozenset, list, tuple)):
                continue
            valid = {
                int(rank)
                for rank in ranks
                if isinstance(rank, int) and not isinstance(rank, bool)
            }
            if valid:
                self.no_write_ranks.setdefault(rid, set()).update(valid)

    def is_recovered(self, req_id: str) -> bool:
        return req_id in self.recovered_reqs

    def is_blocked(self, req_id: str) -> bool:
        return req_id in self.blocked_reqs

    def is_fenced(self, req_id: str) -> bool:
        return req_id in self.fenced

    def is_finished(self, req_id: str) -> bool:
        return req_id in self.finished_reqs

    def expected_ranks(self) -> int:
        vllm_config = getattr(self._sched, "vllm_config", None)
        parallel = getattr(vllm_config, "parallel_config", None)
        tp = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
        pp = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
        pcp = int(getattr(parallel, "prefill_context_parallel_size", 1) or 1)
        dcp = int(getattr(parallel, "decode_context_parallel_size", 1) or 1)
        # A non-sharded producer ignores all PCP replicas except rank zero.
        return max(1, tp * pp * (pcp if dcp > 1 else 1))

    def no_write_confirmed(self, req_id: str) -> bool:
        ranks = self.no_write_ranks.get(req_id)
        if not ranks:
            return False
        return all(rank in ranks for rank in range(self.expected_ranks()))

    def budget_ok(self, req_id: str) -> bool:
        admitted = self._sched._producer_admitted_at
        if req_id not in admitted:
            return False
        timeout = float(self._sched._push_registration_timeout)
        lease = float(self._sched._kv_lease_duration)
        margin = max(lease, 60.0)
        elapsed = self._now() - float(admitted[req_id])
        return elapsed + margin < timeout

    def can_recover_store_load(self, req_id: str) -> bool:
        """Direct-buffer (AILFP-76) recovery safety predicate."""
        sched = self._sched
        if sched._host_staging_producer:
            return False
        if req_id in self.blocked_reqs:
            return False
        candidate = sched._chunk_candidates.get(req_id)
        if not isinstance(candidate, dict):
            return False
        if req_id in sched._chunk_committed:
            return False
        if (
            req_id in sched._reqs_need_send
            or req_id in sched._finished_request_blocks
            or req_id in sched._newly_finished_push_blocks
            or req_id in sched._chunk_blocks
            or req_id in sched._aborted_chunk_send_reqs
            or req_id in sched._reqs_not_processed
        ):
            return False
        if candidate.get("next_chunk_index", 0) != 0:
            return False
        if candidate.get("emitted_tokens", 0) != 0:
            return False
        if any(candidate.get("emitted_target_blocks") or ()):
            return False
        if any(candidate.get("emitted_quant_blocks") or ()):
            return False
        return self.budget_ok(req_id)

    def on_recovered(self, req_id: str) -> None:
        sched = self._sched
        self.recovered_reqs.add(req_id)
        self.no_write_ranks.pop(req_id, None)
        sched._hit_prefix.pop(req_id, None)
        sched._requantize_pending.pop(req_id, None)
        sched._chunk_blocks.pop(req_id, None)
        self.blocked_reqs.discard(req_id)
        self.recompute_blocked.discard(req_id)
        self.cancel_drain_reqs.discard(req_id)
        self.fenced.discard(req_id)
        self.probe_reqs.discard(req_id)
        self.probe_fences.pop(req_id, None)
        self.gate_states.pop(req_id, None)
        self.had_chunks_reqs.discard(req_id)
        self.finished_reqs.discard(req_id)
        self.pending_cleanup.discard(req_id)
        self.generation[req_id] = int(self.generation.get(req_id, 0) or 0) + 1
        if req_id not in self.reset_reqs:
            self.reset_reqs.append(req_id)
        sched._invalidate_pool_claims(req_id)
        sched._chunk_committed.discard(req_id)
        candidate = sched._chunk_candidates.get(req_id)
        if not isinstance(candidate, dict):
            return
        num_groups = len(sched._chunk_block_sizes)
        if num_groups <= 0:
            num_groups = len(candidate.get("emitted_target_blocks") or ())
        candidate["next_chunk_index"] = 0
        candidate["emitted_tokens"] = 0
        candidate["emitted_target_blocks"] = [0] * num_groups
        candidate["emitted_quant_blocks"] = [0] * num_groups

    def _active_for_eviction(self, req_id: str) -> bool:
        return (
            req_id in self.probe_reqs
            or req_id in self.probe_fences
            or req_id in self.fenced
            or req_id in self.pending_cleanup
            or req_id in self.cancel_drain_reqs
        )

    def _evict_inactive(self, container: set[str]) -> bool:
        for stale in list(container):
            if not self._active_for_eviction(stale):
                container.discard(stale)
                return True
        return False

    def _had_chunks(self, req_id: str, *, include_fenced: bool = True) -> bool:
        sched = self._sched
        if req_id in self.had_chunks_reqs or req_id in self.probe_reqs:
            return True
        if include_fenced and req_id in self.fenced:
            return True
        if req_id in self.probe_fences or req_id in sched._chunk_committed:
            return True
        if (
            req_id in sched._reqs_need_send
            or req_id in sched._finished_request_blocks
            or req_id in sched._newly_finished_push_blocks
            or req_id in sched._chunk_blocks
        ):
            return True
        candidate = sched._chunk_candidates.get(req_id)
        return isinstance(candidate, dict) and (
            candidate.get("next_chunk_index", 0) != 0
            or candidate.get("emitted_tokens", 0) != 0
            or any(candidate.get("emitted_target_blocks") or ())
            or any(candidate.get("emitted_quant_blocks") or ())
        )

    def _ensure_probe_fence(self, req_id: str, *, force_new: bool = False) -> int:
        if force_new or req_id not in self.probe_fences:
            self.probe_fence_seq += 1
            seq = self.probe_fence_seq
            if (
                len(self.probe_fences) >= _MAX_ENTRIES
                and req_id not in self.probe_fences
            ):
                for stale_rid in list(self.probe_fences):
                    if stale_rid not in self.probe_reqs:
                        self.probe_fences.pop(stale_rid, None)
                        break
            self.probe_fences[req_id] = seq
            logger.warning(
                "PUSH_REG store recovery gate probe req_id=%s fence=%s state=%s",
                req_id,
                seq,
                self.gate_states.get(req_id) or "pending",
            )
            return seq
        return self.probe_fences[req_id]

    def gate(self, req_id: str, *, for_cancel_drain: bool = False) -> str:
        """Atomically fence new chunk arming and report Host Staging safety.

        Returns ``safe`` / ``drained`` / ``isolated`` / ``pending`` / ``blocked``.
        When ``for_cancel_drain=True``, recompute deadline/budget expiry does
        not block probing: the gate continues polling worker drain status until
        all ranks confirm source KV blocks are no longer read.
        """
        sched = self._sched
        if not sched._write_recovery_enabled:
            if for_cancel_drain and not self._had_chunks(req_id, include_fenced=False):
                return "safe"
            return "safe" if self.can_recover_store_load(req_id) else "blocked"

        was_fenced = req_id in self.fenced
        self.fenced.add(req_id)
        if not was_fenced:
            logger.warning(
                "PUSH_REG store recovery gate fence req_id=%s state=fenced",
                req_id,
            )

        if for_cancel_drain:
            self.cancel_drain_reqs.add(req_id)

        cached = self.gate_states.get(req_id)
        if not for_cancel_drain:
            if req_id in self.recompute_blocked or cached in (
                "blocked",
                "blocked_drained",
            ):
                return "blocked"
            deadline = sched._push_registration_deadlines.get(req_id)
            if deadline is not None and self._now() >= deadline:
                self.recompute_blocked.add(req_id)
                logger.warning(
                    "PUSH_REG store recovery gate blocked req_id=%s state=blocked "
                    "reason=deadline",
                    req_id,
                )
                return "blocked"
            if req_id in sched._producer_admitted_at and not self.budget_ok(req_id):
                self.recompute_blocked.add(req_id)
                logger.warning(
                    "PUSH_REG store recovery gate blocked req_id=%s state=blocked "
                    "reason=budget",
                    req_id,
                )
                return "blocked"

        had_chunks = self._had_chunks(req_id, include_fenced=was_fenced)
        if had_chunks:
            if len(self.had_chunks_reqs) >= _MAX_ENTRIES and (
                req_id not in self.had_chunks_reqs
            ):
                self._evict_inactive(self.had_chunks_reqs)
            self.had_chunks_reqs.add(req_id)
        sched._chunk_candidates.pop(req_id, None)
        sched._chunk_blocks.pop(req_id, None)
        if not had_chunks:
            if for_cancel_drain:
                self.cancel_drain_reqs.discard(req_id)
            return "safe"
        if cached in ("drained", "isolated", "safe"):
            if for_cancel_drain:
                self.cancel_drain_reqs.discard(req_id)
            return cached
        if for_cancel_drain and cached == "blocked_drained":
            self.cancel_drain_reqs.discard(req_id)
            return "drained"

        provider = self.isolation_provider
        if callable(provider):
            try:
                if provider(req_id):
                    self.gate_states[req_id] = "isolated"
                    if for_cancel_drain:
                        self.cancel_drain_reqs.discard(req_id)
                    return "isolated"
            except Exception:
                self.recompute_blocked.add(req_id)
                logger.warning(
                    "PUSH_REG store recovery gate blocked req_id=%s state=blocked "
                    "reason=provider_error",
                    req_id,
                )
                if not for_cancel_drain:
                    return "blocked"

        # If a cancelled request previously saw "blocked" while D2H was still
        # active, keep probing under an active fence until all ranks drain.
        if for_cancel_drain and cached == "blocked":
            self.gate_states.pop(req_id, None)
            self._ensure_probe_fence(req_id, force_new=req_id not in self.probe_reqs)
            self.probe_reqs.add(req_id)
            return "pending"

        self._ensure_probe_fence(req_id)
        self.probe_reqs.add(req_id)
        return cached if cached == "pending" else "pending"

    def on_blocked(self, req_id: str) -> None:
        sched = self._sched
        self.note_blocked([req_id])
        self.recompute_blocked.add(req_id)
        self.fenced.add(req_id)
        previous = self.gate_states.get(req_id)
        if req_id not in self.cancel_drain_reqs:
            self.gate_states[req_id] = "blocked"
            self.probe_reqs.discard(req_id)
            self.probe_fences.pop(req_id, None)
        if previous != "blocked":
            logger.warning(
                "PUSH_REG store recovery blocked req_id=%s state=blocked reason=worker",
                req_id,
            )
        self.blocked_workers.add(req_id)
        self.pending_cleanup.add(req_id)
        sched._invalidate_pool_claims(req_id)
        sched._chunk_candidates.pop(req_id, None)
        sched._chunk_blocks.pop(req_id, None)

    def apply_staging_states(self, meta: Any, expected_p_set: set[int]) -> None:
        staging_states = getattr(meta, "staging_states", None)
        staging_entries = getattr(meta, "staging_state_entries", None)
        if not (
            (isinstance(staging_states, dict) and staging_states) or staging_entries
        ):
            return
        candidate_rids = set(staging_states or ()) | {
            item[0]
            for item in (staging_entries or ())
            if isinstance(item, tuple) and len(item) == 4 and isinstance(item[0], str)
        }
        for rid in candidate_rids:
            if rid not in self.probe_reqs:
                continue
            current_fence = self.probe_fences.get(rid)
            if current_fence is None:
                continue
            current_entries: dict[int, str] = {}
            if isinstance(staging_entries, (set, frozenset, list, tuple)):
                for item in staging_entries:
                    if not (isinstance(item, tuple) and len(item) == 4):
                        continue
                    e_rid, e_rank, e_fence, e_state = item
                    if e_rid != rid or e_fence != current_fence:
                        continue
                    if not isinstance(e_rank, int) or isinstance(e_rank, bool):
                        continue
                    state = _normalize_staging_state(e_state)
                    old = current_entries.get(e_rank)
                    if old is None or staging_state_severity(
                        state
                    ) > staging_state_severity(old):
                        current_entries[e_rank] = state
            if not current_entries:
                continue
            valid = (
                {
                    rank: state
                    for rank, state in current_entries.items()
                    if rank in expected_p_set
                }
                if expected_p_set
                else {}
            )
            if any(state == "blocked" for state in valid.values()):
                normalized = "blocked"
            elif (
                expected_p_set
                and expected_p_set <= valid.keys()
                and all(
                    state in ("safe", "drained", "isolated", "blocked_drained")
                    for state in valid.values()
                )
            ):
                normalized = max(valid.values(), key=staging_state_severity)
            else:
                normalized = "pending"
            self.gate_states[rid] = normalized
            if normalized in ("blocked", "blocked_drained"):
                self.recompute_blocked.add(rid)
            if normalized != "pending":
                gate_message = (
                    "PUSH_REG store recovery gate converged req_id=%s "
                    "fence=%s ranks_reported=%d ranks_expected=%d state=%s"
                )
                gate_args = (
                    rid,
                    current_fence,
                    len(valid),
                    len(expected_p_set),
                    normalized,
                )
                if normalized in ("blocked", "blocked_drained"):
                    logger.warning(gate_message, *gate_args)
                else:
                    logger.info(gate_message, *gate_args)
            if normalized in ("safe", "drained", "isolated", "blocked_drained") or (
                normalized == "blocked" and rid not in self.cancel_drain_reqs
            ):
                self.probe_reqs.discard(rid)

    def is_gate_active(self, rid: str) -> bool:
        if (
            rid in self.probe_reqs
            or rid in self.pending_cleanup
            or rid in self.blocked_workers
            or rid in self.cancel_drain_reqs
        ):
            return True
        if rid not in self.fenced:
            return False
        state = self.gate_states.get(rid)
        return not (
            state in ("blocked", "blocked_drained")
            or rid in self.blocked_reqs
            or rid in self.recompute_blocked
        )

    def mark_finished(self, rid: str) -> None:
        if len(self.finished_reqs) >= _MAX_ENTRIES and rid not in self.finished_reqs:
            self._evict_inactive(self.finished_reqs)
        self.finished_reqs.add(rid)

    def clear(self, rid: str) -> None:
        self.gate_states.pop(rid, None)
        self.generation.pop(rid, None)
        self.probe_fences.pop(rid, None)
        self.no_write_ranks.pop(rid, None)
        self.had_chunks_reqs.discard(rid)
        self.finished_reqs.discard(rid)
        self.pending_cleanup.discard(rid)
        self.fenced.discard(rid)
        self.probe_reqs.discard(rid)
        self.blocked_workers.discard(rid)
        self.blocked_reqs.discard(rid)
        self.recompute_blocked.discard(rid)
        self.cancel_drain_reqs.discard(rid)
        if rid in self.reset_reqs:
            self.reset_reqs[:] = [value for value in self.reset_reqs if value != rid]
        recorded = getattr(self._sched, "_pool_recorded_blocks", None)
        if isinstance(recorded, dict):
            recorded.pop(rid, None)

    def clear_on_request_finished(self, rid: str, *, preserve_gate: bool) -> None:
        if preserve_gate:
            self.mark_finished(rid)
        else:
            self.clear(rid)
        self.blocked_reqs.discard(rid)
        self.recovered_reqs.discard(rid)
        self.no_write_ranks.pop(rid, None)

    def has_pending_work(self) -> bool:
        return bool(
            self.probe_reqs
            or self.blocked_workers
            or self.pending_cleanup
            or self.reset_reqs
        )

    def populate_meta(self, meta: Any) -> None:
        if self.recovered_reqs:
            meta.store_recovered_reqs = tuple(sorted(self.recovered_reqs))
        if self.probe_reqs:
            meta.store_recovery_probes = tuple(sorted(self.probe_reqs))
            meta.store_recovery_probe_fences = {
                rid: int(self.probe_fences[rid])
                for rid in sorted(self.probe_reqs)
                if rid in self.probe_fences
            }
        if self.blocked_workers:
            meta.store_recovery_blocked_reqs = tuple(sorted(self.blocked_workers))
            self.blocked_workers.clear()
        if self.pending_cleanup:
            for rid in list(self.pending_cleanup):
                if rid not in self.cancel_drain_reqs:
                    self.clear(rid)
            self.pending_cleanup.clear()
        if self.reset_reqs:
            meta.store_recovery_reset_reqs = tuple(dict.fromkeys(self.reset_reqs))
            self.reset_reqs.clear()
