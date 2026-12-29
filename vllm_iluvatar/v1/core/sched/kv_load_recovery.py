# SPDX-License-Identifier: Apache-2.0
"""Scoped CPU recovery for Prefill Mooncake Store KV load failures.

Two related paths share the same upstream ``WAITING_FOR_REMOTE_KVS`` release
and reschedule machinery:

* AILFP-76 direct-buffer recovery: an async Mooncake Store load that actually
  emitted ``_pending_async_loads`` and whose sibling NIXL push state proves no
  chunk was sent and the registration budget still holds.  Everything else
  keeps the upstream fail-closed behaviour.
* Preoutput recovery (``enable_preoutput_recovery``): sync Store hits are held
  behind a per-request preload gate until every participating rank finishes,
  and host-staging Store failures are routed through the NIXL shared
  drain/isolation gate before the same logical request recomputes its bad
  external prefix locally.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

STORE_RECOVERY_SAFE = "safe"
STORE_RECOVERY_DRAINED = "drained"
STORE_RECOVERY_ISOLATED = "isolated"
STORE_RECOVERY_PENDING = "pending"
STORE_RECOVERY_BLOCKED = "blocked"
STORE_RECOVERY_TERMINAL_STATES = frozenset(
    {STORE_RECOVERY_SAFE, STORE_RECOVERY_DRAINED, STORE_RECOVERY_ISOLATED}
)
STORE_RECOVERY_RELEASABLE_STATES = STORE_RECOVERY_TERMINAL_STATES

_PENDING_ATTR = "_ilu_preoutput_recovery_pending"
_BLOCKED_NOW_ATTR = "_ilu_preoutput_recovery_blocked_now"
_BLOCKED_REASON_ATTR = "_ilu_preoutput_recovery_blocked_reasons"


def _leaf_connectors(connector: Any) -> list[Any] | None:
    children = getattr(connector, "sub_connectors", None)
    if isinstance(children, (list, tuple)):
        leaves: list[Any] = []
        for child in children:
            nested = _leaf_connectors(child)
            if nested is None:
                return None
            leaves.extend(nested)
        return leaves
    if connector is None:
        return []
    return [connector]


def _is_multi_connector(connector: Any) -> bool:
    return isinstance(getattr(connector, "sub_connectors", None), (list, tuple))


def _resolve_owner_connector(connector: Any, req_id: str) -> Any | None:
    """Follow ``MultiConnector._requests_to_connector`` down to the load owner."""
    current = connector
    seen: set[int] = set()
    while current is not None and _is_multi_connector(current):
        if id(current) in seen:
            return None
        seen.add(id(current))
        mapping = getattr(current, "_requests_to_connector", None)
        if not isinstance(mapping, dict):
            return None
        index = mapping.get(req_id)
        children = getattr(current, "sub_connectors", ())
        if not isinstance(index, int) or not 0 <= index < len(children):
            return None
        current = children[index]
    return current


def _is_store_recovery_connector(connector: Any) -> bool:
    sched = getattr(connector, "connector_scheduler", None)
    return (
        sched is not None
        and callable(getattr(sched, "pending_async_load", None))
        and callable(getattr(sched, "mark_failed_external_hit", None))
        and callable(getattr(sched, "clear_store_recovery_state", None))
    )


def _is_nixl_push_recovery_connector(connector: Any) -> bool:
    sched = getattr(connector, "connector_scheduler", None)
    return (
        sched is not None
        and callable(getattr(sched, "has_active_request_state", None))
        and callable(getattr(sched, "has_delayed_release", None))
    )


def has_store_recovery_enabled(scheduler: Any) -> bool:
    """O(1) fast-path check: True only when recompute or preoutput recovery is on."""
    if getattr(scheduler, "recompute_kv_load_failures", False):
        return True
    if _pending_map(scheduler):
        return True
    blocked = getattr(scheduler, _BLOCKED_NOW_ATTR, None)
    if isinstance(blocked, set) and blocked:
        return True
    connector = getattr(scheduler, "connector", None)
    if connector is None:
        return False
    leaves = _leaf_connectors(connector)
    if not leaves:
        return False
    for leaf in leaves:
        sched = getattr(leaf, "connector_scheduler", None)
        if sched is not None and getattr(sched, "preoutput_recovery", False):
            return True
    return False


def resolve_store_recovery_targets(
    scheduler: Any, req_id: str
) -> tuple[Any, list[Any]] | None:
    """Return ``(mooncake_scheduler, nixl_push_schedulers)`` for a safe request."""
    connector = getattr(scheduler, "connector", None)
    if connector is None:
        return None
    leaves = _leaf_connectors(connector)
    if not leaves:
        return None
    owner = _resolve_owner_connector(connector, req_id)
    if owner is None or not _is_store_recovery_connector(owner):
        return None
    nixl_schedulers: list[Any] = []
    for leaf in leaves:
        if leaf is owner:
            continue
        if not _is_nixl_push_recovery_connector(leaf):
            return None
        nixl_schedulers.append(leaf.connector_scheduler)
    return owner.connector_scheduler, nixl_schedulers


def _nixl_has_request_state(nixl_scheduler: Any, req_id: str) -> bool:
    checker = getattr(nixl_scheduler, "has_active_request_state", None)
    if callable(checker):
        return bool(checker(req_id))
    return True


def async_store_recovery_targets(
    scheduler: Any, req_id: str
) -> tuple[Any, list[Any]] | None:
    """Identify the async Store paths subject to scoped recompute."""
    from vllm.v1.request import RequestStatus

    request = scheduler.requests.get(req_id)
    if request is None or request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
        return None
    targets = resolve_store_recovery_targets(scheduler, req_id)
    if targets is None:
        return None
    mooncake_scheduler, nixl_schedulers = targets
    if not mooncake_scheduler.load_async:
        return None
    return mooncake_scheduler, nixl_schedulers


def is_prefill_nixl_receive_failure(scheduler: Any, req_id: str) -> bool:
    """A Decode-style NIXL failure on a Store-enabled Prefill must fail."""
    from vllm.v1.request import RequestStatus

    request = scheduler.requests.get(req_id)
    if request is None or request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
        return False
    if scheduler.vllm_config.kv_transfer_config.kv_role != "kv_producer":
        return False
    connector = scheduler.connector
    # NIXL may consume do_remote_prefill during allocation.
    # A waiting request's selected NIXL owner identifies the remote receive.
    owner = _resolve_owner_connector(connector, req_id)
    return _is_nixl_push_recovery_connector(owner) and any(
        _is_store_recovery_connector(leaf) for leaf in _leaf_connectors(connector) or ()
    )


def _store_recovery_base(
    scheduler: Any, kv_output: Any, req_id: str
) -> tuple[Any, Any, list[Any], dict[str, Any]] | None:
    """Shared source/lifecycle safety checks for a Store load failure."""
    failed = getattr(kv_output, "failed_recving", None) or ()
    finished = getattr(kv_output, "finished_recving", None) or ()
    if req_id not in failed or req_id not in finished:
        return None
    request = getattr(scheduler, "requests", {}).get(req_id)
    if request is None:
        return None
    from vllm.v1.request import RequestStatus

    if request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
        return None
    params = getattr(request, "kv_transfer_params", None)
    if not isinstance(params, dict):
        return None
    if not params.get("do_remote_decode") or params.get("do_remote_prefill"):
        return None
    targets = resolve_store_recovery_targets(scheduler, req_id)
    if targets is None:
        return None
    mooncake_scheduler, nixl_schedulers = targets
    pending_fn = getattr(mooncake_scheduler, "pending_async_load", None)
    if not callable(pending_fn):
        return None
    pending = pending_fn(req_id)
    if not isinstance(pending, dict):
        return None
    if pending.get("kvpool_cached_tokens") != getattr(
        request, "num_computed_tokens", None
    ):
        return None
    allocated = pending.get("allocated_block_ids") or ()
    if not any(allocated):
        return None
    return request, mooncake_scheduler, nixl_schedulers, pending


def should_recover_store_load(scheduler: Any, kv_output: Any, req_id: str) -> bool:
    """Return True only when every source/lifecycle safety condition holds."""
    failed = getattr(kv_output, "failed_recving", None) or ()
    finished = getattr(kv_output, "finished_recving", None) or ()
    if req_id not in failed or req_id not in finished:
        return False
    targets = async_store_recovery_targets(scheduler, req_id)
    if targets is None:
        return False
    mooncake_scheduler, nixl_schedulers = targets
    request = scheduler.requests[req_id]
    params = request.kv_transfer_params or {}
    if params.get("do_remote_prefill") or (
        not params.get("do_remote_decode") and params.get("remote_engine_id")
    ):
        return False
    pending_fn = getattr(mooncake_scheduler, "pending_async_load", None)
    if not callable(pending_fn):
        return False
    pending = pending_fn(req_id)
    if not isinstance(pending, dict):
        return False
    if pending.get("kvpool_cached_tokens") != getattr(
        request, "num_computed_tokens", None
    ):
        return False
    allocated = pending.get("allocated_block_ids") or ()
    if not any(allocated):
        return False
    if nixl_schedulers and not params.get("do_remote_decode"):
        return not any(_nixl_has_request_state(n, req_id) for n in nixl_schedulers)
    for nixl_scheduler in nixl_schedulers:
        checker = getattr(nixl_scheduler, "can_recover_store_load", None)
        if not callable(checker) or not checker(req_id):
            return False
    return True


def should_attempt_preoutput_store_recovery(
    scheduler: Any, kv_output: Any, req_id: str
) -> bool:
    """Return True for an explicitly enabled preoutput recovery request."""
    base = _store_recovery_base(scheduler, kv_output, req_id)
    if base is None:
        return False
    _, mooncake_scheduler, _, pending = base
    if not getattr(mooncake_scheduler, "preoutput_recovery", False):
        return False
    return bool(
        pending.get("preload_gate") or getattr(mooncake_scheduler, "load_async", False)
    )


def preoutput_recovery_recompute_allowed(scheduler: Any) -> bool:
    """Only an effective explicit P recompute policy may locally recompute."""
    return bool(getattr(scheduler, "recompute_kv_load_failures", False))


def _normalize_gate_state(value: Any) -> str:
    if not isinstance(value, str):
        return STORE_RECOVERY_BLOCKED
    state = value.strip().lower()
    if state in STORE_RECOVERY_TERMINAL_STATES or state == STORE_RECOVERY_PENDING:
        return state
    return STORE_RECOVERY_BLOCKED


def _combine_gate_states(states: list[str]) -> str:
    if not states:
        return STORE_RECOVERY_SAFE
    if STORE_RECOVERY_BLOCKED in states:
        return STORE_RECOVERY_BLOCKED
    if STORE_RECOVERY_PENDING in states:
        return STORE_RECOVERY_PENDING
    if STORE_RECOVERY_ISOLATED in states:
        return STORE_RECOVERY_ISOLATED
    if STORE_RECOVERY_DRAINED in states:
        return STORE_RECOVERY_DRAINED
    return STORE_RECOVERY_SAFE


def _query_nixl_schedulers(
    nixl_schedulers: list[Any], req_id: str, *, for_cancel_drain: bool = False
) -> str:
    if not nixl_schedulers:
        return STORE_RECOVERY_SAFE
    states: list[str] = []
    for nixl_scheduler in nixl_schedulers:
        gate = getattr(nixl_scheduler, "store_load_recovery_gate", None)
        if callable(gate):
            try:
                if for_cancel_drain:
                    try:
                        raw = gate(req_id, for_cancel_drain=True)
                    except TypeError:
                        raw = gate(req_id)
                else:
                    raw = gate(req_id)
                states.append(_normalize_gate_state(raw))
            except Exception:
                states.append(STORE_RECOVERY_BLOCKED)
            continue
        checker = getattr(nixl_scheduler, "can_recover_store_load", None)
        if callable(checker):
            try:
                ok = bool(checker(req_id))
            except Exception:
                ok = False
            states.append(STORE_RECOVERY_SAFE if ok else STORE_RECOVERY_BLOCKED)
        else:
            states.append(STORE_RECOVERY_BLOCKED)
    return _combine_gate_states(states)


def query_nixl_recovery_gate(
    scheduler: Any,
    req_id: str,
    nixl_schedulers: list[Any] | None = None,
    *,
    for_cancel_drain: bool = False,
) -> str:
    """Query the NIXL shared gate; fail closed when the protocol is unknown."""
    if nixl_schedulers is None:
        targets = resolve_store_recovery_targets(scheduler, req_id)
        if targets is None:
            return STORE_RECOVERY_BLOCKED
        _, nixl_schedulers = targets
    return _query_nixl_schedulers(
        nixl_schedulers, req_id, for_cancel_drain=for_cancel_drain
    )


def _pending_map(scheduler: Any, *, create: bool = False) -> dict[str, dict[str, Any]]:
    pending = getattr(scheduler, _PENDING_ATTR, None)
    if isinstance(pending, dict):
        return pending
    if not create:
        return {}
    pending = {}
    setattr(scheduler, _PENDING_ATTR, pending)
    return pending


def mark_preoutput_recovery_pending(
    scheduler: Any,
    req_id: str,
    *,
    finished_seen: bool = True,
) -> None:
    pending = _pending_map(scheduler, create=True)
    targets = resolve_store_recovery_targets(scheduler, req_id)
    nixl_schedulers = targets[1] if targets is not None else []
    pending[req_id] = {
        "finished_seen": bool(finished_seen),
        "nixl_schedulers": list(nixl_schedulers),
    }
    if targets is None:
        return
    mooncake_scheduler, _ = targets
    marker = getattr(mooncake_scheduler, "mark_async_load_recovery_pending", None)
    if callable(marker):
        marker(req_id)


def pop_preoutput_recovery_pending(
    scheduler: Any, req_id: str
) -> dict[str, Any] | None:
    return _pending_map(scheduler).pop(req_id, None)


def pending_preoutput_recovery_ids(scheduler: Any) -> set[str]:
    return set(_pending_map(scheduler))


def clear_preoutput_recovery_state(scheduler: Any, req_id: str) -> None:
    pop_preoutput_recovery_pending(scheduler, req_id)
    leaves = _leaf_connectors(getattr(scheduler, "connector", None)) or ()
    for leaf in leaves:
        mooncake_scheduler = getattr(leaf, "connector_scheduler", None)
        clear_fn = getattr(mooncake_scheduler, "clear_store_recovery_state", None)
        if callable(clear_fn):
            clear_fn(req_id)


def mark_preoutput_recovery_blocked_now(
    scheduler: Any, req_id: str, *, reason: str = "gate_blocked"
) -> None:
    blocked = getattr(scheduler, _BLOCKED_NOW_ATTR, None)
    if not isinstance(blocked, set):
        blocked = set()
        setattr(scheduler, _BLOCKED_NOW_ATTR, blocked)
    blocked.add(req_id)
    reasons = getattr(scheduler, _BLOCKED_REASON_ATTR, None)
    if not isinstance(reasons, dict):
        reasons = {}
        setattr(scheduler, _BLOCKED_REASON_ATTR, reasons)
    reasons[req_id] = reason


def take_preoutput_recovery_blocked_now(scheduler: Any) -> set[str]:
    blocked = getattr(scheduler, _BLOCKED_NOW_ATTR, None)
    if not isinstance(blocked, set):
        return set()
    setattr(scheduler, _BLOCKED_NOW_ATTR, set())
    return blocked


def take_preoutput_recovery_blocked_reasons(scheduler: Any) -> dict[str, str]:
    reasons = getattr(scheduler, _BLOCKED_REASON_ATTR, None)
    if not isinstance(reasons, dict):
        return {}
    setattr(scheduler, _BLOCKED_REASON_ATTR, {})
    return reasons


def notify_nixl_recovery_blocked(scheduler: Any, req_id: str) -> None:
    leaves = _leaf_connectors(getattr(scheduler, "connector", None))
    if not leaves:
        return
    for leaf in leaves:
        nixl_scheduler = getattr(leaf, "connector_scheduler", None)
        note = getattr(nixl_scheduler, "on_store_load_recovery_blocked", None)
        if callable(note):
            note(req_id)


def apply_store_load_recovery(
    scheduler: Any, req_id: str, *, gate_state: str | None = None
) -> bool:
    """Rewind a validated request onto the upstream recompute path."""
    targets = resolve_store_recovery_targets(scheduler, req_id)
    if targets is None:
        return False
    request = getattr(scheduler, "requests", {}).get(req_id)
    if request is None:
        return False
    prev_computed_tokens = getattr(request, "num_computed_tokens", None)
    request.num_computed_tokens = 0
    scheduler.failed_recving_kv_req_ids.add(req_id)
    mooncake_scheduler, nixl_schedulers = targets
    marker = getattr(mooncake_scheduler, "mark_failed_external_hit", None)
    if callable(marker):
        marker(req_id)
    params = getattr(request, "kv_transfer_params", None) or {}
    if params.get("do_remote_decode"):
        for nixl_scheduler in nixl_schedulers:
            notify = getattr(nixl_scheduler, "on_store_load_recovered", None)
            if callable(notify):
                notify(req_id)
    logger.info(
        "Store load recovery req_id=%s action=rewind_recompute "
        "prev_computed_tokens=%s gate_state=%s",
        req_id,
        prev_computed_tokens,
        gate_state or "unknown",
    )
    return True


def fail_blocked_store_recovery(
    scheduler: Any,
    req_ids: Any,
    engine_core_outputs: Any,
    *,
    reasons: dict[str, str] | None = None,
) -> None:
    """Fail a blocked recovery request closed and emit its error output."""
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
    from vllm.v1.request import RequestStatus

    reasons = reasons or {}
    for req_id in sorted(req_ids):
        request = getattr(scheduler, "requests", {}).get(req_id)
        reason = reasons.get(req_id)
        if reason is None:
            if request is None:
                reason = "request_missing"
            elif request.is_finished():
                reason = "already_finished"
            else:
                reason = "gate_blocked"
        logger.warning(
            "Store load recovery req_id=%s action=fail_closed reason=%s",
            req_id,
            reason,
        )
        clear_preoutput_recovery_state(scheduler, req_id)
        if request is None or request.is_finished():
            continue
        notify_nixl_recovery_blocked(scheduler, req_id)
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            scheduler.finished_recving_kv_req_ids.add(req_id)
        scheduler.failed_recving_kv_req_ids.discard(req_id)
        finished = scheduler.finish_requests({req_id}, RequestStatus.FINISHED_ERROR)
        for req in finished:
            output = EngineCoreOutput(
                request_id=req.request_id,
                new_token_ids=[],
                finish_reason=req.get_finished_reason(),
                events=req.take_events(),
                trace_headers=getattr(req, "trace_headers", None),
            )
            if not isinstance(engine_core_outputs, dict):
                continue
            client_index = getattr(req, "client_index", 0)
            container = engine_core_outputs.get(client_index)
            if container is None:
                container = EngineCoreOutputs(outputs=[output])
                engine_core_outputs[client_index] = container
            else:
                container.outputs.append(output)
            finished_requests = getattr(container, "finished_requests", None)
            if isinstance(finished_requests, set):
                finished_requests.add(req.request_id)
            else:
                container.finished_requests = {req.request_id}
            finished_dict = getattr(scheduler, "finished_req_ids_dict", None)
            if isinstance(finished_dict, dict):
                for values in finished_dict.values():
                    if isinstance(values, set):
                        values.discard(req.request_id)


def _log_recovery_decision(
    log_fn: Any,
    req_id: str,
    *,
    state: str,
    request_finished: bool,
    recompute_allowed: bool,
    decision: str,
) -> None:
    log_fn(
        "Preoutput store recovery req_id=%s state=%s request_finished=%s "
        "recompute_allowed=%s decision=%s",
        req_id,
        state,
        request_finished,
        recompute_allowed,
        decision,
    )


def note_preoutput_recovery_pending_hold(
    scheduler: Any,
    req_id: str,
    *,
    state: str,
    recompute_allowed: bool,
) -> None:
    """Record and log the initial pending hold transition without double-polling."""
    entry = _pending_map(scheduler).get(req_id)
    if not isinstance(entry, dict):
        return
    if entry.get("last_state") != state:
        entry["last_state"] = state
        _log_recovery_decision(
            logger.info,
            req_id,
            state=state,
            request_finished=False,
            recompute_allowed=recompute_allowed,
            decision="hold",
        )


def _nixl_holds_delayed_release(
    scheduler: Any,
    req_id: str,
    *,
    nixl_schedulers: list[Any] | None = None,
) -> bool:
    """Return True if a sibling NIXL scheduler still owns delayed release."""
    if nixl_schedulers is None:
        targets = resolve_store_recovery_targets(scheduler, req_id)
        if targets is None:
            return False
        _, schedulers = targets
    else:
        schedulers = nixl_schedulers
    for ns in schedulers:
        checker = getattr(ns, "has_delayed_release", None)
        if callable(checker) and checker(req_id):
            return True
    return False


def process_preoutput_recovery_after_update(
    scheduler: Any,
    engine_core_outputs: Any,
    *,
    skip_newly_pending: set[str] | None = None,
) -> Any:
    """Poll pending gates and finish blocked requests after upstream update."""
    from vllm.v1.request import RequestStatus

    blocked = take_preoutput_recovery_blocked_now(scheduler)
    reasons = take_preoutput_recovery_blocked_reasons(scheduler)
    pending = _pending_map(scheduler)
    recompute_allowed = preoutput_recovery_recompute_allowed(scheduler)
    if pending:
        for req_id in list(pending):
            entry = pending.get(req_id) or {}
            nixl_schedulers = entry.get("nixl_schedulers")
            if not isinstance(nixl_schedulers, list):
                nixl_schedulers = None
            request = getattr(scheduler, "requests", {}).get(req_id)
            if request is None:
                clear_preoutput_recovery_state(scheduler, req_id)
                notify_nixl_recovery_blocked(scheduler, req_id)
                continue
            if request.is_finished():
                state = query_nixl_recovery_gate(
                    scheduler,
                    req_id,
                    nixl_schedulers=nixl_schedulers,
                    for_cancel_drain=True,
                )
                if state not in STORE_RECOVERY_RELEASABLE_STATES:
                    # pending/blocked/unknown do not prove the old D2H or
                    # WRITE stopped reading the source pages. Keep holding and
                    # poll again; a late safe proof or the connector's own
                    # delayed-release path reclaims the blocks later.
                    if entry.get("cancel_hold_state") != state:
                        entry["cancel_hold_state"] = state
                        _log_recovery_decision(
                            logger.warning
                            if state == STORE_RECOVERY_BLOCKED
                            else logger.info,
                            req_id,
                            state=state,
                            request_finished=True,
                            recompute_allowed=recompute_allowed,
                            decision="hold_after_cancel",
                        )
                    continue
                clear_preoutput_recovery_state(scheduler, req_id)
                notify_nixl_recovery_blocked(scheduler, req_id)
                scheduler.finished_recving_kv_req_ids.discard(req_id)
                scheduler.failed_recving_kv_req_ids.discard(req_id)
                connector_holds_release = _nixl_holds_delayed_release(
                    scheduler, req_id, nixl_schedulers=nixl_schedulers
                )
                if not connector_holds_release and req_id in scheduler.requests:
                    free_blocks = getattr(scheduler, "_free_blocks", None)
                    if callable(free_blocks):
                        free_blocks(request)
                _log_recovery_decision(
                    logger.info,
                    req_id,
                    state=state,
                    request_finished=True,
                    recompute_allowed=recompute_allowed,
                    decision=(
                        "defer_release_after_cancel"
                        if connector_holds_release
                        else "release_after_cancel"
                    ),
                )
                continue
            if request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
                clear_preoutput_recovery_state(scheduler, req_id)
                notify_nixl_recovery_blocked(scheduler, req_id)
                continue
            scheduler.finished_recving_kv_req_ids.discard(req_id)
            if skip_newly_pending and req_id in skip_newly_pending:
                # Gate was already polled in _handle_failed_recving during this
                # same scheduler step; avoid polling it a second time.
                continue
            state = query_nixl_recovery_gate(
                scheduler, req_id, nixl_schedulers=nixl_schedulers
            )
            if state in STORE_RECOVERY_TERMINAL_STATES:
                if recompute_allowed and apply_store_load_recovery(
                    scheduler, req_id, gate_state=state
                ):
                    pending.pop(req_id, None)
                    if entry.get("finished_seen"):
                        scheduler.finished_recving_kv_req_ids.add(req_id)
                    _log_recovery_decision(
                        logger.info,
                        req_id,
                        state=state,
                        request_finished=False,
                        recompute_allowed=recompute_allowed,
                        decision="rewind_recompute",
                    )
                else:
                    clear_preoutput_recovery_state(scheduler, req_id)
                    blocked.add(req_id)
                    reasons[req_id] = (
                        "rewind_failed"
                        if recompute_allowed
                        else "recompute_not_allowed"
                    )
                    _log_recovery_decision(
                        logger.warning,
                        req_id,
                        state=state,
                        request_finished=False,
                        recompute_allowed=recompute_allowed,
                        decision="fail_closed",
                    )
            elif state == STORE_RECOVERY_PENDING:
                if entry.get("last_state") != state:
                    entry["last_state"] = state
                    _log_recovery_decision(
                        logger.info,
                        req_id,
                        state=state,
                        request_finished=False,
                        recompute_allowed=recompute_allowed,
                        decision="hold",
                    )
                continue
            else:
                clear_preoutput_recovery_state(scheduler, req_id)
                blocked.add(req_id)
                reasons[req_id] = "gate_blocked"
                _log_recovery_decision(
                    logger.warning,
                    req_id,
                    state=state,
                    request_finished=False,
                    recompute_allowed=recompute_allowed,
                    decision="fail_closed",
                )
    if blocked:
        fail_blocked_store_recovery(
            scheduler, blocked, engine_core_outputs, reasons=reasons
        )
    return engine_core_outputs


def collect_blocked_recovery_req_ids(meta: Any) -> set[str]:
    """Collect NIXL cancellation/expiry markers from worker metadata."""
    blocked: set[str] = set()
    _collect_blocked(meta, blocked, set())
    return blocked


def _collect_blocked(meta: Any, blocked: set[str], seen: set[int]) -> None:
    if meta is None or id(meta) in seen:
        return
    seen.add(id(meta))
    for attr in ("cancelled_producers", "expired_registrations"):
        values = getattr(meta, attr, None)
        if isinstance(values, (set, frozenset, list, tuple)):
            blocked.update(v for v in values if isinstance(v, str))
    nested = getattr(meta, "metadata", None)
    if isinstance(nested, (list, tuple)):
        for child in nested:
            _collect_blocked(child, blocked, seen)


def collect_no_write_recovery_ranks(meta: Any) -> dict[str, set[int]]:
    """Collect per-request worker ranks proving no WRITE was ever submitted."""
    ranks: dict[str, set[int]] = {}
    _collect_no_write(meta, ranks, set())
    return ranks


def _collect_no_write(meta: Any, ranks: dict[str, set[int]], seen: set[int]) -> None:
    if meta is None or id(meta) in seen:
        return
    seen.add(id(meta))
    values = getattr(meta, "no_write_confirmations", None)
    if isinstance(values, (set, frozenset, list, tuple)):
        for item in values:
            if (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and isinstance(item[0], str)
                and isinstance(item[1], int)
                and not isinstance(item[1], bool)
            ):
                ranks.setdefault(item[0], set()).add(item[1])
    nested = getattr(meta, "metadata", None)
    if isinstance(nested, (list, tuple)):
        for child in nested:
            _collect_no_write(child, ranks, seen)


def _is_active_pending_store_candidate(scheduler: Any, req_id: str) -> bool:
    """Active P-only Store request: pending load or proven recovered."""
    request = getattr(scheduler, "requests", {}).get(req_id)
    if request is None:
        return False
    is_finished = getattr(request, "is_finished", None)
    if callable(is_finished) and is_finished():
        return False
    params = getattr(request, "kv_transfer_params", None)
    if not isinstance(params, dict):
        return False
    if not params.get("do_remote_decode") or params.get("do_remote_prefill"):
        return False
    targets = resolve_store_recovery_targets(scheduler, req_id)
    if targets is None:
        return False
    mooncake_scheduler, nixl_schedulers = targets
    pending_fn = getattr(mooncake_scheduler, "is_async_load_pending", None)
    if callable(pending_fn) and pending_fn(req_id):
        return True
    if req_id in _pending_map(scheduler):
        return True
    return _is_recovered_store_candidate(scheduler, req_id)


def _is_recovered_store_candidate(scheduler: Any, req_id: str) -> bool:
    """Active P-only request already marked recovered by the NIXL scheduler."""
    request = getattr(scheduler, "requests", {}).get(req_id)
    if request is None:
        return False
    is_finished = getattr(request, "is_finished", None)
    if callable(is_finished) and is_finished():
        return False
    params = getattr(request, "kv_transfer_params", None)
    if not isinstance(params, dict):
        return False
    if not params.get("do_remote_decode") or params.get("do_remote_prefill"):
        return False
    targets = resolve_store_recovery_targets(scheduler, req_id)
    if targets is None:
        return False
    _, nixl_schedulers = targets
    for nixl_scheduler in nixl_schedulers:
        checker = getattr(nixl_scheduler, "is_store_recovered_request", None)
        if callable(checker) and checker(req_id):
            return True
    return False


def note_nixl_recovery_blocked_from_output(scheduler: Any, kv_output: Any) -> None:
    """Record NIXL-side D cancellation/expiry markers before upstream handling."""
    meta = getattr(kv_output, "kv_connector_worker_meta", None)
    blocked = collect_blocked_recovery_req_ids(meta)
    confirmations = collect_no_write_recovery_ranks(meta)
    if not blocked and not confirmations:
        return
    active = {
        req_id
        for req_id in blocked
        if _is_active_pending_store_candidate(scheduler, req_id)
    }
    if active:
        note_nixl_recovery_blocked(scheduler, active)
    active_no_write = {
        req_id: ranks
        for req_id, ranks in confirmations.items()
        if _is_recovered_store_candidate(scheduler, req_id)
    }
    if active_no_write:
        note_nixl_recovery_no_write(scheduler, active_no_write)


def note_nixl_recovery_blocked(scheduler: Any, blocked: Any) -> None:
    leaves = _leaf_connectors(getattr(scheduler, "connector", None))
    if not leaves:
        return
    for leaf in leaves:
        nixl_scheduler = getattr(leaf, "connector_scheduler", None)
        note = getattr(nixl_scheduler, "note_store_recovery_blocked", None)
        if callable(note):
            note(blocked)


def note_nixl_recovery_no_write(scheduler: Any, ranks_by_req: Any) -> None:
    leaves = _leaf_connectors(getattr(scheduler, "connector", None))
    if not leaves:
        return
    for leaf in leaves:
        nixl_scheduler = getattr(leaf, "connector_scheduler", None)
        note = getattr(nixl_scheduler, "note_store_recovery_no_write", None)
        if callable(note):
            note(ranks_by_req)
