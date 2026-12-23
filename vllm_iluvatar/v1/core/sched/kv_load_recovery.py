# SPDX-License-Identifier: Apache-2.0
"""Scoped CPU recovery for Prefill Mooncake Store KV load failures.

Only a Prefill request whose async Mooncake Store load was actually emitted
(``IluMooncakeStoreScheduler._pending_async_loads``), whose aggregated
``failed_recving`` arrived after every worker finished, and whose sibling
direct-buffer NIXL push state proves no chunk was sent and the registration budget still
holds is recovered by rewinding ``num_computed_tokens`` and reusing the
upstream ``WAITING_FOR_REMOTE_KVS`` release and reschedule path. Everything
else keeps the upstream fail-closed behaviour.
"""

from __future__ import annotations

from typing import Any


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


def _leaf_classes():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
        IluMooncakeStoreConnector,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        IluNixlPushConnector,
    )

    return IluMooncakeStoreConnector, IluNixlPushConnector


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
    mooncake_cls, nixl_cls = _leaf_classes()
    owner = _resolve_owner_connector(connector, req_id)
    if owner is None or not isinstance(owner, mooncake_cls):
        return None
    nixl_schedulers: list[Any] = []
    for leaf in leaves:
        if leaf is owner:
            continue
        if not isinstance(leaf, nixl_cls):
            return None
        nixl_scheduler = getattr(leaf, "connector_scheduler", None)
        if nixl_scheduler is None:
            return None
        nixl_schedulers.append(nixl_scheduler)
    mooncake_scheduler = getattr(owner, "connector_scheduler", None)
    if mooncake_scheduler is None:
        return None
    return mooncake_scheduler, nixl_schedulers


def _nixl_has_request_state(nixl_scheduler: Any, req_id: str) -> bool:
    for attr in (
        "_chunk_candidates",
        "_chunk_committed",
        "_reqs_need_send",
        "_reqs_need_recv",
        "_push_registration_deadlines",
        "_push_pending_registrations",
        "_reg_allocations",
        "_store_recovery_blocked_reqs",
        "_finished_request_blocks",
        "_newly_finished_push_blocks",
        "_chunk_blocks",
        "_aborted_chunk_send_reqs",
        "_reqs_not_processed",
    ):
        state = getattr(nixl_scheduler, attr, None)
        if state is not None and req_id in state:
            return True
    return False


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
    mooncake_cls, nixl_cls = _leaf_classes()
    connector = scheduler.connector
    # NIXL may consume do_remote_prefill during allocation.
    # A waiting request's selected NIXL owner identifies the remote receive.
    owner = _resolve_owner_connector(connector, req_id)
    return isinstance(owner, nixl_cls) and any(
        isinstance(leaf, mooncake_cls) for leaf in _leaf_connectors(connector) or ()
    )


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


def apply_store_load_recovery(scheduler: Any, req_id: str) -> None:
    """Rewind a validated request onto the upstream recompute path."""
    targets = resolve_store_recovery_targets(scheduler, req_id)
    if targets is None:
        return
    request = getattr(scheduler, "requests", {}).get(req_id)
    if request is None:
        return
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
        recovered = getattr(nixl_scheduler, "_store_recovered_reqs", None)
        if isinstance(recovered, (set, frozenset)) and req_id in recovered:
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
