# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-to-worker tracking of batch-level ``do_remote_decode`` status.

Pure PD ``kv_producer`` workers may still receive local requests that do not
set ``kv_transfer_params["do_remote_decode"] = True``. To keep speculative
draft skipping strictly safe (for both greedy and probabilistic
``draft_logits`` rejection sampling), the scheduler computes a per-step
``all_remote_decode`` flag over all scheduled requests in the step and
propagates it via ``kv_connector_metadata``.
"""

from __future__ import annotations

from typing import Any


def record_request_remote_decode(tracker: set[str], request: Any) -> None:
    """Record whether ``request`` is marked ``do_remote_decode=True``."""
    req_id = getattr(request, "request_id", None)
    if not req_id:
        return
    params = getattr(request, "kv_transfer_params", None)
    if isinstance(params, dict) and bool(params.get("do_remote_decode")):
        tracker.add(req_id)
    else:
        tracker.discard(req_id)


def discard_request_remote_decode(tracker: set[str], request: Any) -> None:
    """Remove a finished or aborted request from the remote-decode tracker."""
    req_id = getattr(request, "request_id", None)
    if req_id:
        tracker.discard(req_id)


def compute_batch_all_remote_decode(
    tracker: set[str],
    scheduler_output: Any,
) -> bool:
    """Return True iff the scheduled step is non-empty and every request is remote-decode.

    Covers newly scheduled requests, chunked-prefill continuations, and resumed
    requests. Prunes ``finished_req_ids`` that are no longer active in this step
    after computing the batch flag so the tracker remains bounded.
    """
    scheduled_ids: set[str] = set()
    for new_req in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
        req_id = getattr(new_req, "req_id", None)
        if req_id is not None:
            scheduled_ids.add(req_id)
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is not None:
        for req_id in getattr(cached, "req_ids", None) or ():
            if req_id is not None:
                scheduled_ids.add(req_id)
    num_sched = getattr(scheduler_output, "num_scheduled_tokens", None)
    if isinstance(num_sched, dict):
        for req_id, n_toks in num_sched.items():
            if n_toks:
                scheduled_ids.add(req_id)

    all_remote = bool(scheduled_ids) and scheduled_ids.issubset(tracker)

    finished_ids = getattr(scheduler_output, "finished_req_ids", None)
    if finished_ids:
        for req_id in finished_ids:
            if req_id not in scheduled_ids:
                tracker.discard(req_id)
    return all_remote


def extract_all_remote_decode_from_metadata(meta: Any) -> bool | None:
    """Unwrap ``MultiKVConnectorMetadata`` and extract boolean ``all_remote_decode``.

    Returns:
      - ``True`` if at least one metadata object provides a boolean
        ``all_remote_decode`` and all such objects report ``True``.
      - ``False`` if any metadata object reports ``all_remote_decode=False``.
      - ``None`` if no metadata object declares a boolean ``all_remote_decode``.
    """
    if meta is None:
        return None
    children = getattr(meta, "metadata", None)
    if isinstance(children, (tuple, list)):
        found = False
        for child in children:
            val = extract_all_remote_decode_from_metadata(child)
            if val is None:
                continue
            found = True
            if not val:
                return False
        return True if found else None
    val = getattr(meta, "all_remote_decode", None)
    if isinstance(val, bool):
        return val
    return None
