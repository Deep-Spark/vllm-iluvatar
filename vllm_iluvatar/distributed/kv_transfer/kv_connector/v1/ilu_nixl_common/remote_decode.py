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


def _effective_max_tokens(request: Any) -> int | None:
    """Return the request's effective generation limit, or None if unknown."""
    max_tokens = getattr(request, "max_tokens", None)
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
        return max_tokens
    return None


def request_skips_local_decode(request: Any) -> bool:
    """True iff ``request`` is remote-decode AND stops after at most 1 token.

    vLLM's ``check_stop`` terminates a request immediately after the first
    sampled token whenever ``request.max_tokens <= 1`` (evaluated before
    ``min_tokens`` and repetition checks). Requests with ``do_remote_decode=True``
    whose effective ``max_tokens`` exceeds 1 (for example when
    ``_truncate_request_for_prefill`` leaves ``max_tokens`` unchanged for
    ``backoff == 0`` or ``num_prompt_tokens <= backoff``) or is unknown may
    continue decoding locally on P and consume draft tokens / probabilistic
    ``draft_logits`` on the next step, so they must retain full draft sampling.
    """
    params = getattr(request, "kv_transfer_params", None)
    if not (isinstance(params, dict) and bool(params.get("do_remote_decode"))):
        return False
    max_tokens = _effective_max_tokens(request)
    return max_tokens is not None and 0 <= max_tokens <= 1


def record_request_remote_decode(tracker: set[str], request: Any) -> None:
    """Record whether ``request`` is safe to skip local draft verification on P."""
    req_id = getattr(request, "request_id", None)
    if not req_id:
        return
    if request_skips_local_decode(request):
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
