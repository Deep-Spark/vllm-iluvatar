# SPDX-License-Identifier: Apache-2.0
"""Align PP draft tokens with the bonus row required by speculative decode."""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import wraps
from typing import Any

from vllm_iluvatar.ilu_patch import general_patch as p

from . import ScheduleTransform, SourceEdit

# PP can advance the computed position until its sampled token comes back.
# A negative budget must take the same path as a zero budget.
_IDLE_CHECK = re.compile(r"(?m)^(?P<indent>[ \t]*)if num_new_tokens == 0:")
_IDLE_CHECK_FIXED = re.compile(r"(?m)^[ \t]*if num_new_tokens <= 0:")


def _validate_idle_guard(source: str) -> None:
    if _IDLE_CHECK.search(source) or not _IDLE_CHECK_FIXED.search(source):
        raise RuntimeError(
            "Expected Scheduler.schedule nonpositive token budget guards"
        )


def _plan_idle_guard(source: str) -> tuple[SourceEdit, ...]:
    edits = tuple(
        SourceEdit(
            match.start(), match.end(), match["indent"] + "if num_new_tokens <= 0:"
        )
        for match in _IDLE_CHECK.finditer(source)
    )
    if not edits:
        _validate_idle_guard(source)
    return edits


SCHEDULE_TRANSFORM = ScheduleTransform(
    plan=_plan_idle_guard, validate=_validate_idle_guard
)


def _align_computed_for_drafts(scheduler: Any, draft_token_ids: Any) -> None:
    """Restore drafts+bonus schedule shape; drop drafts if PP is still ahead.

    When ``computed == tokens`` and nothing is in flight, roll ``computed``
    back one so the next schedule is ``num_sched = drafts + 1``.

    When ``computed == tokens`` but ``num_in_flight_tokens > 0``, a sample
    for that position is still in the PP queue. Rewinding would schedule
    another verify from the same token and emit it twice. Drop the drafts
    instead of rewinding.

    When ``computed > tokens``, PP is still ahead — drop drafts.
    """
    for req_id in draft_token_ids.req_ids:
        request = scheduler.requests.get(req_id)
        if request is None or request.is_finished() or not request.spec_token_ids:
            continue
        pending = request.num_tokens + request.num_output_placeholders
        in_flight = int(getattr(request, "num_in_flight_tokens", 0) or 0)
        if request.num_computed_tokens > pending or (
            request.num_computed_tokens == pending and in_flight > 0
        ):
            request.spec_token_ids = []
        elif request.num_computed_tokens == pending:
            request.num_computed_tokens -= 1


def _wrap_update_draft_token_ids(original: Callable[..., None]) -> Callable[..., None]:
    @wraps(original)
    def update_draft_token_ids(self, draft_token_ids) -> None:
        original(self, draft_token_ids)
        _align_computed_for_drafts(self, draft_token_ids)

    return update_draft_token_ids


def register() -> None:
    p.register_once(__name__, _apply, detail="PP speculative draft and bonus alignment")


def _apply() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler.update_draft_token_ids, "_ilu_pp_spec_draft_patched", False):
        return
    wrapped = _wrap_update_draft_token_ids(Scheduler.update_draft_token_ids)
    wrapped._ilu_pp_spec_draft_patched = True  # type: ignore[attr-defined]
    Scheduler.update_draft_token_ids = wrapped  # type: ignore[method-assign]
