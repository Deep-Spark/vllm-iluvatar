# SPDX-License-Identifier: Apache-2.0
"""Reserve KV capacity for in-flight loads on push-capable connectors."""

import textwrap
from typing import Any

from ..scheduler import ScheduleTransform, SourceEdit

_WATERMARK_ARG = "has_scheduled_reqs=bool(self.running),"
_WAITING_RESERVATION = textwrap.indent(
    """\
reserved_blocks = 0
if load_kv_async:
    # An async load holds its blocks for the whole transfer with
    # no forward progress and isn't preemptible here. Admit it
    # only if it fits in (free - other in-flight reservations)
    # plus its own spec decode step blocks, to avoid deadlock and
    # predictable preemptions.
    reserved_blocks = (
        self._inflight_prefill_reserved_blocks()
        + self._spec_decode_step_blocks()
    )
""",
    " " * 12,
)
_PUSH_WAITING_RESERVATION = textwrap.indent(
    """\
reserved_blocks, has_watermark_peer = _ilu_waiting_kv_budget(
    self, request, load_kv_async
)
""",
    " " * 12,
)

_PUSH_WATERMARK_ARG = "has_scheduled_reqs=has_watermark_peer,"


def _plan(source: str) -> tuple[SourceEdit, ...]:
    if _PUSH_WATERMARK_ARG in source:
        _validate(source)
        return ()
    return (
        SourceEdit.replace_once(
            source, _WAITING_RESERVATION, _PUSH_WAITING_RESERVATION
        ),
        SourceEdit.replace_once(source, _WATERMARK_ARG, _PUSH_WATERMARK_ARG),
    )


def _validate(source: str) -> None:
    if (
        source.count(_PUSH_WAITING_RESERVATION) != 1
        or source.count(_PUSH_WATERMARK_ARG) != 1
        or _WATERMARK_ARG in source
        or _WAITING_RESERVATION in source
    ):
        raise RuntimeError(
            "Expected exactly one Scheduler.schedule push watermark gate"
        )


def _uses_push_watermark(connector: Any) -> bool:
    return bool(getattr(connector, "watermark_inflight_loads", False)) or any(
        _uses_push_watermark(child)
        for child in getattr(connector, "sub_connectors", ())
    )


def _waiting_kv_budget(
    scheduler: Any, request: Any, load_kv_async: bool
) -> tuple[int, bool]:
    cache = scheduler.kv_cache_manager
    own_async_blocks = scheduler._spec_decode_step_blocks() if load_kv_async else 0
    if not cache.watermark_blocks or not _uses_push_watermark(scheduler.connector):
        reserved = scheduler._inflight_prefill_reserved_blocks() if load_kv_async else 0
        return reserved + own_async_blocks, bool(scheduler.running)

    # Failed receives can remain in _inflight_prefills after the scheduler
    # frees their blocks. A replay can also rewind computed tokens to zero
    # while retaining KV. Look at the pool when deciding who still owns KV.
    holding = {
        admitted
        for admitted in scheduler._inflight_prefills
        if any(
            not block.is_null
            for group in cache.get_blocks(admitted.request_id).blocks
            for block in reversed(group)
        )
    }
    resuming = request in holding and not load_kv_async
    holding.discard(request)
    reserved = sum(scheduler._request_remaining_blocks(peer) for peer in holding)
    # A request resuming from an existing allocation keeps the other
    # reservations and still has to fit in the free blocks.
    has_watermark_peer = not resuming and (bool(scheduler.running) or bool(holding))
    return reserved + own_async_blocks, has_watermark_peer


SCHEDULE_TRANSFORM = ScheduleTransform(
    plan=_plan,
    validate=_validate,
    helper_name="_ilu_waiting_kv_budget",
    helper=_waiting_kv_budget,
)
