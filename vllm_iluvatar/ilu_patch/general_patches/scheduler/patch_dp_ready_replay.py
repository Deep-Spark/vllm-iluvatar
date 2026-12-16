# SPDX-License-Identifier: Apache-2.0
"""Respect DP prefill throttling for completed remote KV replay."""

from . import ScheduleTransform, SourceEdit

_READY_GATE_OLD = """\
    defer_prefills = (
        throttle_prefills and not self.prefill_capacity_bound
    ) and any(not r.is_prefill_chunk for r in self.running)
"""
_READY_GATE_NEW = """\
    defer_prefills = getattr(self, "_ilu_ready_replay_throttle", False) or (
        (throttle_prefills and not self.prefill_capacity_bound)
        and any(not r.is_prefill_chunk for r in self.running)
    )
"""


def _plan(source: str) -> tuple[SourceEdit, ...]:
    """Apply the EngineCore readiness decision to the live scheduler body.

    A completed remote-KV replay must obey the common DP admission gate even
    when the previous scheduling pass left transport requests in ``waiting``.
    That queue sets ``prefill_capacity_bound`` and would otherwise bypass the
    gate. With the readiness flag false, preserve the community expression.
    """
    if _READY_GATE_NEW in source:
        _validate(source)
        return ()
    return (SourceEdit.replace_once(source, _READY_GATE_OLD, _READY_GATE_NEW),)


def _validate(source: str) -> None:
    if source.count(_READY_GATE_NEW) != 1 or _READY_GATE_OLD in source:
        raise RuntimeError("Expected exactly one Scheduler.schedule ready-replay gate")


SCHEDULE_TRANSFORM = ScheduleTransform(
    plan=_plan,
    validate=_validate,
)
