# SPDX-License-Identifier: Apache-2.0
"""Opt-in age-bounded KV backfill hook for ``Scheduler.schedule``.

Corresponds to: vllm/v1/core/sched/scheduler.py
Target        : Scheduler.schedule (waiting-queue admission loop)
Baseline      : v0.31.0 (db9527a468)
Why           : Under full-ISL KV reservation, a large prompt at the head of
                ``scheduler.waiting`` can fail allocation and stall smaller
                fitting requests behind it while substantial KV cache is free.
How           : Declare a ``ScheduleTransform`` composed by
                ``general_patches/scheduler/patch_schedule.py`` that invokes
                ``safe_kv_backfill(self)`` right before waiting admission when
                ``VLLM_ILU_KV_BACKFILL_ENABLE=1``.
Scope         : Opt-in only (disabled by default); anti-starvation bounded by
                wait age and skip count; never bypasses ``PREEMPTED`` requests.
Remove        : When upstream vLLM supports age-bounded waiting-queue backfill.
"""

from __future__ import annotations

import vllm_iluvatar.envs as ilu_envs

from . import ScheduleTransform, SourceEdit

_WAITING_GATE_OLD = (
    "    if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:\n"
    "        step_skipped_waiting: deque[Request] = deque()\n"
)
_WAITING_GATE_NEW = (
    "    if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:\n"
    "        _ilu_kv_backfill(self)\n"
    "        step_skipped_waiting: deque[Request] = deque()\n"
)


def _safe_kv_backfill_lazy(scheduler) -> None:
    from vllm_iluvatar.v1.core.sched.kv_backfill import safe_kv_backfill

    safe_kv_backfill(scheduler)


def _plan(source: str) -> tuple[SourceEdit, ...]:
    if _WAITING_GATE_NEW in source:
        _validate(source)
        return ()
    return (SourceEdit.replace_once(source, _WAITING_GATE_OLD, _WAITING_GATE_NEW),)


def _validate(source: str) -> None:
    if source.count("_ilu_kv_backfill(self)") != 1:
        raise RuntimeError("Expected exactly one _ilu_kv_backfill(self) hook")


SCHEDULE_TRANSFORM = ScheduleTransform(
    plan=_plan,
    validate=_validate,
    helper_name="_ilu_kv_backfill",
    helper=_safe_kv_backfill_lazy,
    enabled=lambda: bool(ilu_envs.VLLM_ILU_KV_BACKFILL_ENABLE),
)
