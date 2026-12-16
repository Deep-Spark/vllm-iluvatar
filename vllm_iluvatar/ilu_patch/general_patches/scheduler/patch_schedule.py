# SPDX-License-Identifier: Apache-2.0
"""Compose discovered transforms into Scheduler.schedule."""

from __future__ import annotations

import inspect
import textwrap

from vllm_iluvatar.ilu_patch import general_patch as p

from . import ScheduleTransform, SourceEdit


def register_schedule(transforms: tuple[ScheduleTransform, ...]) -> None:
    p.register_once(
        __name__,
        lambda: _apply(transforms),
        detail="Scheduler.schedule registered transforms",
    )


def _compose(source: str, transforms: tuple[ScheduleTransform, ...]) -> str:
    """Plan against one snapshot and reject conflicts before changing any text."""
    edits: list[tuple[SourceEdit, str]] = []
    for transform in transforms:
        owner = transform.plan.__module__
        for edit in transform.plan(source):
            if not 0 <= edit.start <= edit.end <= len(source):
                raise RuntimeError(
                    f"Invalid Scheduler.schedule edit from {owner}: {edit}"
                )
            edits.append((edit, owner))

    edits.sort(key=lambda item: item[0].start)
    for (left, first), (right, second) in zip(edits, edits[1:]):
        # Also reject two insertions or an insertion and replacement at one start.
        if right.start < left.end or right.start == left.start:
            line = source.count("\n", 0, right.start) + 1
            raise RuntimeError(
                f"Scheduler.schedule conflict at method line {line}: "
                f"{first} [{left.start}, {left.end}) and "
                f"{second} [{right.start}, {right.end})"
            )

    patched = source
    for edit, _ in reversed(edits):
        patched = patched[: edit.start] + edit.replacement + patched[edit.end :]
    for transform in transforms:
        transform.validate(patched)
    return patched


def _apply(transforms: tuple[ScheduleTransform, ...]) -> None:
    from vllm.v1.core.sched import scheduler as sched_mod
    from vllm.v1.core.sched.scheduler import Scheduler

    transforms = tuple(t for t in transforms if t.enabled is None or t.enabled())
    if not transforms:
        return
    if getattr(Scheduler.schedule, "_ilu_schedule_patched", False):
        source = Scheduler.schedule._ilu_schedule_source
        for transform in transforms:
            transform.validate(source)
        return

    # Read the community body while it still has a source file. An exec'd
    # replacement is not inspect-able, so never getsource the patched method.
    source = textwrap.dedent(inspect.getsource(Scheduler.schedule))
    helpers = {}
    for transform in transforms:
        name = transform.helper_name
        if name is None:
            continue
        if name in helpers:
            raise RuntimeError(f"Duplicate schedule helper: {name}")
        if name in vars(sched_mod) and vars(sched_mod)[name] is not transform.helper:
            raise RuntimeError(
                f"Schedule helper conflicts with {sched_mod.__name__}.{name}"
            )
        helpers[name] = transform.helper
    patched = _compose(source, transforms)
    namespace: dict[str, object] = {}
    exec(patched, sched_mod.__dict__, namespace)  # noqa: S102
    schedule = namespace["schedule"]
    sched_mod.__dict__.update(helpers)
    schedule._ilu_schedule_patched = True  # type: ignore[attr-defined]
    schedule._ilu_schedule_source = patched  # type: ignore[attr-defined]
    Scheduler.schedule = schedule  # type: ignore[method-assign]
