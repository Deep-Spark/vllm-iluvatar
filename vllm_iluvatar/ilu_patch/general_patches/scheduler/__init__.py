# SPDX-License-Identifier: Apache-2.0
"""Wiring for upstream scheduler methods."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class SourceEdit:
    """Half-open character range in the original dedented schedule body."""

    start: int
    end: int
    replacement: str

    @classmethod
    def replace_once(cls, source: str, old: str, new: str) -> "SourceEdit":
        if not old or source.count(old) != 1:
            raise RuntimeError(f"Expected one Scheduler.schedule anchor: {old!r}")
        start = source.index(old)
        return cls(start, start + len(old), new)


@dataclass(frozen=True)
class ScheduleTransform:
    """One source rewrite, its final validation and optional runtime helper."""

    plan: Callable[[str], tuple[SourceEdit, ...]]
    validate: Callable[[str], None]
    helper_name: str | None = None
    helper: Callable | None = None
    enabled: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        if (self.helper_name is None) != (self.helper is None):
            raise ValueError(
                "Schedule helper_name and helper must be supplied together"
            )
