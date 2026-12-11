# SPDX-License-Identifier: Apache-2.0
"""Track attention layers whose online FP8 KV scale is not frozen yet.

The worker arms this after warmup, each layer drops out of it when real
traffic freezes its scale, and V1 dispatch keeps those steps eager so no
KV is written at the initial scale and read back at the calibrated one.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

_pending: list[Any] = []


def _awaiting(target: Any) -> bool:
    return bool(
        getattr(target, "_fp8_kv_scale_calibration_enabled", False)
    ) and not getattr(target, "_fp8_kv_scale_frozen", False)


def arm(targets: Iterable[Any]) -> None:
    """Record the layers that still have to calibrate on real traffic."""
    global _pending
    _pending = [target for target in targets if _awaiting(target)]


def calibration_pending() -> bool:
    """Whether some layer would still write KV at its initial scale."""
    global _pending
    if not _pending:
        # Steady state, and every deployment that never armed, stops here.
        return False
    _pending = [target for target in _pending if _awaiting(target)]
    return bool(_pending)


def reset() -> None:
    global _pending
    _pending = []
