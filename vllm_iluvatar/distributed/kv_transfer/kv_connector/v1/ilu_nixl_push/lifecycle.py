# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Remote-engine lifecycle state for IluNixlPushConnector.

Mirrors the session state machine proven in ``opt_nixl/lifecycle.py`` while
remaining free of NIXL/CUDA calls so all transport mutations stay owned by
``nixl-push-writer``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal

WorkerRole = Literal["producer", "consumer"]


class RemoteSessionState(Enum):
    CONNECTING = auto()
    ACTIVE = auto()
    DRAINING = auto()
    STUCK = auto()
    CLOSED = auto()


@dataclass
class RemoteEngineSession:
    """Writer-owned lifecycle of one remote engine generation."""

    engine_id: str
    generation: int
    role: WorkerRole
    state: RemoteSessionState = RemoteSessionState.CONNECTING
    disconnected_at: float | None = None
    drain_deadline: float | None = None
    stuck_reported: bool = False
    disconnect_fail_dispatched: bool = False
    # Router teardown token carried through the drain/close path.
    teardown_id: int | None = None
    reported_teardown_id: int | None = None

    def activate(self) -> None:
        if self.state not in (
            RemoteSessionState.CONNECTING,
            RemoteSessionState.ACTIVE,
        ):
            raise RuntimeError(
                f"cannot activate {self.engine_id} from state {self.state.name}"
            )
        self.state = RemoteSessionState.ACTIVE

    def start_draining(self, now: float, timeout: float) -> None:
        if self.state in (RemoteSessionState.CLOSED, RemoteSessionState.STUCK):
            return
        if self.state != RemoteSessionState.DRAINING:
            self.state = RemoteSessionState.DRAINING
            self.disconnected_at = now
            self.drain_deadline = now + max(0.0, float(timeout))
        elif self.drain_deadline is None:
            self.drain_deadline = now + max(0.0, float(timeout))

    @property
    def accepts_work(self) -> bool:
        return self.state in (
            RemoteSessionState.CONNECTING,
            RemoteSessionState.ACTIVE,
        )

    @property
    def is_draining_or_stuck(self) -> bool:
        return self.state in (
            RemoteSessionState.DRAINING,
            RemoteSessionState.STUCK,
        )
