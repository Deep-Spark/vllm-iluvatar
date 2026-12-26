# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Remote-engine lifecycle state for IluNixlPushConnector.

Mirrors the session state machine proven in ``opt_nixl/lifecycle.py`` while
remaining free of NIXL/CUDA calls so all transport mutations stay owned by
``nixl-push-writer``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Literal

WorkerRole = Literal["producer", "consumer"]

MAX_OBSERVED_TEARDOWN_IDS = 128


PEER_ROUTE_TABLES = (
    "region_pairings",
    "_compiled_xfer_plans",
    "_remote_desc_cumsum",
    "_remote_kv_layer_end_by_engine",
    "_remote_supports_block_starts",
    "_remote_group_is_ssm_by_engine",
    "_inactive_remote_keys",
    "local_region_ids_by_group",
    "remote_region_ids_by_group",
    "_mamba_hma_routes",
    "_remote_fa_num_regions",
    "_selected_ssm_remote_region_ids",
    "_remote_pp_size_by_engine",
    "_remote_pp_split_by_engine",
)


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
    # Terminal ("closed") teardown token already acknowledged to the scheduler.
    reported_teardown_id: int | None = None
    # Non-terminal ("stuck") teardown token last reported to avoid loop spam.
    stuck_reported_teardown_id: int | None = None
    # Bounded set (insertion-ordered dict) of non-zero teardown tokens observed
    # during this session generation so all earlier retries are marked acked
    # once the generation closes.
    observed_teardown_ids: dict[int, None] = field(default_factory=dict)
    # Bounded set of teardown tokens explicitly superseded by a newer retry in
    # this session generation so late metadata for a retired token cannot
    # overwrite the active ``teardown_id`` while DRAINING/STUCK.
    superseded_teardown_ids: dict[int, None] = field(default_factory=dict)

    def record_teardown_id(self, teardown_id: int) -> None:
        tid = int(teardown_id)
        if not tid:
            return
        self.observed_teardown_ids.pop(tid, None)
        self.observed_teardown_ids[tid] = None
        if len(self.observed_teardown_ids) > MAX_OBSERVED_TEARDOWN_IDS:
            self.observed_teardown_ids.pop(next(iter(self.observed_teardown_ids)))

    def record_superseded_teardown_id(self, teardown_id: int) -> None:
        tid = int(teardown_id)
        if not tid:
            return
        self.record_teardown_id(tid)
        self.superseded_teardown_ids.pop(tid, None)
        self.superseded_teardown_ids[tid] = None
        if len(self.superseded_teardown_ids) > MAX_OBSERVED_TEARDOWN_IDS:
            self.superseded_teardown_ids.pop(next(iter(self.superseded_teardown_ids)))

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
