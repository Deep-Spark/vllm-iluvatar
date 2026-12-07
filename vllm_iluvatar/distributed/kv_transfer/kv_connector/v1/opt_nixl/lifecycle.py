"""Remote-engine lifecycle state shared by the worker's uvloop actor.

The objects in this module contain no NIXL or CUDA calls.  They only describe
ownership and completion data so the worker can keep all transport mutations on
one thread while the engine main thread consumes immutable result batches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Literal

import torch

if TYPE_CHECKING:
    from .utils import NotifyPayload

ReqId = str
WorkerRole = Literal["producer", "consumer"]


class RemoteSessionState(Enum):
    CONNECTING = auto()
    ACTIVE = auto()
    DRAINING = auto()
    STUCK = auto()
    CLOSED = auto()


@dataclass
class RemoteEngineSession:
    """Uvloop-owned lifecycle of one remote engine generation."""

    engine_id: str
    generation: int
    role: WorkerRole
    state: RemoteSessionState = RemoteSessionState.CONNECTING
    disconnected_at: float | None = None
    drain_deadline: float | None = None
    pending_send: set[ReqId] = field(default_factory=set)
    inflight_send: set[ReqId] = field(default_factory=set)
    pending_recv: set[ReqId] = field(default_factory=set)
    stuck_reported: bool = False
    # Router teardown token carried through the existing drain/close path.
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
        self.state = RemoteSessionState.DRAINING
        self.disconnected_at = now
        self.drain_deadline = now + timeout

    @property
    def accepts_work(self) -> bool:
        return self.state in (
            RemoteSessionState.CONNECTING,
            RemoteSessionState.ACTIVE,
        )

    @property
    def request_count(self) -> int:
        return len(self.pending_send) + len(self.inflight_send) + len(self.pending_recv)

    @property
    def can_release(self) -> bool:
        return (
            self.state
            in (
                RemoteSessionState.DRAINING,
                RemoteSessionState.STUCK,
            )
            and self.request_count == 0
        )


@dataclass
class CompletionBatch:
    """One uvloop-to-main-thread completion message."""

    done_sending: set[ReqId] = field(default_factory=set)
    done_recving: set[ReqId] = field(default_factory=set)
    # Main thread performs CUDA layout/quantization post-processing with ReqMeta.
    recv_metadata: dict[ReqId, Any] = field(default_factory=dict)
    invalid_block_ids: set[int] = field(default_factory=set)
    failures: dict[ReqId, str] = field(default_factory=dict)
    cancel_recving: set[ReqId] = field(default_factory=set)
    fatal_error: str | None = None

    @property
    def is_empty(self) -> bool:
        return not (
            self.done_sending
            or self.done_recving
            or self.recv_metadata
            or self.invalid_block_ids
            or self.failures
            or self.cancel_recving
            or self.fatal_error
        )

    def merge(self, other: CompletionBatch) -> None:
        self.done_sending.update(other.done_sending)
        self.done_recving.update(other.done_recving)
        self.recv_metadata.update(other.recv_metadata)
        self.invalid_block_ids.update(other.invalid_block_ids)
        self.failures.update(other.failures)
        self.cancel_recving.update(other.cancel_recving)
        self.fatal_error = self.fatal_error or other.fatal_error


@dataclass
class IluReceiveLease:
    """Own destination blocks until every writer completes or acknowledges drain."""

    deadline: float
    hard_deadline: float
    failure: str | None = None
    drain_deadline: float | None = None
    writer_range: tuple[int, int, int, int] | None = None
    drained_writers: set[tuple[int, int]] = field(default_factory=set)

    def progress(self, now: float, duration: float) -> None:
        if self.failure is None and now < self.deadline:
            self.deadline = min(now + duration, self.hard_deadline)

    def acknowledge_drain(self, payload: NotifyPayload) -> bool | None:
        """One acknowledgement per actual producer rank, in rank wire format."""
        tp_start, tp_end = payload.tp_start, payload.tp_end
        pp_start, pp_end = payload.pp_start, payload.pp_end
        if not (
            tp_start <= payload.src_tp < tp_end
            and pp_start <= payload.src_pp < pp_end
            and payload.pp_layer == payload.src_pp
            and payload.pp_layer_start == pp_start
            and payload.pp_layer_end == pp_end
            and payload.count == 1
        ):
            return None
        writer_range = (tp_start, tp_end, pp_start, pp_end)
        if self.writer_range is None:
            self.writer_range = writer_range
        if self.writer_range != writer_range:
            return None
        self.drained_writers.add((payload.src_tp, payload.src_pp))
        return len(self.drained_writers) == (tp_end - tp_start) * (pp_end - pp_start)


@dataclass
class SendRequestState:
    """Uvloop-owned join state for one producer request.

    Local layer readiness, remote destination blocks, and session activation
    arrive independently.  None of those events is consumed until all required
    inputs are present.
    """

    req_id: ReqId
    metadata: Any | None = None
    session: RemoteEngineSession | None = None
    deadline: float | None = None
    queue_deadline: float | None = None
    ready_layers: list[tuple[int, Any]] = field(default_factory=list)
    layerwise: bool = False
    transfer_intent: str | None = None
    remote_block_ids: Any | None = None
    remote_block_starts: list[int] | None = None
    started: bool = False
    draining: bool = False

    def install_metadata(self, metadata: Any, deadline: float | None) -> None:
        """Merge scheduler metadata without dropping earlier join inputs."""

        self.metadata = metadata
        if deadline is not None:
            self.deadline = deadline

    def is_ready(self) -> bool:
        """Return whether all independent producer prerequisites have joined."""

        return (
            self.metadata is not None
            and self.session is not None
            and self.session.state == RemoteSessionState.ACTIVE
            and self.transfer_intent is not None
            and self.has_remote_blocks
            and self.has_local_kv
            and not self.draining
        )

    @property
    def has_local_kv(self) -> bool:
        return bool(self.ready_layers)

    @property
    def has_remote_blocks(self) -> bool:
        return self.remote_block_ids is not None


@dataclass
class IluExpiredSendLease:
    """A send that ended before any WRITE could start."""

    forget_after: float
    layerwise: bool
    notified: bool = False


@dataclass(frozen=True)
class LayerReadyBatch:
    """Main-thread layer-ready event consumed by the uvloop actor."""

    requests: dict[ReqId, Any]
    layer_index: int | str
    cuda_event: Any
    slot_mapping: torch.Tensor | None = None
