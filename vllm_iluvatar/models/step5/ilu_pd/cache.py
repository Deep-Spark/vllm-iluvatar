# SPDX-License-Identifier: Apache-2.0
"""Step5 PD prefix checkpoints and publication barrier for received KV."""

from dataclasses import dataclass
from enum import Enum, auto

from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec
from vllm.v1.request import Request, RequestStatus

from .policy import (
    ALIGNMENT,
    PRODUCER_REPLAY,
    IluReplayPlan,
    checkpoint_prune_ranges,
    prompt_checkpoint_boundary,
)


class IluReplayPhase(Enum):
    RECEIVING = auto()
    REPLAYING = auto()


@dataclass
class IluPendingReplay:
    plan: IluReplayPlan
    phase: IluReplayPhase = IluReplayPhase.RECEIVING
    prefix_key: tuple | None = None


class IluStep5PrefixCoordinator(HybridKVCacheCoordinator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.scheduler_block_size != ALIGNMENT:
            raise ValueError("Step5 replay requires 768-token scheduler alignment")
        self.pending_replays: dict[str, IluPendingReplay] = {}
        self.requests: dict[str, Request] = {}

    def replay_prefix_key(self, request: Request, plan: IluReplayPlan) -> tuple | None:
        units = plan.resume // self.block_pool.hash_block_size
        if not units or len(request.block_hashes) < units:
            return None
        return plan.resume, request.block_hashes[units - 1]

    def has_pending_matching_prefix(
        self, request: Request, plan: IluReplayPlan
    ) -> bool:
        key = self.replay_prefix_key(request, plan)
        return key is not None and any(
            rid != request.request_id and pending.prefix_key == key
            for rid, pending in self.pending_replays.items()
        )

    def begin_receive(
        self, request_id: str, plan: IluReplayPlan, *, prefix_key=None
    ) -> None:
        if request_id in self.pending_replays:
            raise RuntimeError("Step5 request already owns a pending receive")
        self.pending_replays[request_id] = IluPendingReplay(plan, prefix_key=prefix_key)

    def remove_skipped_blocks(
        self, request_id, processed_computed_tokens, num_prompt_tokens=None
    ):
        request = self.requests.get(request_id)
        certified_decode = (
            request is not None
            and request_id not in self.pending_replays
            and request.status == RequestStatus.RUNNING
            and request.num_output_tokens > 0
            and processed_computed_tokens >= request.num_prompt_tokens
        )
        for manager in self.single_type_managers:
            if certified_decode and isinstance(
                manager.kv_cache_spec, SlidingWindowSpec
            ):
                ranges = checkpoint_prune_ranges(
                    processed_computed_tokens,
                    request.num_prompt_tokens,
                    len(manager.req_to_blocks[request_id]),
                )
                if ranges is not None:
                    for first, last in ranges:
                        manager._remove_blocks_in_range(request_id, first, last)
                    continue
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )

    def receive_completed(self, request: Request) -> None:
        pending = self.pending_replays[request.request_id]
        if pending.phase != IluReplayPhase.RECEIVING:
            raise RuntimeError("Step5 receive was already consumed")
        request.num_computed_tokens = pending.plan.resume
        pending.phase = IluReplayPhase.REPLAYING

    def can_publish(self, request: Request) -> bool:
        pending = self.pending_replays.get(request.request_id)
        return (
            pending is not None
            and pending.phase == IluReplayPhase.REPLAYING
            and request.num_computed_tokens - request.num_in_flight_tokens
            >= pending.plan.end
        )

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        if request.request_id not in self.pending_replays:
            super().cache_blocks(request, num_computed_tokens)

    def get_replay_boundaries(self, request: Request) -> tuple[int, ...]:
        # Native sparse retention defaults to semantic checkpoints only. Its
        # generic Eagle boundary is one full alignment unit lower; Step5's
        # certified replay also makes this later 512-token window reusable.
        # Publish the same boundary that the live-page policy preserves.
        return tuple(
            sorted(
                {
                    *super().get_replay_boundaries(request),
                    prompt_checkpoint_boundary(request.num_prompt_tokens),
                }
            )
        )

    def publish_replay(self, request: Request) -> None:
        """Publish only after the scheduler has consumed the completed GPU step."""
        if not self.can_publish(request):
            raise RuntimeError("Cannot publish unfinished Step5 draft replay")
        plan = self.pending_replays[request.request_id].plan
        if plan.invalid_before:
            for manager in self.single_type_managers:
                if isinstance(manager.kv_cache_spec, SlidingWindowSpec):
                    end = plan.invalid_before + manager.block_size - 1
                    end //= manager.block_size
                    manager._remove_blocks_in_range(request.request_id, 0, end)
        del self.pending_replays[request.request_id]
        super().cache_blocks(
            request,
            min(
                request.num_computed_tokens - request.num_in_flight_tokens,
                request.num_tokens,
            ),
        )

    def free(self, request_id: str) -> None:
        super().free(request_id)
        self.pending_replays.pop(request_id, None)

    def pop_blocks_for_free(self, request_id: str):
        blocks = super().pop_blocks_for_free(request_id)
        self.pending_replays.pop(request_id, None)
        return blocks


class IluStep5ProducerPrefixCoordinator(HybridKVCacheCoordinator):
    def get_replay_boundaries(self, request: Request) -> tuple[int, ...]:
        boundaries = super().get_replay_boundaries(request)
        if not (request.kv_transfer_params or {}).get("do_remote_decode"):
            return boundaries
        # Producer lookup deliberately stops before the source replay tail.
        # Keep every aligned resume point a resend or short extension can use
        # within that bounded tail. Keeping only prompt-1 publishes a newer SWA
        # checkpoint than lookup can reach and collapses an otherwise long hit
        # to zero under semantic-only retention. The ordinary cache mask still
        # publishes only computed blocks and allocates no additional KV pages.
        first = max(0, request.num_prompt_tokens - 1 - PRODUCER_REPLAY)
        first = first // ALIGNMENT * ALIGNMENT
        last = max(0, request.num_prompt_tokens - 1) // ALIGNMENT * ALIGNMENT
        return tuple(sorted({*boundaries, *range(first, last + 1, ALIGNMENT)}))


class IluStep5ProducerCacheManager(KVCacheManager):
    coordinator_factory = IluStep5ProducerPrefixCoordinator

    def get_max_cache_hit_length(self, request: Request) -> int:
        maximum = super().get_max_cache_hit_length(request)
        if (request.kv_transfer_params or {}).get("do_remote_decode"):
            return max(0, maximum - PRODUCER_REPLAY)
        return maximum


class IluStep5ConsumerCacheManager(KVCacheManager):
    coordinator_factory = IluStep5PrefixCoordinator

    def prefix_cache_lookup_enabled(self, request: Request) -> bool:
        # Short receives replay from token zero. The scheduler revisits local
        # lookup, but this request already owns the transfer destinations.
        return (
            request.request_id not in self.coordinator.pending_replays
            and super().prefix_cache_lookup_enabled(request)
        )
