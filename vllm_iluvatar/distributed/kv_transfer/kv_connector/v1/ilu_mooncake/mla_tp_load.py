# SPDX-License-Identifier: Apache-2.0
"""Rebuild replicated MLA KV on the model execution thread."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from itertools import groupby

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import init_logger

from .errors import MooncakeWorkerFatalError
from .layout import ReqMeta, StoreRegion

logger = init_logger(__name__)

# Cap transient gathered HBM per window (except for a single row per rank).
_GATHER_BYTES = 64 * 1024 * 1024
# MIN gives a fatal state priority over all other results. Pending takes
# precedence over a recoverable failure while a peer may still be writing.
FATAL, PENDING, FAILED, READY = -3, -2, -1, 1


class UnsafeKVLoadError(MooncakeWorkerFatalError):
    """The destination cannot be released because GPU completion is unknown."""


@dataclass
class MLATPLoad:
    request: ReqMeta
    tp_size: int
    before_read: torch.cuda.Event | None
    # (group, writer rank, destination block) in Mooncake's load order.
    slots: list[tuple[int, int, int]] = field(default_factory=list, init=False)
    read: Future[bool] = field(default_factory=Future, init=False)


def region_byte_view(
    region: StoreRegion, storage: torch.UntypedStorage, num_blocks: int
) -> torch.Tensor:
    """Alias exactly the registered bytes, including auxiliary scale planes."""
    offset = region.base_addr - region.storage_addr
    end = offset + (num_blocks - 1) * region.block_stride_bytes + region.page_bytes
    if offset < 0 or end > storage.nbytes():
        raise ValueError(f"Mooncake MLA region is outside storage: {region.layer}")
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
        storage,
        offset,
        (num_blocks, region.page_bytes),
        (region.block_stride_bytes, 1),
    )


def sync_load_state(tp: GroupCoordinator, state: int) -> int:
    try:
        status = torch.tensor(state, dtype=torch.int32, device="cpu")
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=tp.cpu_group)
        return int(status.item())
    except Exception as exc:
        # The group can no longer coordinate a safe retry or completion.
        # Let the fatal error escape the model step to the executor.
        raise MooncakeWorkerFatalError("Mooncake TP CPU MIN failed") from exc


def gather_window_rows(row_bytes: int, tp_size: int) -> int:
    return max(1, _GATHER_BYTES // (row_bytes * tp_size))


def _pack_rows(
    regions: Sequence[torch.Tensor], block_ids: list[list[int]], rank: int
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    rows = max(map(len, block_ids))
    widths = [region.shape[1] for region in regions]
    device = regions[0].device
    indices = [torch.tensor(ids, dtype=torch.long, device=device) for ids in block_ids]
    owned = len(block_ids[rank])
    send = torch.empty((rows, sum(widths)), dtype=torch.uint8, device=device)
    send[owned:].zero_()
    recv = send.new_empty((len(block_ids) * rows, send.shape[1]))
    for region, segment in zip(regions, send.split(widths, dim=1), strict=True):
        segment[:owned].copy_(region.index_select(0, indices[rank]))
    return send, recv, indices


def rebuild_mla_kv(
    tp: GroupCoordinator,
    slots: Sequence[tuple[int, int, int]],
    group_views: Sequence[Sequence[torch.Tensor]],
) -> bool:
    """Called by every TP rank after all backing reads have completed."""
    for group_id, group_slots in groupby(slots, key=lambda slot: slot[0]):
        regions = group_views[group_id]
        by_owner: list[list[int]] = [[] for _ in range(tp.world_size)]
        for _, owner, block_id in group_slots:
            by_owner[owner].append(block_id)
        widths = [region.shape[1] for region in regions]
        rows_per_window = gather_window_rows(sum(widths), tp.world_size)
        for start in range(0, max(map(len, by_owner)), rows_per_window):
            block_ids = [ids[start : start + rows_per_window] for ids in by_owner]
            state = READY
            stream = None
            try:
                if regions[0].is_cuda:
                    stream = torch.cuda.current_stream(regions[0].device)
                send, recv, indices = _pack_rows(regions, block_ids, tp.rank_in_group)
            except Exception:
                logger.exception("Failed to pack Mooncake MLA TP gather input")
                state = FAILED
            # A broken CPU group takes the fatal exit path even if local
            # CUDA work is pending. Its KV pages will stay pinned until exit.
            state = sync_load_state(tp, state)
            try:
                if state == READY:
                    # Peers must reach the same post-drain MIN even if only one
                    # rank sees an exception at the device collective boundary.
                    try:
                        dist.all_gather_into_tensor(recv, send, group=tp.device_group)
                    except Exception:
                        logger.exception("Mooncake MLA TP device AllGather failed")
                        state = FATAL
                    else:
                        try:
                            for rank, ids in enumerate(block_ids):
                                if rank == tp.rank_in_group or not ids:
                                    continue
                                rows = recv.narrow(0, rank * send.shape[0], len(ids))
                                for region, segment in zip(
                                    regions, rows.split(widths, dim=1), strict=True
                                ):
                                    region.index_copy_(0, indices[rank], segment)
                        except Exception:
                            logger.exception(
                                "Failed to scatter Mooncake MLA TP gather output"
                            )
                            state = FAILED
            finally:
                # Pack/scatter can enqueue work before raising. Even a rank
                # that packed successfully must drain when a peer fails to pack.
                if stream is not None:
                    try:
                        stream.synchronize()
                    except Exception:
                        logger.exception(
                            "Cannot fence Mooncake MLA TP GPU work; KV pages are unsafe"
                        )
                        state = FATAL

            state = sync_load_state(tp, state)
            if state == FATAL:
                raise UnsafeKVLoadError(
                    "Mooncake MLA TP load could not fence KV page access after rebuild"
                )
            if state == FAILED:
                return False
    return True
