# SPDX-License-Identifier: Apache-2.0
"""Publish the all-ranks decode-only bit from the V2 DP sync.

Corresponds to: vllm/v1/worker/gpu/dp_utils.py
Baseline : v0.31.0 (db9527a468)
Why      : hybrid EP selects the LL decode backend from
           ``DPMetadata.all_ranks_decode_only``. The V1 coordinator publishes
           that bit; the V2 runner never calls it. 0.31 already all-reduces
           token counts inside ``sync_cudagraph_and_dp_padding`` and passes a
           per-rank ``uniform_decode`` flag, but does not store the agreed bit.
How      : sync publishes the rank vote. Dispatch publishes the final result
           using the returned agreement, including single-rank and reused-sync
           paths that bypass sync. Capture is handled by cudagraph_utils.
Scope    : V2 DP+EP MoE forward and CUDA graph capture.
Remove   : when community DP sync writes this bit into forward metadata.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

import torch
import torch.distributed as dist
from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_dp_group
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState

from vllm_iluvatar import envs
from vllm_iluvatar.v1.worker.dp_utils import set_last_all_ranks_decode_only
from vllm_iluvatar.v1.worker.idle_dummy_state import (
    is_idle_dummy_batch,
    mark_idle_dummy_short_circuited,
)

_ORIGINAL_SYNC: Callable[..., Any] | None = None


def _all_ranks_set(bits: torch.Tensor) -> bool:
    return bool(torch.all(bits == 1).item())


def _publish_all_ranks_decode_only(
    uniform_decode: bool,
    dp_size: int,
    dp_rank: int,
) -> bool:
    """Agree the per-rank uniform-decode and idle-dummy votes; return True if all idle."""
    bits = torch.zeros((2, dp_size), dtype=torch.int32)
    bits[0, dp_rank] = int(bool(uniform_decode))
    from vllm_iluvatar.runtime_extensions import dp_consume as _gc_consume
    from vllm_iluvatar.runtime_extensions import dp_vote as _gc_vote

    bits[1, dp_rank] = int(is_idle_dummy_batch())
    skip_coord = should_skip_dp_coordination()
    if skip_coord:
        bits[:] = bits[:, dp_rank, None]
    else:
        bits[1, dp_rank] += _gc_vote() << 1
        dist.all_reduce(bits, group=get_dp_group().cpu_group)
        _gc_consume(bits[1])
    if not skip_coord and _all_ranks_set(bits[1]):
        set_last_all_ranks_decode_only(False)
        mark_idle_dummy_short_circuited()
        return True
    set_last_all_ranks_decode_only(_all_ranks_set(bits[0]))
    return False


def sync_cudagraph_and_dp_padding(
    cudagraph_manager: CudaGraphManager | None,
    desired_batch_desc: BatchExecutionDescriptor,
    num_tokens: int,
    num_reqs: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Community V2 DP sync, plus the all-ranks decode-only bit."""
    if _ORIGINAL_SYNC is None:
        raise RuntimeError("sync_cudagraph_and_dp_padding patch is not installed")
    if envs.VLLM_ILU_MERGE_DP_SYNC:
        from .merged_dp_sync import sync_cudagraph_and_dp_padding as sync
    else:
        if _publish_all_ranks_decode_only(uniform_decode, dp_size, dp_rank):
            return (
                BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
                ),
                None,
            )
        sync = _ORIGINAL_SYNC
    return sync(
        cudagraph_manager,
        desired_batch_desc,
        num_tokens,
        num_reqs,
        uniform_token_count,
        dp_size,
        dp_rank,
        max_query_len=max_query_len,
        num_active_loras=num_active_loras,
        parallel_config=parallel_config,
        allow_ubatching=allow_ubatching,
        uniform_decode=uniform_decode,
    )


_ORIGINAL_DISPATCH: Callable[..., Any] | None = None
draft_decode_query_len: ContextVar[int | None] = ContextVar(
    "ilu_draft_decode_query_len", default=None
)


def dispatch_cg_and_sync_dp(
    cudagraph_manager: CudaGraphManager | None,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    need_eager: bool = False,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool | None = None,
    dp_sync: DPSyncState | None = None,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    if _ORIGINAL_DISPATCH is None:
        raise RuntimeError("dispatch_cg_and_sync_dp patch is not installed")
    # Draft prefill reuses the target's DP sync. Equal query widths can also
    # come from the initial memory-profiling batch, so require a decode width.
    # Shorter decode steps and subsequent single-token draft steps also fit.
    if uniform_decode is None:
        decode_query_len = draft_decode_query_len.get()
        uniform_decode = (
            dp_size > 1
            and dp_sync is not None
            and uniform_token_count is not None
            and (
                decode_query_len is None or 0 < uniform_token_count <= decode_query_len
            )
        )
    batch_desc, synced = _ORIGINAL_DISPATCH(
        cudagraph_manager,
        num_reqs,
        num_tokens,
        uniform_token_count,
        dp_size,
        dp_rank,
        max_query_len=max_query_len,
        need_eager=need_eager,
        num_active_loras=num_active_loras,
        parallel_config=parallel_config,
        allow_ubatching=allow_ubatching,
        uniform_decode=uniform_decode,
        dp_sync=dp_sync,
    )
    # Use the returned agreement: a drafter can reuse the target's sync
    # without running another collective. No work returns no sync for DP > 1.
    if dp_size == 1:
        decode_only = bool(uniform_decode)
    else:
        decode_only = bool(
            uniform_decode
            and synced is not None
            and synced.uniform_token_count == uniform_token_count
        )
    set_last_all_ranks_decode_only(decode_only)
    return batch_desc, synced
