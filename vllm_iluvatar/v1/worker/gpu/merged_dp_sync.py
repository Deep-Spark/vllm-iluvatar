# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""0.31 DP sync with the decode-only vote appended to its existing collective.

Rows 0–5 preserve the upstream DPSyncState contract. Row 6 carries the decode
bit and target vocabulary vote; row 7 marks idle dummy batches.
"""

from __future__ import annotations

from contextvars import ContextVar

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
from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds, get_num_ubatches

from vllm_iluvatar import envs
from vllm_iluvatar.v1.worker.dp_utils import set_last_all_ranks_decode_only
from vllm_iluvatar.v1.worker.idle_dummy_state import (
    is_idle_dummy_batch,
    mark_idle_dummy_short_circuited,
)

target_vocab_step = ContextVar("ilu_target_vocab_step", default=None)


def validate_dp_sync_config(vllm_config, runner) -> None:
    """Agree on the collective sequence once, before optional DP subgroups."""
    parallel = vllm_config.parallel_config
    dp = get_dp_group()
    backend = parallel.distributed_executor_backend
    if isinstance(backend, type):
        backend = f"{backend.__module__}.{backend.__qualname__}"
    draft = getattr(runner, "speculator", None)
    use_v2 = vllm_config.use_v2_model_runner
    try:
        merged = use_v2 and envs.VLLM_ILU_MERGE_DP_SYNC
        group_size = envs.VLLM_ILU_DP_VOCAB_GROUP_SIZE
        settings = {
            "dp_size": parallel.data_parallel_size,
            "runner_v2": use_v2,
            "merge_dp_sync": merged,
            "gather_broadcast": merged and envs.VLLM_ILU_DP_GATHER_BROADCAST,
            "vocab_group_size": group_size,
        }
        if group_size and use_v2:
            from vllm_iluvatar.distributed.dp_vocab_projection import (
                dp_vocab_projection_signature,
            )

            draft_config = getattr(draft, "speculative_config", None)
            settings.update(
                tp=parallel.tensor_parallel_size,
                pp=parallel.pipeline_parallel_size,
                draft_kind=type(draft).__qualname__,
                eager=getattr(draft_config, "enforce_eager", None),
                local_argmax=getattr(draft, "use_local_argmax_reduction", None),
                projection=dp_vocab_projection_signature(runner, group_size),
                steps=getattr(draft, "num_speculative_steps", None),
                max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
                executor=backend,
                sampled_per_step=getattr(
                    runner.model_state, "num_new_sampled_tokens_per_step", None
                ),
            )
    except (AttributeError, TypeError, ValueError, RuntimeError, LookupError) as error:
        # Even a rank with a malformed head must join the CPU agreement.
        settings = {"error": f"{type(error).__name__}: {error}"}

    peers = [None] * dp.world_size
    dist.all_gather_object(
        peers, (parallel.data_parallel_rank, settings), group=dp.cpu_group
    )
    ranks = [rank for rank, _ in peers]
    if sorted(ranks) != list(range(dp.world_size)):
        raise ValueError(f"Invalid logical DP ranks {ranks}")
    reference = peers[0][1]
    if reference.get("dp_size") != dp.world_size or any(
        config != reference for _, config in peers
    ):
        raise ValueError(f"Incompatible DP collective settings across ranks: {peers}")


def _gather_dp_columns(
    tensor: torch.Tensor, dp_rank: int, group: dist.ProcessGroup
) -> None:
    """Exchange disjoint CPU columns without reducing a mostly zero matrix."""
    # Carry the logical rank explicitly. Group order may differ from DP order.
    column = tensor.new_empty(tensor.size(0) + 1)
    column[0] = dp_rank
    column[1:] = tensor[:, dp_rank]
    packets = None
    if dist.get_rank(group) == 0:
        packets = tensor.new_empty((tensor.size(1), column.numel()))
    dist.gather(
        column,
        list(packets.unbind()) if packets is not None else None,
        group_dst=0,
        group=group,
    )
    if packets is not None:
        tensor.index_copy_(1, packets[:, 0].long(), packets[:, 1:].T)
    dist.broadcast(tensor, group_src=0, group=group)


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
    """Coordinates the batch descriptor and DP padding across all ranks.

    `parallel_config` is only needed to decide whether to microbatch, so callers
    that never do (`allow_ubatching=False`) can leave it out.

    Returns (synced_batch_desc, sync). `sync` is None when no rank has work.
    """
    assert dp_size > 1, "DP size must be greater than 1"
    group = get_dp_group().cpu_group
    skip_coord = should_skip_dp_coordination()
    tensor = torch.zeros(8, dp_size, dtype=torch.int32, device="cpu")
    tensor[0][dp_rank] = num_tokens
    tensor[1][dp_rank] = desired_batch_desc.cg_mode.value
    tensor[2][dp_rank] = uniform_token_count or 0  # (0 means None)
    tensor[3][dp_rank] = max_query_len or -1  # (-1 means None)
    tensor[4][dp_rank] = int(allow_ubatching)
    tensor[5][dp_rank] = num_reqs
    target = target_vocab_step.get()
    idle = is_idle_dummy_batch()
    vote = target.sync_vote(idle=idle) if target is not None else 0
    # Keep the uniform-decode bit independent of target vocabulary participation.
    tensor[6][dp_rank] = int(uniform_decode) | (vote << 1)
    from vllm_iluvatar.runtime_extensions import dp_consume as _gc_consume
    from vllm_iluvatar.runtime_extensions import dp_vote as _gc_vote

    tensor[7][dp_rank] = int(idle)
    if skip_coord:
        tensor[:] = tensor[:, dp_rank, None].clone()
    elif envs.VLLM_ILU_DP_GATHER_BROADCAST:
        _gather_dp_columns(tensor, dp_rank, group)
    else:
        tensor[7][dp_rank] += _gc_vote() << 1
        dist.all_reduce(tensor, group=group)
        _gc_consume(tensor[7])

    if target is not None:
        target.resolve_capacity(None if skip_coord else (tensor[6] >> 1))
    if not skip_coord and bool(torch.all(tensor[7] == 1).item()):
        set_last_all_ranks_decode_only(False)
        mark_idle_dummy_short_circuited()
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
            ),
            None,
        )

    agreed_decode_only = bool(torch.all((tensor[6] & 1) != 0).item())
    set_last_all_ranks_decode_only(agreed_decode_only)

    num_tokens_across_dp = tensor[0]
    cg_mode_across_dp = tensor[1]
    uniform_token_counts_across_dp = tensor[2]
    max_query_lens_across_dp = tensor[3]
    allow_ubatching_across_dp = tensor[4]
    num_reqs_across_dp = tensor[5]

    # If ranks disagree on the uniform token count, or its 0 (means None) set to None
    synced_uniform_token_count: int | None = int(uniform_token_counts_across_dp[0])
    if synced_uniform_token_count == 0 or not torch.all(
        uniform_token_counts_across_dp == synced_uniform_token_count
    ):
        synced_uniform_token_count = None

    if torch.all(num_tokens_across_dp == 0).item():
        synced_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
        )
        return synced_desc, None

    if torch.all(allow_ubatching_across_dp == 1):
        # This rank voted too, so its caller passed a config.
        assert parallel_config is not None
        # A uniform decode only if every rank runs the same uniform query
        # length, so every rank reaches the same answer here.
        uniform_decode_across_dp = uniform_decode and torch.all(
            uniform_token_counts_across_dp == (uniform_token_count or 0)
        )
        if check_ubatch_thresholds(
            parallel_config,
            # Thresholds only grow with the token count, so holding the smallest
            # rank to them holds every rank to them.
            int(num_tokens_across_dp.min()),
            uniform_decode=uniform_decode_across_dp,
        ):
            # Expert all-to-all requires every rank to split and pad equally.
            # Empty microbatches run as dummy batches.
            ubatch_num_tokens = int(num_tokens_across_dp.max())
            num_ubatches = get_num_ubatches(parallel_config)
            ubatch_desc = None
            if cudagraph_manager is not None:
                # Match a FULL microbatched CUDA graph, falling back to an eager
                # descriptor if no graph matches.
                ubatch_desc = cudagraph_manager.dispatch(
                    num_reqs,
                    ubatch_num_tokens,
                    synced_uniform_token_count,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
                if 2 * int(num_tokens_across_dp.min()) < ubatch_desc.num_tokens:
                    # If one rank has an empty second microbatch, run without
                    # CUDA graphs.
                    ubatch_desc = None
            if ubatch_desc is None:
                ubatch_desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=ubatch_num_tokens,
                    num_reqs=num_reqs,
                    num_ubatches=num_ubatches,
                )
            # Refresh the token count to include CUDA graph padding.
            ubatch_num_tokens = ubatch_desc.num_tokens
            num_reqs = int(num_reqs_across_dp.max())
            if ubatch_desc.cg_mode == CUDAGraphMode.FULL:
                assert ubatch_desc.num_reqs is not None
                num_reqs = ubatch_desc.num_reqs
            state = DPSyncState(
                num_tokens_across_dp=torch.full_like(
                    num_tokens_across_dp, ubatch_num_tokens
                ),
                uniform_token_count=synced_uniform_token_count,
                eager=ubatch_desc.cg_mode == CUDAGraphMode.NONE,
                num_reqs=num_reqs,
            )
            object.__setattr__(state, "_ilu_all_ranks_decode_only", agreed_decode_only)
            return ubatch_desc, state

    synced_cg_mode = CUDAGraphMode(int(cg_mode_across_dp.min().item()))

    # If any rank wants to run eager, all ranks run eager
    if synced_cg_mode == CUDAGraphMode.NONE:
        state = DPSyncState(
            num_tokens_across_dp=num_tokens_across_dp,
            uniform_token_count=synced_uniform_token_count,
            eager=True,
            num_reqs=int(num_reqs_across_dp.max()),
        )
        object.__setattr__(state, "_ilu_all_ranks_decode_only", agreed_decode_only)
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=desired_batch_desc.num_active_loras,
            ),
            state,
        )

    assert cudagraph_manager is not None, (
        "cudagraph_manager should only be None during profile run, "
        "where synced_cg_mode must be NONE across all DP ranks"
    )
    synced_num_tokens = int(num_tokens_across_dp.max().item())

    # Varlen decode graphs are selected by the query-length bound, so ranks must agree
    # on it or they pad to different token counts below.
    synced_max_query_len: int | None = None
    if bool(torch.all(max_query_lens_across_dp != -1).item()):
        synced_max_query_len = int(max_query_lens_across_dp.max().item())

    # Dispatch for the final synced values, use num_reqs instead of synced_num_reqs
    # so we don't perform request padding for PIECEWISE graphs.
    # num_active_loras is per-rank and doesn't need cross-rank agreement.
    synced_desc = cudagraph_manager.dispatch(
        num_reqs,
        synced_num_tokens,
        synced_uniform_token_count,
        num_active_loras=num_active_loras,
        max_query_len=synced_max_query_len,
    )

    # Update num_tokens_across_dp to reflect padded size.
    num_tokens_across_dp[:] = synced_desc.num_tokens

    state = DPSyncState(
        num_tokens_across_dp=num_tokens_across_dp,
        uniform_token_count=synced_uniform_token_count,
        eager=False,
        num_reqs=(
            synced_desc.num_reqs
            if synced_desc.cg_mode == CUDAGraphMode.FULL
            and synced_desc.num_reqs is not None
            else int(num_reqs_across_dp.max())
        ),
    )
    object.__setattr__(state, "_ilu_all_ranks_decode_only", agreed_decode_only)
    return synced_desc, state
