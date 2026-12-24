# SPDX-License-Identifier: Apache-2.0
"""BS2-scoped IXMM low-latency MoE forward (replica dispatch + side-stream shared)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
    IxmmLLLayerState,
    _all_gather_tp_shards,
    run_routed_experts,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
    forward as ixmm_ll_forward_base,
)

from .runtime import get_bs2_runtime


def bs2_ixmm_ll_forward(
    routed_layer: Any,
    state: IxmmLLLayerState,
    capacity: int,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    shared_layer: Callable[[Any], torch.Tensor],
    shared_input: Any,
    routed_scale: float,
    tp_chunk_sizes: Sequence[int] | None,
    tp_group: Any,
    *,
    use_fused_ag_ar: bool = True,
    full_topk_ids: torch.Tensor | None = None,
    pending_shared: tuple[torch.Tensor, torch.cuda.Stream] | None = None,
) -> torch.Tensor:
    """BS2 MoE decode forward with optional replica arena & side-stream shared overlap.

    Keeps replica dispatch and side-stream shared-expert joining completely
    scoped inside ``perf/ivcore11/bs2`` without modifying common
    ``ilu_ixmm_ll_decode.py``. Falls back directly to mainline
    ``ilu_ixmm_ll_decode.forward`` when neither replica nor side-stream shared
    is active.
    """
    rt = get_bs2_runtime()
    controller = rt.replica_controller

    # Fast-path fallback: when neither side-stream shared nor an eligible
    # replica binding can fire, delegate original tensors directly to common
    # ilu_ixmm_ll_decode.forward without redundant dtype conversion or padding.
    if pending_shared is None and (
        controller is None
        or capacity != 6
        or ids.ndim != 2
        or ids.shape[1] != 6
        or not controller.has_binding(routed_layer)
    ):
        return ixmm_ll_forward_base(
            state,
            capacity,
            hidden,
            ids,
            weights,
            shared_layer,
            shared_input,
            routed_scale,
            tp_chunk_sizes,
            tp_group,
            use_fused_ag_ar=use_fused_ag_ar,
        )

    replica_pair = None
    ids_i32 = ids.to(torch.int32).contiguous()
    weights_f32 = weights.float().contiguous()
    padding = capacity - hidden.shape[0]
    if padding:
        hidden = torch.nn.functional.pad(hidden, (0, 0, 0, padding))
        ids_i32 = torch.nn.functional.pad(ids_i32, (0, 0, 0, padding), value=-1)
        weights_f32 = torch.nn.functional.pad(weights_f32, (0, 0, 0, padding))

    if controller is not None:
        replica_pair = controller.active_entry(routed_layer, ids_i32)

    if replica_pair is None and pending_shared is None:
        return ixmm_ll_forward_base(
            state,
            capacity,
            hidden[: hidden.shape[0] - padding] if padding else hidden,
            ids_i32[: ids_i32.shape[0] - padding] if padding else ids_i32,
            weights_f32[: weights_f32.shape[0] - padding] if padding else weights_f32,
            shared_layer,
            shared_input,
            routed_scale,
            tp_chunk_sizes,
            tp_group,
            use_fused_ag_ar=use_fused_ag_ar,
        )

    runtime = state.runtime
    tp_world = int(tp_group.world_size)

    if replica_pair is not None:
        arena, entry = replica_pair
        chunks = (
            (int(tp_chunk_sizes[0]), int(tp_chunk_sizes[1]))
            if tp_chunk_sizes is not None and len(tp_chunk_sizes) == 2
            else None
        )
        mapped = arena.plan(entry, ids_i32, full_topk_ids, chunks)
        arena.start(hidden, mapped)
        if pending_shared is not None:
            shared, side_stream = pending_shared
            cur_stream = torch.cuda.current_stream(shared.device)
            cur_stream.wait_stream(side_stream)
            shared.record_stream(cur_stream)
        else:
            shared = shared_layer(shared_input)
        routed = arena.finish(entry, mapped, weights_f32)
    else:
        buffers = runtime.dispatch_send(hidden, ids_i32)
        if pending_shared is not None:
            shared, side_stream = pending_shared
            cur_stream = torch.cuda.current_stream(shared.device)
            cur_stream.wait_stream(side_stream)
            shared.record_stream(cur_stream)
        else:
            shared = shared_layer(shared_input)
        runtime.dispatch_recv(buffers)
        if (
            tp_chunk_sizes is None
            and tp_world == 1
            and padding == 0
            and getattr(runtime.ops, "combine_supports_shared_x", False)
        ):
            return run_routed_experts(
                buffers,
                state,
                ids_i32,
                weights_f32,
                shared_x=shared.contiguous(),
                router_scale=routed_scale,
                shared_scale=1.0,
            )
        routed = run_routed_experts(buffers, state, ids_i32, weights_f32)

    if (
        tp_chunk_sizes is not None
        and use_fused_ag_ar
        and runtime.tp_workspace is not None
    ):
        local_rows = int(tp_chunk_sizes[int(tp_group.rank_in_group)])
        shared_contig = shared.contiguous()
        tp_out = getattr(runtime, "tp_out", None)
        out = (
            tp_out[: shared_contig.shape[0]]
            if tp_out is not None
            and tp_out.shape[0] >= shared_contig.shape[0]
            and tp_out.dtype == shared_contig.dtype
            else torch.empty_like(shared_contig)
        )
        join_kwargs: dict[str, Any] = {
            "router_scale": float(routed_scale),
            "shared_scale": 1.0,
        }
        tp_team = getattr(runtime, "tp_team", None)
        if tp_team is not None:
            join_kwargs["team"] = tp_team
        runtime.ops.tp_join(
            routed[:local_rows].contiguous(),
            shared_contig,
            [int(n) for n in tp_chunk_sizes],
            out,
            runtime.tp_workspace,
            **join_kwargs,
        )
        return out

    if tp_chunk_sizes is not None:
        max_chunk = max(tp_chunk_sizes)
        routed_shard = routed[:max_chunk]
        if routed_scale != 1.0:
            routed_shard.mul_(routed_scale)
        routed_full = _all_gather_tp_shards(routed_shard, tp_chunk_sizes, tp_group)
        if tp_world > 1:
            shared = tp_group.all_reduce(shared)
        return shared + routed_full[: shared.shape[0]]

    routed_local = routed[: shared.shape[0]]
    if routed_scale != 1.0:
        routed_local.mul_(routed_scale)
    if tp_world > 1:
        shared = tp_group.all_reduce(shared)
    return shared + routed_local
