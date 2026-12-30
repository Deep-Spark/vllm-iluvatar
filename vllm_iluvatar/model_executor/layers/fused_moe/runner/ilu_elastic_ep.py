# SPDX-License-Identifier: Apache-2.0
"""Iluvatar/corex adaptations for elastic-EP MoE routing.

Migrated from upstream ``vllm/model_executor/layers/fused_moe/iluvatar_runner/
ilu_elastic_ep.py`` + ``vllm/distributed/eplb/ilu_rebalance.py``.

Baseline : v0.31.0 (db9527a468)

Contains:
  ilu_eplb_map_and_record       pure-torch EPLB mapping (replaces Triton kernel)
  ilu_rearrange_expert_weights  all_gather reshuffling (replaces ncclSend/Recv)
  ilu_is_monolithic             wrapped unquantized W16A16 detection
  ilu_kernel_handles_own_dispatch  dispatch ownership check
  ilu_modular_apply             W16A16 ixformer path after modular wrap
  install_ilu_elastic_ep_patches  entry point (called from IluMoERunner.__init__)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.distributed import ProcessGroup, all_gather_into_tensor

# floor(2^32 / phi): Knuth hash multiplier, same as the Triton kernel so the
# torch fallback picks the same replica / physical ids.
ILU_EPLB_KNUTH_MULTIPLIER = 2654435769


# -----------------------------------------------------------------------
# EPLB mapping (pure-torch replacement for the Triton kernel)
# -----------------------------------------------------------------------
def _resolve_dp_token_slice(num_tokens: int) -> tuple[int, int] | None:
    """Return ``(tok_start, tok_end)`` owned by this DP rank in gathered ``topk_ids``."""
    from vllm.distributed import get_dp_group
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    dp_md = getattr(get_forward_context(), "dp_metadata", None)
    if dp_md is None:
        return None
    sizes = (
        dp_md.get_chunk_sizes_across_dp_rank()
        if getattr(dp_md, "local_sizes", None) is not None
        else getattr(dp_md, "num_tokens_across_dp_cpu", None)
    )
    if sizes is None or (isinstance(sizes, torch.Tensor) and sizes.is_cuda):
        return None
    sizes_list = sizes.tolist() if isinstance(sizes, torch.Tensor) else list(sizes)
    if len(sizes_list) <= 1 or sum(sizes_list) != num_tokens:
        return None
    from vllm.distributed import get_ep_group

    try:
        ep_group = get_ep_group()
    except AssertionError:
        ep_group = None
    dp_group = get_dp_group()
    ep_ws = getattr(ep_group, "world_size", None)
    dp_ws = getattr(dp_group, "world_size", None)
    if ep_ws is not None and len(sizes_list) == ep_ws:
        rank = ep_group.rank_in_group
    elif (
        dp_ws is not None
        and len(sizes_list) == dp_ws
        or (
            ep_ws is None
            and dp_ws is None
            and 0 <= dp_group.rank_in_group < len(sizes_list)
        )
    ):
        rank = dp_group.rank_in_group
    else:
        return None
    tok_start = sum(sizes_list[:rank])
    return tok_start, tok_start + sizes_list[rank]


def ilu_eplb_map_and_record(
    topk_ids: torch.Tensor,
    expert_load_view: torch.Tensor,
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    record_enabled: torch.Tensor,
    num_unpadded_tokens: torch.Tensor | None = None,
    knuth_multiplier: int = ILU_EPLB_KNUTH_MULTIPLIER,
) -> torch.Tensor:
    """Pure-torch equivalent of ``_eplb_map_and_record_i32_kernel``."""
    numel = topk_ids.numel()
    if numel == 0:
        return topk_ids
    num_active_experts = topk_ids.shape[-1]
    num_logical_experts = logical_replica_count.shape[0]
    map_slots = logical_to_physical_map.shape[1]
    out_size = expert_load_view.shape[0]
    device = topk_ids.device

    flat = topk_ids.contiguous().reshape(-1).to(torch.int64)
    valid_expert = (flat >= 0) & (flat < num_logical_experts)
    safe_expert_id = torch.where(valid_expert, flat, torch.zeros_like(flat))

    replica_count = logical_replica_count.reshape(-1)[safe_expert_id].to(torch.int64)
    replica_count = torch.clamp(replica_count, min=1)
    idx = torch.arange(numel, device=device, dtype=torch.int64)
    token_idx = idx // num_active_experts
    hashed = (token_idx * knuth_multiplier) & 0xFFFFFFFF
    replica_idx = hashed % replica_count

    map_index = safe_expert_id * map_slots + replica_idx
    physical_id = logical_to_physical_map.contiguous().reshape(-1)[map_index]
    physical_id = torch.where(
        valid_expert, physical_id, torch.full_like(physical_id, -1)
    )

    rec_mask = (physical_id >= 0) & (physical_id < out_size)
    dp_slice = _resolve_dp_token_slice(int(topk_ids.shape[0]))
    if dp_slice is not None:
        tok_start, tok_end = dp_slice
        rec_mask &= (token_idx >= tok_start) & (token_idx < tok_end)
        if num_unpadded_tokens is not None:
            u_tok = num_unpadded_tokens.reshape(-1)[0].to(torch.int64)
            rec_mask &= token_idx < (tok_start + u_tok)
    elif num_unpadded_tokens is not None:
        is_unpadded = idx < (
            num_unpadded_tokens.reshape(-1)[0].to(torch.int64) * num_active_experts
        )
        rec_mask &= is_unpadded
    rec_flag = record_enabled.reshape(-1)[0].to(expert_load_view.dtype)
    safe_phys = torch.where(rec_mask, physical_id, torch.zeros_like(physical_id)).to(
        torch.long
    )
    weights = rec_mask.to(expert_load_view.dtype) * rec_flag
    expert_load_view.index_add_(0, safe_phys, weights)

    return physical_id.to(topk_ids.dtype).reshape(topk_ids.shape)


# -----------------------------------------------------------------------
# Expert-weight reshuffling (all_gather replacement for ncclSend/Recv)
# -----------------------------------------------------------------------
# Target upper bound on the transient all_gather buffer during EPLB weight
# reshuffling (bytes). Chunks along the local-expert dimension keep peak extra
# VRAM well below 0.5 GiB even on 16-rank W4A8 models.
_ILU_EPLB_MAX_GATHER_BYTES = 512 * 1024 * 1024


def ilu_rearrange_expert_weights_allgather(
    num_moe_layers: int,
    num_local_physical_experts: int,
    ep_rank: int,
    ep_size: int,
    expert_weights: Sequence[Sequence[torch.Tensor]],
    old_global_expert_indices_cpu: np.ndarray,
    new_global_expert_indices_cpu: np.ndarray,
    ep_group: ProcessGroup,
    *,
    expert_buffer: Sequence[torch.Tensor] | None = None,
    is_profile: bool = False,
) -> None:
    """Chunked byte-view all_gather expert-weight reshuffle (deadlock-free on corex).

    Gathers at most ``_ILU_EPLB_MAX_GATHER_BYTES`` of raw uint8 bytes per call
    and reuses upstream's pre-allocated ``expert_buffer`` as staging memory,
    keeping peak transient VRAM small and dtype-agnostic (FP8/INT8/BF16/FP32).
    """

    def _chunk_size(w: torch.Tensor) -> tuple[int, int]:
        expert_nbytes = (w.numel() // num_local_physical_experts) * w.element_size()
        denom = max(1, ep_size * expert_nbytes)
        chunk_e = max(
            1,
            min(num_local_physical_experts, _ILU_EPLB_MAX_GATHER_BYTES // denom),
        )
        return chunk_e, expert_nbytes

    if is_profile:
        if num_moe_layers > 0 and expert_weights and expert_weights[0]:

            def _profile_gather_bytes(t: torch.Tensor) -> int:
                ce, eb = _chunk_size(t)
                return ep_size * ce * eb

            largest = max(expert_weights[0], key=_profile_gather_bytes)
            chunk_e, expert_nbytes = _chunk_size(largest)
            w_chunk_u8 = (
                largest[:chunk_e]
                .contiguous()
                .view(torch.uint8)
                .reshape(chunk_e, expert_nbytes)
            )
            gathered_u8 = torch.empty(
                (ep_size, chunk_e, expert_nbytes),
                dtype=torch.uint8,
                device=largest.device,
            )
            all_gather_into_tensor(gathered_u8, w_chunk_u8, group=ep_group)
            is_cuda = largest.is_cuda
            del gathered_u8, w_chunk_u8
            if is_cuda:
                torch.cuda.synchronize()
        return

    local_lo = ep_rank * num_local_physical_experts
    local_hi = local_lo + num_local_physical_experts
    has_cuda = False
    for layer_idx in range(num_moe_layers):
        old_l = old_global_expert_indices_cpu[layer_idx]
        new_l = new_global_expert_indices_cpu[layer_idx]
        if np.array_equal(old_l, new_l):
            continue

        src_plan: list[tuple[int, int] | None] = []
        for j in range(num_local_physical_experts):
            logical = int(new_l[local_lo + j])
            if logical < 0:
                src_plan.append(None)
                continue
            matches = np.flatnonzero(old_l == logical)
            if matches.size == 0:
                src_plan.append(None)
                continue
            local_matches = matches[(matches >= local_lo) & (matches < local_hi)]
            src_g = int(local_matches[0] if local_matches.size else matches[0])
            src_plan.append(divmod(src_g, num_local_physical_experts))

        for w_idx, w in enumerate(expert_weights[layer_idx]):
            has_cuda = has_cuda or w.is_cuda
            chunk_e, expert_nbytes = _chunk_size(w)
            if chunk_e >= num_local_physical_experts:
                w_u8 = (
                    w.contiguous()
                    .view(torch.uint8)
                    .reshape(num_local_physical_experts, expert_nbytes)
                )
                gathered_u8 = torch.empty(
                    (ep_size, num_local_physical_experts, expert_nbytes),
                    dtype=torch.uint8,
                    device=w.device,
                )
                all_gather_into_tensor(gathered_u8, w_u8, group=ep_group)
                gathered = gathered_u8.view(w.dtype).view(
                    ep_size, num_local_physical_experts, *w.shape[1:]
                )
                for j, src in enumerate(src_plan):
                    if src is not None:
                        w[j].copy_(gathered[src[0], src[1]])
                del gathered, gathered_u8, w_u8
                continue

            buf_ok = (
                expert_buffer is not None
                and w_idx < len(expert_buffer)
                and expert_buffer[w_idx].shape == w.shape
                and expert_buffer[w_idx].dtype == w.dtype
                and expert_buffer[w_idx].device == w.device
            )
            dst = expert_buffer[w_idx] if buf_ok else torch.empty_like(w)
            for j, src in enumerate(src_plan):
                if src is None:
                    dst[j].copy_(w[j])
            for c0 in range(0, num_local_physical_experts, chunk_e):
                c1 = min(c0 + chunk_e, num_local_physical_experts)
                cur = c1 - c0
                w_chunk_u8 = (
                    w[c0:c1].contiguous().view(torch.uint8).reshape(cur, expert_nbytes)
                )
                gathered_u8 = torch.empty(
                    (ep_size, cur, expert_nbytes),
                    dtype=torch.uint8,
                    device=w.device,
                )
                all_gather_into_tensor(gathered_u8, w_chunk_u8, group=ep_group)
                gathered = gathered_u8.view(w.dtype).view(ep_size, cur, *w.shape[1:])
                for j, src in enumerate(src_plan):
                    if src is not None and c0 <= src[1] < c1:
                        dst[j].copy_(gathered[src[0], src[1] - c0])
                del gathered, gathered_u8, w_chunk_u8
            w.copy_(dst)
            if not buf_ok:
                del dst
    if has_cuda:
        torch.cuda.synchronize()


# -----------------------------------------------------------------------
# Modular W16A16 helpers
# -----------------------------------------------------------------------
def ilu_is_monolithic(modular_method) -> bool:
    """Whether a ``FusedMoEModularMethod`` wraps the W16A16 unquantized path.

    Elastic EP may wrap ``UnquantizedFusedMoEMethod`` into
    ``FusedMoEModularMethod``. That wrapper's community apply path would call
    ``moe_kernel.apply``; for Iluvatar W16A16 we instead keep using the plugin's
    ixformer path.
    """
    cached = getattr(modular_method, "_ilu_is_monolithic", None)
    if cached is None:
        quant_method = getattr(modular_method, "old_quant_method", modular_method)
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )

        cached = isinstance(quant_method, UnquantizedFusedMoEMethod)
        modular_method._ilu_is_monolithic = cached
    return cached


def ilu_kernel_handles_own_dispatch(quant_method) -> bool:
    """True when the modular kernel does its own DP/EP dispatch/combine,
    so the runner skips its own. Monolithic Iluvatar layers still need
    the runner's dispatch."""
    from vllm.model_executor.layers.fused_moe.fused_moe_modular_method import (
        FusedMoEModularMethod,
    )

    if not isinstance(quant_method, FusedMoEModularMethod):
        return False
    return not ilu_is_monolithic(quant_method)


def ilu_modular_apply(
    modular_method,
    layer,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor | None:
    """Run the plugin-local W16A16 path after elastic EP modular wrapping.

    Returns the fused output for wrapped unquantized layers, else None so the
    caller takes the regular modular path.
    """
    if not ilu_is_monolithic(modular_method):
        return None

    # Fork delta formerly patched community fused_moe.py. Keep this dispatch in
    # the plugin so community fused_moe.py stays identical to upstream main.
    from vllm_iluvatar.model_executor.layers.fused_moe.fused_moe import (
        ilu_w16a16_fused_experts,
    )

    return ilu_w16a16_fused_experts(
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=layer.activation,
        weight_format=layer.__dict__.get("_ilu_w16a16_weight_format", "TN"),
        apply_router_weight_on_input=layer.apply_router_weight_on_input,
        global_num_experts=layer.global_num_experts,
        quant_config=modular_method.moe_quant_config,
        expert_map=layer.expert_map,
        step5_native_activation=getattr(layer, "_ilu_step5_native_activation", False),
        swiglu_limit=getattr(layer, "swiglu_limit", None),
    )


# -----------------------------------------------------------------------
# Patch installers
# -----------------------------------------------------------------------
def _install_rebalance_patches() -> None:
    """Patch ``rearrange_expert_weights_inplace`` to the all_gather
    reshuffle. Idempotent."""
    from vllm.distributed.eplb import eplb_state, rebalance_execute

    if getattr(rebalance_execute, "_ilu_elastic_ep_patched", False):
        return

    def rearrange_expert_weights_inplace(
        old_global_expert_indices,
        new_global_expert_indices,
        expert_weights,
        expert_buffer,
        ep_group,
        communicator,
        is_profile: bool = False,
        rank_mapping: dict[int, int] | None = None,
    ) -> None:
        if is_profile:
            num_moe_layers = old_global_expert_indices.shape[0]
            num_local_physical_experts = expert_weights[0][0].shape[0]
            ilu_rearrange_expert_weights_allgather(
                num_moe_layers=num_moe_layers,
                num_local_physical_experts=num_local_physical_experts,
                ep_rank=ep_group.rank(),
                ep_size=ep_group.size(),
                expert_weights=expert_weights,
                old_global_expert_indices_cpu=None,
                new_global_expert_indices_cpu=None,
                ep_group=ep_group,
                expert_buffer=expert_buffer,
                is_profile=True,
            )
            return

        if rank_mapping is not None:
            if len(rank_mapping) == ep_group.size():
                new_global_expert_indices = (
                    rebalance_execute._map_new_expert_indices_with_rank_mapping(
                        new_global_expert_indices, rank_mapping
                    )
                )
            else:
                old_global_expert_indices = (
                    rebalance_execute._map_old_expert_indices_with_rank_mapping(
                        old_global_expert_indices,
                        rank_mapping,
                        ep_group.size(),
                    )
                )

        assert old_global_expert_indices.shape[1] == new_global_expert_indices.shape[1]
        num_moe_layers = old_global_expert_indices.shape[0]
        num_local_physical_experts = expert_weights[0][0].shape[0]
        ep_size = ep_group.size()
        ep_rank = ep_group.rank()

        ilu_rearrange_expert_weights_allgather(
            num_moe_layers=num_moe_layers,
            num_local_physical_experts=num_local_physical_experts,
            ep_rank=ep_rank,
            ep_size=ep_size,
            expert_weights=expert_weights,
            old_global_expert_indices_cpu=(old_global_expert_indices.cpu().numpy()),
            new_global_expert_indices_cpu=(new_global_expert_indices.cpu().numpy()),
            ep_group=ep_group,
            expert_buffer=expert_buffer,
        )

    rebalance_execute.rearrange_expert_weights_inplace = (
        rearrange_expert_weights_inplace
    )
    eplb_state.rearrange_expert_weights_inplace = rearrange_expert_weights_inplace
    rebalance_execute._ilu_elastic_ep_patched = True


def _install_eplb_map_patches() -> None:
    """Patch ``base_router.eplb_map_to_physical_and_record`` to the
    pure-torch mapping. Idempotent."""
    from vllm.model_executor.layers.fused_moe.router import base_router

    if getattr(base_router, "_ilu_elastic_ep_patched", False):
        return

    base_router.eplb_map_to_physical_and_record = ilu_eplb_map_and_record
    base_router._ilu_elastic_ep_patched = True


def _install_modular_method_patches() -> None:
    """Patch ``FusedMoEModularMethod.apply`` for wrapped W16A16 layers.

    The W16A16 path no longer lives in community modular kernels. This wrapper
    intercepts only modular wrappers around ``UnquantizedFusedMoEMethod`` and
    lets every other modular quant method fall through unchanged.
    """
    from vllm.model_executor.layers.fused_moe.fused_moe_modular_method import (
        FusedMoEModularMethod,
    )

    if getattr(FusedMoEModularMethod, "_ilu_elastic_ep_patched", False):
        return

    _orig_apply = FusedMoEModularMethod.apply

    def apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        ilu_output = ilu_modular_apply(self, layer, x, topk_weights, topk_ids)
        if ilu_output is not None:
            if shared_experts_input is not None:
                return ilu_output + shared_experts_input
            return ilu_output
        return _orig_apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        )

    FusedMoEModularMethod.apply = apply
    FusedMoEModularMethod._ilu_elastic_ep_patched = True


_PATCHES_INSTALLED = False


def install_ilu_elastic_ep_patches() -> None:
    """Install all corex/Iluvatar elastic-EP runtime patches.

    Called from ``IluMoERunner.__init__`` (model build time), before any
    patched path runs. Idempotent."""
    global _PATCHES_INSTALLED
    if _PATCHES_INSTALLED:
        return

    _install_rebalance_patches()
    _install_eplb_map_patches()
    _install_modular_method_patches()
    _PATCHES_INSTALLED = True
