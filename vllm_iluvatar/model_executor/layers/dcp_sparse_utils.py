# SPDX-License-Identifier: Apache-2.0
"""DCP coordinates and global candidate selection for uncompressed DSA caches."""

import torch
import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def local_to_global(indices, world_size, rank, interleave):
    return ((indices // interleave) * world_size + rank) * interleave + (
        indices % interleave
    )


def merge_topk(logits, indices, valid_lens, group, interleave):
    """Exact global top-K from the union of rank-local top-K candidates.

    Scores retain their BF16 bits and positions remain INT32, including in the
    optional combined payload. Invalid/padded candidates stay invalid.
    Every rank sees the same ordered candidate array and selects the same top-K.
    """
    if envs.VLLM_ILU_GLM_DCP_PACKED_TOPK:
        import ixformer.inference.functions as ops

        logger.info_once(
            "GLM DCP fused candidate preparation + combined payload AllGather"
        )
        payload = ops.dcp_pack_topk_candidates(
            logits,
            indices,
            valid_lens,
            group.world_size,
            group.rank_in_group,
            interleave,
        )
        # Flat rank-major gather avoids the communicator's dim=1 layout copy.
        gathered = group.all_gather(payload, dim=0)
        from vllm_iluvatar.ilu_util.arch import is_ivcore30

        if (
            envs.VLLM_ILU_GLM_DCP_FUSED_TOPK
            and is_ivcore30()
            and group.world_size in (4, 8)
            and indices.shape[1] == 2048
            and indices.dtype == torch.int32
            and hasattr(ops, "dcp_unpack_radix_topk_bf16")
        ):
            logger.info_once("GLM DCP fused zero-atomic Radix Top-2048 unpack + select")
            if indices.is_contiguous():
                ops.dcp_unpack_radix_topk_bf16(
                    gathered, indices.shape[0], group.world_size, out=indices
                )
            else:
                out = ops.dcp_unpack_radix_topk_bf16(
                    gathered, indices.shape[0], group.world_size
                )
                indices.copy_(out)
            return
        scores, global_ids = ops.dcp_unpack_topk_candidates(
            gathered,
            indices.shape[0],
            indices.shape[1],
            group.world_size,
        )
        if envs.VLLM_ILU_GLM_DCP_FUSED_TOPK and indices.shape[1] == 2048:
            logger.info_once("GLM DCP fused score sorting + global top-k ID selection")
            values, order = scores.topk(indices.shape[1], dim=1, sorted=False)
            ops.dcp_sort_select_topk_ids(values, order, global_ids, indices)
        else:
            values, order = scores.topk(indices.shape[1], dim=1)
            ops.dcp_select_topk_ids(values, order, global_ids, indices)
        return
    width = logits.shape[1]
    safe = indices.clamp(min=0, max=width - 1).long()
    scores = logits.gather(1, safe)
    valid = (indices >= 0) & (indices < valid_lens[:, None]) & (indices < width)
    scores = scores.masked_fill(~valid, -torch.inf)
    global_ids = local_to_global(
        indices, group.world_size, group.rank_in_group, interleave
    ).masked_fill(~valid, -1)
    scores = group.all_gather(scores.contiguous(), dim=1)
    global_ids = group.all_gather(global_ids.contiguous(), dim=1)
    if envs.VLLM_ILU_GLM_DCP_FUSED_TOPK and indices.shape[1] == 2048:
        import ixformer.inference.functions as ops

        values, order = scores.topk(indices.shape[1], dim=1, sorted=False)
        ops.dcp_sort_select_topk_ids(values, order, global_ids, indices)
    else:
        values, order = scores.topk(indices.shape[1], dim=1)
        indices.copy_(
            global_ids.gather(1, order).masked_fill(~torch.isfinite(values), -1)
        )


def remap_draft_slots(positions, block_table, slots, block_size, group, interleave):
    """Overwrite an autoregressive draft step's replicated slots with DCP slots."""
    owner = (positions // interleave) % group.world_size
    local = (positions // (group.world_size * interleave)) * interleave
    local = local + positions % interleave
    blocks = local // block_size
    valid = (slots >= 0) & (owner == group.rank_in_group)
    valid &= (blocks >= 0) & (blocks < block_table.shape[1])
    rows = torch.arange(positions.numel(), device=positions.device)
    block_ids = block_table[rows, blocks.clamp(0, block_table.shape[1] - 1).long()]
    slots.copy_(
        (block_ids.to(torch.int64) * block_size + local % block_size).masked_fill(
            ~valid, -1
        )
    )
