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


def merge_topk(logits, indices, valid_lens, group, interleave, score_dtype=None):
    """Exact global top-K from the union of rank-local top-K candidates.

    Scores retain their BF16 bits and positions remain INT32, including in the
    optional combined payload. Invalid/padded candidates stay invalid.
    Every rank sees the same ordered candidate array and selects the same top-K.
    Empty local shards (``logits is None`` or zero-width) participate in the
    same collective with all-invalid candidates so DCP ranks never desync.
    """
    num_tokens, topk = indices.shape
    if num_tokens == 0:
        return
    resolved_dtype = (
        score_dtype
        if score_dtype is not None
        else (logits.dtype if logits is not None else torch.bfloat16)
    )
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if envs.VLLM_ILU_GLM_DCP_PACKED_TOPK and is_ivcore30():
        import ixformer.inference.functions as ops

        if (
            resolved_dtype == torch.bfloat16
            and indices.is_cuda
            and indices.dtype == torch.int32
            and hasattr(ops, "dcp_pack_topk_candidates")
            and hasattr(ops, "dcp_unpack_topk_candidates")
            and hasattr(ops, "dcp_select_topk_ids")
        ):
            logger.info_once(
                "GLM DCP fused candidate preparation + combined payload AllGather"
            )
            if logits is None or logits.shape[1] == 0:
                indices.fill_(-1)
                pack_logits = torch.full(
                    (num_tokens, 1),
                    -torch.inf,
                    dtype=torch.bfloat16,
                    device=indices.device,
                )
                pack_valid = torch.zeros(
                    (num_tokens,), dtype=torch.int32, device=indices.device
                )
            else:
                pack_logits = logits
                pack_valid = valid_lens
            payload = ops.dcp_pack_topk_candidates(
                pack_logits,
                indices,
                pack_valid,
                group.world_size,
                group.rank_in_group,
                interleave,
            )
            # Flat rank-major gather avoids the communicator's dim=1 layout copy.
            gathered = group.all_gather(payload, dim=0)
            if (
                envs.VLLM_ILU_GLM_DCP_FUSED_TOPK
                and group.world_size in (4, 8)
                and topk == 2048
                and hasattr(ops, "dcp_unpack_radix_topk_bf16")
            ):
                logger.info_once(
                    "GLM DCP fused zero-atomic Radix Top-2048 unpack + select"
                )
                if indices.is_contiguous():
                    ops.dcp_unpack_radix_topk_bf16(
                        gathered, num_tokens, group.world_size, out=indices
                    )
                else:
                    out = ops.dcp_unpack_radix_topk_bf16(
                        gathered, num_tokens, group.world_size
                    )
                    indices.copy_(out)
                return
            scores, global_ids = ops.dcp_unpack_topk_candidates(
                gathered,
                num_tokens,
                topk,
                group.world_size,
            )
            if (
                envs.VLLM_ILU_GLM_DCP_FUSED_TOPK
                and topk == 2048
                and hasattr(ops, "dcp_sort_select_topk_ids")
            ):
                logger.info_once(
                    "GLM DCP fused score sorting + global top-k ID selection"
                )
                values, order = scores.topk(topk, dim=1, sorted=False)
                ops.dcp_sort_select_topk_ids(values, order, global_ids, indices)
            else:
                values, order = scores.topk(topk, dim=1)
                ops.dcp_select_topk_ids(values, order, global_ids, indices)
            return

    if logits is None or logits.shape[1] == 0:
        scores = torch.full(
            (num_tokens, topk), -torch.inf, dtype=resolved_dtype, device=indices.device
        )
        global_ids = torch.full(
            (num_tokens, topk), -1, dtype=torch.int32, device=indices.device
        )
    else:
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
    if (
        envs.VLLM_ILU_GLM_DCP_FUSED_TOPK
        and is_ivcore30()
        and topk == 2048
        and indices.is_cuda
    ):
        import ixformer.inference.functions as ops

        if hasattr(ops, "dcp_sort_select_topk_ids"):
            values, order = scores.topk(topk, dim=1, sorted=False)
            ops.dcp_sort_select_topk_ids(values, order, global_ids, indices)
            return
    values, order = scores.topk(topk, dim=1)
    indices.copy_(global_ids.gather(1, order).masked_fill(~torch.isfinite(values), -1))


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
