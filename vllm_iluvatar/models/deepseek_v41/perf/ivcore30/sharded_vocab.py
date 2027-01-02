# SPDX-License-Identifier: Apache-2.0
"""Original-order BF16 Markov proposals for synchronized EP8/EP16 CQ draft graphs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from dsv41_kernels.ivcore30 import dspark

from . import settings

_DRAFT_VOCAB_ROWS = frozenset(
    {48, 80, 96, 144, 160, 192, 288, 320, 400, 432, 480, 560, 640, 800, 960, 1280}
)
_DRAFT_PAIR_REQS_5 = frozenset({64, 80, 96, 112, 128, 160, 192, 256})
_STEADY_STEP_REQS = frozenset({16, 32, 64, 96, 128, 160})
# Shapes added in ds4.1f PR #20; gracefully fall back on older dsv41_kernels builds.
_OPTIONAL_DRAFT_VOCAB_ROWS = frozenset({960})
_EP16_DRAFT_VOCAB_ROWS = frozenset({48, 80, 160, 320, 480, 640, 800, 960, 1280})
_OPTIONAL_DRAFT_PAIR_REQS_5 = frozenset({80, 192})
_UNSUPPORTED_DRAFT_VOCAB_ROWS: set[int] = set()
_UNSUPPORTED_DRAFT_VOCAB_SHAPES: set[tuple[int, int]] = set()
_UNSUPPORTED_PAIR_REQS_5: set[int] = set()


def _steady_draft_enabled() -> bool:
    return bool(settings.VLLM_ILU_DSV41_STEADY_DRAFT)


def _eligible(query: torch.Tensor, shard: torch.Tensor) -> bool:
    rows = query.shape[0]
    return (
        _steady_draft_enabled()
        and rows in _DRAFT_VOCAB_ROWS
        and query.shape == (rows, 5120)
        and (
            shard.shape == (16160, 5120)
            or (
                bool(settings.VLLM_ILU_DSV41_EP16_DRAFT_VOCAB)
                and shard.shape == (8080, 5120)
                and rows in _EP16_DRAFT_VOCAB_ROWS
            )
        )
        and query.dtype == shard.dtype == torch.bfloat16
        and query.is_cuda
        and shard.device == query.device
        and query.is_contiguous()
        and shard.is_contiguous()
        and (query.data_ptr() | shard.data_ptr()) % 64 == 0
    )


def _project(query, shard, total_reqs, steps, world_size, spec, dense):
    # Only the paired Markov consumer accepts this private column order.
    if (
        world_size == 8
        and (
            (steps == 3 and total_reqs == 160)
            or (
                steps == 5
                and total_reqs in _DRAFT_PAIR_REQS_5
                and total_reqs not in _UNSUPPORTED_PAIR_REQS_5
            )
        )
        and query.shape == (steps * total_reqs, 5120)
        and _eligible(query, shard)
        and spec.draft_tokens.stride(0) == steps
        and dense.weight.data_ptr() % 64 == 0
        and hasattr(torch.ops.dsv41_ivcore30, "draft_vocab_pair")
        and hasattr(torch.ops.dsv41_ivcore30, "draft_pair_step")
    ):
        try:
            return torch.ops.dsv41_ivcore30.draft_vocab_pair(query, shard), True
        except RuntimeError as exc:
            if (
                steps == 5
                and total_reqs in _OPTIONAL_DRAFT_PAIR_REQS_5
                and "unsupported query rows" in str(exc)
            ):
                _UNSUPPORTED_PAIR_REQS_5.add(total_reqs)
            else:
                raise
    return draft_shard_linear(query, shard), False


def draft_shard_linear(query: torch.Tensor, shard: torch.Tensor) -> torch.Tensor:
    # CQ 5.1 EP8/EP16. Preserve both FP32 split accumulators at 48 rows.
    rows = query.shape[0]
    cols = shard.shape[0]
    shape_key = (rows, cols)
    if (
        _eligible(query, shard)
        and shape_key not in _UNSUPPORTED_DRAFT_VOCAB_SHAPES
        and not (cols == 16160 and rows in _UNSUPPORTED_DRAFT_VOCAB_ROWS)
        and hasattr(torch.ops.dsv41_ivcore30, "draft_vocab")
    ):
        try:
            return torch.ops.dsv41_ivcore30.draft_vocab(query, shard)
        except RuntimeError as exc:
            msg = str(exc)
            if (
                cols == 8080
                and (
                    "unsupported query rows" in msg
                    or "expected aligned BF16 EP8 shard" in msg
                )
            ) or (
                cols == 16160
                and rows in _OPTIONAL_DRAFT_VOCAB_ROWS
                and "unsupported query rows" in msg
            ):
                _UNSUPPORTED_DRAFT_VOCAB_SHAPES.add(shape_key)
                if cols == 16160:
                    _UNSUPPORTED_DRAFT_VOCAB_ROWS.add(rows)
            else:
                raise
    if (
        _steady_draft_enabled()
        and rows in (80, 96, 120)
        and query.shape == (rows, 5120)
        and shard.shape == (16160, 5120)
        and query.dtype == shard.dtype == torch.bfloat16
        and query.is_contiguous()
        and shard.is_contiguous()
    ):
        return F.linear(F.pad(query, (0, 0, 0, 128 - rows)), shard)[:rows]
    return F.linear(query, shard)


def preflight(
    sampler, table, draft, hidden, input_ids, num_reqs=None, steps: int = 5
) -> bool:
    min_reqs = 16 if num_reqs is None else num_reqs
    weight = getattr(sampler, "weight", None)
    return (
        1 <= min_reqs <= 64
        and 1 <= steps <= 8
        and weight is not None
        and getattr(sampler, "embed", None) is table
        and weight.dtype == torch.bfloat16
        and weight.is_cuda
        and weight.is_contiguous()
        and weight.shape == (2020, 16, 4, 2, 4, 16, 2)
        and table.shape == (129280, 256)
        and table.dtype == weight.dtype
        and table.device == weight.device == hidden.device
        and table.is_contiguous()
        and input_ids.device == table.device
        and input_ids.dtype in (torch.int32, torch.int64)
        and draft.dtype == torch.int64
        and draft.device == table.device
        and draft.ndim == 2
        and draft.shape[0] >= min_reqs
        and draft.shape[1] == steps
        and draft.stride(1) == 1
        and draft.stride(0) >= steps
    )


class ExactShard:
    def __init__(self, sampler, start: int, total_rows: int = 128, width: int = 16160):
        if not 1 <= total_rows <= 1024:
            raise ValueError(f"ExactShard supports 1..1024 rows, got {total_rows}")
        self.table = sampler.embed
        self.start = int(start)
        self.width = int(width)
        self.total_rows = int(total_rows)
        self.packed = sampler.weight[start // 64 :]
        frag_blocks = (
            4 * ((total_rows + 63) // 64)
            if total_rows > 32
            else (total_rows + 15) // 16
        )
        max_tiles = ((start & 63) + self.width + 63) // 64
        self.fragments = torch.zeros(
            (frag_blocks, 2048), device=self.table.device, dtype=torch.int32
        )
        self.partial = torch.empty(
            (total_rows, max_tiles), device=self.table.device, dtype=torch.int32
        )
        self.pairs = torch.empty(
            (total_rows, 2), device=self.table.device, dtype=torch.float32
        )

    def run(
        self, ids: torch.Tensor, base: torch.Tensor, scores: torch.Tensor | None = None
    ):
        rows = ids.numel()
        if not (0 < rows <= self.total_rows):
            raise ValueError(
                f"ExactShard configured for 1..{self.total_rows} rows, got {rows}"
            )
        if base.shape[0] < rows:
            raise ValueError(f"base rows {base.shape[0]} < ids rows {rows}")
        dspark.exact_shard_rows(
            self.table,
            self.packed,
            base,
            ids,
            self.fragments,
            self.partial,
            self.pairs,
            scores,
            self.width,
            rows,
            self.start,
        )
        return self.pairs if rows == self.pairs.shape[0] else self.pairs[:rows]


def select(
    candidates: torch.Tensor,
    table: torch.Tensor,
    ids: torch.Tensor,
    local_column: torch.Tensor,
    rank: int,
    next_embedding: torch.Tensor | None = None,
    total_rows: int | None = None,
    local_rows: int | None = None,
    world_size: int = 8,
) -> None:
    if total_rows is None:
        total_rows = ids.numel()
    if local_rows is None:
        local_rows = local_column.shape[0]
    dspark.sharded_select(
        candidates,
        table,
        ids,
        local_column,
        next_embedding,
        total_rows,
        local_rows,
        rank,
        world_size,
    )


def sample(spec, hidden: torch.Tensor, num_reqs: int, sampler=None) -> bool:
    from vllm.distributed import get_dp_group
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.model_executor.layers.logits_processor import (
        IluLogitsProcessor,
    )

    if sampler is None:
        sampler = getattr(spec, "_greedy_markov", None)
    if sampler is None or not torch.cuda.is_current_stream_capturing():
        return False
    group = get_dp_group()
    model = spec.model
    head = model.lm_head
    lp = model.logits_processor
    markov = model.model.markov_head
    steps = spec.num_speculative_steps
    world_size = group.world_size
    if (
        not spec.vllm_config.parallel_config.enable_expert_parallel
        or world_size not in (8, 16)
        or not 1 <= steps <= 8
        or not 1 <= num_reqs <= 64
        or hidden.shape != (steps * num_reqs, 5120)
        or hidden.dtype != torch.bfloat16
        or not hidden.is_cuda
        or type(head) is not ParallelLMHead
        or type(head.quant_method) is not UnquantizedEmbeddingMethod
        or getattr(head, "bias", None) is not None
        or getattr(head, "tp_size", 1) != 1
        or type(lp) not in (LogitsProcessor, IluLogitsProcessor)
        or lp.logits_as_input
        or lp.soft_cap is not None
        or lp.scale != 1.0
        or lp.org_vocab_size != 129280
        or model.get_draft_vocab_shard() != (0, 0)
        or head.weight.shape != (129280, 5120)
        or head.weight.dtype != hidden.dtype
        or head.weight.device != hidden.device
        or not head.weight.is_contiguous()
        or spec._d2t_scatter_index is not None
        or getattr(spec, "_draft_vocab", None) is not None
    ):
        return False

    dense = getattr(sampler, "dense", sampler)
    table = markov.markov_w1.weight
    if not preflight(
        dense,
        table,
        spec.draft_tokens,
        hidden,
        spec.input_buffers.input_ids,
        num_reqs,
        steps=steps,
    ):
        return False
    from . import ep_p2p

    def _all_gather(tensor: torch.Tensor) -> torch.Tensor:
        ctx = (
            ep_p2p.relay_allgather_context(group, int(tensor.nbytes))
            if tensor.is_cuda
            else None
        )
        if ctx is not None:
            src = tensor if tensor.is_contiguous() else tensor.contiguous()
            if (src.data_ptr() & 3) == 0:
                out = torch.empty(
                    (world_size * src.shape[0], *src.shape[1:]),
                    dtype=src.dtype,
                    device=src.device,
                )
                if (out.data_ptr() & 3) == 0:
                    ctx.relay_allgather(src, out)
                    return out
        return group.all_gather(tensor, dim=0)

    total_reqs = world_size * num_reqs
    rank = group.rank_in_group
    width = 129280 // world_size
    start = rank * width
    query = _all_gather(model.model.norm(hidden))
    base, paired = _project(
        query,
        head.weight.narrow(0, start, width),
        total_reqs,
        steps,
        world_size,
        spec,
        dense,
    )
    base = base.view(total_reqs, steps, width)
    anchors = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
    previous = _all_gather(anchors)
    exact = ExactShard(dense, start, total_reqs, width=width)
    previous = previous.long()
    ids = torch.empty_like(previous)
    step_op_name = "draft_pair_step" if paired else "steady_step"
    if (
        _steady_draft_enabled()
        and world_size == 8
        and steps in (3, 5)
        and (paired or total_reqs in _STEADY_STEP_REQS)
        and spec.draft_tokens.stride(0) == steps
        and exact.packed.data_ptr() % 64 == 0
        and base.is_contiguous()
        and previous.is_contiguous()
        and hasattr(torch.ops.dsv41_ivcore30, step_op_name)
    ):
        # Keep each all-gather in place. Select its winner while building the
        # next MMA fragments. The last step has no successor to prepare.
        advance = getattr(torch.ops.dsv41_ivcore30, step_op_name)
        candidates = None
        for step in range(steps):
            advance(
                candidates,
                table,
                exact.packed,
                base[:, step],
                previous if step == 0 else ids,
                spec.draft_tokens[:num_reqs, max(step - 1, 0)],
                exact.fragments,
                exact.partial,
                exact.pairs,
                rank,
            )
            candidates = _all_gather(exact.pairs)
        select(
            candidates,
            table,
            ids,
            spec.draft_tokens[:num_reqs, steps - 1],
            rank,
            total_rows=total_reqs,
            local_rows=num_reqs,
            world_size=world_size,
        )
        return True
    if paired:
        base = (
            base.view(total_reqs, steps, -1, 16, 2)
            .transpose(-2, -1)
            .reshape(total_reqs, steps, width)
        )
    for step in range(steps):
        pairs = exact.run(previous, base[:, step])
        candidates = _all_gather(pairs)
        select(
            candidates,
            table,
            ids,
            spec.draft_tokens[:num_reqs, step],
            rank,
            total_rows=total_reqs,
            local_rows=num_reqs,
            world_size=world_size,
        )
        previous = ids
    return True
