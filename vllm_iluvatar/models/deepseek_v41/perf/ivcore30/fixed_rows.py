# SPDX-License-Identifier: Apache-2.0
"""Bound compact GEMM views and reject an overflowing distributed step at output."""

from __future__ import annotations

from functools import lru_cache

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv


def capacity(tokens: int, topk: int, pct: int) -> int:
    return min(tokens * 8 * topk, 256 * ((tokens * topk * pct + 25599) // 25600))


@lru_cache(maxsize=1)
def _buffers(device):
    return (
        torch.empty(1, dtype=torch.int32, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
    )


# Each DP worker owns a single model stream. Only uniform, real 16K steps
# participate. All ranks use the same predicate from DP metadata.
_step_group = None
_flags_for_copy = None


def protect(inverse, layout, actual, cap, group):
    global _step_group
    from dsv41_kernels.prefill_row_guard import protect_rows

    used, sticky = _buffers(actual.device)
    protect_rows(inverse, layout, actual, used, sticky, int(cap))
    _step_group = group
    return used


def finish_forward(device):
    global _step_group, _flags_for_copy
    if _step_group is None:
        return
    import ixformer.distributed as ixfd

    _, sticky = _buffers(device)
    # Every rank's RS result depends on every sender. Propagate an overflow
    # before any rank can accept this output. Sticky is never reset in service.
    snapshot = sticky.clone()
    ixfd.all_reduce(snapshot, group=_step_group, async_op=True)
    _flags_for_copy = snapshot
    _step_group = None


def take_snapshot():
    global _flags_for_copy
    snapshot, _flags_for_copy = _flags_for_copy, None
    return snapshot


def reserve(arena, ops, compute, weights, strips, device, chunks, pct):
    """Called inside the first model forward, including the profiling fallback."""
    max_chunk = max(chunks)
    rows = capacity(max_chunk, 6, pct)
    hidden = compute.hidden
    largest_width = max(w for _, _, _, w in strips)
    native = dp8_getenv("DP8_LARGE_LEGACY") == "1"
    b_width = max(
        2 * compute.intermediate,
        largest_width,
        hidden if native and weights.w2_weight is not None else 0,
    )
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
        DP8MoEExtension,
    )

    arena.get_storage(
        device,
        "a",
        rows
        * max(
            compute.config.w13_k,
            DP8MoEExtension._w2_padded_k(weights),
            compute.intermediate,
        )
        + 4096,
    )
    arena.get_storage(device, "b", rows * b_width * 2 + 4096)
    arena.get_storage(device, "s", rows * 4 + 4096, align=1024**2)
    combined = sum(chunks) if native else max_chunk
    arena.get_storage(
        device, "p1_comb", 8 * combined * hidden * 2 + (16384 if native else 8192)
    )
    for i, (_, _, _, width) in enumerate(strips):
        ops.get_scratch(
            device, f"t3_chunk_rs_{i}", (sum(chunks), width), torch.bfloat16
        )
    if native:
        arena.get_storage(
            device, "p1_rs", sum(chunks) * hidden * 2 + 8192, align=4 * 1024**2
        )
        if (
            dp8_getenv("DP8_16K_NATIVE_BULK") == "1" or weights.w2_weight is not None
        ) and dp8_getenv("DP8_16K_H1_BULK") != "1":
            arena.get_storage(
                device, "t3_rs_h0", chunks[0] * hidden * 2 + 4096, align=4 * 1024**2
            )
    if native or dp8_getenv("DP8_PREPACK_SHARED") == "1":
        ops.get_scratch(device, "t3_q_sh", (sum(chunks), hidden), torch.float8_e4m3fn)
        ops.get_scratch(device, "t3_s_sh", (sum(chunks),), torch.float32)
