# SPDX-License-Identifier: Apache-2.0
"""Opt-in compact MoE replay for TG300 DP8/EP8 prefill."""

from collections.abc import Callable

import torch


def replay_collective_mode() -> int:
    """Reject unknown modes before selecting where to add the shared expert."""
    from .dp8_options import dp8_getenv

    mode = dp8_getenv("DP8_REPLAY_EXACT_COLLECTIVE", "1").strip()
    if mode not in ("0", "1", "2", "3"):
        raise ValueError(f"Invalid DP8_REPLAY_EXACT_COLLECTIVE={mode!r}, expected 0..3")
    return int(mode)


def replay_gemm_rows(
    rows: int,
    raw_sizes: list[int] | None,
    topk: int,
    *,
    decode_limit: int,
    exact_mode: int,
    gemm_mode: int | None,
) -> int:
    """Bound every rank's grouped GEMM without reading a device row count."""
    if raw_sizes is None or exact_mode != 3 or gemm_mode not in (None, 0):
        return rows
    # The packer fills each padded token's expert IDs with -1. The layout
    # compacts valid routes, even if all of them land on a single EP rank.
    limit = sum(raw_sizes) * topk
    return limit if decode_limit < limit < rows else rows


def run_shared_aux(
    comm_ctx: dict,
    compute_stream: torch.cuda.Stream,
    shared_fn: Callable[..., torch.Tensor],
    hidden: torch.Tensor,
    quant: torch.Tensor | None,
    scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Launch the full shared expert on a per-device stream after packing."""
    if "shared_aux" not in comm_ctx:
        comm_ctx["shared_aux"] = (
            torch.cuda.Stream(device=hidden.device),
            torch.cuda.Event(enable_timing=False),
        )
    aux, ready = comm_ctx["shared_aux"]
    aux.wait_stream(compute_stream)
    with torch.cuda.stream(aux):
        output = shared_fn(hidden, quant, scale)
        ready.record(aux)
    # The caller joins before combining the output or reusing pack scratch.
    # Its allocator must also protect the result until the last compute read.
    output.record_stream(compute_stream)
    return output, ready
