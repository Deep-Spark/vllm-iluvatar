# SPDX-License-Identifier: Apache-2.0
"""Opt-in compact MoE replay for TG300 DP8/EP8 prefill."""

from collections.abc import Callable

import torch


def replay_gemm_rows(
    rows: int,
    raw_sizes: list[int] | None,
    topk: int,
    *,
    decode_limit: int,
    exact_mode: int,
    xlayer_rs: bool,
    w13_mode: int | None,
    w2_mode: int | None,
) -> int:
    """Bound every rank's grouped GEMM without reading a device row count."""
    if (
        raw_sizes is None
        or exact_mode != 3
        or xlayer_rs
        or w13_mode not in (None, 0)
        or w2_mode not in (None, 0)
    ):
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
