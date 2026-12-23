# SPDX-License-Identifier: Apache-2.0
"""Apply the row-independent Engram gate to an owned mHC post result."""

from __future__ import annotations

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
    engram_gate_collapse_norm_fp8,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv


def gate_into_post(
    x,
    kv,
    qk,
    pre_mix,
    norm,
    out,
    sqrsum,
    h_out,
    fp8,
    scales,
    gate_eps,
    clamp,
    norm_eps,
):
    assert out is x and x.is_contiguous()
    library = dp8_getenv("DP8_ENGRAM_OWNED_LIB", "builtin")
    if library and library.lower() not in ("0", "false", "no", "off"):
        from .engram_owned import apply_owned

        if apply_owned(
            library,
            x,
            kv,
            qk,
            pre_mix,
            norm,
            sqrsum,
            h_out,
            fp8,
            scales,
            gate_eps,
            clamp,
            norm_eps,
        ):
            return
    tile_rows = int(dp8_getenv("DP8_ENGRAM_TILE_ROWS", "256"))
    assert tile_rows > 0
    scratch = torch.empty_like(x[:tile_rows])
    for begin in range(0, x.shape[0], tile_rows):
        end = min(begin + tile_rows, x.shape[0])
        sl = slice(begin, end)
        tile = scratch[: end - begin]
        engram_gate_collapse_norm_fp8(
            x[sl],
            kv[sl],
            qk,
            pre_mix[sl],
            norm,
            tile,
            sqrsum[sl],
            None if h_out is None else h_out[sl],
            fp8[sl],
            scales[sl],
            gate_eps,
            clamp,
            norm_eps,
        )
        out[sl].copy_(tile)
