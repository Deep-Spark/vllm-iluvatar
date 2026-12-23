# SPDX-License-Identifier: Apache-2.0
"""Bound the temporary output for the attention post of an owned inference residual."""

from __future__ import annotations

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
    mhc_post_collapse_norm,
)


def into_owned_residual(
    x, residual, post, combine, pre, norm, squares, hidden, eps, rows
):
    work = torch.empty_like(residual[:rows])
    for start in range(0, x.shape[0], rows):
        part = slice(start, min(start + rows, x.shape[0]))
        src = residual[part]
        out = work[: src.shape[0]]
        mhc_post_collapse_norm(
            x[part],
            [],
            None,
            None,
            0,
            src,
            post[part],
            combine[part],
            pre[part],
            norm,
            out,
            squares[part],
            hidden[part],
            None,
            None,
            eps,
        )
        src.copy_(out)
