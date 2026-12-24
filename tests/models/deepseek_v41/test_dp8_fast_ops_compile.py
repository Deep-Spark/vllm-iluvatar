# SPDX-License-Identifier: Apache-2.0
"""Compile fallback for the optional DP8 clamped-SwiGLU FP8 hook."""

from __future__ import annotations

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops


def test_fast_silu_clamp_returns_none_for_unsupported_width():
    gate_up = torch.zeros((2, 32), dtype=torch.bfloat16)
    scales = torch.empty((2,), dtype=torch.float32)
    assert dp8_fast_ops.try_silu_clamp_fp8_fast(gate_up, scales, 7.0) is None


def test_fast_silu_clamp_falls_back_under_fullgraph():
    gate_up = torch.zeros((2, 4608), dtype=torch.bfloat16)
    scales = torch.empty((2,), dtype=torch.float32)

    def run(hidden: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        values = dp8_fast_ops.try_silu_clamp_fp8_fast(hidden, scale, 7.0)
        if values is None:
            return hidden.new_zeros(())
        return values.float().sum()

    compiled = torch.compile(run, fullgraph=True, backend="eager")
    assert compiled(gate_up, scales).item() == 0
