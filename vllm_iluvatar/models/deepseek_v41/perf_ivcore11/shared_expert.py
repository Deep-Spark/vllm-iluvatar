# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) W8A8 panel shared-expert MLP and side-stream overlap."""

from __future__ import annotations

from typing import Any

import torch
from vllm import _custom_ops as ops

from . import ivcore11_bs2_enabled, load_ivcore11_kernels

_SIDE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def get_shared_side_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _SIDE_STREAMS[device] = stream
    return stream


def forward_shared_panel(layer: Any, x: Any) -> torch.Tensor | None:
    if not ivcore11_bs2_enabled():
        return None
    is_quant = isinstance(x, tuple)
    if is_quant:
        if len(x) != 3:
            return None
        t, sc, dtype = x
    else:
        t = x
        dtype = t.dtype
    if (
        t.shape != (12, 5120)
        or dtype != torch.bfloat16
        or not t.is_cuda
        or not t.is_contiguous()
    ):
        return None
    g, d = layer.gate_up_proj, layer.down_proj
    if (
        not getattr(layer.act_fn, "fuse_quant", False)
        or d.reduce_results
        or not d.input_is_parallel
    ):
        return None
    if not (
        g.weight.shape == (5120, 2304)
        and d.weight.shape == (1152, 5120)
        and g.weight.dtype == torch.int8
        and d.weight.dtype == torch.int8
        and g.weight_scale.dtype == torch.float32
        and d.weight_scale.dtype == torch.float32
        and g.bias is None
        and d.bias is None
    ):
        return None
    if is_quant and (
        t.dtype != torch.int8
        or sc.dtype != torch.float32
        or sc.numel() != 12
        or not sc.is_contiguous()
    ):
        return None

    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None

    buffers = getattr(layer, "_iv11_panel_buffers", None)
    if buffers is None:
        buffers = (
            iv11.shared_expert.pack_shared_panel(g.weight.data),
            iv11.shared_expert.pack_shared_panel(d.weight.data),
            torch.empty((2, 12, 2304), device=t.device, dtype=torch.int32),
            torch.empty((12, 1152), device=t.device, dtype=torch.int8),
            torch.empty((12,), device=t.device, dtype=torch.float32),
            torch.empty((12, 5120), device=t.device, dtype=torch.bfloat16),
        )
        layer._iv11_panel_buffers = buffers
    if not is_quant:
        t, sc, _ = ops.scaled_int8_quant(t, None, None, symmetric=True)
    wg, wd, parts, q, qs, z = buffers
    iv11.shared_expert.shared_gate_fold(
        5, t, wg, sc, g.weight_scale, float(layer.act_fn.swiglu_limit), parts, q, qs
    )
    iv11.shared_expert.shared_down_panel(
        1152, 1, q, wd, qs, d.weight_scale, z, None
    )
    return z
