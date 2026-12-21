# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) W8A8 panel shared-expert MLP and side-stream overlap."""

from __future__ import annotations

from typing import Any

import torch
from vllm import _custom_ops as ops

from . import bs2_enabled, load_ivcore11_kernels

_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}


def preallocate_shared_side_stream(device: torch.device | int) -> torch.cuda.Stream:
    dev = torch.device("cuda", device) if isinstance(device, int) else device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = _SIDE_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev)
        _SIDE_STREAMS[idx] = stream
    return stream


def get_shared_side_stream(device: torch.device) -> torch.cuda.Stream | None:
    """Return pre-allocated shared side stream; never allocate during capture."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _SIDE_STREAMS.get(idx)
    if stream is None and not torch.cuda.is_current_stream_capturing():
        stream = preallocate_shared_side_stream(device)
    return stream


def release_shared_side_streams() -> None:
    _SIDE_STREAMS.clear()


def _is_dynamic_symmetric_w8a8(linear: Any) -> bool:
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes.ilu_compressed_tensors_w8a8_int8 import (  # noqa: E501
        IluCompressedTensorsW8A8Int8,
    )

    scheme = getattr(linear, "scheme", None)
    if scheme is None:
        scheme = getattr(getattr(linear, "quant_method", None), "scheme", None)
    if (
        type(scheme) is not IluCompressedTensorsW8A8Int8
        or scheme.is_static_input_scheme
        or not scheme.input_symmetric
        or getattr(linear, "bias", None) is not None
    ):
        return False
    _, _, xs, zp, azp = scheme._get_layer_params(linear)
    return xs is None and zp is None and azp is None


def _shared_layer_eligible(layer: Any) -> bool:
    g = getattr(layer, "gate_up_proj", None)
    d = getattr(layer, "down_proj", None)
    act_fn = getattr(layer, "act_fn", None)
    if g is None or d is None or act_fn is None:
        return False
    if (
        not getattr(act_fn, "fuse_quant", False)
        or getattr(d, "reduce_results", True)
        or not getattr(d, "input_is_parallel", False)
    ):
        return False
    if not (_is_dynamic_symmetric_w8a8(g) and _is_dynamic_symmetric_w8a8(d)):
        return False
    return bool(
        g.weight.is_cuda
        and d.weight.is_cuda
        and g.weight.device == d.weight.device
        and g.weight.shape == (5120, 2304)
        and d.weight.shape == (1152, 5120)
        and g.weight.dtype == torch.int8
        and d.weight.dtype == torch.int8
        and g.weight.is_contiguous()
        and d.weight.is_contiguous()
        and g.weight_scale.dtype == torch.float32
        and d.weight_scale.dtype == torch.float32
        and g.weight_scale.is_contiguous()
        and d.weight_scale.is_contiguous()
        and g.weight_scale.device == g.weight.device
        and d.weight_scale.device == d.weight.device
    )


@torch.no_grad()
def prepare_shared_panels(model: torch.nn.Module) -> int:
    """Pack or in-place refresh shared-expert panels OUTSIDE CUDA Graph capture.

    When ``_iv11_panel_buffers`` already exists with matching shape/dtype/device
    (e.g. after ``finish_weight_update`` / ``reload_weights``), the packed
    weight tensors are updated in place via ``.copy_()`` so already-captured
    FULL CUDA graphs keep reading valid device addresses with the new weights.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "prepare_shared_panels must be called outside CUDA Graph capture"
        )
    iv11 = load_ivcore11_kernels(strict=True)
    count = 0
    for mod in model.modules():
        shared = getattr(mod, "shared_experts", None)
        if shared is None:
            continue
        if not _shared_layer_eligible(shared):
            if hasattr(shared, "_iv11_panel_buffers"):
                delattr(shared, "_iv11_panel_buffers")
            continue
        g, d = shared.gate_up_proj, shared.down_proj
        dev = g.weight.device
        new_wg = iv11.shared_expert.pack_shared_panel(g.weight.data)
        new_wd = iv11.shared_expert.pack_shared_panel(d.weight.data)
        existing = getattr(shared, "_iv11_panel_buffers", None)
        if (
            existing is not None
            and len(existing) == 6
            and existing[0].shape == new_wg.shape
            and existing[0].dtype == new_wg.dtype
            and existing[0].device == new_wg.device
            and existing[1].shape == new_wd.shape
            and existing[1].dtype == new_wd.dtype
            and existing[1].device == new_wd.device
            and all(buf.device == dev for buf in existing[2:])
        ):
            existing[0].copy_(new_wg)
            existing[1].copy_(new_wd)
        else:
            shared._iv11_panel_buffers = (
                new_wg,
                new_wd,
                torch.empty((2, 12, 2304), device=dev, dtype=torch.int32),
                torch.empty((12, 1152), device=dev, dtype=torch.int8),
                torch.empty((12,), device=dev, dtype=torch.float32),
                torch.empty((12, 5120), device=dev, dtype=torch.bfloat16),
            )
        count += 1
    return count


def invalidate_shared_panels(model: torch.nn.Module) -> None:
    """Drop cached shared-expert panel buffers (e.g. on reload or shutdown)."""
    for mod in model.modules():
        shared = getattr(mod, "shared_experts", None)
        if shared is not None and hasattr(shared, "_iv11_panel_buffers"):
            delattr(shared, "_iv11_panel_buffers")


def forward_shared_panel(layer: Any, x: Any) -> torch.Tensor | None:
    if not bs2_enabled():
        return None
    buffers = getattr(layer, "_iv11_panel_buffers", None)
    if buffers is None:
        # Never lazily pack weights or cache buffers inside CUDA Graph capture.
        if torch.cuda.is_current_stream_capturing():
            return None
        if not _shared_layer_eligible(layer):
            return None
        iv11 = load_ivcore11_kernels()
        if iv11 is None:
            return None
        g, d = layer.gate_up_proj, layer.down_proj
        dev = g.weight.device
        buffers = (
            iv11.shared_expert.pack_shared_panel(g.weight.data),
            iv11.shared_expert.pack_shared_panel(d.weight.data),
            torch.empty((2, 12, 2304), device=dev, dtype=torch.int32),
            torch.empty((12, 1152), device=dev, dtype=torch.int8),
            torch.empty((12,), device=dev, dtype=torch.float32),
            torch.empty((12, 5120), device=dev, dtype=torch.bfloat16),
        )
        layer._iv11_panel_buffers = buffers

    is_quant = isinstance(x, tuple)
    if is_quant:
        if len(x) != 3:
            return None
        t, sc, dtype = x
    else:
        t = x
        dtype = t.dtype
    if (
        not isinstance(t, torch.Tensor)
        or t.shape != (12, 5120)
        or dtype != torch.bfloat16
        or not t.is_cuda
        or not t.is_contiguous()
    ):
        return None
    g, d = layer.gate_up_proj, layer.down_proj
    if t.device != g.weight.device:
        return None
    if is_quant and (
        t.dtype != torch.int8
        or sc.dtype != torch.float32
        or sc.numel() != 12
        or sc.device != t.device
        or not sc.is_contiguous()
    ):
        return None

    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None

    if not is_quant:
        t, sc, _ = ops.scaled_int8_quant(t, None, None, symmetric=True)
    wg, wd, parts, q, qs, z = buffers
    iv11.shared_expert.shared_gate_fold(
        t, wg, sc, g.weight_scale, float(layer.act_fn.swiglu_limit), parts, q, qs
    )
    iv11.shared_expert.shared_down_panel(q, wd, qs, d.weight_scale, z)
    return z
