# SPDX-License-Identifier: Apache-2.0
"""Upstream ixmm origin/master V4 (1 KiB SME tiled) W13 weight conversion & dispatch.

Preserves canonical 3D shape ``[E, K, N/2]`` int8 (zero extra HBM, zero custom
``.so``) and uses unmodified ``ixmm.gemm.i4_i8_fp16.{pack_w4a8_tiled_weight,
gemm_i4_i8_fp16_graph_group_v4}`` for Decode (Target + DSpark) and Prefill.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_iluvatar import envs

V4_REGISTRY: dict[int, tuple[str, torch.Tensor]] = {}
_V4_OP: Any = None
_PACK_OP: Any = None
_CHECKED: bool | None = None


def v4_available() -> bool:
    global _V4_OP, _PACK_OP, _CHECKED
    if not envs.VLLM_ILU_V41_IXMM_W13_V4:
        return False
    if _CHECKED is None:
        try:
            from ixmm.gemm.i4_i8_fp16 import (
                gemm_i4_i8_fp16_graph_group_v4,
                pack_w4a8_tiled_weight,
            )

            _V4_OP = gemm_i4_i8_fp16_graph_group_v4
            _PACK_OP = pack_w4a8_tiled_weight
            _CHECKED = True
        except (ImportError, AttributeError, OSError, RuntimeError):
            _CHECKED = False
    return bool(_CHECKED)


def is_v4_weight(w: torch.Tensor | None) -> bool:
    return (
        w is not None
        and w.is_cuda
        and w.ndim == 3
        and w.dtype == torch.int8
        and w.data_ptr() in V4_REGISTRY
    )


def get_v4_scale(w: torch.Tensor) -> torch.Tensor:
    return V4_REGISTRY[w.data_ptr()][1]


def _nn_to_logical(w_nn: torch.Tensor) -> torch.Tensor:
    """Invert ``ixmm.gemm.i4_i8_fp16.preswizzle_w4a8_weight(panel_n=0)`` on GPU."""
    e, k, n2 = w_nn.shape
    n = n2 * 2
    u = w_nn.view(torch.uint8)
    lo = ((u & 0x0F).to(torch.int8) << 4) >> 4
    hi = u.to(torch.int8) >> 4
    sw = torch.stack((lo, hi), dim=-1).reshape(e, k, n)
    x = sw.reshape(e, k // 32, 2, 16, n // 32, 16, 2).transpose(-2, -1).contiguous()
    out = x.clone()
    out[:, :, 0, :, :, 1, :] = x[:, :, 1, :, :, 0, :]
    out[:, :, 1, :, :, 0, :] = x[:, :, 0, :, :, 1, :]
    return out.reshape(e, k, n).contiguous()


def _v4_to_logical(w_v4: torch.Tensor) -> torch.Tensor:
    """Invert ``ixmm.gemm.i4_i8_fp16.pack_w4a8_tiled_weight`` on GPU."""
    e, k, n2 = w_v4.shape
    n = n2 * 2
    u = w_v4.view(torch.uint8).reshape(e, k // 32, n // 64, 4, 4, 16, 4)
    lo = ((u & 0x0F).to(torch.int8) << 4) >> 4
    hi = u.to(torch.int8) >> 4
    lo = lo.permute(0, 1, 4, 6, 2, 3, 5)
    hi = hi.permute(0, 1, 4, 6, 2, 3, 5)
    return torch.stack((lo, hi), dim=2).reshape(e, k, n).contiguous()


@torch.no_grad()
def nn_to_v4(w_nn: torch.Tensor, *, chunk: int = 4) -> torch.Tensor:
    assert v4_available() and _PACK_OP is not None
    out = torch.empty_like(w_nn)
    for i in range(0, w_nn.shape[0], chunk):
        out[i : i + chunk].copy_(_PACK_OP(_nn_to_logical(w_nn[i : i + chunk])))
    return out


@torch.no_grad()
def v4_to_nn(w_v4: torch.Tensor, *, chunk: int = 4) -> torch.Tensor:
    e, k, n2 = w_v4.shape
    n = n2 * 2
    out = torch.empty_like(w_v4)
    for i in range(0, e, chunk):
        sl = w_v4[i : i + chunk]
        ce = sl.shape[0]
        w_log = _v4_to_logical(sl)
        x = w_log.reshape(ce, k // 32, 2, 16, n // 32, 2, 16).clone()
        tr = x[:, :, 0, :, :, 1, :].clone()
        x[:, :, 0, :, :, 1, :] = x[:, :, 1, :, :, 0, :]
        x[:, :, 1, :, :, 0, :] = tr
        x = x.reshape(ce, k, n // 32, 2, 16).transpose(-2, -1).reshape(ce, k, n2, 2)
        lo = x[..., 0].to(torch.uint8) & 0x0F
        hi = x[..., 1].to(torch.uint8) & 0x0F
        out[i : i + chunk].copy_((lo | (hi << 4)).view(torch.int8))
    return out


@torch.no_grad()
def pack_inplace(
    w: torch.Tensor, scale: torch.Tensor, name: str = "", *, chunk: int = 4
) -> bool:
    """Convert canonical NN ``[E, K, N/2]`` int8 to V4 layout in-place (idempotent)."""
    if not v4_available() or _PACK_OP is None:
        return False
    if (
        not w.is_cuda
        or not w.is_contiguous()
        or w.ndim != 3
        or w.dtype != torch.int8
        or w.shape[1] % 32 != 0
        or (w.shape[2] * 2) % 64 != 0
    ):
        return False
    ptr = w.data_ptr()
    if ptr in V4_REGISTRY:
        prev_name, _ = V4_REGISTRY[ptr]
        V4_REGISTRY[ptr] = (name or prev_name, scale)
        return True
    for i in range(0, w.shape[0], chunk):
        w[i : i + chunk].copy_(_PACK_OP(_nn_to_logical(w[i : i + chunk])))
    V4_REGISTRY[ptr] = (name, scale)
    return True


def v4_fc1(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_x: torch.Tensor,
    scale_w: torch.Tensor,
    group_layout: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    assert _V4_OP is not None or v4_available()
    _V4_OP(x, w, scale_x, scale_w, group_layout, out)
    return out


def eager_v4_fc1(
    weights: Any,
    x: torch.Tensor,
    scale: torch.Tensor,
    device_counts: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Run Prefill FC1 directly on ixmm V4 weights."""
    weight = weights.w13_weight
    w_scale = get_v4_scale(weight)
    out_n = int(w_scale.shape[-1])
    end = torch.cumsum(device_counts, dim=0, dtype=torch.int32)
    layout = torch.stack((end - device_counts, end), dim=1).to(torch.int32)
    out = torch.empty((x.shape[0], out_n), device=x.device, dtype=dtype)
    return v4_fc1(x, weight, scale.reshape(-1).contiguous(), w_scale, layout, out)
