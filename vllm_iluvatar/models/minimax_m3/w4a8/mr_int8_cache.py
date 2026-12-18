# SPDX-License-Identifier: Apache-2.0
"""Static channel scale I/O and packed INT8 cache writes for MiniMax M3.1."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from vllm.triton_utils import tl, triton

HEAD_DIM = 128


@triton.jit
def _write_packed_int8(
    qkv,
    slots,
    cache,
    scales,
    slot_count: tl.constexpr,
    q_size: tl.constexpr,
    row_stride: tl.constexpr,
    kv_heads: tl.constexpr,
    pages: tl.constexpr,
    page_rows: tl.constexpr,
    head_dim: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + token, token < slot_count, other=-1).to(tl.int64)
    if (slot >= 0) & (slot < pages * page_rows):
        col = tl.arange(0, 2 * head_dim)
        offset = q_size + head * head_dim + col % head_dim
        offset += tl.where(col < head_dim, 0, kv_heads * head_dim)
        value = tl.load(qkv + token.to(tl.int64) * row_stride + offset).to(tl.float32)
        scale = tl.load(scales + col)
        scaled = tl.minimum(tl.maximum(value / scale, -127.0), 127.0)
        lower = tl.floor(scaled)
        fraction = scaled - lower
        round_up = (fraction > 0.5) | (
            (fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0)
        )
        packed = (lower + round_up.to(tl.float32)).to(tl.int8)
        row = (slot // page_rows * kv_heads + head) * page_rows + slot % page_rows
        tl.store(cache + row * (2 * head_dim) + col, packed)


def write_packed_int8(qkv, slot_mapping, cache, scales, q_size):
    """Insert the post-RoPE K and unmodified V from the fused projection row."""
    slots = slot_mapping.flatten()[: qkv.shape[0]]
    pages, kv_heads, page_rows, width = cache.shape
    if qkv.ndim != 2 or qkv.dtype != torch.bfloat16 or qkv.stride(1) != 1:
        raise ValueError("MiniMax INT8 KV writer expects BF16 projection rows")
    if cache.dtype != torch.int8 or not cache.is_contiguous() or width != 2 * HEAD_DIM:
        raise ValueError(
            "MiniMax INT8 KV writer expects contiguous packed signed-byte pages"
        )
    if (
        scales.shape != (2, HEAD_DIM)
        or scales.dtype != torch.float32
        or not scales.is_contiguous()
    ):
        raise ValueError("MiniMax INT8 KV writer expects FP32 K and V channel scales")
    if q_size <= 0 or qkv.shape[1] < q_size + 2 * kv_heads * HEAD_DIM:
        raise ValueError(
            "MiniMax main K/V projection row does not fit its configured geometry"
        )
    if slots.dtype not in (torch.int32, torch.int64) or not slots.is_contiguous():
        raise ValueError("MiniMax main cache requires contiguous integer slots")
    if not cache.is_cuda or any(t.device != cache.device for t in (qkv, slots, scales)):
        raise ValueError("MiniMax INT8 KV inputs must share one GPU")
    if not qkv.shape[0]:
        return
    _write_packed_int8[(qkv.shape[0], kv_heads)](
        qkv,
        slots,
        cache,
        scales,
        slots.numel(),
        q_size,
        qkv.stride(0),
        kv_heads,
        pages,
        page_rows,
        HEAD_DIM,
        num_warps=1,
    )


def scale_file(directory: str, layer_id: int, tp_rank: int) -> Path:
    return Path(directory) / f"layer-{layer_id:03d}.tp-{tp_rank:02d}.json"


def read_channel_scales(path: Path, device: torch.device | None = None) -> torch.Tensor:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("format") != "minimax_m31_kv_int8_channel_v1":
        raise ValueError(f"Unexpected MiniMax INT8 scale format in {path}")
    scales = torch.tensor([record["k"], record["v"]], dtype=torch.float32, device="cpu")
    if scales.shape != (2, HEAD_DIM) or not (scales.isfinite() & (scales > 0)).all():
        raise ValueError(
            f"MiniMax K and V scales must be finite positive [2, 128] in {path}"
        )
    return scales.to(device=device)


def calibrate_channel_scales(qkv, slots, q_size, kv_heads, destination: Path) -> None:
    """Offline helper: compute per-channel K/V peaks from a valid BF16 prefill."""
    slots = slots.flatten()[: qkv.shape[0]]
    main = qkv[: slots.numel(), q_size : q_size + 2 * kv_heads * HEAD_DIM].reshape(
        slots.numel(),
        2,
        kv_heads,
        HEAD_DIM,
    )
    valid = slots >= 0
    count = int(valid.sum())
    if count == 0:
        raise ValueError("MiniMax INT8 calibration has no valid main-cache writes")
    peaks = (
        main.float().abs().masked_fill(~valid[:, None, None, None], 0).amax(dim=(0, 2))
    )
    scales = torch.where(peaks > 0, peaks / 127, 1).cpu()
    if not (peaks.isfinite() & (peaks >= 0)).all():
        raise ValueError("MiniMax INT8 calibration observed nonfinite K/V values")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "format": "minimax_m31_kv_int8_channel_v1",
                "valid_tokens": count,
                "k": scales[0].tolist(),
                "v": scales[1].tolist(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(destination)
