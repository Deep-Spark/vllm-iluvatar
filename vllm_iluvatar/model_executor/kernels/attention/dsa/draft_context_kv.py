# SPDX-License-Identifier: Apache-2.0
"""Publish normalized DSpark context rows to the draft layers' FP8 SWA caches."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _insert(
    rows,
    caches,
    mappings,
    trigs,
    positions,
    row_strides,
    block_strides,
    pages,
    limits,
    max_pos,
    trig_strides,
    scales,
    COUNT: tl.constexpr,
):
    t = tl.program_id(0)
    layer = tl.program_id(1)
    for i in tl.static_range(COUNT):
        if layer == i:
            slot = tl.load(mappings[i] + t).to(tl.int64)
            pos = tl.load(positions + t).to(tl.int64)
            if (slot >= 0) & (slot < limits[i]) & (pos >= 0) & (pos < max_pos[i]):
                j = tl.arange(0, 256)
                x = tl.load(rows[i] + t.to(tl.int64) * row_strides[i] + 2 * j).to(
                    tl.float32
                )
                y = tl.load(rows[i] + t.to(tl.int64) * row_strides[i] + 2 * j + 1).to(
                    tl.float32
                )
                tail = j >= 224
                cs = trigs[i] + pos * trig_strides[i]
                c = tl.load(cs + j - 224, mask=tail, other=1.0)
                s = tl.load(cs + 32 + j - 224, mask=tail, other=0.0)
                # Match the native path's BF16 rounding between RoPE and E4M3.
                xe = (
                    tl.where(tail, tl.fma(x, c, -y * s), x)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                yo = (
                    tl.where(tail, tl.fma(y, c, x * s), y)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                offset = (slot // pages[i]) * block_strides[i] + (slot % pages[i]) * 512
                dst = caches[i] + offset + 2 * j
                tl.store(
                    dst, tl.minimum(448.0, tl.maximum(-448.0, tl.div_rn(xe, scales[i])))
                )
                tl.store(
                    dst + 1,
                    tl.minimum(448.0, tl.maximum(-448.0, tl.div_rn(yo, scales[i]))),
                )


def supported(kv, cache, slot, pos, trig, scale):
    if kv.ndim != 2:
        return False
    n = kv.shape[0]
    return (
        kv.shape[1] == 512
        and kv.stride(1) == 1
        and kv.dtype == torch.bfloat16
        and kv.is_cuda
        and all(x.device == kv.device for x in (cache, slot, pos, trig))
        and cache.dtype == torch.float8_e4m3fn
        and cache.ndim == 3
        and cache.shape[2] == 512
        and cache.stride(2) == 1
        and cache.stride(1) == 512
        and cache.stride(0) >= cache.shape[1] * 512
        and cache.shape[1] > 0
        and trig.ndim == 2
        and trig.shape[1] == 64
        and trig.dtype == torch.float32
        and trig.stride(1) == 1
        and all(
            x.ndim == 1
            and x.numel() >= n
            and x.is_contiguous()
            and x.dtype in (torch.int32, torch.int64)
            for x in (slot, pos)
        )
        and isinstance(scale, float)
        and math.isfinite(scale)
        and scale > 0
    )


def store_context(layers, positions):
    rows, caches, mappings, trigs, scales = zip(*layers)
    n = rows[0].shape[0]
    if n:
        _insert[(n, len(rows))](
            rows,
            caches,
            mappings,
            trigs,
            positions,
            tuple(x.stride(0) for x in rows),
            tuple(x.stride(0) for x in caches),
            tuple(x.shape[1] for x in caches),
            tuple(x.shape[0] * x.shape[1] for x in caches),
            tuple(x.shape[0] for x in trigs),
            tuple(x.stride(0) for x in trigs),
            scales,
            COUNT=len(rows),
            num_warps=1,
            enable_fp_fusion=False,
        )
