# SPDX-License-Identifier: Apache-2.0
"""Compressed-tensors signed INT4 Group128 conversion for ixInfer NN v1 and IxMM."""

import torch


def validate_packed_shape(packed, shape):
    """Validate the checkpoint's logical [N, K] before loading a Linear."""
    if (
        packed.dtype != torch.int32
        or packed.ndim != 2
        or tuple(shape.tolist()) != (packed.size(0), packed.size(1) * 8)
    ):
        raise ValueError("Invalid packed INT4 weight shape or dtype")


def unpack_codes(packed):
    """Decode eight offset-binary nibbles per int32, least significant first."""
    if packed.dtype != torch.int32:
        raise TypeError("Packed INT4 weights require int32")
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    return (((packed.unsqueeze(-1) >> shifts) & 15) - 8).to(torch.int8).flatten(-2)


def pack_nn_v1(packed):
    """Reorder [*, N, K/8] to [*, K, N/2] for ixInfer v1 and IxMM.

    Swapping the middle 16x16 quadrants and pairing columns j and j+16
    implements IxMM's non-panel preswizzle with the same bytes as NN v1.
    """
    *batch, n, words = packed.shape
    k = words * 8
    if n % 32 or k % 128:
        raise ValueError(f"Invalid NN v1 Group128 dimensions {n=}, {k=}")
    codes = unpack_codes(packed)
    tiles = codes.transpose(-1, -2).reshape(-1, k // 32, 2, 16, n // 32, 2, 16)
    tiles = tiles.permute(0, 1, 5, 3, 4, 2, 6)
    return (
        ((tiles[..., 0, :] & 15) | (tiles[..., 1, :] << 4))
        .reshape(*batch, k, n // 2)
        .contiguous()
    )


def group128_scales(scales, n, k):
    """View checkpoint scales in runtime order [..., K/128, N]."""
    if not scales.is_floating_point():
        raise TypeError("Group128 scales must be floating point")
    if k % 128 or scales.shape[-2:] != (n, k // 128):
        raise ValueError(f"Invalid Group128 scales {scales.shape} for {n=}, {k=}")
    return scales.transpose(-1, -2)


def dequantize_group128(packed, scales):
    """BF16 fallback for runtimes without packed INT4 Linear."""
    n, words = packed.shape
    if scales.ndim != 2:
        raise ValueError("Expected two-dimensional Linear scales")
    group128_scales(scales, n, words * 8)
    codes = unpack_codes(packed).unflatten(-1, (-1, 128))
    return (codes.float() * scales.float().unsqueeze(-1)).flatten(-2).bfloat16()
