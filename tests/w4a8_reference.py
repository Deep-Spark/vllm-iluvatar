# SPDX-License-Identifier: Apache-2.0
"""Independent PyTorch reference for the INT4 checkpoint layout."""

import torch


def pack_reference(raw: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "NN":
        experts, n, k = raw.shape
        raw = (
            raw.transpose(-2, -1)
            .contiguous()
            .view(experts, k // 32, 2, 16, n // 32, 2, 16)
            .permute(0, 1, 5, 3, 4, 2, 6)
            .contiguous()
            .view(experts, k, n)
        )
    *lead, columns = raw.shape
    pairs = raw.view(*lead, columns // 32, 32)
    return (
        ((pairs[..., :16] & 0x0F) | (pairs[..., 16:] << 4))
        .reshape(*lead, columns // 2)
        .contiguous()
    )
