# SPDX-License-Identifier: Apache-2.0
"""Lossless W4A8 v2 packed-weight layout conversion for loaded MoE experts.

The TN checkpoint stores pairs of INT4 values along K in ``[E, N, K/2]``.
Ixformer's NN kernel stores pairs along N in a swizzled ``[E, K, N/2]``.
Conversion copies the original signed four-bit payloads exactly; it does
not dequantize and requantize the checkpoint weights.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def repack_w4a8_tn_to_nn(
    packed_tn: torch.Tensor,
    *,
    logical_n: int,
    logical_k: int,
    nn_n: int,
    nn_k: int,
) -> torch.Tensor:
    """Return NN weights by permuting the packed TN bytes directly.

    ``packed_tn`` may already contain TN zero-padding. ``logical_n`` and
    ``logical_k`` identify checkpoint payload dimensions; output padding is
    recreated for NN rather than carrying over TN's different alignment.
    The swizzle and 32-element nibble pairing match ixformer's
    ``quant_repack_int4(..., version=2, format="NN")`` exactly.
    """
    if packed_tn.dtype != torch.int8 or packed_tn.ndim != 3:
        raise ValueError("packed_tn must be a [E, N, K/2] torch.int8 tensor")
    if not packed_tn.is_contiguous():
        raise ValueError("packed_tn must be contiguous")
    experts, tn_n, tn_k_half = packed_tn.shape
    tn_k = tn_k_half * 2
    if experts <= 0 or not (0 < logical_n <= tn_n and 0 < logical_k <= tn_k):
        raise ValueError("invalid logical dimensions for packed TN weight")
    if tn_k % 32 or nn_n % 128 or nn_k % 64 or nn_k < 256:
        raise ValueError("packed TN or target NN dimensions violate kernel alignment")
    if logical_n > nn_n or logical_k > nn_k:
        raise ValueError("target NN weight is smaller than logical weight")

    packed_nn = torch.empty(
        (experts, nn_k, nn_n // 2),
        dtype=torch.int8,
        device=packed_tn.device,
    )
    # The NN swizzle exchanges the two tiles' half selectors. As a result,
    # K[j] and K[j+16] stay paired in the same byte, in the same nibble order.
    # Index the output in TN order [E, N//32, N-half, N%16, K//32, K%16].
    nn_tiles = packed_nn.view(experts, nn_k // 32, 2, 16, nn_n // 32, 16)
    dst = nn_tiles.permute(0, 4, 2, 5, 1, 3)
    k_groups = (logical_k + 31) // 32
    dst = dst[..., :k_groups, :]
    src = packed_tn.view(experts, tn_n, tn_k // 32, 16)[:, :logical_n, :k_groups]

    if logical_n != nn_n or logical_k != nn_k:
        packed_nn.zero_()
    n_tiles, tail_rows = divmod(logical_n, 32)
    if n_tiles:
        full = src[:, : n_tiles * 32].unflatten(1, (n_tiles, 2, 16))
        dst[:, :n_tiles].copy_(full)
    if tail_rows:
        for half, rows in enumerate(src[:, n_tiles * 32 :].split(16, dim=1)):
            dst[:, n_tiles, half, : rows.size(1)].copy_(rows)

    # A partial K group can contain a valid low nibble paired with TN padding.
    tail_k = logical_k % 32
    if tail_k:
        last = dst[..., -1, :]
        last[..., max(0, tail_k - 16) : min(16, tail_k)].bitwise_and_(0x0F)
        last[..., min(16, tail_k) :].zero_()
    return packed_nn
