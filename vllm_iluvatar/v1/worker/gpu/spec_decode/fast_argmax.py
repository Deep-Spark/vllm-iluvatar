# SPDX-License-Identifier: Apache-2.0
"""Fast 2-stage Triton vocab argmax for large-vocabulary decoding on ivcore30.

Preserves ``torch.argmax(dim=-1)`` tie-breaking semantics (smallest index wins)
while avoiding slow single-CTA reductions on wide vocabularies (e.g. V=154880).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_STAGE1 = 4096
_MIN_VOCAB_SIZE = 32768
_MAX_STAGE2_BLKS = 4096
_MAX_VOCAB_SIZE = _BLOCK_STAGE1 * _MAX_STAGE2_BLKS
_WARMED_KEYS: set[tuple[int, torch.dtype, int]] = set()


@triton.jit
def _vocab_argmax_stage1_kernel(
    x_ptr,
    scratch_ptr,
    stride_row,
    vocab_size,
    scratch_plane,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    blk_i64 = blk.to(tl.int64)
    blk_base = blk * BLOCK
    # Uniform 64-bit block base + 32-bit local vector offset avoids int32 row*stride
    # overflow (>2^31) without forcing per-lane 64-bit a64 vector loads.
    blk_ptr = x_ptr + row * stride_row.to(tl.int64) + blk_i64 * BLOCK
    local_offs = tl.arange(0, BLOCK)
    rem = vocab_size - blk_base
    mask = local_offs < rem
    # rem >= 1 for every launched block, so lane 0 is always valid with key >= key(-inf);
    # OOB lanes receive -inf and lose ties (smallest index wins), preventing OOB ids.
    x = tl.load(blk_ptr + local_offs, mask=mask, other=-float("inf")).to(tl.float32)
    # Strictly monotonic signed int32 key matching torch.argmax(dim=-1):
    # -inf (-2139095041) < finite < -0.0 == +0.0 (0) < +inf (2139095040) < NaN (2147483647).
    bits = x.to(tl.int32, bitcast=True)
    ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    ordered = tl.where(ordered == -1, 0, ordered)
    key = tl.where(x != x, 0x7FFFFFFF, ordered)
    max_key, local_idx = tl.max(key, axis=0, return_indices=True)
    out_off = row * tl.num_programs(1).to(tl.int64) + blk_i64
    tl.store(scratch_ptr + out_off, max_key)
    tl.store(scratch_ptr + scratch_plane.to(tl.int64) + out_off, blk_base + local_idx)


@triton.jit
def _vocab_argmax_stage2_kernel(
    scratch_ptr,
    out_ptr,
    n_blks,
    scratch_plane,
    BLOCK2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_off = row * n_blks.to(tl.int64)
    offs = tl.arange(0, BLOCK2)
    mask = offs < n_blks
    v = tl.load((scratch_ptr + row_off) + offs, mask=mask, other=-2147483647)
    _, best_b = tl.max(v, axis=0, return_indices=True)
    best_idx = tl.load(
        scratch_ptr + scratch_plane.to(tl.int64) + row_off + best_b.to(tl.int64)
    )
    tl.store(out_ptr + row, best_idx.to(tl.int64))


def can_use_fast_vocab_argmax(logits: torch.Tensor) -> bool:
    return (
        logits.is_cuda
        and logits.ndim == 2
        and logits.shape[0] > 0
        and _MIN_VOCAB_SIZE <= logits.shape[1] <= _MAX_VOCAB_SIZE
        and logits.stride(1) == 1
        and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def fast_vocab_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Drop-in fast replacement for ``logits.argmax(dim=-1)`` on large vocabs."""
    if not can_use_fast_vocab_argmax(logits):
        return logits.argmax(dim=-1)
    bsz, vocab = logits.shape
    n_blks = (vocab + _BLOCK_STAGE1 - 1) // _BLOCK_STAGE1
    block2 = triton.next_power_of_2(n_blks)
    key = (logits.device.index or 0, logits.dtype, block2)
    if key not in _WARMED_KEYS and torch.cuda.is_current_stream_capturing():
        return logits.argmax(dim=-1)
    # 16-element aligned plane keeps Triton's scratch_plane divisibility constant
    # across batch sizes (preventing recompilation during CUDA Graph capture).
    plane = ((bsz * n_blks + 15) // 16) * 16
    scratch = torch.empty((2 * plane,), device=logits.device, dtype=torch.int32)
    out = torch.empty((bsz,), device=logits.device, dtype=torch.int64)
    _vocab_argmax_stage1_kernel[(bsz, n_blks)](
        logits,
        scratch,
        logits.stride(0),
        vocab,
        plane,
        BLOCK=_BLOCK_STAGE1,
        num_warps=8,
    )
    _vocab_argmax_stage2_kernel[(bsz,)](
        scratch,
        out,
        n_blks,
        plane,
        BLOCK2=block2,
        num_warps=2 if block2 <= 128 else 4,
    )
    _WARMED_KEYS.add(key)
    return out


def warmup_fast_vocab_argmax(
    device: torch.device,
    vocab_size: int,
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
) -> None:
    """Pre-compile Triton kernels before CUDA Graph capture."""
    if (
        not _MIN_VOCAB_SIZE <= vocab_size <= _MAX_VOCAB_SIZE
        or not torch.cuda.is_available()
    ):
        return
    for dt in dtypes:
        dummy = torch.empty((1, vocab_size), device=device, dtype=dt)
        dummy.zero_()
        fast_vocab_argmax(dummy)
