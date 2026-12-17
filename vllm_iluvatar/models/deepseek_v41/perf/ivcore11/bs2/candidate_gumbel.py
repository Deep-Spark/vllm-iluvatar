# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BI-V150S (ivcore11) candidate Gumbel-max sampling kernel with optional lane keys.

Adapted from community ``vllm/v1/worker/gpu/sample/gumbel.py`` (baseline v0.31.0)
to accept an optional pre-computed 64-lane key permutation tensor for deterministic
warp-64 lane-aligned Gumbel sampling in DSpark.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

# Offset salt keeping the draft's Gumbel noise disjoint from the target's.
_DRAFT_NOISE_SALT = tl.constexpr(1 << 30)


@triton.jit
def _murmur3_rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _murmur3_rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _murmur3_rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _murmur3_fmix32(h):
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    return h


@triton.jit
def _murmur3_hash(seed, pos, key, stream: tl.constexpr):
    seed_u64 = seed.to(tl.uint64)
    pos_u64 = pos.to(tl.uint64)
    h = tl.full([1], stream, dtype=tl.uint32)
    h = _murmur3_mix(h, seed_u64.to(tl.uint32))
    h = _murmur3_mix(h, (seed_u64 >> 32).to(tl.uint32))
    h = _murmur3_mix(h, pos_u64.to(tl.uint32))
    h = _murmur3_mix(h, (pos_u64 >> 32).to(tl.uint32))
    h = _murmur3_mix(h, key.to(tl.uint32))
    h ^= 20
    return _murmur3_fmix32(h)


@triton.jit
def murmur3_uniform32(seed, pos, key):
    """Hash ``(seed, pos, key)`` to a uniform fp32 in ``(0, 1]``."""
    bits = _murmur3_hash(seed, pos, key, stream=0x9E3779B9)
    return ((bits >> 8) + 1).to(tl.float32) * (1.0 / (1 << 24))


@triton.jit
def murmur3_uniform64(seed, pos, key):
    """Hash ``(seed, pos, key)`` to a uniform fp64 in ``(0, 1)``."""
    lo = _murmur3_hash(seed, pos, key, stream=0x9E3779B9)
    hi = _murmur3_hash(seed, pos, key, stream=0x85EBCA6B)
    u53 = (hi.to(tl.uint64) >> 11) | ((lo.to(tl.uint64) & 0x7FFFFFFF) << 21)
    return (u53.to(tl.float64) + 0.5) * (1.0 / (1 << 53))


@triton.jit
def _log1p_neg_stable(value):
    """Evaluate ``log(1 - value)`` for ``value`` in ``(0, 1)``."""
    series = -(value + value * value * (0.5 + value * (1.0 / 3.0 + value * 0.25)))
    direct = tl.log(1.0 - value)
    return tl.where(value < 0.25, series, direct)


@triton.jit
def gumbel_noised_argmax(
    logits,
    keys,
    mask,
    seed,
    pos,
    temp,
    IS_DRAFTING: tl.constexpr,
    USE_FP64: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr = True,
):
    if temp != 0.0 and APPLY_TEMPERATURE:
        logits = logits / temp

    if USE_FP64:
        logits = logits.to(tl.float64)
    if temp != 0.0:
        if IS_DRAFTING:
            pos = pos + _DRAFT_NOISE_SALT
        if USE_FP64:
            u = murmur3_uniform64(seed, pos, keys)
            gumbel_noise = -tl.log(-tl.log(u))
        else:
            u = murmur3_uniform32(seed, pos, keys)
            gumbel_noise = -tl.log(-_log1p_neg_stable(u))
        logits = tl.where(mask, logits + gumbel_noise, float("-inf"))

    return tl.max(logits, axis=0, return_indices=True)


@triton.jit
def gumbel_block_argmax(
    logits,
    block,
    mask,
    token_idx,
    expanded_idx_mapping_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    vocab_size,
    IS_DRAFTING: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    USE_FP64: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr = False,
    lane_keys_ptr=None,
):
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    safe_req = tl.where(is_valid_req, req_state_idx, 0)
    temp = tl.load(temp_ptr + safe_req, mask=is_valid_req, other=0.0).to(tl.float32)
    if logits_cache_ptr is not None:
        if PER_TOKEN_COL:
            col = tl.load(logits_cache_col_ptr + token_idx)
        else:
            col = tl.load(logits_cache_col_ptr)
        tl.store(
            logits_cache_ptr
            + safe_req * logits_cache_stride_0
            + col * logits_cache_stride_1
            + block,
            logits,
            mask=mask & is_valid_req,
        )

    seed = tl.load(seeds_ptr + safe_req, mask=is_valid_req, other=0)
    pos = tl.load(pos_ptr + token_idx)
    keys = (
        block
        if lane_keys_ptr is None
        else (block & -64) + tl.load(lane_keys_ptr + (block & 63))
    )
    return gumbel_noised_argmax(
        logits,
        keys,
        mask,
        seed,
        pos,
        temp,
        IS_DRAFTING=IS_DRAFTING,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=APPLY_TEMPERATURE,
    )


@triton.jit
def _gumbel_sample_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    IS_DRAFTING: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    USE_FP64: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr,
    lane_keys_ptr=None,
):
    token_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(
        logits_ptr + token_idx * logits_stride + block,
        mask=mask,
        other=float("-inf"),
    )
    logits = logits.to(tl.float32)

    value, idx = gumbel_block_argmax(
        logits,
        block,
        mask,
        token_idx,
        expanded_idx_mapping_ptr,
        temp_ptr,
        seeds_ptr,
        pos_ptr,
        logits_cache_ptr,
        logits_cache_stride_0,
        logits_cache_stride_1,
        logits_cache_col_ptr,
        vocab_size,
        IS_DRAFTING=IS_DRAFTING,
        APPLY_TEMPERATURE=APPLY_TEMPERATURE,
        USE_FP64=USE_FP64,
        PER_TOKEN_COL=PER_TOKEN_COL,
        lane_keys_ptr=lane_keys_ptr,
    )
    token_id = block_idx * BLOCK_SIZE + idx
    tl.store(local_argmax_ptr + token_idx * local_argmax_stride + block_idx, token_id)
    tl.store(local_max_ptr + token_idx * local_max_stride + block_idx, value)


def gumbel_sample(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool,
    is_drafting: bool,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
    lane_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens, vocab_size = logits.shape
    if num_tokens == 0:
        return logits.new_empty((0,), dtype=torch.int64)
    expanded_idx_mapping = expanded_idx_mapping.contiguous()
    pos = pos.contiguous()
    if logits_cache_col is not None:
        logits_cache_col = logits_cache_col.contiguous()
    if lane_keys is not None and (
        not isinstance(lane_keys, torch.Tensor)
        or lane_keys.ndim != 1
        or lane_keys.numel() < 64
        or lane_keys.dtype != torch.int32
        or not lane_keys.is_cuda
        or lane_keys.device != logits.device
        or not lane_keys.is_contiguous()
    ):
        raise ValueError(
            "lane_keys must be a contiguous CUDA int32 tensor with >= 64 elements "
            "on the same device as logits"
        )
    if logits_cache is not None:
        assert logits_cache.size(-1) >= vocab_size, (
            f"draft logits cache vocab dim ({logits_cache.size(-1)}) is narrower "
            f"than the sampled logits ({vocab_size}). Cached logits would be truncated."
        )
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    local_argmax = logits.new_empty(num_tokens, num_blocks, dtype=torch.int64)
    local_max_dtype = torch.float64 if use_fp64 else torch.float32
    local_max = logits.new_empty(num_tokens, num_blocks, dtype=local_max_dtype)
    per_token_col = logits_cache_col is not None and logits_cache_col.dim() > 0
    _gumbel_sample_kernel[(num_tokens, num_blocks)](
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        logits_cache,
        logits_cache.stride(0) if logits_cache is not None else 0,
        logits_cache.stride(1) if logits_cache is not None else 0,
        logits_cache_col,
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        seed,
        pos,
        temperature,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
        IS_DRAFTING=is_drafting,
        APPLY_TEMPERATURE=apply_temperature,
        USE_FP64=use_fp64,
        PER_TOKEN_COL=per_token_col,
        lane_keys_ptr=lane_keys,
    )
    max_block_idx = local_max.argmax(dim=-1, keepdim=True)
    return local_argmax.gather(dim=-1, index=max_block_idx).view(-1)
