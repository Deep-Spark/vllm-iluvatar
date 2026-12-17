# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BI-V150S (ivcore11) candidate Gumbel-max sampling kernel with safe lane keys.

Adapted from community ``vllm/v1/worker/gpu/sample/gumbel.py`` (baseline v0.31.0)
and aligned bit-for-bit with ``dsv41_kernels.ivcore11`` (``gumbel_noise.cuh``).
Always supplies a warp-64 lane-key table so CoreX Triton never scalarizes linear
``tl.arange`` keys into incorrect hashes.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

# Offset salt keeping the draft's Gumbel noise disjoint from the target's.
_DRAFT_NOISE_SALT = tl.constexpr(1 << 30)

# Per-device cached ``[0..63]`` int32 lane-key table (populated outside capture).
_DEFAULT_LANE_KEYS: dict[int, torch.Tensor] = {}


def get_default_lane_keys(device: torch.device | int) -> torch.Tensor:
    """Return a contiguous CUDA int32 ``[0..63]`` lane-key tensor for ``device``."""
    dev = torch.device("cuda", device) if isinstance(device, int) else device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    keys = _DEFAULT_LANE_KEYS.get(idx)
    if keys is None:
        keys = torch.arange(64, dtype=torch.int32, device=dev)
        if not torch.cuda.is_current_stream_capturing():
            _DEFAULT_LANE_KEYS[idx] = keys
    return keys


def release_default_lane_keys() -> None:
    """Release cached default lane-key tensors on worker shutdown."""
    _DEFAULT_LANE_KEYS.clear()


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
def murmur3_hash32(seed, pos, key, domain: tl.constexpr = 0):
    """4-word Murmur3 hash aligned with ``vllm`` ``gumbel.py`` and ``gumbel_noise.cuh``."""
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    key = key.to(tl.uint32)
    # Keep the request-wide prefix scalar until the token key is mixed in.
    h = (seed ^ seed).to(tl.uint32)
    h ^= domain
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, key)
    return _murmur3_fmix32(h ^ 16)


@triton.jit
def murmur3_uniform32(seed, pos, key):
    """Hash ``(seed, pos, key)`` to a full 32-bit midpoint fp32 uniform in ``(0, 1]``."""
    random32 = murmur3_hash32(seed, pos, key, domain=0)
    hi16 = (random32 >> 16).to(tl.int32)
    lo16 = (random32 & 0xFFFF).to(tl.int32)
    return (
        hi16.to(tl.float32) * 1.52587890625e-05
        + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )


@triton.jit
def _uniform64_from_random53(random53):
    # Split 53-bit integer into two signed 32-bit halves so backends without
    # native uint64-to-fp64 conversion preserve full precision.
    high = (random53 >> 26).to(tl.int32).to(tl.float64)
    low = (random53 & 0x3FFFFFF).to(tl.int32).to(tl.float64)
    uniform = high * 7.450580596923828e-09 + (low + 0.5) * 1.1102230246251565e-16
    # Keep the open interval (0, 1) when the largest midpoint rounds to 1.0.
    return tl.where(uniform == 1.0, uniform - 1.1102230246251565e-16, uniform)


@triton.jit
def murmur3_random53(seed, pos, key):
    """Hash ``(seed, pos, key)`` to an unsigned 53-bit integer in ``[0, 2^53)``."""
    lo = murmur3_hash32(seed, pos, key, domain=0).to(tl.uint64)
    hi = murmur3_hash32(seed, pos, key, domain=0x9E3779B9).to(tl.uint64)
    return ((hi << 32) | lo) >> 11


@triton.jit
def murmur3_uniform64(seed, pos, key):
    """Hash ``(seed, pos, key)`` to an open-interval fp64 uniform in ``(0, 1)``."""
    return _uniform64_from_random53(murmur3_random53(seed, pos, key))


@triton.jit
def _log_positive_normal_fp64(value):
    """Range-reduced fp64 ``log(value)`` avoiding broken ivcore11 Triton fp64 ``tl.log``."""
    bits = value.to(tl.uint64, bitcast=True)
    exponent = ((bits >> 52).to(tl.int32) - 1023).to(tl.float64)
    frac_bits = (bits & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000
    frac = frac_bits.to(tl.float64, bitcast=True)
    gt = frac > 1.4142135623730951
    frac = tl.where(gt, frac * 0.5, frac)
    exponent = tl.where(gt, exponent + 1.0, exponent)
    z = (frac - 1.0) / (frac + 1.0)
    zz = z * z
    series = tl.full(value.shape, 1.0 / 23.0, dtype=tl.float64)
    series = 1.0 / 21.0 + zz * series
    series = 1.0 / 19.0 + zz * series
    series = 1.0 / 17.0 + zz * series
    series = 1.0 / 15.0 + zz * series
    series = 1.0 / 13.0 + zz * series
    series = 1.0 / 11.0 + zz * series
    series = 1.0 / 9.0 + zz * series
    series = 1.0 / 7.0 + zz * series
    series = 1.0 / 5.0 + zz * series
    series = 1.0 / 3.0 + zz * series
    series = 1.0 + zz * series
    return exponent * 0.6931471805599453 + 2.0 * z * series


@triton.jit
def _gumbel_noise_fp64(seed, pos, key):
    """Compute finite fp64 Gumbel noise matching ``gumbel_noise.cuh``."""
    bits = murmur3_random53(seed, pos, key)
    # Upper-tail distance for bits >= 3 * 2^51 (u >= 0.75) avoids 1 - u cancellation
    # and stays strictly positive even at bits == 2^53 - 1.
    inv_bits = 0x001FFFFFFFFFFFFF - bits
    tail = _uniform64_from_random53(inv_bits)
    series = tl.full(tail.shape, 1.0 / 16.0, dtype=tl.float64)
    series = 1.0 / 15.0 + tail * series
    series = 1.0 / 14.0 + tail * series
    series = 1.0 / 13.0 + tail * series
    series = 1.0 / 12.0 + tail * series
    series = 1.0 / 11.0 + tail * series
    series = 1.0 / 10.0 + tail * series
    series = 1.0 / 9.0 + tail * series
    series = 1.0 / 8.0 + tail * series
    series = 1.0 / 7.0 + tail * series
    series = 1.0 / 6.0 + tail * series
    series = 1.0 / 5.0 + tail * series
    series = 1.0 / 4.0 + tail * series
    series = 1.0 / 3.0 + tail * series
    series = 1.0 / 2.0 + tail * series
    series = 1.0 + tail * series
    upper_neg_log = tail * series
    lower_neg_log = -_log_positive_normal_fp64(_uniform64_from_random53(bits))
    neg_log = tl.where(bits >= 0x0018000000000000, upper_neg_log, lower_neg_log)
    return -_log_positive_normal_fp64(neg_log)


@triton.jit
def _fp64_to_ordered_int64(value):
    """Map IEEE-754 fp64 to an order-preserving signed int64 key."""
    bits = value.to(tl.int64, bitcast=True)
    return bits ^ ((bits >> 63) & 0x7FFFFFFFFFFFFFFF)


@triton.jit
def _log1p_neg_stable(value):
    """Evaluate ``log(1 - value)`` safely for ``value`` in ``(0, 1]``."""
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial
    # Clamp 1.0 - value away from 0 so rounded u == 1.0 never yields -inf.
    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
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
            gumbel_noise = _gumbel_noise_fp64(seed, pos, keys)
        else:
            u = murmur3_uniform32(seed, pos, keys)
            gumbel_noise = -tl.log(-_log1p_neg_stable(u))
        logits = logits + gumbel_noise

    if USE_FP64:
        # Reduce via order-preserving signed int64 keys so neither Triton nor
        # PyTorch needs CUDA float64 reductions on ivcore11.
        ordered = tl.where(
            mask,
            _fp64_to_ordered_int64(logits),
            tl.full(logits.shape, -0x7FFFFFFFFFFFFFFF, dtype=tl.int64),
        )
        return tl.max(ordered, axis=0, return_indices=True)
    else:
        logits = tl.where(mask, logits, float("-inf"))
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
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [num_tokens, vocab], got {logits.ndim}D")
    num_tokens, vocab_size = logits.shape
    if num_tokens == 0:
        return logits.new_empty((0,), dtype=torch.int64)
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    expanded_idx_mapping = expanded_idx_mapping.contiguous()
    pos = pos.contiguous()
    if logits_cache_col is not None:
        logits_cache_col = logits_cache_col.contiguous()
    if lane_keys is None:
        lane_keys = get_default_lane_keys(logits.device)
    elif (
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
        if logits_cache.ndim != 3 or logits_cache.stride(-1) != 1:
            raise ValueError(
                "logits_cache must be a 3D tensor with contiguous last dimension "
                f"(stride(-1) == 1), got shape={tuple(logits_cache.shape)} "
                f"strides={tuple(logits_cache.stride())}"
            )
        if logits_cache.size(-1) < vocab_size:
            raise ValueError(
                f"draft logits cache vocab dim ({logits_cache.size(-1)}) is narrower "
                f"than the sampled logits ({vocab_size}). Cached logits would be truncated."
            )
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    local_argmax = logits.new_empty(num_tokens, num_blocks, dtype=torch.int64)
    # FP64 path emits order-preserving signed int64 keys so argmax never uses
    # broken CUDA float64 reductions on ivcore11.
    local_max_dtype = torch.int64 if use_fp64 else torch.float32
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
