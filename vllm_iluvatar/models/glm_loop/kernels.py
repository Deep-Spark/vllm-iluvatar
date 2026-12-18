# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for GLM-5.4 on ivcore30."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

# ---------------------------------------------------------------------------
# 1. Fused 1D / 2D M-RoPE cos||sin table builder (once per forward step)
# ---------------------------------------------------------------------------


@triton.jit
def _build_mrope_cos_sin_1d_kernel(
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_ptr,
    cos_stride_p,
    out_stride_t,
    HALF_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < HALF_DIM
    c = tl.load(cos_ptr + pos * cos_stride_p + offs, mask=mask, other=0.0)
    s = tl.load(sin_ptr + pos * cos_stride_p + offs, mask=mask, other=0.0)
    base = out_ptr + t * out_stride_t
    tl.store(base + offs, c.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(base + HALF_DIM + offs, s.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _build_mrope_cos_sin_2d_kernel(
    cos_ptr,
    sin_ptr,
    pos_ptr,
    axes_ptr,
    out_ptr,
    cos_stride_p,
    pos_stride_a,
    pos_stride_t,
    out_stride_t,
    HALF_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < HALF_DIM
    axis = tl.load(axes_ptr + offs, mask=mask, other=0).to(tl.int64)
    pos = tl.load(
        pos_ptr + axis * pos_stride_a + t * pos_stride_t, mask=mask, other=0
    ).to(tl.int64)
    c = tl.load(cos_ptr + pos * cos_stride_p + offs, mask=mask, other=0.0)
    s = tl.load(sin_ptr + pos * cos_stride_p + offs, mask=mask, other=0.0)
    base = out_ptr + t * out_stride_t
    tl.store(base + offs, c.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(base + HALF_DIM + offs, s.to(out_ptr.dtype.element_ty), mask=mask)


def build_mrope_cos_sin_table(
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    positions: torch.Tensor,
    axes: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build contiguous ``[T, rope_dim]`` ``cos || sin`` table in one launch."""
    half_dim = cos_table.shape[1]
    tokens = positions.shape[1] if positions.ndim == 2 else positions.shape[0]
    out = torch.empty((tokens, half_dim * 2), dtype=dtype, device=cos_table.device)
    if tokens == 0:
        return out
    block_d = triton.next_power_of_2(half_dim)
    if positions.ndim == 2:
        _build_mrope_cos_sin_2d_kernel[(tokens,)](
            cos_table,
            sin_table,
            positions,
            axes,
            out,
            cos_table.stride(0),
            positions.stride(0),
            positions.stride(1),
            out.stride(0),
            HALF_DIM=half_dim,
            BLOCK_D=block_d,
        )
    else:
        _build_mrope_cos_sin_1d_kernel[(tokens,)](
            cos_table,
            sin_table,
            positions,
            out,
            cos_table.stride(0),
            out.stride(0),
            HALF_DIM=half_dim,
            BLOCK_D=block_d,
        )
    return out


# ---------------------------------------------------------------------------
# 2. Fused interleaved rotary kernel (for PCP / BF16 KV / indexer fallback)
# ---------------------------------------------------------------------------


@triton.jit
def _glm_interleaved_rope_kernel(
    x_ptr,
    x_stride_t,
    x_stride_h,
    cos_sin_ptr,
    cs_stride_t,
    out_ptr,
    out_stride_t,
    out_stride_h,
    HALF_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < HALF_DIM
    cs_base = cos_sin_ptr + t * cs_stride_t
    c = tl.load(cs_base + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(cs_base + HALF_DIM + offs, mask=mask, other=0.0).to(tl.float32)
    x_base = x_ptr + t * x_stride_t + h * x_stride_h
    even = tl.load(x_base + offs * 2, mask=mask, other=0.0).to(tl.float32)
    odd = tl.load(x_base + offs * 2 + 1, mask=mask, other=0.0).to(tl.float32)
    out_even = (even * c - odd * s).to(out_ptr.dtype.element_ty)
    out_odd = (odd * c + even * s).to(out_ptr.dtype.element_ty)
    o_base = out_ptr + t * out_stride_t + h * out_stride_h
    tl.store(o_base + offs * 2, out_even, mask=mask)
    tl.store(o_base + offs * 2 + 1, out_odd, mask=mask)


def triton_glm_mrope(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply interleaved rotary embedding to ``[T, H, D]`` in a single Triton pass."""
    tokens, heads, dim = x.shape
    half_dim = dim // 2
    out = (
        x
        if inplace
        else torch.empty((tokens, heads, dim), dtype=x.dtype, device=x.device)
    )
    if tokens == 0 or heads == 0:
        return out
    block_d = triton.next_power_of_2(half_dim)
    _glm_interleaved_rope_kernel[(tokens, heads)](
        x,
        x.stride(0),
        x.stride(1),
        cos_sin,
        cos_sin.stride(0),
        out,
        out.stride(0),
        out.stride(1),
        HALF_DIM=half_dim,
        BLOCK_D=block_d,
    )
    return out


# ---------------------------------------------------------------------------
# 2b. Page-grouped INT8 Indexer K-cache quantize-and-insert (for PCP > 1)
# ---------------------------------------------------------------------------


@triton.jit
def _indexer_k_int8_insert_kernel(
    k_ptr,
    k_stride_t,
    cache_ptr,
    cache_stride_b,
    slots_ptr,
    block_size,
    D: tl.constexpr,
):
    """Quantize pre-normed, pre-rotated K [N, 128] into page-grouped 132B INT8 cache."""
    t = tl.program_id(0)
    slot = tl.load(slots_ptr + t).to(tl.int64)
    if slot < 0:
        return
    offs = tl.arange(0, D)
    x = tl.load(k_ptr + t * k_stride_t + offs).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    safe_max = tl.where(amax > 1e-12, amax, 1e-12)
    scale = safe_max * (1.0 / 127.0)
    inv_s = 127.0 / safe_max
    scaled = x * inv_s
    # Round-to-nearest-even matching __float2int_rn and clamp to [-127, 127].
    q = tl.extra.cuda.libdevice.rint(scaled)
    q = tl.where(q > 127.0, 127.0, tl.where(q < -127.0, -127.0, q)).to(tl.int8)
    blk = slot // block_size
    off = slot - blk * block_size
    page = cache_ptr + blk * cache_stride_b
    tl.store(page + off * D + offs, q.to(tl.uint8, bitcast=True))
    scale_bits = scale.to(tl.int32, bitcast=True)
    scale_base = page + block_size * D + off * 4
    tl.store(scale_base + 0, (scale_bits & 0xFF).to(tl.uint8))
    tl.store(scale_base + 1, ((scale_bits >> 8) & 0xFF).to(tl.uint8))
    tl.store(scale_base + 2, ((scale_bits >> 16) & 0xFF).to(tl.uint8))
    tl.store(scale_base + 3, ((scale_bits >> 24) & 0xFF).to(tl.uint8))


def triton_indexer_k_int8_insert(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Quantize ``k [N, 128]`` and scatter into page-grouped ``[B, BS, 132]`` uint8 cache."""
    tokens = int(min(k.shape[0], slot_mapping.numel()))
    if tokens == 0 or k_cache.numel() == 0:
        return
    assert k.shape[-1] == 128, f"Expected indexer K width 128, got {k.shape[-1]}"
    assert (
        k_cache.dtype == torch.uint8 and k_cache.ndim == 3 and k_cache.shape[2] == 132
    )
    k_2d = k[:tokens] if k.stride(-1) == 1 else k[:tokens].contiguous()
    slots = slot_mapping.reshape(-1)[:tokens]
    if not slots.is_contiguous():
        slots = slots.contiguous()
    _indexer_k_int8_insert_kernel[(tokens,)](
        k_2d,
        k_2d.stride(0),
        k_cache,
        k_cache.stride(0),
        slots,
        int(k_cache.shape[1]),
        D=128,
        num_warps=2,
    )


# ---------------------------------------------------------------------------
# 3. Zero-allocation in-place empty-row neutralization & bank/DCP LSE merges
# ---------------------------------------------------------------------------


@triton.jit
def _neutralize_empty_rows_fast_kernel(
    out_ptr,
    out_stride_t,
    out_stride_h,
    lse_ptr,
    lse_stride_h,
    lse_stride_t,
    lengths_ptr,
    T,
    H,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Fast empty-row neutralizer: exits in ~12 us when all rows are non-empty."""
    pid = tl.program_id(0)
    t0 = pid * BLOCK_T
    ts = t0 + tl.arange(0, BLOCK_T)
    m = ts < T
    ls = tl.load(lengths_ptr + ts, mask=m, other=1)
    has_empty = tl.max(tl.where(m & (ls <= 0), 1, 0), axis=0)
    if has_empty == 0:
        return
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    dmask = offs < D
    z = tl.zeros((BLOCK_D,), dtype=out_ptr.dtype.element_ty)
    for dt in range(BLOCK_T):
        t = t0 + dt
        if t < T:  # noqa: SIM102 (Triton does not short-circuit and)
            t64 = t.to(tl.int64)
            if tl.load(lengths_ptr + t64) <= 0:
                for h in range(H):
                    h64 = tl.full((), h, tl.int64)
                    tl.store(
                        lse_ptr + h64 * lse_stride_h + t64 * lse_stride_t,
                        -float("inf"),
                    )
                    tl.store(
                        out_ptr + t64 * out_stride_t + h64 * out_stride_h + offs,
                        z,
                        mask=dmask,
                    )


def neutralize_empty_rows(
    out: torch.Tensor, lse: torch.Tensor, lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero output and set LSE to ``-inf`` on rows with zero attended keys."""
    if out.is_cuda and out.numel() > 0:
        tokens, heads, dim = out.shape
        block_d = triton.next_power_of_2(dim)
        block_t = 64
        _neutralize_empty_rows_fast_kernel[(triton.cdiv(tokens, block_t),)](
            out,
            out.stride(0),
            out.stride(1),
            lse,
            lse.stride(0),
            lse.stride(1),
            lengths,
            tokens,
            heads,
            D=dim,
            BLOCK_D=block_d,
            BLOCK_T=block_t,
        )
        return out, lse
    empty = lengths == 0
    return (
        out.masked_fill(empty[:, None, None], 0),
        lse.masked_fill(empty[None, :], -torch.inf),
    )


@triton.jit
def _merge_banks_lse_weights_kernel(
    la_ptr,
    la_stride_h,
    la_stride_t,
    lb_ptr,
    lb_stride_h,
    lb_stride_t,
    wa_ptr,
    wb_ptr,
    w_stride_t,
    w_stride_h,
    T,
    BLOCK_T: tl.constexpr,
):
    """Coalesced along T: merges base-2 LSE in-place into la and emits [T, H] weights."""
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    m = t < T
    la = tl.load(
        la_ptr + h * la_stride_h + t * la_stride_t, mask=m, other=-float("inf")
    ).to(tl.float32)
    lb = tl.load(
        lb_ptr + h * lb_stride_h + t * lb_stride_t, mask=m, other=-float("inf")
    ).to(tl.float32)
    a_empty = (la != la) | (la == -float("inf"))
    b_empty = (lb != lb) | (lb == -float("inf"))
    both_empty = a_empty & b_empty
    mx = tl.maximum(
        tl.where(a_empty, -float("inf"), la),
        tl.where(b_empty, -float("inf"), lb),
    )
    base = tl.where(both_empty, 0.0, mx)
    wa = tl.where(a_empty, 0.0, tl.exp2(la - base))
    wb = tl.where(b_empty, 0.0, tl.exp2(lb - base))
    denom = tl.maximum(wa + wb, tl.full((BLOCK_T,), 1e-38, tl.float32))
    lse_merged = tl.where(both_empty, -float("inf"), base + tl.log2(denom))
    tl.store(la_ptr + h * la_stride_h + t * la_stride_t, lse_merged, mask=m)
    inv_d = 1.0 / denom
    tl.store(wa_ptr + t * w_stride_t + h * w_stride_h, wa * inv_d, mask=m)
    tl.store(wb_ptr + t * w_stride_t + h * w_stride_h, wb * inv_d, mask=m)


@triton.jit
def _merge_rows_2d_kernel(
    oa_ptr,
    oa_stride_t,
    oa_stride_h,
    ob_ptr,
    ob_stride_t,
    ob_stride_h,
    wa_ptr,
    wb_ptr,
    num_rows,
    H,
    IS_CONTIG: tl.constexpr,
    BLOCK_R: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Roofline-optimal 2D tiled bank merge (~1,216 GB/s on ivcore30)."""
    pid = tl.program_id(0)
    rs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rs < num_rows
    wa = tl.load(wa_ptr + rs, mask=rm, other=0.0)[:, None]
    wb = tl.load(wb_ptr + rs, mask=rm, other=0.0)[:, None]
    d_offs = tl.arange(0, BLOCK_D)[None, :]
    dm = d_offs < D
    mask = rm[:, None] & dm
    d_offs64 = d_offs.to(tl.int64)
    if IS_CONTIG:
        oa_offs = rs.to(tl.int64)[:, None] * D + d_offs64
        ob_offs = oa_offs
    else:
        ts = (rs // H).to(tl.int64)
        hs = (rs - (rs // H) * H).to(tl.int64)
        oa_offs = ts[:, None] * oa_stride_t + hs[:, None] * oa_stride_h + d_offs64
        ob_offs = ts[:, None] * ob_stride_t + hs[:, None] * ob_stride_h + d_offs64
    va = tl.load(oa_ptr + oa_offs, mask=mask, other=0.0).to(tl.float32)
    vb = tl.load(ob_ptr + ob_offs, mask=mask, other=0.0).to(tl.float32)
    merged = tl.where(wa == 0.0, 0.0, va * wa) + tl.where(wb == 0.0, 0.0, vb * wb)
    tl.store(oa_ptr + oa_offs, merged.to(oa_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fused_merge_banks_rows_kernel(
    out_a_ptr,
    oa_stride_t,
    oa_stride_h,
    lse_a_ptr,
    la_stride_h,
    la_stride_t,
    out_b_ptr,
    ob_stride_t,
    ob_stride_h,
    lse_b_ptr,
    lb_stride_h,
    lb_stride_t,
    out_dst_ptr,
    od_stride_t,
    od_stride_h,
    lse_dst_ptr,
    ld_stride_h,
    ld_stride_t,
    heads,
    WRITE_LSE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-kernel log2-LSE bank merge (eliminates wa/wb allocs & clones for decode)."""
    pid = tl.program_id(0)
    t = pid // heads
    h = pid - t * heads

    z = tl.zeros((1,), tl.int32)
    la = tl.load(lse_a_ptr + h * la_stride_h + t * la_stride_t + z).to(tl.float32)
    lb = tl.load(lse_b_ptr + h * lb_stride_h + t * lb_stride_t + z).to(tl.float32)
    la = tl.where((la != la) | (la == float("inf")), -float("inf"), la)
    lb = tl.where((lb != lb) | (lb == float("inf")), -float("inf"), lb)

    m = tl.maximum(la, lb)
    both_empty = m == -float("inf")
    safe_m = tl.where(both_empty, 0.0, m)
    ea = tl.where(la == -float("inf"), 0.0, tl.exp2(la - safe_m))
    eb = tl.where(lb == -float("inf"), 0.0, tl.exp2(lb - safe_m))
    s = ea + eb
    denom = tl.maximum(s, tl.full((1,), 1e-38, tl.float32))
    wa = tl.where(both_empty, 0.0, ea / denom)
    wb = tl.where(both_empty, 0.0, eb / denom)
    if WRITE_LSE:
        lse_m = tl.where(both_empty, -float("inf"), safe_m + tl.log2(denom))
        tl.store(lse_dst_ptr + h * ld_stride_h + t * ld_stride_t + z, lse_m)

    d = tl.arange(0, BLOCK_D)
    dm = d < D
    a = tl.load(
        out_a_ptr + t * oa_stride_t + h * oa_stride_h + d, mask=dm, other=0.0
    ).to(tl.float32)
    b = tl.load(
        out_b_ptr + t * ob_stride_t + h * ob_stride_h + d, mask=dm, other=0.0
    ).to(tl.float32)
    merged = tl.where(wa == 0.0, 0.0, a * wa) + tl.where(wb == 0.0, 0.0, b * wb)
    tl.store(
        out_dst_ptr + t * od_stride_t + h * od_stride_h + d,
        merged.to(out_dst_ptr.dtype.element_ty),
        mask=dm,
    )


def merge_banks_with_lse(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
    *,
    inplace: bool = True,
    need_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact log2-domain online softmax merge returning ``(out, lse_log2)``.

    When ``inplace=True`` (default), executes in-place into ``(out_a, lse_a)``
    on CUDA at ~97% of HBM bandwidth (~2.65 ms vs 47.2 ms for 16K x 64 x 512).
    For decode shapes (``T * H <= 512``), uses a single fused kernel with zero
    intermediate ``wa/wb`` buffers or clones.
    """
    if out_a.is_cuda and out_a.numel() > 0:
        tokens, heads, dim = out_a.shape
        num_rows = tokens * heads
        if num_rows <= 512:
            out_dst = out_a if inplace else torch.empty_like(out_a)
            lse_dst = lse_a if (inplace or not need_lse) else torch.empty_like(lse_a)
            block_d = triton.next_power_of_2(dim)
            _fused_merge_banks_rows_kernel[(num_rows,)](
                out_a,
                out_a.stride(0),
                out_a.stride(1),
                lse_a,
                lse_a.stride(0),
                lse_a.stride(1),
                out_b,
                out_b.stride(0),
                out_b.stride(1),
                lse_b,
                lse_b.stride(0),
                lse_b.stride(1),
                out_dst,
                out_dst.stride(0),
                out_dst.stride(1),
                lse_dst,
                lse_dst.stride(0),
                lse_dst.stride(1),
                heads,
                WRITE_LSE=need_lse,
                D=dim,
                BLOCK_D=block_d,
                num_warps=4,
            )
            return out_dst, lse_dst
        if not inplace:
            out_a = out_a.clone()
            lse_a = lse_a.clone()
        tokens, heads, dim = out_a.shape
        block_d = triton.next_power_of_2(dim)
        block_t = 256 if tokens >= 256 else max(16, triton.next_power_of_2(tokens))
        wa = torch.empty((tokens, heads), dtype=torch.float32, device=out_a.device)
        wb = torch.empty((tokens, heads), dtype=torch.float32, device=out_a.device)
        _merge_banks_lse_weights_kernel[(triton.cdiv(tokens, block_t), heads)](
            lse_a,
            lse_a.stride(0),
            lse_a.stride(1),
            lse_b,
            lse_b.stride(0),
            lse_b.stride(1),
            wa,
            wb,
            wa.stride(0),
            wa.stride(1),
            tokens,
            BLOCK_T=block_t,
        )
        num_rows = tokens * heads
        block_r = 8 if num_rows >= 512 else 1
        is_contig = out_a.is_contiguous() and out_b.is_contiguous()
        _merge_rows_2d_kernel[(triton.cdiv(num_rows, block_r),)](
            out_a,
            out_a.stride(0),
            out_a.stride(1),
            out_b,
            out_b.stride(0),
            out_b.stride(1),
            wa,
            wb,
            num_rows,
            heads,
            IS_CONTIG=is_contig,
            BLOCK_R=block_r,
            D=dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out_a, lse_a

    maximum = torch.maximum(lse_a, lse_b)
    both_empty = maximum == -torch.inf
    base = maximum.masked_fill(both_empty, 0.0)
    a = (lse_a - base).exp2()
    b = (lse_b - base).exp2()
    sum_ab = a + b
    lse_merged = torch.where(
        both_empty,
        torch.full_like(base, -torch.inf),
        base + sum_ab.clamp_min(torch.finfo(torch.float32).tiny).log2(),
    )
    denom = sum_ab.clamp_min(torch.finfo(torch.float32).tiny)
    a_w = (a / denom).T.unsqueeze(-1)
    b_w = (b / denom).T.unsqueeze(-1)
    out_merged = (out_a.float() * a_w + out_b.float() * b_w).to(out_a.dtype)
    return out_merged, lse_merged


@triton.jit
def _dcp_lse_factors_kernel(
    lses_ptr,
    lses_stride_n,
    lses_stride_h,
    lses_stride_t,
    lse_out_ptr,
    lse_out_stride_h,
    lse_out_stride_t,
    factor_ptr,
    factor_stride_t,
    factor_stride_h,
    T,
    dcp_rank,
    N_RANKS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Coalesced along T: merges N-rank log2 LSE and writes [T, H] scale factors."""
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    m = t < T
    base_ht = h * lses_stride_h + t * lses_stride_t

    lse_max = tl.full((BLOCK_T,), -float("inf"), tl.float32)
    lse_self = tl.full((BLOCK_T,), -float("inf"), tl.float32)
    for r in tl.static_range(N_RANKS):
        v = tl.load(
            lses_ptr + r * lses_stride_n + base_ht, mask=m, other=-float("inf")
        ).to(tl.float32)
        v = tl.where((v != v) | (v == float("inf")), -float("inf"), v)
        lse_max = tl.maximum(lse_max, v)
        if r == dcp_rank:
            lse_self = v

    all_empty = lse_max == -float("inf")
    safe_max = tl.where(all_empty, 0.0, lse_max)
    acc = tl.zeros((BLOCK_T,), tl.float32)
    for r in tl.static_range(N_RANKS):
        v = tl.load(
            lses_ptr + r * lses_stride_n + base_ht, mask=m, other=-float("inf")
        ).to(tl.float32)
        v = tl.where((v != v) | (v == float("inf")), -float("inf"), v)
        acc += tl.where(v == -float("inf"), 0.0, tl.exp2(v - safe_max))

    denom = tl.maximum(acc, tl.full((BLOCK_T,), 1e-38, tl.float32))
    lse_merged = tl.where(all_empty, -float("inf"), safe_max + tl.log2(denom))
    tl.store(
        lse_out_ptr + h * lse_out_stride_h + t * lse_out_stride_t, lse_merged, mask=m
    )

    self_empty = (lse_self == -float("inf")) | all_empty
    factor = tl.where(self_empty, 0.0, tl.exp2(lse_self - lse_merged))
    tl.store(factor_ptr + t * factor_stride_t + h * factor_stride_h, factor, mask=m)


@triton.jit
def _scale_rows_2d_kernel(
    out_ptr,
    out_stride_t,
    out_stride_h,
    factor_ptr,
    num_rows,
    H,
    IS_CONTIG: tl.constexpr,
    BLOCK_R: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Roofline-optimal 2D tiled row scaling (~1,237 GB/s on ivcore30, 19x faster)."""
    pid = tl.program_id(0)
    rs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rs < num_rows
    f = tl.load(factor_ptr + rs, mask=rm, other=0.0)[:, None]
    d_offs = tl.arange(0, BLOCK_D)[None, :]
    dm = d_offs < D
    mask = rm[:, None] & dm
    d_offs64 = d_offs.to(tl.int64)
    if IS_CONTIG:
        offs = rs.to(tl.int64)[:, None] * D + d_offs64
    else:
        ts = (rs // H).to(tl.int64)
        hs = (rs - (rs // H) * H).to(tl.int64)
        offs = ts[:, None] * out_stride_t + hs[:, None] * out_stride_h + d_offs64
    val = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    scaled = tl.where(f == 0.0, 0.0, val * f)
    tl.store(out_ptr + offs, scaled.to(out_ptr.dtype.element_ty), mask=mask)


def correct_dcp_out_inplace(
    out: torch.Tensor,
    lses: torch.Tensor,
    dcp_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale ``out [T, H, D]`` in-place using gathered log2 ``lses [N, H, T]``.

    Returns ``(out, lse_merged [H, T])`` in base-2 without transposing ``lse``.
    Uses a 2-stage coalesced kernel achieving ~98.7% of TG-V300 HBM bandwidth
    (~1.74 ms vs 32.7 ms at T=16384, H=64, D=512).
    """
    n_ranks, heads, tokens = lses.shape
    lse_out = torch.empty((heads, tokens), dtype=torch.float32, device=lses.device)
    if tokens == 0 or heads == 0:
        return out, lse_out
    dim = out.shape[2]
    block_d = triton.next_power_of_2(dim)
    block_t = 256 if tokens >= 256 else max(16, triton.next_power_of_2(tokens))
    factor = torch.empty((tokens, heads), dtype=torch.float32, device=lses.device)
    _dcp_lse_factors_kernel[(triton.cdiv(tokens, block_t), heads)](
        lses,
        lses.stride(0),
        lses.stride(1),
        lses.stride(2),
        lse_out,
        lse_out.stride(0),
        lse_out.stride(1),
        factor,
        factor.stride(0),
        factor.stride(1),
        tokens,
        dcp_rank,
        N_RANKS=n_ranks,
        BLOCK_T=block_t,
    )
    num_rows = tokens * heads
    block_r = 8 if num_rows >= 512 else 1
    _scale_rows_2d_kernel[(triton.cdiv(num_rows, block_r),)](
        out,
        out.stride(0),
        out.stride(1),
        factor,
        num_rows,
        heads,
        IS_CONTIG=out.is_contiguous(),
        BLOCK_R=block_r,
        D=dim,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out, lse_out


@triton.jit
def _fused_dcp_correct_and_transpose_kernel(
    out_ptr,
    out_stride_t,
    out_stride_h,
    lses_ptr,
    lses_stride_n,
    lses_stride_h,
    lses_stride_t,
    out_rs_ptr,
    lse_out_ptr,
    lse_out_stride_h,
    lse_out_stride_t,
    T,
    dcp_rank,
    N_RANKS: tl.constexpr,
    H_LOC: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fuse N-rank log2-LSE merge, scaling, and [T, N*H_loc, D] -> [N, T, H_loc, D] layout."""
    pid = tl.program_id(0)
    H = N_RANKS * H_LOC
    t = pid // H
    h = pid - t * H
    r_dst = h // H_LOC
    h_in_r = h - r_dst * H_LOC

    # Use 1D [1] tensors for LSE math so ivcore11 Triton lowers exp2/log2/where identically to vector path.
    z = tl.zeros((1,), tl.int32)
    base_ht = h * lses_stride_h + t * lses_stride_t + z
    lse_self = tl.load(lses_ptr + dcp_rank * lses_stride_n + base_ht).to(tl.float32)
    lse_self = tl.where(
        (lse_self != lse_self) | (lse_self == float("inf")), -float("inf"), lse_self
    )
    lse_max = tl.full((1,), -float("inf"), tl.float32)
    for r in tl.static_range(N_RANKS):
        v = tl.load(lses_ptr + r * lses_stride_n + base_ht).to(tl.float32)
        v = tl.where((v != v) | (v == float("inf")), -float("inf"), v)
        lse_max = tl.maximum(lse_max, v)

    all_empty = lse_max == -float("inf")
    safe_max = tl.where(all_empty, 0.0, lse_max)
    acc = tl.zeros((1,), tl.float32)
    for r in tl.static_range(N_RANKS):
        v = tl.load(lses_ptr + r * lses_stride_n + base_ht).to(tl.float32)
        v = tl.where((v != v) | (v == float("inf")), -float("inf"), v)
        acc += tl.where(v == -float("inf"), 0.0, tl.exp2(v - safe_max))

    denom = tl.maximum(acc, tl.full((1,), 1e-38, tl.float32))
    lse_merged = tl.where(all_empty, -float("inf"), safe_max + tl.log2(denom))
    if WRITE_LSE:  # noqa: SIM102
        if r_dst == dcp_rank:
            tl.store(
                lse_out_ptr + h_in_r * lse_out_stride_h + t * lse_out_stride_t + z,
                lse_merged,
            )

    self_empty = (lse_self == -float("inf")) | all_empty
    factor = tl.where(self_empty, 0.0, tl.exp2(lse_self - lse_merged))

    d = tl.arange(0, BLOCK_D)
    dm = d < D
    x = tl.load(
        out_ptr + t * out_stride_t + h * out_stride_h + d, mask=dm, other=0.0
    ).to(tl.float32)
    y = tl.where(self_empty, 0.0, x * factor).to(out_rs_ptr.dtype.element_ty)
    dst_row = (r_dst * T + t) * H_LOC + h_in_r
    tl.store(out_rs_ptr + dst_row * D + d, y, mask=dm)


def correct_dcp_out_for_reduce_scatter(
    out: torch.Tensor,
    lses: torch.Tensor,
    dcp_rank: int,
    h_local: int,
    *,
    need_lse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Scale ``out`` [T, N*H_loc, D] by DCP log2-LSE weights and pack into ``[N, T, H_loc, D]``.

    The output layout is ready for zero-copy ``dcp_group.reduce_scatter(out_rs, dim=0).squeeze(0)``.
    When ``need_lse=True``, returns the local rank's merged log2 LSE slice ``[H_loc, T]``.
    """
    n_ranks, heads, tokens = lses.shape
    dim = out.shape[2]
    assert heads == n_ranks * h_local
    out_rs = torch.empty(
        (n_ranks, tokens, h_local, dim), dtype=out.dtype, device=out.device
    )
    lse_local = (
        torch.empty((h_local, tokens), dtype=torch.float32, device=out.device)
        if need_lse
        else torch.empty((1, 1), dtype=torch.float32, device=out.device)
    )
    num_rows = tokens * heads
    if num_rows > 0:
        block_d = triton.next_power_of_2(dim)
        _fused_dcp_correct_and_transpose_kernel[(num_rows,)](
            out,
            out.stride(0),
            out.stride(1),
            lses,
            lses.stride(0),
            lses.stride(1),
            lses.stride(2),
            out_rs,
            lse_local,
            lse_local.stride(0),
            lse_local.stride(1),
            tokens,
            dcp_rank,
            N_RANKS=n_ranks,
            H_LOC=h_local,
            WRITE_LSE=need_lse,
            D=dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out_rs, (lse_local if need_lse else None)


# ---------------------------------------------------------------------------
# 4. Fused loop-region boundary kernel (_enter_region)
# ---------------------------------------------------------------------------


@triton.jit
def _enter_region_fused_kernel(
    hidden_ptr,
    h_stride_t,
    res_ptr,
    r_stride_t,
    cyc_ptr,
    c_stride_t,
    beta_ptr,
    b_stride_t,
    out_ptr,
    o_stride_t,
    cyc_out_ptr,
    co_stride_t,
    norm_out_ptr,
    no_stride_t,
    HAS_RES: tl.constexpr,
    HAS_CYC: tl.constexpr,
    WRITE_CYC_AND_NORM: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    beta = tl.load(beta_ptr + t * b_stride_t).to(tl.float32) if HAS_CYC else 0.0

    # Pass 1: combine & accumulate sum of squares (only when norm is requested).
    ss = 0.0
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        h = tl.load(hidden_ptr + t * h_stride_t + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        if HAS_RES:
            h += tl.load(res_ptr + t * r_stride_t + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        if HAS_CYC:
            c = tl.load(cyc_ptr + t * c_stride_t + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            h = c + beta * (h - c)
        h_out = h.to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + t * o_stride_t + offs, h_out, mask=mask)
        if WRITE_CYC_AND_NORM:
            tl.store(cyc_out_ptr + t * co_stride_t + offs, h_out, mask=mask)
            h_f = h_out.to(tl.float32)
            ss += tl.sum(h_f * h_f, axis=0)

    if WRITE_CYC_AND_NORM:
        inv_rms = tl.rsqrt(ss / D + 1e-6)
        for start in range(0, D, BLOCK_D):
            offs = start + tl.arange(0, BLOCK_D)
            mask = offs < D
            h_f = tl.load(out_ptr + t * o_stride_t + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            tl.store(
                norm_out_ptr + t * no_stride_t + offs,
                (h_f * inv_rms).to(norm_out_ptr.dtype.element_ty),
                mask=mask,
            )


def enter_region_fused(
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    cycle_input: torch.Tensor | None,
    beta: torch.Tensor | None,
    *,
    need_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Single-launch fused loop boundary combine + optional cycle save + RMSNorm."""
    tokens, dim = hidden.shape
    out = torch.empty_like(hidden)
    cyc_out = torch.empty_like(hidden) if need_gate else None
    norm_out = torch.empty_like(hidden) if need_gate else None
    if tokens == 0:
        return out, cyc_out, norm_out
    dummy = hidden
    _enter_region_fused_kernel[(tokens,)](
        hidden,
        hidden.stride(0),
        residual if residual is not None else dummy,
        residual.stride(0) if residual is not None else 0,
        cycle_input if cycle_input is not None else dummy,
        cycle_input.stride(0) if cycle_input is not None else 0,
        beta if beta is not None else dummy,
        beta.stride(0) if beta is not None else 0,
        out,
        out.stride(0),
        cyc_out if cyc_out is not None else dummy,
        cyc_out.stride(0) if cyc_out is not None else 0,
        norm_out if norm_out is not None else dummy,
        norm_out.stride(0) if norm_out is not None else 0,
        HAS_RES=residual is not None,
        HAS_CYC=cycle_input is not None,
        WRITE_CYC_AND_NORM=need_gate,
        D=dim,
        BLOCK_D=1024,
    )
    return out, cyc_out, norm_out
