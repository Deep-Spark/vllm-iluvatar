# SPDX-License-Identifier: Apache-2.0
"""Iluvatar FP8 block-scaled dense linear kernel.

New backend implementation living in the upstream-mirrored "by-backend"
directory ``vllm/model_executor/kernels/linear/scaled_mm/`` (siblings:
``triton.py`` / ``cutlass.py`` / ``deep_gemm.py``); per the plugin naming rules a
new backend file in such a mirror gets the ``ilu_`` prefix and the class carries
the ``Ilu`` prefix aligned with its community sibling
``TritonFp8BlockScaledMMKernel``.

Design: the DeepSeek-V4 raw-FP8 dense linears arrive as 128x128 block-scaled fp8
weights. At load time ``process_weights_after_loading`` **requantizes** them to a
per-output-channel fp8 layout (``B_fp8[N,K]`` e4m3 + ``Bs[N]`` fp32) via the
ixformer op ``ixfops.fp8_weight_block_to_channel_requant`` (multi-backend:
ivcore30-native CUDA kernel + torch reference, so corex11 / non-ivcore30 fall
back automatically). The op decodes the block scale (fp32 or e8m0) and handles
strided inputs internally, and is called in place (``fp8_output=weight``) so the
requant reuses the weight buffer. At runtime ``apply_block_scaled_mm``
dynamically per-token-quantizes the bf16 activation. When the activation is
*not* prefetched, decode shape fits the gemv gate (``M <= 16``,
``N % 16 == 0``, …), *and* the matching ixformer API plus ixmm gemv backend
are available, it fuses quant with the CUDA ``nt_v2`` pack
(``fp8_per_token_dynamic_scaled_nt_v2``, exact ``M``, no pad-to-4) and runs
``fp8_per_channel_gemv(..., format=\"TN_V2\", backend=\"ixmm\")``. Prefetched
plain FP8, shapes outside the gate, an older ixformer without the nt_v2
helper, or a build without usable ixmm gemv keep
``fp8_per_token_dynamic_scaled`` (or the prequant pair) +
``fp8_per_channel_mm`` — no separate ``pack_act`` on the prequant path, and no
``RuntimeError`` catch around the gemv call. This is the standard W8A8 recipe
(per-token activation x per-channel weight): a small precision drop from the
128x128 block scale, sufficient for "跑通 + 单句正确".

Grouped ``wo_a``-style weights (marked ``is_bmm=True`` and carrying a
``bmm_geom``) are also requantized to per-channel fp8 at load time, but are then
reshaped into the grouped views ``bmm_b_fp8`` [G, D, R] + ``bmm_bs`` [G, D] that
the DeepSeek-V4 fp8 grouped-einsum ``_o_proj`` consumes
(``ds4_inv_rope_fp8_quant`` + ``fp8_per_channel_einsum``), instead of going
through ``apply_block_scaled_mm``. Unlike NV's ``deep_gemm.fp8_einsum`` (which
eats the 128-block scale natively, so wo_a needs no weight transform), the
ixformer per-channel einsum requires this one extra block->per-channel requant.
An ``is_bmm`` layer *without* ``bmm_geom`` has no einsum consumer and keeps the
block layout untouched.

Constraint: per-channel requant + ``fp8_per_channel_mm`` require ``K % 64 == 0``
(satisfied by every DeepSeek-V4 dense linear, whose K is a multiple of 128); a
non-conforming K raises at load time rather than silently falling back. The pure
torch block dequant+matmul math is retained as ``_apply_block_scaled_mm_torch``
for a future block-GEMM reference; it is NOT on the runtime path (it needs the
un-requantized block layout).

Registration is done by the general patch
``ilu_patch.general_patches.quantization.patch_fp8_block_scaled_kernel`` (this module holds no
``register()``); on Iluvatar Triton and the other CUDA candidates cannot run, so
after that patch inserts this kernel at the head of the CUDA list it is the sole
viable block-FP8 dense path.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import ClassVar, NamedTuple

import torch
from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
    Fp8BlockScaledMMLinearKernel,
)
from vllm.model_executor.utils import replace_parameter

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore30

# Module-level zero-arg arch predicate, resolved as a module global at call time
# so tests can monkeypatch it (mirrors
# ``distributed/parallel_state.py::_is_ivcore30_fn`` and the mxfp4 oracle).
_is_ivcore30_fn = is_ivcore30

# ixmm fp8 gemv decode regime; TN_V2 needs N % 16 and packed activation.
_IXMM_FP8_GEMV_MAX_M = 16
_IXMM_FP8_GEMV_OP = "fp8_per_channel_gemv"
_IXMM_BACKEND = "ixmm"

# One-forward pre-quantized activation handoff. The DeepSeek-V4.1 MHC pre-norm
# kernel (``mhc_pre_with_sqrsum_fp8``) can fold the per-token fp8 quant of
# the normed hidden state it just wrote into its own epilogue, bit-identical to
# ``fp8_per_token_dynamic_scaled`` run here. When the model registers that
# ``(a_fp8, a_scale)`` pair for a hidden-state buffer, ``apply_block_scaled_mm``
# reuses it instead of re-running the per-token quant, so the activation quant
# that otherwise precedes ``fused_wqa_wkv`` costs one fewer launch and rides the
# norm kernel's bandwidth. Keyed by storage ``data_ptr`` (which survives the
# ``apply_weights`` ``x.view(-1, K)``); validated by shape + dtype and read
# without popping so one hidden state can feed several fp8 GEMMs.
#
# Prefetched FP8 is always *plain* row-major and always feeds
# ``fp8_per_channel_mm`` (TN_V2 gemv is only used when quant+pack is fused
# from bf16 via ``fp8_per_token_dynamic_scaled_nt_v2``).
_PREQUANT_LOCAL = threading.local()


def _prequant_table() -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    table = getattr(_PREQUANT_LOCAL, "entries", None)
    if table is None:
        table = {}
        _PREQUANT_LOCAL.entries = table
    return table


class Fp8LinearInput(NamedTuple):
    """Row-major FP8 [M, K] and a per-token FP32 scale from a fused producer."""

    values: torch.Tensor
    scales: torch.Tensor


def supports_fp8_linear_input(module: object) -> bool:
    """Check all consumers before replacing a real BF16 activation."""
    method = getattr(module, "quant_method", None)
    return (
        _is_ivcore30_fn()
        and not ilu_envs.VLLM_ILU_FP8_BLOCK_SCALED_NATIVE
        and isinstance(getattr(method, "fp8_linear", None), IluFp8BlockScaledMMKernel)
        and getattr(method, "block_quant", False)
        and getattr(method, "int8_scheme", None) is None
    )


def register_activation_prequant(
    a: torch.Tensor, a_fp8: torch.Tensor, a_scale: torch.Tensor
) -> None:
    """Hand ``apply_block_scaled_mm`` a ready per-token quant for ``a``."""
    if a.is_contiguous() and a.dtype == torch.bfloat16:
        _prequant_table()[a.data_ptr()] = (a_fp8, a_scale)


def unregister_activation_prequant(a: torch.Tensor) -> None:
    """Drop a single registered pre-quant entry."""
    table = getattr(_PREQUANT_LOCAL, "entries", None)
    if table:
        table.pop(a.data_ptr(), None)


def _moe_post_ln_pack_table() -> dict[
    int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int], torch.dtype]
]:
    table = getattr(_PREQUANT_LOCAL, "moe_pack_entries", None)
    if table is None:
        table = {}
        _PREQUANT_LOCAL.moe_pack_entries = table
    return table


def register_moe_post_ln_pack(
    hidden: torch.Tensor,
    pack_local: torch.Tensor,
    q_shared: torch.Tensor,
    s_shared: torch.Tensor,
    *,
    pack_dtype: torch.dtype = torch.float8_e4m3fn,
) -> None:
    """Hand ``IluMoERunner`` pre-quantized pack + shared FP8 prequant from post_attention_layernorm."""
    if hidden.is_contiguous() and hidden.dtype == torch.bfloat16 and hidden.ndim == 2:
        _moe_post_ln_pack_table()[hidden.data_ptr()] = (
            pack_local,
            q_shared,
            s_shared,
            (int(hidden.shape[0]), int(hidden.shape[1])),
            pack_dtype,
        )


def unregister_moe_post_ln_pack(hidden: torch.Tensor) -> None:
    table = getattr(_PREQUANT_LOCAL, "moe_pack_entries", None)
    if table:
        table.pop(hidden.data_ptr(), None)


def lookup_moe_post_ln_pack(
    hidden: torch.Tensor,
    *,
    expected_pack_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(pack_local, q_shared, s_shared)`` registered for ``hidden``, if valid."""
    if not (
        hidden.is_contiguous() and hidden.dtype == torch.bfloat16 and hidden.ndim == 2
    ):
        return None
    table = getattr(_PREQUANT_LOCAL, "moe_pack_entries", None)
    hit = table.get(hidden.data_ptr()) if table else None
    if hit is None:
        return None
    pack_local, q_shared, s_shared, orig_shape, pack_dtype = hit
    if (
        orig_shape != (int(hidden.shape[0]), int(hidden.shape[1]))
        or (expected_pack_dtype is not None and pack_dtype != expected_pack_dtype)
        or pack_local.device != hidden.device
        or q_shared.device != hidden.device
        or s_shared.device != hidden.device
    ):
        return None
    if hidden.is_cuda and not torch.cuda.is_current_stream_capturing():
        stream = torch.cuda.current_stream(hidden.device)
        pack_local.record_stream(stream)
        q_shared.record_stream(stream)
        s_shared.record_stream(stream)
    return (pack_local, q_shared, s_shared)


def clear_moe_post_ln_pack() -> None:
    """Drop all registered post-LN MoE pack entries on the current thread."""
    table = getattr(_PREQUANT_LOCAL, "moe_pack_entries", None)
    if table:
        table.clear()


_lookup_moe_post_ln_pack = lookup_moe_post_ln_pack


def clear_activation_prequant() -> None:
    """Drop all registered pre-quants and post-LN packs on the current thread."""
    table = getattr(_PREQUANT_LOCAL, "entries", None)
    if table:
        table.clear()
    moe_pack_table = getattr(_PREQUANT_LOCAL, "moe_pack_entries", None)
    if moe_pack_table:
        moe_pack_table.clear()


def lookup_activation_prequant(
    A: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(a_fp8, a_scale)`` registered for ``A``, if shape and device match."""
    if not (A.is_contiguous() and A.dtype == torch.bfloat16):
        return None
    table = getattr(_PREQUANT_LOCAL, "entries", None)
    hit = table.get(A.data_ptr()) if table else None
    if hit is None:
        return None
    a_fp8, a_scale = hit
    if (
        a_fp8.shape != A.shape
        or a_scale.numel() != A.shape[0]
        or a_fp8.device != A.device
    ):
        return None
    if A.is_cuda and not torch.cuda.is_current_stream_capturing():
        stream = torch.cuda.current_stream(A.device)
        a_fp8.record_stream(stream)
        a_scale.record_stream(stream)
    return (a_fp8, a_scale)


# Back-compat alias for pre-existing callers importing the private helper name.
_lookup_activation_prequant = lookup_activation_prequant


def can_reuse_fp8_gemv_quant(a: object, *linears: torch.nn.Module) -> bool:
    """Check whether the projections can share a small-M TN_V2 activation."""
    return (
        not torch.compiler.is_compiling()
        and isinstance(a, torch.Tensor)
        and a.is_cuda
        and a.ndim == 2
        and a.dtype in (torch.bfloat16, torch.float16)
        and 0 < a.shape[0] <= _IXMM_FP8_GEMV_MAX_M
        and all(
            isinstance(
                getattr(getattr(layer, "quant_method", None), "fp8_linear", None),
                IluFp8BlockScaledMMKernel,
            )
            for layer in linears
        )
    )


@contextmanager
def reuse_fp8_gemv_quant(a: torch.Tensor) -> Iterator[None]:
    """Reuse quantized views of an unchanged activation within this scope."""
    previous = getattr(_PREQUANT_LOCAL, "gemv_scope", None)
    _PREQUANT_LOCAL.gemv_scope = (a, {})
    try:
        yield
    finally:
        _PREQUANT_LOCAL.gemv_scope = previous


def _quantize_fp8_gemv_activation(A: torch.Tensor, ixfops):
    scope = getattr(_PREQUANT_LOCAL, "gemv_scope", None)
    if scope is None:
        return ixfops.fp8_per_token_dynamic_scaled_nt_v2(A)
    a, packs = scope
    if (
        A.device != a.device
        or A.dtype != a.dtype
        or A.shape != a.shape
        or A.stride() != a.stride()
        or A.data_ptr() != a.data_ptr()
    ):
        return ixfops.fp8_per_token_dynamic_scaled_nt_v2(A)
    # Keep each stream's pack local to that stream, including during capture.
    stream = torch.cuda.current_stream(A.device) if A.is_cuda else None
    if stream not in packs:
        packs[stream] = ixfops.fp8_per_token_dynamic_scaled_nt_v2(A)
    return packs[stream]


def _nt_v2_gemv_ready(ixfops) -> bool:
    """True iff fused nt_v2 quant API and ixmm gemv backend are usable.

    Probe happens *before* quant+pack so an older ixformer (no
    ``fp8_per_token_dynamic_scaled_nt_v2``) or a build without a compiled ixmm
    gemv backend returns to plain quant + ``fp8_per_channel_mm`` instead of
    raising ``AttributeError`` / ``RuntimeError``. Does not catch gemv runtime
    failures — only missing capability.
    """
    if not hasattr(ixfops, "fp8_per_token_dynamic_scaled_nt_v2"):
        return False
    try:
        from ixformer.inference.backend_registry import registry
    except ImportError:
        return False
    try:
        return _IXMM_BACKEND in registry.available_backends(_IXMM_FP8_GEMV_OP)
    except Exception:
        # Probe broken ≠ "ixmm absent"; degrade to the always-available MM path.
        return False


def _apply_fp8_per_channel_gemv_nt_v2(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    ixfops,
) -> torch.Tensor | None:
    """Decode path: fused quant+nt_v2 pack then gemv TN_V2.

    Caller must only invoke this for *unquantized* activations. Returns
    ``None`` when the shape/stride gate fails, or when the nt_v2 API / ixmm
    gemv backend is unavailable, so the caller can fall back to plain quant +
    ``fp8_per_channel_mm``.
    """
    m = int(A.shape[0])
    n = int(B.shape[0])
    k = int(A.shape[1])
    if not (
        1 <= m <= _IXMM_FP8_GEMV_MAX_M
        and n % 16 == 0
        and k % 64 == 0
        and B.stride(0) % 64 == 0
    ):
        return None

    # Large-K shapes (e.g. o_proj K=16384, dense_down/eh_proj K=12288):
    # fp8_per_token_dynamic_scaled + fp8_per_channel_mm beats nt_v2 by 4-13 us at M=1..16.
    if k > 8192:
        return None
    # Wide-N, small-M shapes (e.g. q_b_proj [16384, 2048], dense_gu [24576, 6144]):
    # single-kernel bf16xFP8 gemv beats nt_v2 by 3-21 us for M <= 6.
    if (
        1 <= m <= 6
        and n >= 16384
        and k <= 6144
        and n % 32 == 0
        and A.is_cuda
        and A.dtype == torch.bfloat16
        and A.stride(1) == 1
        and A.stride(0) % 8 == 0
        and B.stride(1) == 1
        and Bs.is_contiguous()
        and A.data_ptr() % 16 == 0
        and B.data_ptr() % 16 == 0
        and hasattr(ixfops, "per_channel_gemv_bf16_fp8_bf16")
    ):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=A.device)
        ixfops.per_channel_gemv_bf16_fp8_bf16(A, B, Bs, out)
        return out.to(out_dtype)
    # At M=6 (e.g. MTP=5 single-request decode), nt_v2 pads M to 8 and loses to q+mm.
    if m == 6:
        return None

    if not _nt_v2_gemv_ready(ixfops):
        return None

    # fused quant+pack
    a_fp8, a_scale, logical_m = _quantize_fp8_gemv_activation(A, ixfops)
    out = torch.empty(
        (a_fp8.shape[0], n),
        dtype=torch.bfloat16,
        device=A.device,
    )
    ixfops.fp8_per_channel_gemv(
        a_fp8,
        B,
        a_scale,
        Bs,
        out,
        format="TN_V2",
        backend=_IXMM_BACKEND,
    )
    return out[:logical_m].to(out_dtype)


@contextmanager
def sliced_activation_prequant(
    a: torch.Tensor, start: int, end: int
) -> Iterator[torch.Tensor]:
    """Slice ``a[start:end]`` while propagating any registered FP8 pre-quant."""
    orig = _lookup_activation_prequant(a)
    sub = a[start:end]
    if orig is None:
        yield sub
        return

    a_fp8, a_scale = orig
    register_activation_prequant(sub, a_fp8[start:end], a_scale[start:end])
    try:
        yield sub
    finally:
        if sub.data_ptr() == a.data_ptr():
            register_activation_prequant(a, a_fp8, a_scale)
        else:
            unregister_activation_prequant(sub)


def _native_block_scaled_enabled() -> bool:
    return bool(ilu_envs.VLLM_ILU_FP8_BLOCK_SCALED_NATIVE)


def _fp8_e8m0_enabled() -> bool:
    return bool(ilu_envs.VLLM_ILU_FP8_E8M0)


def _act_ue8m0_enabled() -> bool:
    return _fp8_e8m0_enabled() or bool(ilu_envs.VLLM_ILU_FP8_ACT_UE8M0)


def requant_weight_ue8m0_inplace_fast(
    weight: torch.Tensor,
    scale_nk: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> None:
    """In-place UE8M0 weight requant matching vLLM DeepGEMM Blackwell behavior.

    Exact match to vllm.model_executor.layers.quantization.utils.fp8_utils
    ``requant_weight_ue8m0_inplace`` + ``per_block_cast_to_fp8(..., use_ue8m0=True)``.
    Supports 2D ``[N, K]`` or 3D ``[E, N, K]`` weights with ``scale_nk`` shaped
    ``[..., ceil(N/bn), ceil(K/bk)]`` float32.
    """
    if weight.numel() == 0:
        return
    bn, bk = int(block_size[0]), int(block_size[1])
    is_2d = weight.ndim == 2
    w3 = weight.unsqueeze(0) if is_2d else weight
    s3 = scale_nk.unsqueeze(0) if is_2d else scale_nk
    E, N, K = int(w3.shape[0]), int(w3.shape[1]), int(w3.shape[2])
    nb = (N + bn - 1) // bn
    kb = (K + bk - 1) // bk
    pad_n = nb * bn - N
    pad_k = kb * bk - K
    chunk = 4
    for start in range(0, E, chunk):
        end = min(start + chunk, E)
        wc = w3[start:end]
        sc = s3[start:end].float()
        if pad_n or pad_k:
            wc_pad = torch.nn.functional.pad(wc, (0, pad_k, 0, pad_n))
        else:
            wc_pad = wc
        w_blk = wc_pad.view(end - start, nb, bn, kb, bk).float()
        w_dq = w_blk * sc[:, :, None, :, None]
        amax = w_dq.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-4)
        sf = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
        w_new = (w_dq * (1.0 / sf)).to(torch.float8_e4m3fn)
        w_new = w_new.view(end - start, nb * bn, kb * bk)[:, :N, :K]
        w3[start:end].copy_(w_new)
        s3[start:end].copy_(sf.view(end - start, nb, kb))


@functools.lru_cache(maxsize=1)
def _get_quant_1x128_ue8m0_kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _quant_1x128_ue8m0_kernel(
        x_ptr,
        x_row_stride,
        q_ptr,
        q_row_stride,
        s_ptr,
        s_col_stride,
        G,
        eps: tl.constexpr,
        fp8_min: tl.constexpr,
        fp8_max: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid // G
        g = pid % G
        cols = tl.arange(0, BLOCK)
        x = tl.load(
            x_ptr + row.to(tl.int64) * x_row_stride + g.to(tl.int64) * BLOCK + cols
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x)), eps)
        scale_raw = amax * (1.0 / fp8_max)
        s = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))
        q = tl.clamp(x / s, fp8_min, fp8_max).to(q_ptr.dtype.element_ty)
        tl.store(
            q_ptr + row.to(tl.int64) * q_row_stride + g.to(tl.int64) * BLOCK + cols,
            q,
        )
        tl.store(s_ptr + g.to(tl.int64) * s_col_stride + row, s)

    return _quant_1x128_ue8m0_kernel


def quant_act_1x128_fp8(
    A: torch.Tensor,
    *,
    use_ue8m0: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] activation into 1x128 FP8 (e4m3fn) + [K//128, M] fp32 scale."""
    if not A.is_contiguous():
        A = A.contiguous()
    M, K = int(A.shape[0]), int(A.shape[1])
    if K % 128 != 0:
        raise ValueError(f"quant_act_1x128_fp8 requires K % 128 == 0, got K={K}")
    G = K // 128
    if M == 0:
        return (
            torch.empty((0, K), dtype=torch.float8_e4m3fn, device=A.device),
            torch.empty((G, 0), dtype=torch.float32, device=A.device),
        )
    if use_ue8m0 is None:
        use_ue8m0 = _act_ue8m0_enabled()
    if use_ue8m0:
        if A.is_cuda:
            a_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=A.device)
            a_scale = torch.empty((G, M), dtype=torch.float32, device=A.device)
            _get_quant_1x128_ue8m0_kernel()[(M * G,)](
                A,
                A.stride(0),
                a_fp8,
                a_fp8.stride(0),
                a_scale,
                a_scale.stride(0),
                G,
                eps=1e-10,
                fp8_min=-448.0,
                fp8_max=448.0,
                BLOCK=128,
                num_warps=4,
            )
            return a_fp8, a_scale
        xf = A.float().view(M, G, 128)
        amax = xf.abs().amax(dim=-1).clamp(min=1e-10)
        scale_raw = amax * (1.0 / 448.0)
        scale = torch.pow(2.0, torch.ceil(torch.log2(scale_raw)))
        a_fp8 = (
            (xf / scale.unsqueeze(-1))
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .view(M, K)
            .contiguous()
        )
        return a_fp8, scale.t().clone(memory_format=torch.contiguous_format)
    import ixformer.inference.functions as ixfops

    a_fp8_flat, s_flat = ixfops.fp8_per_token_dynamic_scaled(A.reshape(M * G, 128))
    return a_fp8_flat.view(M, K), s_flat.view(M, G).t().clone(
        memory_format=torch.contiguous_format
    )


def fp8_block_scaled_linear(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs_kn: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    use_ue8m0: bool | None = None,
) -> torch.Tensor:
    """Native 128x128 block-scaled FP8 GEMM via ixformer ixmm backend.

    Args:
        A:     [M, K] bf16/fp16 activation (K % 128 == 0)
        B:     [N, K] float8_e4m3fn weight (K-contiguous)
        Bs_kn: [K//128, ceil(N/128)] float32 weight block scale (contiguous)
    """
    M = int(A.shape[0])
    N = int(B.shape[0])
    if M == 0:
        return torch.empty((0, N), dtype=out_dtype, device=A.device)
    # Workaround: ixmm fp8_block_scaled_mm currently requires M >= 2.
    # Remove once ixformer/ixmm supports M == 1 natively.
    pad_one = M == 1
    A_in = torch.cat([A, A], dim=0) if pad_one else A
    a_fp8, a_scale = quant_act_1x128_fp8(A_in, use_ue8m0=use_ue8m0)
    import ixformer.inference.functions as ixfops

    out = ixfops.fp8_block_scaled_mm(
        a_fp8,
        B,
        a_scale,
        Bs_kn,
        block_size=(128, 128),
        backend="ixmm",
    )
    if pad_one:
        out = out[:1]
    return out if out.dtype == out_dtype else out.to(out_dtype)


def _tp16_fp32_reduce_enabled() -> bool:
    return bool(ilu_envs.VLLM_ILU_TP16_FP32_REDUCE)


def fp8_block_scaled_linear_fp32(
    A: torch.Tensor,
    B: torch.Tensor,
    Bs_kn: torch.Tensor,
    *,
    use_ue8m0: bool | None = None,
) -> torch.Tensor:
    """Exact FP32 partial GEMM for TP-sharded RowParallelLinear (e.g. o_proj/down_proj).

    Avoids BF16 rounding before TP=16 all-reduce so TP=16 matches TP=1 FP32 accumulation.
    """
    M, K = int(A.shape[0]), int(A.shape[1])
    N = int(B.shape[0])
    if M == 0:
        return torch.empty((0, N), dtype=torch.float32, device=A.device)
    G = K // 128
    nb = (N + 127) // 128
    bs_nk = Bs_kn.t()
    if N % 128 == 0:
        w_dq = (B.view(nb, 128, G, 128).float() * bs_nk[:, None, :, None]).view(N, K)
    else:
        b_pad = torch.nn.functional.pad(B, (0, 0, 0, nb * 128 - N))
        w_dq = (b_pad.view(nb, 128, G, 128).float() * bs_nk[:, None, :, None]).view(
            nb * 128, K
        )[:N, :]
    if M <= 8192:
        a_fp8, a_scale_gm = quant_act_1x128_fp8(A, use_ue8m0=use_ue8m0)
        a_dq = (a_fp8.view(M, G, 128).float() * a_scale_gm.t().unsqueeze(-1)).view(M, K)
        return torch.mm(a_dq, w_dq.t())
    out = torch.empty((M, N), dtype=torch.float32, device=A.device)
    w_dq_t = w_dq.t()
    for start in range(0, M, 8192):
        end = min(start + 8192, M)
        mc = end - start
        a_fp8, a_scale_gm = quant_act_1x128_fp8(A[start:end], use_ue8m0=use_ue8m0)
        a_dq = (a_fp8.view(mc, G, 128).float() * a_scale_gm.t().unsqueeze(-1)).view(
            mc, K
        )
        torch.mm(a_dq, w_dq_t, out=out[start:end])
    return out


def row_parallel_fp8_block_scaled_fp32(
    proj: torch.nn.Module,
    x: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Run TP-sharded RowParallelLinear in FP32 partial GEMM + FP32 all-reduce.

    Returns ``None`` when ``VLLM_ILU_TP16_FP32_REDUCE`` is disabled or ``proj``
    does not carry a 2D block-scaled FP8 weight. When ``proj.reduce_results`` is
    False (e.g. MoE shared experts reduced downstream), returns the unreduced
    FP32 partial tensor; otherwise all-reduces in FP32 and casts to ``out_dtype``.
    """
    if not (x.is_cuda and x.ndim == 2 and _tp16_fp32_reduce_enabled()):
        return None
    if (
        getattr(proj, "bias", None) is not None
        or getattr(proj, "skip_bias_add", False)
        or not getattr(proj, "input_is_parallel", True)
        or not getattr(proj, "_ilu_block_scale_kn_transposed", False)
    ):
        return None
    weight = getattr(proj, "weight", None)
    scale_inv = getattr(proj, "weight_scale_inv", None)
    if (
        weight is None
        or weight.dtype != torch.float8_e4m3fn
        or weight.ndim != 2
        or x.shape[1] != weight.shape[1]
        or (weight.shape[1] % 128) != 0
        or scale_inv is None
        or scale_inv.dim() != 2
    ):
        return None
    out_f32 = fp8_block_scaled_linear_fp32(x, weight, scale_inv)
    if getattr(proj, "reduce_results", True):
        if getattr(proj, "tp_size", 1) > 1:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out_f32 = tensor_model_parallel_all_reduce(out_f32)
        return out_f32.to(out_dtype)
    return out_f32


def uses_fp8_activation_prequant(proj: torch.nn.Module) -> bool:
    """True iff ``proj`` consumes ``_PREQUANT_LOCAL`` entries on forward."""
    if ilu_envs.VLLM_ILU_FP8_BLOCK_SCALED_NATIVE:
        return False
    if not getattr(proj, "input_is_parallel", True):
        return False
    qm = getattr(proj, "quant_method", None)
    if qm is None or getattr(qm, "int8_scheme", None) is not None:
        return False
    if getattr(qm, "block_quant", False):
        fp8_linear = getattr(qm, "fp8_linear", None)
        kernel = (
            fp8_linear
            if isinstance(fp8_linear, IluFp8BlockScaledMMKernel)
            else getattr(fp8_linear, "kernel", None)
        )
        if not isinstance(kernel, IluFp8BlockScaledMMKernel):
            return False
    else:
        from vllm_iluvatar.model_executor.kernels.linear.mxfp8.ilu_mxfp8_linear import (
            IluMxfp8LinearKernel,
        )
        from vllm_iluvatar.model_executor.layers.quantization.backends.fp8.linear import (
            IluFp8LinearMethod,
        )

        kernel = getattr(qm, "kernel", None)
        if not isinstance(qm, IluFp8LinearMethod) and not isinstance(
            kernel, (IluFp8BlockScaledMMKernel, IluMxfp8LinearKernel)
        ):
            return False
    w = getattr(proj, "weight", None)
    if w is None or w.dtype != torch.float8_e4m3fn:
        return False
    s = getattr(proj, "weight_scale_inv", None)
    if s is None:
        s = getattr(proj, "weight_scale", None)
    return s is not None and s.dim() == 1 and int(s.shape[0]) == int(w.shape[0])


def _e8m0_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Torch-equivalent decode of an E8M0 (exponent-only) scale to fp32.

    E8M0 stores only the 8-bit biased exponent (bias=127); reconstruct fp32 by
    placing those bits into the exponent field (bits 23-30), sign=0, mantissa=0.
    Kept as a local torch implementation rather than importing the community
    ``fp8_utils._upcast_e8m0_to_fp32`` (a private helper not treated as a stable
    interface).
    """
    exp_bits = scale.view(torch.uint8).to(torch.int32)
    return (exp_bits << 23).view(torch.float32)


class IluFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    """FP8 block-scaled dense GEMM for Iluvatar (per-channel requant stage)."""

    # Iluvatar has no ``torch.ops._C.per_token_group_fp8_quant`` op, so the base
    # ``apply_weights`` activation-quant step (``self.quant_fp8``) is unavailable.
    # Take the sanctioned base-class escape hatch (same as FlashInfer): skip the
    # activation quant and feed the bf16 activation straight into
    # ``apply_block_scaled_mm``, which does its own per-token dynamic quant via
    # ``ixfops.fp8_per_token_dynamic_scaled``.
    apply_input_quant: ClassVar[bool] = False

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        # Arch gate only: this kernel is inserted into the CUDA list solely on
        # corex30 (patch is is_ivcore30()-gated), so reaching here already means
        # an Iluvatar device — no separate cuda_alike check needed.
        if not _is_ivcore30_fn():
            return False, "requires Iluvatar ivcore30 (corex30) architecture."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Base first: produces the block-scaled fp8 ``weight`` [N, K] and the
        # 128x128 block scale (``weight_scale_inv`` for Fp8LinearMethod, else
        # ``weight_scale`` for compressed-tensors — mirror the base selection).
        super().process_weights_after_loading(layer)

        # ``wo_a``-style grouped weights (``is_bmm=True``) are consumed via the
        # fp8 grouped-einsum path (``fp8_attention._o_proj`` ->
        # ``ds4_inv_rope_fp8_quant`` + ``fp8_per_channel_einsum``), which -- like
        # every dense linear here -- needs per-channel fp8 weights, not the
        # 128x128 block layout. Unlike NV's ``deep_gemm.fp8_einsum`` (native
        # 128-block scale, no weight transform), ixformer's per-channel einsum
        # requires one extra block->per-channel requant; we do it here at load
        # time and attach the grouped views the einsum consumes so ``_o_proj``
        # does zero weight work in forward (plan §3.1). A ``is_bmm`` layer
        # *without* ``bmm_geom`` has no einsum consumer and is left in the block
        # layout untouched.
        is_bmm = bool(getattr(layer, "is_bmm", False))
        bmm_geom = getattr(layer, "bmm_geom", None)
        if is_bmm and bmm_geom is None:
            return

        params = self._get_layer_params(layer)
        weight = params.weight
        if params.weight_scale_inv is not None:
            block_scale = params.weight_scale_inv
            scale_attr_name = params.WEIGHT_SCALE_INV
        else:
            block_scale = params.weight_scale
            scale_attr_name = params.WEIGHT_SCALE

        K = int(weight.shape[1])
        if K % 64 != 0:
            raise ValueError(
                "IluFp8BlockScaledMMKernel requires K % 64 == 0 for the "
                f"per-channel requant / fp8_per_channel_mm path, got K={K}."
            )

        # Deferred import keeps ixformer off the non-ivcore30 eager import path
        # (matches the patch / is_supported arch gate).
        import ixformer.inference.functions as ixfops

        # The ixformer op decodes the block scale (fp32 or e8m0) and handles
        # strided inputs internally; ``fp8_output=weight`` requantizes in place
        # (weight stays e4m3 [N, K]), so only the scale parameter is replaced.
        # Requant in place on ``weight.data`` (a plain tensor) rather than the
        # Parameter, so an in-place ``copy_`` never trips the leaf-requires-grad
        # guard regardless of the Parameter's ``requires_grad``.
        gn, gk = int(self.weight_group_shape[0]), int(self.weight_group_shape[1])
        if (
            _native_block_scaled_enabled()
            and not is_bmm
            and gn == 128
            and gk == 128
            and K % 128 == 0
        ):
            bs_raw = block_scale.data
            if bs_raw.dtype == torch.float8_e8m0fnu:
                bs_raw = _e8m0_to_fp32(bs_raw)
            else:
                bs_raw = bs_raw.to(torch.float32)
                if _fp8_e8m0_enabled():
                    requant_weight_ue8m0_inplace_fast(weight.data, bs_raw, (gn, gk))
            bs_kn = bs_raw.transpose(0, 1).clone(memory_format=torch.contiguous_format)
            replace_parameter(layer, scale_attr_name, bs_kn)
            layer._ilu_block_scale_kn_transposed = True
            return

        _b_fp8, bs = ixfops.fp8_weight_block_to_channel_requant(
            weight.data, block_scale.data, gn, gk, fp8_output=weight.data
        )

        # Overwrite the block scale parameter: base ``apply_weights`` re-reads the
        # weight (requantized in place above) and (weight_scale_inv or
        # weight_scale) and hands the latter in as ``Bs`` — now the [N]
        # per-channel scale — so no new weight buffer / flag is needed.
        replace_parameter(layer, scale_attr_name, bs)

        if not is_bmm:
            return

        # ``wo_a`` (is_bmm) with geometry: build the load-time grouped zero-copy
        # views the fp8 einsum consumes. The flat weight is
        # ``[N, R] = [G*D, heads_per_group*head_dim]`` and ``bs`` is the flat
        # per-channel ``[N]`` scale.
        #   bmm_b_fp8 [G, D, R] e4m3, contiguous (fp8_per_channel_einsum ``b``).
        #   bmm_bs    [G, D]   fp32, read-safe row stride (``Bs``).
        G = int(bmm_geom.n_local_groups)
        D = int(bmm_geom.o_lora_rank)
        R = int(bmm_geom.heads_per_group) * int(bmm_geom.head_dim)
        N = G * D
        if R % 64 != 0 or R < 128:
            raise ValueError(
                "IluFp8BlockScaledMMKernel wo_a (is_bmm) requires R = "
                f"heads_per_group*head_dim to be a multiple of 64 and >= 128, "
                f"got R={R}."
            )
        if tuple(weight.shape) != (N, R):
            raise ValueError(
                "IluFp8BlockScaledMMKernel wo_a (is_bmm) weight shape "
                f"{tuple(weight.shape)} does not match bmm_geom "
                f"(n_local_groups={G}, o_lora_rank={D}, R={R}) -> expected "
                f"[{N}, {R}]."
            )

        layer.bmm_b_fp8 = weight.data.view(G, D, R)

        # Read-safe ``Bs`` for fp8_per_channel_einsum: last dim contiguous and
        # row stride >= ceil(D/128)*128. ``D = o_lora_rank`` is 128-aligned in
        # DeepSeek-V4, so the contiguous ``[G, D]`` view already qualifies; only
        # a non-128-aligned ``D`` needs a copy into a padded read-safe buffer.
        bs_gd = bs.view(G, D)
        safe_stride = ((D + 127) // 128) * 128
        if bs_gd.stride(1) == 1 and bs_gd.stride(0) >= safe_stride:
            layer.bmm_bs = bs_gd
        else:
            bs_safe = ixfops.alloc_readsafe_scale(G, D, device=bs_gd.device)
            bs_safe.copy_(bs_gd)
            layer.bmm_bs = bs_safe

    def apply_clamped_swiglu(
        self, layer: torch.nn.Module, gate_up: torch.Tensor, limit: float
    ) -> torch.Tensor | None:
        """Use the down projection's per-channel weights with a prequantized activation."""
        import ixformer.inference.functions as ixfops

        from vllm_iluvatar.model_executor.layers.quantization.common.fp8_input import (
            try_quantize_clamped_swiglu,
        )

        params = self._get_layer_params(layer)
        if params.block_scale.ndim != 1:
            return None
        act = try_quantize_clamped_swiglu(layer, gate_up, limit)
        if act is None:
            return None
        return ixfops.fp8_per_channel_mm(
            act.values, params.weight, act.scales.view(-1), params.block_scale
        ).to(self.config.out_dtype)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | Fp8LinearInput,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not isinstance(x, Fp8LinearInput):
            return super().apply_weights(layer, x, bias, **kwargs)

        # A fused producer may have no BF16 result. Consume its output inside
        # the normal linear call, before TP reduction or indexer side effects.
        import ixformer.inference.functions as ixfops

        q, scale = x
        params = self._get_layer_params(layer)
        weight, weight_scale = params.weight, params.block_scale
        if (
            q.ndim != 2
            or q.dtype != torch.float8_e4m3fn
            or q.size(1) != weight.size(1)
            or scale.dtype != torch.float32
            or scale.shape != (q.size(0),)
            or not q.is_contiguous()
            or not scale.is_contiguous()
            or q.device != scale.device
            or q.device != weight.device
            or weight_scale.ndim != 1
            or weight_scale.numel() != weight.size(0)
        ):
            raise ValueError("Invalid FP8 per-token activation or per-channel weight")
        out = ixfops.fp8_per_channel_mm(q, weight, scale, weight_scale)
        out = out.to(self.config.out_dtype)
        return out if bias is None else (out + bias).to(self.config.out_dtype)

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        # Layouts handed in by the base ``apply_weights`` after the load-time
        # requant:
        #   A  [M, K]      bf16/fp16   raw activation (apply_input_quant=False,
        #                              so ``As`` is an unused placeholder).
        #   B  [N, K]      fp8_e4m3    per-output-channel requantized weight.
        #   Bs [N]         fp32        per-output-channel weight scale.
        # A layer skipped by ``process_weights_after_loading`` still carries a
        # 2-D block scale here; feeding that to ``fp8_per_channel_mm`` (which
        # wants ``[N]``) would be silently wrong rather than an error.
        if Bs.dim() == 2 and _native_block_scaled_enabled():
            expected_shape = (int(A.shape[1]) // 128, (int(B.shape[0]) + 127) // 128)
            if tuple(Bs.shape) != expected_shape:
                raise RuntimeError(
                    "IluFp8BlockScaledMMKernel native block-scaled path expects "
                    f"transposed Bs shape {expected_shape}, got {tuple(Bs.shape)}."
                )
            return fp8_block_scaled_linear(A, B, Bs, out_dtype=self.config.out_dtype)
        if Bs.dim() != 1:
            raise RuntimeError(
                "IluFp8BlockScaledMMKernel.apply_block_scaled_mm expects a "
                f"per-channel [N] weight scale, got shape {list(Bs.shape)}. The "
                "load-time requant did not run for this layer."
            )
        # Deferred import keeps ixformer off the non-ivcore30 eager import path
        # (matches the patch/is_supported arch gate).
        import ixformer.inference.functions as ixfops

        prequant = _lookup_activation_prequant(A)
        # Unquantized decode only: fused quant+pack+ gemv TN_V2.
        # Prefetched plain FP8 always stays on the mm path below.
        if prequant is None:
            gemv_out = _apply_fp8_per_channel_gemv_nt_v2(
                A, B, Bs, out_dtype=self.config.out_dtype, ixfops=ixfops
            )
            if gemv_out is not None:
                return gemv_out

        # ``fp8_per_token_dynamic_scaled`` only requires the last dim contiguous
        # (``stride(-1) == 1``), which the base ``apply_weights`` guarantees via
        # ``x.view(-1, x.shape[-1])`` — no explicit ``.contiguous()`` needed.
        # A V4.1 pre-norm kernel may already have produced this exact quant for
        # ``A`` (bit-identical, same hidden-state storage); reuse it when present.
        if prequant is not None:
            a_fp8, a_scale = prequant
        else:
            from .linear_extensions import get_linear_extension

            extension = get_linear_extension()
            quantized = None if extension is None else extension.quantize(A)
            if quantized is None:
                a_fp8, a_scale = ixfops.fp8_per_token_dynamic_scaled(A)
            else:
                a_fp8, a_scale = quantized
        from .linear_extensions import get_linear_extension

        extension = get_linear_extension()
        if extension is None:
            out = ixfops.fp8_per_channel_mm(a_fp8, B, a_scale, Bs)
        else:
            target = extension.output_target(self, A, B)
            out = ixfops.fp8_per_channel_mm(a_fp8, B, a_scale, Bs, output=target)
        return out.to(self.config.out_dtype)

    def _apply_block_scaled_mm_torch(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-torch block-scaled dequant+matmul reference (NOT on the runtime
        path).

        Retained for a future block-GEMM reference. It expects the original
        block-scaled layout (``B`` e4m3 [N, K], ``Bs`` block scale
        [N/gn, K/gk]) and is therefore incompatible with the per-channel weights
        produced by ``process_weights_after_loading``; construct a kernel without
        requant (or feed block-layout tensors directly) to use it.

        Semantics match the community base class / Triton kernel
        (``output = dequant(A) @ dequant(B).T``): within each K-block the scalar
        scale factors out of the dot product, so dequantizing up front then a
        single matmul is numerically identical to the per-block tiled
        dequant+accumulate (see
        ``tests/kernels/quant_utils.py::native_w8a8_block_matmul``).
        """
        gn, gk = int(self.weight_group_shape[0]), int(self.weight_group_shape[1])

        # E8M0 scales are exponent-only; Iluvatar does not auto-decode them, so
        # upcast to fp32 in the adapter via a local torch equivalent.
        if Bs.dtype == torch.float8_e8m0fnu:
            Bs = _e8m0_to_fp32(Bs)
        Bs = Bs.to(torch.float32)

        a = A.to(torch.float32)
        b = B.to(torch.float32)
        M, K = a.shape
        N = b.shape[0]

        bs_full = Bs.repeat_interleave(gn, dim=0).repeat_interleave(gk, dim=1)[:N, :K]
        b = b * bs_full

        # Only dequantize the activation when it was actually fp8-quantized. On
        # the runtime (apply_input_quant=False) path A is already real bf16 and
        # As is a dummy placeholder, so it must be ignored.
        if self.apply_input_quant:
            if As.dtype == torch.float8_e8m0fnu:
                As = _e8m0_to_fp32(As)
            As = As.to(torch.float32)
            as_full = As.repeat_interleave(gk, dim=1)[:, :K]
            a = a * as_full

        out = torch.matmul(a, b.t())
        return out.to(self.config.out_dtype)
