# SPDX-License-Identifier: Apache-2.0
"""Per-attention dispatch. Declines delegate to the original instance."""

from functools import partial

from ixformer.inference.functions.models import deepseek_v41 as ixfops
from vllm import envs

from ....attention import (
    _dp8_fast_ops_if_enabled,
    _tiled_index_rows,
    indexer_kv_dtype,
)
from .indexer import bind_indexer
from .wo import bind_wo


def _insert(
    attn, ops, original, q, kv, positions, attn_metadata, *, quantize_query=True
):
    _dp8_fast = _dp8_fast_ops_if_enabled() if quantize_query else None
    swa = (
        attn_metadata.get(attn.swa_cache_layer.prefix)
        if isinstance(attn_metadata, dict)
        else None
    )
    if (
        quantize_query
        and swa is not None
        and attn.kv_cache_dtype == "fp8_e4m3"
        and envs.VLLM_ILU_V41_FUSED_Q_QUANT
        and hasattr(attn, "_q_fp8_pt")
        and hasattr(attn, "_q_scale_pt")
        and swa.num_decode_tokens == 0
        and swa.num_prefills > 0
        and not (
            _dp8_fast is not None
            and _dp8_fast.FAST_QKV
            and q.shape[0] > 16
            and q.dtype == kv.dtype
            and q.shape[1:] == (64, 512)
            and q.is_contiguous()
            and kv.is_contiguous()
            and attn.cos_sin.shape[1] == 64
        )
    ):
        n = q.shape[0]
        attn._prefill_q_source = None
        if ops.maybe_prefill_qwrite(
            q,
            kv,
            attn.swa_cache_layer.kv_cache,
            attn.kv_scale,
            attn._padded_insert_slots(swa.slot_mapping, n),
            positions,
            attn.cos_sin,
            attn._q_fp8_pt[:n],
            attn._q_scale_pt[:n],
        ):
            attn._prefill_q_source = (q.data_ptr(), n, q.stride(0) * q.element_size())
            return q
    if not quantize_query:
        return original(q, kv, positions, attn_metadata, quantize_query=False)
    return original(q, kv, positions, attn_metadata)


def _fmha(
    attn,
    ops,
    original,
    q,
    swa_indices,
    swa_lens,
    extra_cache,
    extra_indices,
    extra_lens,
    output,
    use_fmhadsa=False,
    positions=None,
    cos_sin_cache=None,
    fuse_prefill_fp8_o_proj=False,
):
    _dp8_fast = _dp8_fast_ops_if_enabled() if fuse_prefill_fp8_o_proj else None
    use_fused_dp8_fmha = (
        fuse_prefill_fp8_o_proj
        and _dp8_fast is not None
        and _dp8_fast.FAST_FMHADSA_FUSED_INV_ROPE
        and positions is not None
        and attn.n_local_groups == 8
    )
    if not use_fmhadsa or q.shape[1] != 64 or q.shape[0] < 512 or use_fused_dp8_fmha:
        return original(
            q,
            swa_indices,
            swa_lens,
            extra_cache,
            extra_indices,
            extra_lens,
            output,
            use_fmhadsa,
            positions,
            cos_sin_cache,
            fuse_prefill_fp8_o_proj=fuse_prefill_fp8_o_proj,
        )
    # Both FP8 pools reserve a zeroed first page at bind time. Masked
    # rows may read slot zero (PrefillKernels FiniteRowZero contract).
    args = (
        *attn._fp8_query(q),
        attn.swa_cache_layer.kv_cache,
        attn._tile_window(swa_indices),
        output,
        attn.scale,
        attn.kv_scale,
        swa_lens,
        attn.attn_sink,
        extra_cache,
        None if extra_indices is None else _tiled_index_rows(extra_indices),
        extra_lens,
    )
    if not ops.maybe_prefill_fmha(*args):
        ixfops.fmhadsa(*args, backend="ixformer_native")
    return False  # Neither FMHA reader applies inverse RoPE.


def bind_attention(attn, ops):
    if envs.VLLM_ILU_V41_PREFILL_FP8_O_PROJ:
        bind_wo(attn, ops)
    if ops.qwrite_active():
        attn._fused_qnorm_rope_kv_insert = partial(
            _insert, attn, ops, attn._fused_qnorm_rope_kv_insert
        )
    if ops.fmha_active():
        attn._sparse_fp8_pt_mla = partial(_fmha, attn, ops, attn._sparse_fp8_pt_mla)
    if (
        ops.indexer_active()
        and indexer_kv_dtype() == "fp8"
        and attn.indexer is not None
    ):
        bind_indexer(attn.indexer.indexer_op, ops)
