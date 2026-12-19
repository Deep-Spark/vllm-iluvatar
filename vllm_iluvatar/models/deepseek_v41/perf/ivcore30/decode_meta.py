# SPDX-License-Identifier: Apache-2.0
"""CQ (ivcore30) fused decode metadata helpers for V4.1 indexer and sparse MLA."""

from __future__ import annotations

from functools import partial

import numpy as np
import torch
from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping

from vllm_iluvatar.ilu_util.arch import is_ivcore30
from vllm_iluvatar.models.deepseek_v41.sparse_mla import (
    IluDeepseekV4FlashMLABackend,
    IluDeepseekV4FlashMLAMetadata,
    IluDeepseekV4FlashMLAMetadataBuilder,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepSeekV32IndexerDecodeMetadata,
    IluDeepseekV32IndexerMetadata,
    IluDeepseekV41IndexerBackend,
    IluDeepseekV41IndexerMetadataBuilder,
    IluDeepseekV41IndexerRatio2Backend,
    indexer_kv_dtype,
)

_UNSET = object()
_SPARSE_INDEXER: object = _UNSET


def _load_sparse_indexer():
    global _SPARSE_INDEXER
    if _SPARSE_INDEXER is _UNSET:
        if not is_ivcore30():
            _SPARSE_INDEXER = None
        else:
            try:
                from dsv41_kernels.ivcore30 import sparse_indexer

                if hasattr(sparse_indexer, "decode_indexer_spans_out") and hasattr(
                    sparse_indexer, "compressed_slot_mapping_out"
                ):
                    _SPARSE_INDEXER = sparse_indexer
                else:
                    _SPARSE_INDEXER = None
            except (ImportError, OSError, RuntimeError):
                _SPARSE_INDEXER = None
    return _SPARSE_INDEXER


def _ranges_overlap(tensors: tuple[torch.Tensor, ...]) -> bool:
    regions = sorted(
        (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors
    )
    return any(left[1] > right[0] for left, right in zip(regions, regions[1:]))


def try_decode_indexer_spans(
    builder,
    common_attn_metadata,
    num_decodes: int,
    decode_lens: torch.Tensor,
    num_decode_tokens: int,
    metadata_cls,
    *,
    capturing: bool = False,
):
    """Build uniform decode indexer spans in a single CQ kernel when eligible."""
    cm = common_attn_metadata
    n, t, q = num_decodes, num_decode_tokens, cm.max_query_len
    ratio = builder.compress_ratio
    if (
        capturing
        or builder.dcp_world_size != 1
        or cm.causal is not True
        or not 0 < n <= 64
        or not q
        or t != n * q
        or t >= 2**30
        or ratio < 1
        or ratio >= 2**31
        or (ratio & (ratio - 1)) != 0
        or not cm.seq_lens.is_cuda
        or t != cm.num_actual_tokens
        or n != cm.num_reqs
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    host = cm.query_start_loc_cpu.numpy()
    if len(host) != n + 1 or host[0] != 0 or not np.all(np.diff(host) == q):
        return None

    q_out = builder.cu_seqlens_q_buffer[: n + 1]
    kv = builder.cu_seqlens_kv_buffer[: n + 1]
    ks = builder.cu_seqlen_ks_buffer[:t]
    ke = builder.cu_seqlen_ke_buffer[:t]
    valid = builder.valid_lens_buffer[:t]
    need_compact = ratio > 1 or getattr(
        builder, "supports_draft_decode_metadata_update", False
    )
    compact = builder.decode_compressed_seq_lens_buffer[:n] if need_compact else None
    seq = cm.seq_lens[:n]
    qsl = cm.query_start_loc[: n + 1]

    tensors = (seq, qsl, q_out, kv, ks, ke, valid) + (
        (compact,) if compact is not None else ()
    )
    expected_numels = [n, n + 1, n + 1, n + 1, t, t, t] + (
        [n] if compact is not None else []
    )
    if any(
        x.dtype != torch.int32
        or not x.is_cuda
        or x.device != seq.device
        or x.ndim != 1
        or not x.is_contiguous()
        for x in tensors
    ):
        return None
    if [x.numel() for x in tensors] != expected_numels:
        return None

    pointers = tuple(x.data_ptr() for x in tensors)
    geometry = (n, t, pointers)
    if getattr(builder, "_v41_spans_geometry", None) != geometry:
        if _ranges_overlap(tensors):
            return None
        builder._v41_spans_geometry = geometry

    ops = _load_sparse_indexer()
    if ops is None:
        return None

    ops.decode_indexer_spans_out(seq, qsl, q_out, kv, ks, ke, valid, compact, ratio)
    uniform_offsets = getattr(builder, "uniform_score_offsets", {})
    uniform_score_q = uniform_offsets[q][: n + 1] if q in uniform_offsets else None
    return metadata_cls(
        block_table=cm.block_table_tensor[:n, ...],
        seq_lens=compact if compact is not None else seq,
        decode_lens=decode_lens,
        requires_padding=False,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
        valid_lens=valid,
        cu_seqlens_kv=kv,
        cu_seqlens_q=q_out,
        max_context_len=builder.max_decode_context_len,
        max_q_len=q,
        max_kv_len=builder.max_decode_context_len,
        # Pre-populated by IluDeepseekV41IndexerMetadataBuilder.build() before build_decode_metadata().
        per_req_decode_lens=builder.per_req_decode_lens_buffer[:n],
        decode_is_uniform=True,
        score_q_is_complete=True,
        uniform_score_q=uniform_score_q,
        write_max_decode_len=q,
    )


def compressed_slot_mapping(
    original,
    count: int,
    source: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    pages: torch.Tensor,
    block_size: int,
    compress_ratio: int,
    *,
    out: torch.Tensor,
    clamp_pages: bool = True,
    capturing: bool = False,
) -> torch.Tensor:
    """Compute compressed slot mapping with CQ fused kernel when eligible."""
    n = seq_lens.numel()
    tensors = (source, query_start_loc, seq_lens, pages, out)
    if (
        not capturing
        and 0 < n <= 2**31 - 21
        and 0 < count <= source.numel()
        and source.ndim == out.ndim == seq_lens.ndim == 1
        and query_start_loc.shape == (n + 1,)
        and count <= out.numel() < 2**29 - 64
        and pages.ndim == 2
        and pages.shape[0] >= n
        and 0 < pages.shape[1] <= 2**30
        and pages.stride(1) == 1
        and pages.stride(0) >= pages.shape[1]
        and pages.stride(0) < 2**31
        and 0 < block_size < 2**31
        and (block_size & (block_size - 1)) == 0
        and 0 < compress_ratio < 2**31
        and (compress_ratio & (compress_ratio - 1)) == 0
        and all(
            x.is_cuda
            and x.device == seq_lens.device
            and (x.is_contiguous() if x is not pages else True)
            for x in tensors
        )
        and (
            source.dtype,
            query_start_loc.dtype,
            seq_lens.dtype,
            pages.dtype,
            out.dtype,
        )
        == (torch.int64, torch.int32, torch.int32, torch.int32, torch.int64)
        and not torch.cuda.is_current_stream_capturing()
    ):
        lo, hi = out.data_ptr(), out.data_ptr() + out.numel() * 8
        overlap = any(
            x.data_ptr() < hi
            and lo
            < x.data_ptr()
            + (
                (x.shape[0] * x.stride(0)) * x.element_size()
                if x is pages
                else x.numel() * x.element_size()
            )
            for x in tensors[:-1]
        )
        if not overlap:
            ops = _load_sparse_indexer()
            if ops is not None:
                ops.compressed_slot_mapping_out(
                    source,
                    query_start_loc,
                    seq_lens,
                    pages,
                    out,
                    count,
                    block_size,
                    compress_ratio,
                    clamp_pages,
                )
                return out[:count]
    return original(
        count,
        source,
        query_start_loc,
        seq_lens,
        pages.clamp(min=0) if clamp_pages else pages,
        block_size,
        compress_ratio,
        out=out,
    )


class CQFlashMLAMetadataBuilder(IluDeepseekV4FlashMLAMetadataBuilder):
    """CQ-scoped FlashMLA metadata builder using fused compressed slot mapping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cq_capturing = False

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> IluDeepseekV4FlashMLAMetadata:
        previous = getattr(self, "_cq_capturing", False)
        self._cq_capturing = True
        try:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        finally:
            self._cq_capturing = previous

    def _compute_compressed_slot_mapping(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        block_size: int,
        clamp_pages: bool,
    ) -> torch.Tensor:
        cm = common_attn_metadata
        return compressed_slot_mapping(
            get_compressed_slot_mapping,
            cm.num_actual_tokens,
            cm.slot_mapping,
            cm.query_start_loc,
            cm.seq_lens,
            cm.block_table_tensor,
            block_size,
            self.compress_ratio,
            out=self.compressed_slot_mapping_buffer,
            clamp_pages=clamp_pages,
            capturing=getattr(self, "_cq_capturing", False),
        )


class CQFlashMLABackend(IluDeepseekV4FlashMLABackend):
    @staticmethod
    def get_builder_cls() -> type[CQFlashMLAMetadataBuilder]:
        return CQFlashMLAMetadataBuilder


class CQIndexerMetadataBuilder(IluDeepseekV41IndexerMetadataBuilder):
    """CQ-scoped indexer metadata builder using fused decode spans and slot mapping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cq_capturing = False

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> IluDeepseekV32IndexerMetadata:
        previous = getattr(self, "_cq_capturing", False)
        self._cq_capturing = True
        try:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        finally:
            self._cq_capturing = previous

    def _compute_compressed_slot_mapping(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        indexer_block_table: torch.Tensor,
    ) -> torch.Tensor:
        return compressed_slot_mapping(
            get_compressed_slot_mapping,
            common_attn_metadata.num_actual_tokens,
            common_attn_metadata.slot_mapping,
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            indexer_block_table,
            self.kv_cache_spec.num_states,
            self.compress_ratio,
            out=self.compressed_slot_mapping_buffer,
            clamp_pages=True,
            capturing=getattr(self, "_cq_capturing", False),
        )

    def build_decode_metadata(
        self, common_attn_metadata, num_decodes, decode_lens, num_decode_tokens
    ):
        fused = try_decode_indexer_spans(
            self,
            common_attn_metadata,
            num_decodes,
            decode_lens,
            num_decode_tokens,
            IluDeepSeekV32IndexerDecodeMetadata,
            capturing=getattr(self, "_cq_capturing", False),
        )
        if fused is not None:
            return fused
        return super().build_decode_metadata(
            common_attn_metadata, num_decodes, decode_lens, num_decode_tokens
        )


class CQIndexerBackend(IluDeepseekV41IndexerBackend):
    @staticmethod
    def get_builder_cls() -> type[CQIndexerMetadataBuilder]:
        return CQIndexerMetadataBuilder


class CQIndexerRatio2Backend(IluDeepseekV41IndexerRatio2Backend):
    @staticmethod
    def get_builder_cls() -> type[CQIndexerMetadataBuilder]:
        return CQIndexerMetadataBuilder


def cq_indexer_backend_cls(compress_ratio: int) -> type[AttentionBackend]:
    if indexer_kv_dtype() == "int8" and compress_ratio == 2:
        return CQIndexerRatio2Backend
    return CQIndexerBackend


def bind_cq_indexer_backend(k_cache) -> None:
    if k_cache is not None:
        k_cache.get_attn_backend = partial(
            cq_indexer_backend_cls, k_cache.compress_ratio
        )
