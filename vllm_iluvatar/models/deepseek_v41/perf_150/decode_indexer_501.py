# SPDX-License-Identifier: Apache-2.0
"""Target-Decode-only Sparse Attention Indexer path backed by dsv41_kernels.ivcore11.sparse_indexer.

Imported lazily ONLY when ``should_bind_decode_indexer_501`` is True
(``ILUVATAR_DSV41_DECODE_INDEXER_OPT=1`` on BI150 ``kv_consumer`` TP1xDP16/EP16
DeepSeek-V4.1 target backbone). Prefill (64), vision, and DSpark draft never
import this module.
"""

from __future__ import annotations

import torch
from dsv41_kernels.ivcore11 import sparse_indexer as dsv41_idx
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
    IluSparseAttnIndexer,
    ilu_sparse_attn_indexer,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
)

from .indexer_501_common import (
    _can_use_501_split_int8,
    _select_candidate_blocks_501,
)

logger = init_logger(__name__)

_DEVICE_SCRATCH: dict[tuple[int, int, int, int], dict[str, torch.Tensor]] = {}
_DEVICE_SCRATCH_CONFIG: dict[int, tuple[int, int, int]] = {}


def _get_device_scratch(
    device: torch.device,
    max_decode_rows: int | None = None,
    max_nblocks: int | None = None,
    max_seqs: int | None = None,
) -> dict[str, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cfg_rows, cfg_nblocks, cfg_seqs = _DEVICE_SCRATCH_CONFIG.get(
        dev_idx, (24, 131072, 8)
    )
    rows = max(cfg_rows, max_decode_rows or 24)
    nblocks = max(cfg_nblocks, max_nblocks or 131072)
    seqs = max(cfg_seqs, max_seqs or 8)
    _DEVICE_SCRATCH_CONFIG[dev_idx] = (rows, nblocks, seqs)
    key = (dev_idx, rows, nblocks, seqs)
    scratch = _DEVICE_SCRATCH.get(key)
    if scratch is None:
        stride_hybrid = (dsv41_idx.DECODE_HYBRID_CROSSOVER + 31) // 32 * 32
        stride_nb = max(
            (nblocks + 31) // 32 * 32,
            stride_hybrid,
        )
        shared_bf16 = torch.empty(
            (rows * stride_nb,), dtype=torch.bfloat16, device=device
        )
        scratch = {
            "hybrid_logits": shared_bf16[: rows * stride_hybrid].view(
                rows, stride_hybrid
            )[:, : dsv41_idx.DECODE_HYBRID_CROSSOVER],
            "metadata_flat": torch.empty((6 * rows,), dtype=torch.int32, device=device),
            "dense_ck": torch.empty((seqs + 1,), dtype=torch.int32, device=device),
            "selected": torch.empty((rows, 512), dtype=torch.int32, device=device),
            "topk_workspace": torch.empty(
                (2 * rows * 8 * 256,), dtype=torch.int32, device=device
            ),
            "l20_scores": shared_bf16.view(rows, stride_nb)[:, :nblocks],
            "l20_bounds_flat": torch.empty(
                (2 * rows,), dtype=torch.int32, device=device
            ),
        }
        _DEVICE_SCRATCH[key] = scratch
    return scratch


def ilu_dsv41_decode_indexer_501(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    owned_logits: torch.Tensor | None = None,
    previous_extent: torch.Tensor | None = None,
) -> torch.Tensor:
    assert topk_indices_buffer is not None
    forward_ctx = get_forward_context()
    attn_metadata = forward_ctx.attn_metadata
    if not isinstance(attn_metadata, dict):
        return topk_indices_buffer

    no_compile_layers = getattr(forward_ctx, "no_compile_layers", None)
    cache_layer = (
        no_compile_layers.get(k_cache_prefix)
        if isinstance(no_compile_layers, dict)
        else None
    )
    kv_scales = (
        cache_layer.kv_cache_scales
        if getattr(cache_layer, "split_indexer", False)
        else None
    )
    md = attn_metadata.get(k_cache_prefix)
    if (
        not isinstance(md, IluDeepseekV32IndexerMetadata)
        or not skip_k_cache_insert
        or kv_scales is None
    ):
        return ilu_sparse_attn_indexer(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q,
            k,
            weights,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            candidate_blocks,
            candidate_block_size,
            candidate_write,
            owned_logits,
            previous_extent,
        )

    scratch = _get_device_scratch(q.device)

    # 1. Target-Decode SWA replay prefill chunks (typically 128 query rows/request)
    if md.num_prefills > 0 and md.prefill is not None:
        for chunk in md.prefill.chunks:
            t0, t1 = chunk.token_start, chunk.token_end
            if chunk.max_context_len == 0 or t0 == t1:
                continue
            q_chunk = q[t0:t1]
            w_chunk = weights[t0:t1]
            out_chunk = topk_indices_buffer[t0:t1]
            if not _can_use_501_split_int8(
                q_chunk, kv_cache, kv_scales, w_chunk, topk_tokens, out_chunk
            ):
                return ilu_sparse_attn_indexer(
                    hidden_states,
                    k_cache_prefix,
                    kv_cache,
                    q,
                    k,
                    weights,
                    topk_tokens,
                    head_dim,
                    max_model_len,
                    total_seq_lens,
                    topk_indices_buffer,
                    skip_k_cache_insert,
                    candidate_blocks,
                    candidate_block_size,
                    candidate_write,
                    owned_logits,
                    previous_extent,
                )
            if (
                candidate_blocks is not None
                and not candidate_write
                and candidate_block_size == 8
                and candidate_blocks.shape[1] == 2048
            ):
                dsv41_idx.dsa_hybrid_consumer_topk(
                    q_chunk,
                    chunk.cu_seqlens_q,
                    chunk.cu_seq_lens,
                    kv_cache,
                    kv_scales,
                    chunk.block_table,
                    w_chunk,
                    chunk.valid_lens,
                    candidate_blocks[t0:t1],
                    out_chunk,
                    max_q_len=chunk.max_q_len,
                    max_kv_len=chunk.max_kv_len,
                    group=8,
                    decode=False,
                    crossover=dsv41_idx.DECODE_HYBRID_CROSSOVER,
                    eager_dense_crossover=dsv41_idx.EAGER_PREFILL_DENSE_CROSSOVER,
                    cu_seqlen_ks=chunk.cu_seqlen_ks,
                    cu_seqlen_ke=chunk.cu_seqlen_ke,
                )
            elif (
                candidate_blocks is not None
                and candidate_write
                and candidate_block_size == 8
            ):
                logits = dsv41_idx.dsa_indexer_mqa_logits_split(
                    q_chunk,
                    chunk.cu_seqlens_q,
                    chunk.cu_seq_lens,
                    kv_cache,
                    kv_scales,
                    chunk.block_table,
                    w_chunk,
                    max_q_len=chunk.max_q_len,
                    max_kv_len=chunk.max_kv_len,
                    max_context_len=chunk.max_context_len,
                    valid_lens=chunk.valid_lens,
                    bounded=True,
                )
                row_ke = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
                _select_candidate_blocks_501(
                    logits, row_ke, candidate_blocks[t0:t1], scratch=None
                )
                dsv41_idx.dsa_update_topk_indices(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    topk_tokens,
                    out_chunk,
                )
            elif candidate_blocks is None:
                logits = dsv41_idx.dsa_indexer_mqa_logits_split(
                    q_chunk,
                    chunk.cu_seqlens_q,
                    chunk.cu_seq_lens,
                    kv_cache,
                    kv_scales,
                    chunk.block_table,
                    w_chunk,
                    max_q_len=chunk.max_q_len,
                    max_kv_len=chunk.max_kv_len,
                    max_context_len=chunk.max_context_len,
                    valid_lens=chunk.valid_lens,
                    bounded=True,
                )
                dsv41_idx.dsa_update_topk_indices(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    topk_tokens,
                    out_chunk,
                )
            else:
                return ilu_sparse_attn_indexer(
                    hidden_states,
                    k_cache_prefix,
                    kv_cache,
                    q,
                    k,
                    weights,
                    topk_tokens,
                    head_dim,
                    max_model_len,
                    total_seq_lens,
                    topk_indices_buffer,
                    skip_k_cache_insert,
                    candidate_blocks,
                    candidate_block_size,
                    candidate_write,
                    owned_logits,
                    previous_extent,
                )

    # 2. Target-Decode steady/mixed decode batch (6/12/18/24 graph rows or ragged eager)
    if md.num_decodes > 0 and md.decode is not None:
        dec = md.decode
        num_decode_tokens = md.num_decode_tokens
        if dec.max_context_len == 0:
            topk_indices_buffer[:num_decode_tokens].fill_(-1)
            if candidate_blocks is not None and candidate_write:
                candidate_blocks[:num_decode_tokens].fill_(-1)
            return topk_indices_buffer

        q_dec = q[:num_decode_tokens]
        w_dec = weights[:num_decode_tokens]
        out_dec = topk_indices_buffer[:num_decode_tokens]
        if not _can_use_501_split_int8(
            q_dec, kv_cache, kv_scales, w_dec, topk_tokens, out_dec
        ):
            return ilu_sparse_attn_indexer(
                hidden_states,
                k_cache_prefix,
                kv_cache,
                q,
                k,
                weights,
                topk_tokens,
                head_dim,
                max_model_len,
                total_seq_lens,
                topk_indices_buffer,
                skip_k_cache_insert,
                candidate_blocks,
                candidate_block_size,
                candidate_write,
                owned_logits,
                previous_extent,
            )

        if (
            candidate_blocks is not None
            and not candidate_write
            and candidate_block_size == 8
            and candidate_blocks.shape[1] == 2048
        ):
            use_prealloc = (
                num_decode_tokens <= scratch["hybrid_logits"].shape[0]
                and dec.cu_seqlens_q.numel() <= scratch["dense_ck"].numel()
            )
            dsv41_idx.dsa_hybrid_consumer_topk(
                q_dec,
                dec.cu_seqlens_q,
                dec.cu_seqlens_kv,
                kv_cache,
                kv_scales,
                dec.block_table,
                w_dec,
                dec.valid_lens,
                candidate_blocks[:num_decode_tokens],
                out_dec,
                max_q_len=dec.max_q_len,
                max_kv_len=dec.max_kv_len,
                group=8,
                decode=True,
                crossover=dsv41_idx.DECODE_HYBRID_CROSSOVER,
                scratch=scratch if use_prealloc else None,
            )
        elif (
            candidate_blocks is not None
            and candidate_write
            and candidate_block_size == 8
        ):
            logits_buf = owned_logits
            if logits_buf is None:
                lbuf = getattr(cache_layer, "logits_buffer", None)
                if lbuf is not None and num_decode_tokens <= lbuf.shape[0]:
                    logits_buf = lbuf[:num_decode_tokens, : dec.max_context_len]
            logits = dsv41_idx.dsa_indexer_mqa_logits_split(
                q_dec,
                dec.cu_seqlens_q,
                dec.cu_seqlens_kv,
                kv_cache,
                kv_scales,
                dec.block_table,
                w_dec,
                max_q_len=dec.max_q_len,
                max_kv_len=dec.max_kv_len,
                max_context_len=dec.max_context_len,
                valid_lens=dec.valid_lens,
                logits=logits_buf,
                bounded=True,
            )
            row_ke = (
                dec.valid_lens
                if torch.cuda.is_current_stream_capturing()
                else (dec.cu_seqlen_ke - dec.cu_seqlen_ks)
            )
            _select_candidate_blocks_501(
                logits, row_ke, candidate_blocks[:num_decode_tokens], scratch=scratch
            )
            dsv41_idx.dsa_update_topk_indices(
                logits, dec.cu_seqlen_ks, dec.cu_seqlen_ke, topk_tokens, out_dec
            )
        elif candidate_blocks is None:
            logits_buf = owned_logits
            if logits_buf is None:
                lbuf = getattr(cache_layer, "logits_buffer", None)
                if lbuf is not None and num_decode_tokens <= lbuf.shape[0]:
                    logits_buf = lbuf[:num_decode_tokens, : dec.max_context_len]
            logits = dsv41_idx.dsa_indexer_mqa_logits_split(
                q_dec,
                dec.cu_seqlens_q,
                dec.cu_seqlens_kv,
                kv_cache,
                kv_scales,
                dec.block_table,
                w_dec,
                max_q_len=dec.max_q_len,
                max_kv_len=dec.max_kv_len,
                max_context_len=dec.max_context_len,
                valid_lens=dec.valid_lens,
                logits=logits_buf,
                bounded=True,
            )
            dsv41_idx.dsa_update_topk_indices(
                logits, dec.cu_seqlen_ks, dec.cu_seqlen_ke, topk_tokens, out_dec
            )
        else:
            return ilu_sparse_attn_indexer(
                hidden_states,
                k_cache_prefix,
                kv_cache,
                q,
                k,
                weights,
                topk_tokens,
                head_dim,
                max_model_len,
                total_seq_lens,
                topk_indices_buffer,
                skip_k_cache_insert,
                candidate_blocks,
                candidate_block_size,
                candidate_write,
                owned_logits,
                previous_extent,
            )

    return topk_indices_buffer


def ilu_dsv41_decode_indexer_501_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool = False,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    owned_logits: torch.Tensor | None = None,
    previous_extent: torch.Tensor | None = None,
) -> torch.Tensor:
    assert topk_indices_buffer is not None
    return topk_indices_buffer


direct_register_custom_op(
    op_name="ilu_dsv41_decode_indexer_501",
    op_func=ilu_dsv41_decode_indexer_501,
    mutates_args=[
        "kv_cache",
        "topk_indices_buffer",
        "candidate_blocks",
        "owned_logits",
        "previous_extent",
    ],
    fake_impl=ilu_dsv41_decode_indexer_501_fake,
    dispatch_key=current_platform.dispatch_key,
)


class DecodeTargetSparseAttnIndexer501(IluSparseAttnIndexer):
    """Target-Decode-only subclass invoking ``ilu_dsv41_decode_indexer_501``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Preallocate shared device scratch outside graph-capture stream so
        # neither CUDA Graph capture nor eager mixed steps allocate per step.
        if self.topk_indices_buffer is not None and self.topk_indices_buffer.is_cuda:
            max_seqs = max(8, int(kwargs.get("max_num_decode_seqs", 0) or 0))
            max_decode_rows = max(
                24,
                int(kwargs.get("max_num_decode_seqs", 0) or 0) * 6,
                max(self._owned_decode_tokens, default=0),
            )
            max_nblocks = max(131072, (int(self.max_model_len) + 7) // 8)
            _get_device_scratch(
                self.topk_indices_buffer.device,
                max_decode_rows=max_decode_rows,
                max_nblocks=max_nblocks,
                max_seqs=max_seqs,
            )
        logger.info_once(
            "Enabled CoreX 5.0.1 target Decode Indexer optimization "
            "(ILUVATAR_DSV41_DECODE_INDEXER_OPT=1, hybrid crossover=%d).",
            dsv41_idx.DECODE_HYBRID_CROSSOVER,
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
        skip_k_cache_insert: bool = False,
    ):
        owned_logits = previous_extent = None
        if self._owned_decode_tokens:
            metadata = get_forward_context().attn_metadata
            if isinstance(metadata, dict):
                md = metadata.get(self.k_cache.prefix)
                if (
                    isinstance(md, IluDeepseekV32IndexerMetadata)
                    and md.num_prefills == 0
                    and md.decode is not None
                    and not md.decode.requires_padding
                    and md.num_decode_tokens in self._owned_decode_tokens
                ):
                    owned_logits = self._owned_decode_logits[
                        : md.num_decode_tokens, : self.max_model_len
                    ]
                    previous_extent = self._owned_decode_extent[: md.num_decode_tokens]
        return torch.ops.vllm.ilu_dsv41_decode_indexer_501(
            hidden_states,
            self.k_cache.prefix,
            self.k_cache.kv_cache,
            q_quant,
            k,
            weights,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert or skip_k_cache_insert,
            self.candidate_blocks,
            self.candidate_block_size,
            self.candidate_write,
            owned_logits,
            previous_extent,
        )
