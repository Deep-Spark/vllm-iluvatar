# SPDX-License-Identifier: Apache-2.0
"""Target-Prefill Sparse Attention Indexer path backed by shape-dispatched dsv41_kernels.ivcore11.sparse_indexer.

Imported lazily ONLY when ``should_bind_prefill_indexer_501`` is True
(``VLLM_ILU_DSV41_PREFILL_INDEXER_OPT=1`` on BI150 ``kv_producer`` TP1xPP8
DeepSeek-V4.1 target backbone). Keeps ``IluDeepseekV41Indexer.forward``'s
short-context bypass (``max_seq_len // compress_ratio <= 512``) and fast
``ds4_fused_indexer_q_rope_int8_quant`` query preparation, while dispatching
each Prefill chunk's split-INT8 scoring + Top-k chain between
``dsv41_kernels.ivcore11.sparse_indexer`` and ``ixformer`` according to BI-V150S shape
benchmarks.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
from dsv41_kernels.ivcore11 import sparse_indexer as dsv41_idx
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_iluvatar.model_executor.layers.sparse_attn_indexer import (
    IluSparseAttnIndexer,
    _indexer_logits_and_topk,
    ilu_sparse_attn_indexer,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
)

from .indexer_501_common import _can_use_501_split_int8, _select_candidate_blocks_501

logger = init_logger(__name__)

# BI-V150S replay crossover for L>20 candidate-block consumer chunks:
# <= 32768 KV states: dense bounded split-INT8 + initialized mask is 10~27% faster (1.0 overlap);
# > 32768 KV states (40K..160K+): group8 hybrid candidate scoring is 24~71% faster.
PREFILL_CONSUMER_DENSE_CROSSOVER = 32768

_ATTESTED_KEYS: set[tuple[int, str, str, str]] = set()


def _should_use_dsv41_plain_prefill(rows: int, max_kv_len: int) -> bool:
    """Return True iff ``dsv41_ops`` beats stock ``ixformer`` on plain split-INT8 prefill.

    On BI-V150S (``operator-replay/indexer_and_misc.json``), ``dsv41_ops`` is
    faster by -1.7% to -16.0% everywhere except two narrow regimes where
    ``ixformer`` is slightly faster by ~2.7%~3.5%:
      1. medium query chunks on short KV: ``128 <= rows <= 512`` and ``max_kv_len <= 4096``;
      2. ``65536 <= max_kv_len < 131072`` (e.g. ``81920`` states).
    """
    if 128 <= rows <= 512 and max_kv_len <= 4096:
        return False
    return not 65536 <= max_kv_len < 131072


def _maybe_attest_prefill_indexer(
    *,
    prefix: str,
    op_name: str,
    rows: int,
    max_kv_len: int,
    candidate_mode: str,
) -> None:
    attest_dir = os.environ.get("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", "").strip()
    if not attest_dir:
        return
    pid = os.getpid()
    key = (pid, prefix, op_name, candidate_mode)
    if key in _ATTESTED_KEYS:
        return
    _ATTESTED_KEYS.add(key)
    safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix)
    out_dir = Path(attest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"prefill-indexer-pid{pid}-{safe_prefix}-{candidate_mode}.json"
    out_file.write_text(
        json.dumps(
            {
                "pid": pid,
                "k_cache_prefix": prefix,
                "op": op_name,
                "candidate_mode": candidate_mode,
                "rows": int(rows),
                "max_kv_len": int(max_kv_len),
            },
            indent=2,
        )
        + "\n"
    )


def _run_stock_chunk(
    *,
    chunk,
    q_chunk: torch.Tensor,
    w_chunk: torch.Tensor,
    out_chunk: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    topk_tokens: int,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
) -> None:
    _indexer_logits_and_topk(
        is_prefill=True,
        candidate_blocks=candidate_blocks,
        candidate_block_size=candidate_block_size,
        candidate_write=candidate_write,
        q=q_chunk,
        cu_seqlens_q=chunk.cu_seqlens_q,
        cu_seqlens_kv=chunk.cu_seq_lens,
        kv_cache=kv_cache,
        block_table=chunk.block_table,
        weights=w_chunk,
        cu_seqlen_ks=chunk.cu_seqlen_ks,
        cu_seqlen_ke=chunk.cu_seqlen_ke,
        topk_tokens=topk_tokens,
        topk_indices_buffer=out_chunk,
        max_q_len=chunk.max_q_len,
        max_kv_len=chunk.max_kv_len,
        max_context_len=chunk.max_context_len,
        valid_lens=chunk.valid_lens,
        token_start=chunk.token_start,
        token_end=chunk.token_end,
        kv_scales=kv_scales,
    )


def ilu_dsv41_prefill_indexer_501(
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
        or md.num_decodes > 0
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

    if md.num_prefills > 0 and md.prefill is not None:
        for chunk in md.prefill.chunks:
            t0, t1 = chunk.token_start, chunk.token_end
            if chunk.max_context_len == 0 or t0 == t1:
                continue
            q_chunk = q[t0:t1]
            w_chunk = weights[t0:t1]
            out_chunk = topk_indices_buffer[t0:t1]
            rows = t1 - t0
            if not _can_use_501_split_int8(
                q_chunk, kv_cache, kv_scales, w_chunk, topk_tokens, out_chunk
            ):
                _run_stock_chunk(
                    chunk=chunk,
                    q_chunk=q_chunk,
                    w_chunk=w_chunk,
                    out_chunk=out_chunk,
                    kv_cache=kv_cache,
                    kv_scales=kv_scales,
                    topk_tokens=topk_tokens,
                    candidate_blocks=candidate_blocks,
                    candidate_block_size=candidate_block_size,
                    candidate_write=candidate_write,
                )
                continue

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
                    eager_dense_crossover=PREFILL_CONSUMER_DENSE_CROSSOVER,
                    cu_seqlen_ks=chunk.cu_seqlen_ks,
                    cu_seqlen_ke=chunk.cu_seqlen_ke,
                )
                mode = (
                    "consumer_dense"
                    if chunk.max_kv_len <= PREFILL_CONSUMER_DENSE_CROSSOVER
                    else "consumer_group8"
                )
                _maybe_attest_prefill_indexer(
                    prefix=k_cache_prefix,
                    op_name="dsv41_kernels.ivcore11.sparse_indexer.dsa_hybrid_consumer_topk",
                    rows=rows,
                    max_kv_len=chunk.max_kv_len,
                    candidate_mode=mode,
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
                _maybe_attest_prefill_indexer(
                    prefix=k_cache_prefix,
                    op_name="dsv41_kernels.ivcore11.sparse_indexer.l20_shortlist_writer",
                    rows=rows,
                    max_kv_len=chunk.max_kv_len,
                    candidate_mode="writer",
                )
            elif candidate_blocks is None:
                if _should_use_dsv41_plain_prefill(rows, chunk.max_kv_len):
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
                    _maybe_attest_prefill_indexer(
                        prefix=k_cache_prefix,
                        op_name="dsv41_kernels.ivcore11.sparse_indexer.dsa_indexer_mqa_logits_split_bounded",
                        rows=rows,
                        max_kv_len=chunk.max_kv_len,
                        candidate_mode="plain",
                    )
                else:
                    _run_stock_chunk(
                        chunk=chunk,
                        q_chunk=q_chunk,
                        w_chunk=w_chunk,
                        out_chunk=out_chunk,
                        kv_cache=kv_cache,
                        kv_scales=kv_scales,
                        topk_tokens=topk_tokens,
                        candidate_blocks=candidate_blocks,
                        candidate_block_size=candidate_block_size,
                        candidate_write=candidate_write,
                    )
                    _maybe_attest_prefill_indexer(
                        prefix=k_cache_prefix,
                        op_name="ixformer.dsa_indexer_mqa_logits_split",
                        rows=rows,
                        max_kv_len=chunk.max_kv_len,
                        candidate_mode="plain_stock_window",
                    )
            else:
                _run_stock_chunk(
                    chunk=chunk,
                    q_chunk=q_chunk,
                    w_chunk=w_chunk,
                    out_chunk=out_chunk,
                    kv_cache=kv_cache,
                    kv_scales=kv_scales,
                    topk_tokens=topk_tokens,
                    candidate_blocks=candidate_blocks,
                    candidate_block_size=candidate_block_size,
                    candidate_write=candidate_write,
                )

    return topk_indices_buffer


def ilu_dsv41_prefill_indexer_501_fake(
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
    op_name="ilu_dsv41_prefill_indexer_501",
    op_func=ilu_dsv41_prefill_indexer_501,
    mutates_args=[
        "kv_cache",
        "topk_indices_buffer",
        "candidate_blocks",
        "owned_logits",
        "previous_extent",
    ],
    fake_impl=ilu_dsv41_prefill_indexer_501_fake,
    dispatch_key=current_platform.dispatch_key,
)


class PrefillTargetSparseAttnIndexer501(IluSparseAttnIndexer):
    """Target-Prefill subclass invoking ``ilu_dsv41_prefill_indexer_501``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.info_once(
            "Enabled CoreX 5.0.1 target Prefill Indexer optimization "
            "(VLLM_ILU_DSV41_PREFILL_INDEXER_OPT=1, consumer_dense_crossover=%d).",
            PREFILL_CONSUMER_DENSE_CROSSOVER,
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
        skip_k_cache_insert: bool = False,
    ):
        return torch.ops.vllm.ilu_dsv41_prefill_indexer_501(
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
            None,
            None,
        )
