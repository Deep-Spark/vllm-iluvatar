# SPDX-License-Identifier: Apache-2.0
"""FP8 prefill chunk scheduling and bounded fallback for the TG300 producer."""

from __future__ import annotations

from functools import partial

import torch
from ixformer.inference.functions.models.deepseek_v41.indexer.fp8.indexer_mqa_topk_fp8 import (
    indexer_mqa_topk_fp8,
)
from vllm import envs
from vllm.forward_context import get_forward_context

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_indexer_metadata import (
    DP8IndexerBackend as IluDeepseekV41IndexerBackend,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_indexer_metadata import (
    DP8IndexerMetadataBuilder as IluDeepseekV41IndexerMetadataBuilder,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_indexer_metadata import (
    split_indexer_prefill_chunks,
)


def _indexer_max_context() -> int:
    try:
        from dsv41_kernels import prefill_300

        return int(getattr(prefill_300, "_INDEXER_MAX_CONTEXT", 131072))
    except Exception:
        return 131072


class ProducerIndexerBuilder(IluDeepseekV41IndexerMetadataBuilder):
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        md = super().build(common_prefix_len, common_attn_metadata, fast_build)
        # Keep the original budgeted schedule intact: a single cache can
        # serve both producer FP8 scoring and ordinary candidate readers.
        if md.num_decodes or not md.num_prefills or md.pcp_world_size != 1:
            return md
        ordinary = md.prefill.chunks
        if len(ordinary) <= 1:
            return md
        common = common_attn_metadata
        loc = common.query_start_loc_cpu[: md.num_prefills + 1]
        seq = common.seq_lens_cpu_upper_bound[: md.num_prefills]
        specs = self.split_prefill_chunks(
            seq // self.compress_ratio if self.compress_ratio > 1 else seq,
            torch.diff(loc),
            self.max_prefill_buffer_size,
            envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024,
        )
        if len(specs) < len(ordinary):
            md.prefill.producer_chunks = [
                self.build_one_prefill_chunk(
                    reqs, rows, loc, seq, md.block_table, skip_kv_gather=rows.start > 0
                )
                for reqs, rows in specs
            ]
        return md

    @staticmethod
    def split_prefill_chunks(
        seq_lens_cpu, query_lens_cpu, workspace_size, max_logits_bytes, request_offset=0
    ):
        max_ctx = _indexer_max_context()
        merge_limit = 16384 if max_ctx > 131072 else 8192
        if (
            not seq_lens_cpu.numel()
            or int(query_lens_cpu.sum()) < 256
            or int(seq_lens_cpu.max()) > max_ctx
        ):
            return split_indexer_prefill_chunks(
                seq_lens_cpu,
                query_lens_cpu,
                workspace_size,
                max_logits_bytes,
                request_offset,
            )
        # The baseline splitter counts FP32 elements. 960 MiB there represents
        # the same number of elements as 480 MiB of BF16 logits.
        chunks = split_indexer_prefill_chunks(
            seq_lens_cpu, query_lens_cpu, workspace_size, 960 << 20, request_offset
        )
        result = []
        for requests, rows in chunks:
            if requests.stop - requests.start == 1:
                length = int(query_lens_cpu[requests.start - request_offset])
                if length <= merge_limit:
                    if rows.start == 0:
                        result.append((requests, slice(0, length)))
                    continue
            result.append((requests, rows))
        return result


class ProducerIndexerBackend(IluDeepseekV41IndexerBackend):
    @staticmethod
    def get_builder_cls():
        return ProducerIndexerBuilder


def _producer_backend():
    return ProducerIndexerBackend


def bind_indexer(op, ops):
    if op.candidate_blocks is not None or not op.skip_k_cache_insert:
        return
    op.k_cache.get_attn_backend = _producer_backend
    op.forward = partial(_score, op, ops, op.forward)


def _score(
    op, ops, original, hidden_states, q_quant, k, weights, skip_k_cache_insert=False
):
    metadata = get_forward_context().attn_metadata
    cache = op.k_cache
    md = metadata.get(cache.prefix) if isinstance(metadata, dict) else None
    if (
        md is None
        or md.num_decodes
        or not md.num_prefills
        or md.pcp_world_size != 1
        or op.candidate_blocks is not None
        or k is not None
        or not op.skip_k_cache_insert
        or cache.kv_cache.dtype != torch.uint8
        or isinstance(q_quant, tuple)
    ):
        return original(hidden_states, q_quant, k, weights, skip_k_cache_insert)
    out = op.topk_indices_buffer
    for chunk in getattr(md.prefill, "producer_chunks", md.prefill.chunks):
        rows = slice(chunk.token_start, chunk.token_end)
        if chunk.max_context_len == 0:
            out[rows].fill_(-1)
            continue
        if chunk.token_start == chunk.token_end:
            continue
        score_prefill(
            ops,
            indexer_mqa_topk_fp8,
            q_quant[rows],
            chunk.cu_seqlens_q,
            chunk.cu_seq_lens,
            cache.kv_cache,
            chunk.block_table,
            weights[rows],
            chunk.cu_seqlen_ks,
            chunk.cu_seqlen_ke,
            op.topk_tokens,
            out[rows],
            max_q_len=chunk.max_q_len,
            max_kv_len=chunk.max_kv_len,
            max_context_len=chunk.max_context_len,
            valid_lens=chunk.valid_lens,
            previous_extent=None,
            logits=None,
            backend=envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND,
        )
    return out


def score_prefill(
    ops,
    fallback,
    *args,
    max_q_len,
    max_kv_len,
    max_context_len,
    valid_lens,
    previous_extent,
    **kwargs,
):
    if ops.maybe_prefill_indexer(
        *args, max_q_len, max_kv_len, max_context_len, valid_lens, previous_extent, True
    ):
        return
    _indexer_mqa_topk_fp8_budget_safe(
        fallback,
        *args,
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
        max_context_len=max_context_len,
        valid_lens=valid_lens,
        previous_extent=previous_extent,
        **kwargs,
    )


def _indexer_mqa_topk_fp8_budget_safe(
    score,
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    *,
    max_q_len: int,
    max_kv_len: int,
    max_context_len: int,
    valid_lens: torch.Tensor,
    logits: torch.Tensor | None,
    backend: str,
    previous_extent: torch.Tensor | None,
    max_logits_bytes: int | None = None,
) -> None:
    """Invoke ``indexer_mqa_topk_fp8``, enforcing ``max_logits_bytes`` sub-chunking
    if an Opt-512MiB prefill chunk falls back to the default logits kernel.
    """
    budget_bytes = (
        int(envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB) * 1024 * 1024
        if max_logits_bytes is None
        else int(max_logits_bytes)
    )
    total_q = int(q.shape[0])
    if (
        logits is not None
        or budget_bytes <= 0
        or max_context_len <= 0
        or total_q * max_context_len * 4 <= budget_bytes
    ):
        score(
            q,
            cu_seqlens_q,
            cu_seqlens_kv,
            kv_cache,
            block_table,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            topk_tokens,
            topk_indices_buffer,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            max_context_len=max_context_len,
            valid_lens=valid_lens,
            logits=logits,
            backend=backend,
            previous_extent=previous_extent,
        )
        return

    # Fallback path exceeded the default FP32 logits budget (e.g., an unsplit
    # Opt-512MiB prefill chunk fell back at runtime). Sub-chunk each request
    # along the query dimension so every call stays within ``budget_bytes``.
    max_elems = max(1, budget_bytes // 4)
    cu_q_cpu = [int(x) for x in cu_seqlens_q.cpu().tolist()]
    cu_kv_cpu = [int(x) for x in cu_seqlens_kv.cpu().tolist()]
    num_reqs = len(cu_q_cpu) - 1
    for b in range(num_reqs):
        qs, qe = cu_q_cpu[b], cu_q_cpu[b + 1]
        kvs, kve = cu_kv_cpu[b], cu_kv_cpu[b + 1]
        q_len = qe - qs
        kv_len = kve - kvs
        if q_len <= 0:
            continue
        if kv_len <= 0:
            topk_indices_buffer[qs:qe].fill_(-1)
            continue
        req_max_q = max(1, max_elems // kv_len)
        sub_bt = block_table[b : b + 1]
        sub_cu_kv = torch.tensor([0, kv_len], dtype=torch.int32, device=q.device)
        for off in range(0, q_len, req_max_q):
            sub_s = qs + off
            sub_e = min(qe, sub_s + req_max_q)
            sub_m = sub_e - sub_s
            sub_cu_q = torch.tensor([0, sub_m], dtype=torch.int32, device=q.device)
            sub_ks = (
                cu_seqlen_ks[sub_s:sub_e] - kvs
                if kvs != 0
                else cu_seqlen_ks[sub_s:sub_e]
            )
            sub_ke = (
                cu_seqlen_ke[sub_s:sub_e] - kvs
                if kvs != 0
                else cu_seqlen_ke[sub_s:sub_e]
            )
            sub_prev = (
                previous_extent[sub_s:sub_e] if previous_extent is not None else None
            )
            score(
                q[sub_s:sub_e],
                sub_cu_q,
                sub_cu_kv,
                kv_cache,
                sub_bt,
                weights[sub_s:sub_e],
                sub_ks,
                sub_ke,
                topk_tokens,
                topk_indices_buffer[sub_s:sub_e],
                max_q_len=sub_m,
                max_kv_len=kv_len,
                max_context_len=kv_len,
                valid_lens=valid_lens[sub_s:sub_e],
                logits=None,
                backend=backend,
                previous_extent=sub_prev,
            )
