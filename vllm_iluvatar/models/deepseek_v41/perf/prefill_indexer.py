# SPDX-License-Identifier: Apache-2.0
"""FP8 prefill chunk scheduling and bounded fallback for the TG300 producer."""

from __future__ import annotations

import torch
from vllm import envs

from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV41IndexerBackend,
    IluDeepseekV41IndexerMetadataBuilder,
    split_indexer_prefill_chunks,
)


class ProducerIndexerBuilder(IluDeepseekV41IndexerMetadataBuilder):
    @staticmethod
    def split_prefill_chunks(
        seq_lens_cpu, query_lens_cpu, workspace_size, max_logits_bytes, request_offset=0
    ):
        if (
            not seq_lens_cpu.numel()
            or int(query_lens_cpu.sum()) < 256
            or int(seq_lens_cpu.max()) > 131072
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
                if length <= 8192:
                    if rows.start == 0:
                        result.append((requests, slice(0, length)))
                    continue
            result.append((requests, rows))
        return result


class ProducerIndexerBackend(IluDeepseekV41IndexerBackend):
    @staticmethod
    def get_builder_cls():
        return ProducerIndexerBuilder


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
