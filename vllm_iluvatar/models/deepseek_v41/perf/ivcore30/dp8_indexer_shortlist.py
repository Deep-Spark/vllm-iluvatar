# SPDX-License-Identifier: Apache-2.0
"""Exact shortlist TopK for measured long-context prefill shapes."""

from __future__ import annotations

import logging

import torch
from ixformer.inference.functions import (
    dsa_indexer_mqa_logits_with_kvcache_fp8,
    dsa_update_topk_indices,
)
from ixformer.inference.functions.models.deepseek_v41 import (
    indexer_mqa_topk_fp8 as baseline,
)
from vllm.logger import init_logger

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
    topk512_onepass,
    topk512_shortlist,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

_STABLE_TOPK = dp8_getenv("DP8_REPLAY_STABLE_TOPK", "0") == "1"
logger = init_logger(__name__)


def indexer_mqa_topk_fp8(
    q,
    cq,
    ck,
    cache,
    table,
    weights,
    ks,
    ke,
    topk,
    output,
    max_q_len=None,
    max_kv_len=None,
    max_context_len=None,
    valid_lens=None,
    logits=None,
    backend=None,
    previous_extent=None,
):
    if (
        q.shape[0] >= 128
        and topk == 512
        and max_context_len is not None
        and (4096 if dp8_fast_ops.FAST_TOPK512 else 64000) <= max_context_len <= 131072
        and max_context_len % 8 == 0
        and previous_extent is None
        and backend in (None, "ixformer_native")
    ):
        scores = None
        if dp8_fast_ops.FAST_INDEXER_MQA:
            scores = dp8_fast_ops.dsa_indexer_mqa_logits_fp8_h32(
                q,
                cq,
                ck,
                cache,
                table,
                weights,
                logits=logits,
                max_q_len=max_q_len,
                max_kv_len=max_kv_len,
                max_context_len=max_context_len,
                valid_lens=valid_lens,
            )
        if scores is None:
            scores = dsa_indexer_mqa_logits_with_kvcache_fp8(
                q,
                cq,
                ck,
                cache,
                table,
                weights,
                logits=logits,
                max_q_len=max_q_len,
                max_kv_len=max_kv_len,
                max_context_len=max_context_len,
                valid_lens=valid_lens,
                backend=backend,
            )
        if _STABLE_TOPK:
            # Reuse the same scores, valid lengths and buffer. The native scan
            # emits boundary ties in a fixed order, including the cutoff row.
            dsa_update_topk_indices(scores, ks, ke, topk, output)
            logger.info_once("DP8_REPLAY_STABLE_TOPK_ACTIVE")
        elif dp8_fast_ops.FAST_TOPK512:
            try:
                topk512_onepass(scores, ks, ke, output)
            except RuntimeError:
                stats = torch.cuda.memory_stats(scores.device)
                logging.getLogger(__name__).exception(
                    "TopK failure scores=%s stride=%s ks=%s ke=%s out=%s "
                    "allocated=%s reserved=%s retries=%s ooms=%s",
                    tuple(scores.shape),
                    scores.stride(),
                    tuple(ks.shape),
                    tuple(ke.shape),
                    tuple(output.shape),
                    stats.get("allocated_bytes.all.current"),
                    stats.get("reserved_bytes.all.current"),
                    stats.get("num_alloc_retries"),
                    stats.get("num_ooms"),
                )
                raise
        else:
            topk512_shortlist(scores, ks, ke, output)
        return output
    return baseline(
        q,
        cq,
        ck,
        cache,
        table,
        weights,
        ks,
        ke,
        topk,
        output,
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
        max_context_len=max_context_len,
        valid_lens=valid_lens,
        logits=logits,
        backend=backend,
        previous_extent=previous_extent,
    )
