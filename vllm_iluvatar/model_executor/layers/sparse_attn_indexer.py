# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Iluvatar Sparse Attention Indexer custom op layer."""

from __future__ import annotations

from functools import partial

import ixformer.inference.functions as ixfops
import torch
from ixformer.cuda import cuda_arch
from ixformer.inference.functions.models import deepseek_v41 as v41_ops
from ixformer.inference.functions.models.deepseek_v41.indexer.fp8.indexer_mqa_topk_fp8 import (
    indexer_mqa_topk_fp8,
)
from vllm import _custom_ops as ops
from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k

from vllm_iluvatar.model_executor.kernels.attention.dsa.ilu_candidate_blocks import (
    apply_candidate_mask,
    apply_initialized_decode_candidate_mask,
    select_candidate_blocks,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
    get_prefill_indexer_hook,
    indexer_kv_dtype,
)

logger = init_logger(__name__)


def _mqa_logits(*args, **kwargs):
    """Paged MQA logits for one chunk.

    Callers pass the same ``[cu_seqlen_ks, cu_seqlen_ke)`` span that top-k
    consumes. The logits kernels on this ixformer take that visibility as
    ``valid_lens`` (``ke - ks``): column 0 of a row is the request's first
    visible key, and the length is the only bound either side uses. A uint8
    cache with a bf16/fp8 query is the FP8 record.
    """
    q = args[0] if args else kwargs["q"]
    kv_cache = args[3] if len(args) > 3 else kwargs["kv_cache"]
    ks = kwargs.pop("cu_seqlen_ks", None)
    ke = kwargs.pop("cu_seqlen_ke", None)
    owned_logits = kwargs.pop("owned_logits", None)
    previous_extent = kwargs.pop("previous_extent", None)
    kv_scales = kwargs.pop("kv_scales", None)
    packed_queries = kwargs.pop("packed_queries", False)
    if kwargs.get("valid_lens") is None and ks is not None and ke is not None:
        kwargs["valid_lens"] = ke - ks
    # INT8 stores K in the same uint8 pages as FP8. Check the query first:
    # INT8 has local split/owned kernels and the legacy packed dispatch path.
    if q.dtype is torch.int8:
        if kv_scales is not None:
            return ixfops.dsa_indexer_mqa_logits_split(
                q,
                args[1],
                args[2],
                kv_cache,
                kv_scales,
                args[4],
                args[5],
                max_q_len=kwargs["max_q_len"],
                max_kv_len=kwargs["max_kv_len"],
                max_context_len=kwargs.get("max_context_len"),
                valid_lens=kwargs["valid_lens"],
                logits=owned_logits,
                previous_extent=previous_extent,
            )
        if owned_logits is not None and previous_extent is not None:
            return ixfops.dsa_indexer_mqa_logits_owned(
                q,
                args[1],
                args[2],
                kv_cache,
                args[4],
                args[5],
                owned_logits,
                previous_extent,
                max_q_len=kwargs["max_q_len"],
                max_kv_len=kwargs["max_kv_len"],
                valid_lens=kwargs["valid_lens"],
            )
        kwargs["backend"] = "ixinfer"
        return ixfops.dsa_indexer_mqa_logits_with_kvcache(*args, **kwargs)
    if kv_cache.dtype == torch.uint8:
        # The IxFormer facade registry owns FP8 backend selection.
        # ixinfer supports only 64/256-row pages. Ratio1's 128 rows use native.
        if owned_logits is not None:
            kwargs["logits"] = owned_logits
        if previous_extent is not None:
            kwargs["previous_extent"] = previous_extent
        return ixfops.dsa_indexer_mqa_logits_with_kvcache_fp8(*args, **kwargs)
    kwargs["packed_queries"] = packed_queries
    if envs.VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS:
        kwargs.setdefault("backend", "ixformer_native")
    return ixfops.dsa_indexer_mqa_logits_with_kvcache(*args, **kwargs)


def _mqa_logits_for_candidates(candidate_blocks, *args, **kwargs):
    del candidate_blocks
    # Visibility has to reach the producer (``valid_lens`` / ks-ke). Keep a
    # single dispatch so fp8 vs int8 vs bf16 does not fork here.
    return _mqa_logits(*args, **kwargs)


def _two_level_filter(
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    token_start: int,
    token_end: int,
    *,
    initialized_decode: bool = False,
) -> None:
    if candidate_blocks is None:
        return
    assert candidate_block_size > 0
    row_ke = cu_seqlen_ke - cu_seqlen_ks
    rows = candidate_blocks[token_start:token_end]
    if candidate_write:
        select_candidate_blocks(
            logits,
            None,
            row_ke,
            rows.shape[1],
            candidate_block_size,
            rows,
        )
    elif initialized_decode and candidate_block_size == 8:
        apply_initialized_decode_candidate_mask(logits, row_ke, rows)
    else:
        apply_candidate_mask(
            logits,
            None,
            row_ke,
            rows,
            candidate_block_size,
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


def _indexer_logits_and_topk(
    *,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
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
    max_q_len: int,
    max_kv_len: int,
    max_context_len: int,
    valid_lens: torch.Tensor,
    token_start: int,
    token_end: int,
    logits: torch.Tensor | None = None,
    owned_logits: torch.Tensor | None = None,
    previous_extent: torch.Tensor | None = None,
    initialized_decode: bool = False,
    kv_scales: torch.Tensor | None = None,
    is_prefill: bool = False,
    tile_prefill_scores: bool = False,
    packed_queries: bool = False,
) -> None:
    """Score the indexer, mask to candidate blocks, then select the top-k.

    When the fp8 KV cache has no candidate-block stage (the common V4.1 path),
    scoring and top-k go through the fused ``indexer_mqa_topk_fp8`` entry,
    which shares one logits buffer and leaves room for a single fused kernel.
    Supported FP8 shapes apply the candidate mask during scoring. Other
    shapes apply it before top-k in a separate step.
    """
    if (
        candidate_blocks is None
        and kv_cache.dtype == torch.uint8
        and indexer_kv_dtype() == "fp8"
    ):
        score = indexer_mqa_topk_fp8
        if tile_prefill_scores:
            score = getattr(v41_ops, "indexer_mqa_prefill_topk_fp8", score)
        if is_prefill and logits is None:
            prefill_hook = get_prefill_indexer_hook()
            if prefill_hook is not None and prefill_hook(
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
                max_q_len,
                max_kv_len,
                max_context_len,
                valid_lens,
                previous_extent,
                is_prefill,
            ):
                return
            if prefill_hook is not None:
                score = partial(_indexer_mqa_topk_fp8_budget_safe, score)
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
            backend=envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND,
            previous_extent=previous_extent,
        )
        return

    if (
        candidate_write
        and not is_prefill
        and candidate_blocks is not None
        and envs.VLLM_ILU_DS4_CANDIDATE_FILTER
        and candidate_block_size == 8
        and topk_tokens == 512
        and kv_scales is None
        and owned_logits is None
        and previous_extent is None
        and envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND == "ixformer_native"
        and max_context_len == max_kv_len
    ):
        publish = getattr(ixfops, "try_publish_fp8_candidate_blocks", None)
        if publish is not None and publish(
            q,
            kv_cache,
            cu_seqlens_q,
            cu_seqlens_kv,
            block_table,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            valid_lens,
            candidate_blocks[token_start:token_end],
            topk_indices_buffer,
            max_q_len,
            max_context_len,
        ):
            logger.info_once(
                "Using grouped FP8 scoring with block maxima.", scope="process"
            )
            return

    masked_prefill = (
        is_prefill
        and envs.VLLM_ILU_V41_PREFILL_SCORE_MASK
        and 128 < q.shape[0] <= 16384
        and 16384 < max_context_len <= 32768
    )
    masked_decode = False
    if (
        not is_prefill
        and candidate_blocks is not None
        and not candidate_write
        and envs.VLLM_ILU_DS4_CANDIDATE_FILTER
    ):
        supports_decode = getattr(ixfops, "supports_fp8_candidate_decode", None)
        masked_decode = (
            supports_decode is not None
            and not initialized_decode
            and kv_scales is None
            and owned_logits is None
            and previous_extent is None
            and cu_seqlens_q.numel() <= 257
            and block_table.is_contiguous()
            and envs.VLLM_ILU_V41_FP8_INDEXER_BACKEND == "ixformer_native"
            and (
                logits is None
                or (
                    logits.dtype == torch.bfloat16
                    and logits.stride(1) == 1
                    and logits.stride(0) % 8 == 0
                    and logits.data_ptr() % 16 == 0
                )
            )
            and supports_decode(
                q,
                kv_cache,
                candidate_blocks[token_start:token_end],
                max_q_len,
                max_context_len,
            )
        )
    if (
        (masked_prefill or masked_decode)
        and cuda_arch == "ivcore30"
        and candidate_blocks is not None
        and not candidate_write
        and candidate_block_size == 8
        and q.dtype == torch.float8_e4m3fn
        and kv_cache.dtype == torch.uint8
        and q.shape[1] == 32
        and candidate_blocks.is_contiguous()
    ):
        compact_topk = getattr(ixfops, "try_indexer_mqa_candidate_topk_fp8", None)
        if (
            masked_decode
            and topk_tokens == 512
            and compact_topk is not None
            and compact_topk(
                q,
                kv_cache,
                cu_seqlens_q,
                cu_seqlens_kv,
                block_table,
                weights,
                cu_seqlen_ks,
                cu_seqlen_ke,
                valid_lens,
                candidate_blocks[token_start:token_end],
                topk_indices_buffer,
                max_q_len,
                max_context_len,
            )
        ):
            logger.info_once(
                "Using compact FP8 candidate Top-512 for decode.", scope="process"
            )
            return
        logits = ixfops.dsa_indexer_mqa_logits_with_candidate_mask_fp8(
            q,
            cu_seqlens_q,
            cu_seqlens_kv,
            kv_cache,
            block_table,
            weights,
            candidate_blocks[token_start:token_end],
            logits=logits,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            max_context_len=max_context_len,
            valid_lens=valid_lens,
            backend="ixformer_native",
        )
        logger.info_once(
            "Using H32 FP8 candidate scoring for %s.",
            "prefill" if is_prefill else "decode",
            scope="process",
        )
    else:
        logits = _mqa_logits_for_candidates(
            candidate_blocks,
            q,
            cu_seqlens_q,
            cu_seqlens_kv,
            kv_cache,
            block_table,
            weights,
            logits=logits,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            max_context_len=max_context_len,
            valid_lens=valid_lens,
            owned_logits=owned_logits,
            previous_extent=previous_extent,
            kv_scales=kv_scales,
            packed_queries=is_prefill or packed_queries,
        )
        _two_level_filter(
            logits,
            cu_seqlen_ks,
            cu_seqlen_ke,
            candidate_blocks,
            candidate_block_size,
            candidate_write,
            token_start,
            token_end,
            initialized_decode=initialized_decode,
        )
    ixfops.dsa_update_topk_indices(
        logits,
        cu_seqlen_ks,
        cu_seqlen_ke,
        topk_tokens,
        topk_indices_buffer,
    )


def ilu_sparse_attn_indexer(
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
    # attn_metadata is unavailable during dummy/profiling runs.
    assert topk_indices_buffer is not None
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return ilu_sparse_attn_indexer_fake(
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

    forward_ctx = get_forward_context()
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
    if getattr(cache_layer, "split_indexer", False) and kv_scales is None:
        raise RuntimeError("Split indexer payload is missing its scale plane")
    attn_metadata = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata, IluDeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata.slot_mapping
    has_decode = attn_metadata.num_decodes > 0
    has_prefill = attn_metadata.num_prefills > 0
    num_decode_tokens = attn_metadata.num_decode_tokens

    # Grid follows slot_mapping's (CUDA-graph padded) length; truncate k if it
    # is longer. Padding rows carry slot_mapping == -1 and are skipped in the
    # kernel (see vllm_indexer_k_cache.cu ``if (slot_idx < 0) return;``).
    if not skip_k_cache_insert:
        assert k is not None
        num_tokens = slot_mapping.shape[0]
        use_pcp = attn_metadata.pcp_world_size > 1
        if use_pcp:
            num_tokens //= attn_metadata.pcp_world_size
        k = k[:num_tokens]
        k, slot_mapping = maybe_gather_indexer_k(
            k, slot_mapping, num_decode_tokens, use_pcp
        )
        ops.indexer_k_cache(k, kv_cache, slot_mapping)

    if has_prefill:
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata is not None
        for chunk in prefill_metadata.chunks:
            if chunk.max_context_len == 0 or chunk.token_start == chunk.token_end:
                continue
            if (
                candidate_blocks is not None
                and not candidate_write
                and envs.VLLM_ILU_DS4_CANDIDATE_FILTER
            ):
                from vllm_iluvatar.model_executor.kernels.attention.dsa.ilu_sparse_candidate_indexer import (
                    maybe_topk,
                )

                if maybe_topk(
                    q[chunk.token_start : chunk.token_end],
                    chunk.cu_seqlens_q,
                    chunk.cu_seq_lens,
                    kv_cache,
                    kv_scales,
                    chunk.block_table,
                    weights[chunk.token_start : chunk.token_end],
                    chunk.valid_lens,
                    candidate_blocks[chunk.token_start : chunk.token_end],
                    topk_indices_buffer[chunk.token_start : chunk.token_end],
                    max_q_len=chunk.max_q_len,
                    max_kv_len=chunk.max_kv_len,
                    group=candidate_block_size,
                    topk=topk_tokens,
                    decode=False,
                ):
                    continue
            _indexer_logits_and_topk(
                is_prefill=True,
                tile_prefill_scores=getattr(cache_layer, "tile_prefill_scores", False),
                candidate_blocks=candidate_blocks,
                candidate_block_size=candidate_block_size,
                candidate_write=candidate_write,
                q=q[chunk.token_start : chunk.token_end],
                cu_seqlens_q=chunk.cu_seqlens_q,
                cu_seqlens_kv=chunk.cu_seq_lens,
                kv_cache=kv_cache,
                block_table=chunk.block_table,
                weights=weights[chunk.token_start : chunk.token_end],
                cu_seqlen_ks=chunk.cu_seqlen_ks,
                cu_seqlen_ke=chunk.cu_seqlen_ke,
                topk_tokens=topk_tokens,
                topk_indices_buffer=topk_indices_buffer[
                    chunk.token_start : chunk.token_end
                ],
                max_q_len=chunk.max_q_len,
                max_kv_len=chunk.max_kv_len,
                max_context_len=chunk.max_context_len,
                valid_lens=chunk.valid_lens,
                token_start=chunk.token_start,
                token_end=chunk.token_end,
                kv_scales=kv_scales,
            )

    if has_decode:
        decode_metadata = attn_metadata.decode
        assert decode_metadata is not None
        if decode_metadata.max_context_len == 0:
            # Early decode steps can have no KV entries yet: no top-k
            # candidates, and the logits kernel cannot materialize a matrix
            # with zero columns. Write -1 (no selection) and return.
            topk_indices_buffer[:num_decode_tokens].fill_(-1)
            return topk_indices_buffer

        if (
            candidate_blocks is not None
            and not candidate_write
            and envs.VLLM_ILU_DS4_CANDIDATE_FILTER
        ):
            from vllm_iluvatar.model_executor.kernels.attention.dsa.ilu_sparse_candidate_indexer import (
                maybe_topk,
            )

            if maybe_topk(
                q[:num_decode_tokens],
                decode_metadata.cu_seqlens_q,
                decode_metadata.cu_seqlens_kv,
                kv_cache,
                kv_scales,
                decode_metadata.block_table,
                weights[:num_decode_tokens],
                decode_metadata.valid_lens,
                candidate_blocks[:num_decode_tokens],
                topk_indices_buffer[:num_decode_tokens],
                max_q_len=decode_metadata.max_q_len,
                max_kv_len=decode_metadata.max_kv_len,
                group=candidate_block_size,
                topk=topk_tokens,
                decode=True,
            ):
                return topk_indices_buffer

        # Ragged MTP decode batches (for example query lengths [4, 1]) are
        # represented by cu_seqlens_q plus one causal [ks, ke) span per query
        # token. The same variable-query logits kernel used for prefill can
        # therefore handle requires_padding=True without an explicit pack step.
        use_owned = (
            not has_prefill
            and not decode_metadata.requires_padding
            and q.dtype in (torch.int8, torch.float8_e4m3fn)
            and q.shape[1:] == (32, 128)
            and num_decode_tokens in (6, 12, 18, 24)
            and decode_metadata.max_q_len == 6
            and decode_metadata.cu_seqlens_q.numel() == num_decode_tokens // 6 + 1
            and owned_logits is not None
            and previous_extent is not None
            and owned_logits.shape
            == (num_decode_tokens, decode_metadata.max_context_len)
            and owned_logits.dtype == torch.bfloat16
            and previous_extent.shape == (num_decode_tokens,)
            and previous_extent.dtype == torch.int32
            and owned_logits.device == previous_extent.device == q.device
        )

        decode_logits = None
        if not use_owned and kv_cache.dtype == torch.uint8:
            cache_layer = get_forward_context().no_compile_layers[k_cache_prefix]
            logits_buffer = getattr(cache_layer, "logits_buffer", None)
        else:
            logits_buffer = None
        if logits_buffer is not None:
            if num_decode_tokens > logits_buffer.shape[0]:
                raise ValueError("FP8 indexer decode exceeds preallocated logits rows")
            decode_logits = logits_buffer[
                :num_decode_tokens, : decode_metadata.max_context_len
            ]
        score_q, packed_queries = decode_metadata.cu_seqlens_q, False
        if kv_cache.dtype in (torch.bfloat16, torch.float16):
            score_q, packed_queries = decode_metadata.float_score_queries()
        _indexer_logits_and_topk(
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
            candidate_write=candidate_write,
            q=q[:num_decode_tokens],
            cu_seqlens_q=score_q,
            packed_queries=packed_queries,
            cu_seqlens_kv=decode_metadata.cu_seqlens_kv,
            kv_cache=kv_cache,
            block_table=decode_metadata.block_table,
            weights=weights[:num_decode_tokens],
            cu_seqlen_ks=decode_metadata.cu_seqlen_ks,
            cu_seqlen_ke=decode_metadata.cu_seqlen_ke,
            topk_tokens=topk_tokens,
            topk_indices_buffer=topk_indices_buffer[:num_decode_tokens],
            max_q_len=decode_metadata.max_q_len,
            max_kv_len=decode_metadata.max_kv_len,
            max_context_len=decode_metadata.max_context_len,
            valid_lens=decode_metadata.valid_lens,
            token_start=0,
            token_end=num_decode_tokens,
            logits=owned_logits if use_owned else decode_logits,
            owned_logits=owned_logits if use_owned else None,
            previous_extent=previous_extent if use_owned else None,
            initialized_decode=q.dtype == torch.int8,
            kv_scales=kv_scales,
        )

    return topk_indices_buffer


def ilu_sparse_attn_indexer_fake(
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
    op_name="ilu_sparse_attn_indexer",
    op_func=ilu_sparse_attn_indexer,
    mutates_args=[
        "kv_cache",
        "topk_indices_buffer",
        "candidate_blocks",
        "owned_logits",
        "previous_extent",
    ],
    fake_impl=ilu_sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


@SparseAttnIndexer.register_oot()
class IluSparseAttnIndexer(SparseAttnIndexer):
    """Sparse Attention Indexer Custom Op Layer for Iluvatar DSA models."""

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        use_fp4_cache: bool = False,
        compress_ratio: int = 1,
        candidate_blocks: torch.Tensor | None = None,
        candidate_block_size: int = 0,
        candidate_write: bool = False,
        owned_decode_state: bool = False,
        max_num_decode_seqs: int = 2,
    ):
        CustomOp.__init__(self)
        self.k_cache = k_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        self.compress_ratio = compress_ratio
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.candidate_write = candidate_write
        self.skip_k_cache_insert = skip_k_cache_insert
        # Width is already compressed; owners are outside graph-pool scratch.
        # Reserve only shapes allowed by the scheduler. Larger configurations
        # keep the public logits path without allocating owned decode state.
        self._owned_decode_tokens = (
            tuple(6 * batch for batch in range(1, min(max_num_decode_seqs, 4) + 1))
            if owned_decode_state and 1 <= max_num_decode_seqs <= 5
            else ()
        )
        if self._owned_decode_tokens:
            tokens = self._owned_decode_tokens[-1]
            device = topk_indices_buffer.device
            stride = (max_model_len + 31) // 32 * 32
            logits = torch.empty((tokens, stride), dtype=torch.bfloat16, device=device)
            extent = torch.full((tokens,), -1, dtype=torch.int32, device=device)
            # Sequential graph shapes reuse physical rows. Exterior validity
            # therefore belongs to that storage, not to a graph's row count.
            # Register only owners; derive views after module/device transforms.
            self.register_buffer("_owned_decode_logits", logits, persistent=False)
            self.register_buffer("_owned_decode_extent", extent, persistent=False)

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
        skip_k_cache_insert: bool = False,
    ):
        if current_platform.is_cuda():
            return self.forward_cuda(
                hidden_states, q_quant, k, weights, skip_k_cache_insert
            )
        raise NotImplementedError(
            "SparseAttnIndexer native forward is only implemented for CUDA platforms."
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
        return torch.ops.vllm.ilu_sparse_attn_indexer(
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
