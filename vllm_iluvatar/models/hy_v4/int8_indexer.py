# SPDX-License-Identifier: Apache-2.0
"""HYV4 signed-INT8 indexer, grouped K payload plus per-token FP32 scale.

Q/K are dynamically quantized after BF16 projection, normalization and RoPE.
Q scales are folded into FP32 head weights; logits stay BF16, top-k int32.
The grouped scale plane travels with its block for prefix caching/copies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
import vllm.envs as envs
from ixformer.inference.functions.models.deepseek_v4.indexer.float.indexer import (
    dsa_update_topk_indices,
)
from ixformer.inference.functions.ops.attn.indexer.float.dsa_indexer_mqa_logits_with_kvcache import (
    dsa_indexer_mqa_logits_with_kvcache,
)
from ixformer.inference.functions.ops.data_quant.int8.scaled_int8_quant_for_attn import (
    scaled_int8_quant_for_attn,
)
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadata,
    indexer_kv_dtype_for_config,
)

from .fp8_indexer import HYV4Fp8IndexerCache

if TYPE_CHECKING:
    from .attention import Indexer


class HYV4Int8IndexerCache(HYV4Fp8IndexerCache):
    """Packed uint8 [blocks, 64, 132] pages with one FP32 scale per key."""

    def __init__(self, head_dim: int, prefix: str, cache_config: CacheConfig) -> None:
        super().__init__(head_dim, prefix, cache_config)
        cfg = get_current_vllm_config()
        tokens = cfg.scheduler_config.max_num_batched_tokens
        # V2 bounds padded decode graphs by requests * verification width,
        # including the sampled token. The batch token budget also caps rows.
        decode_rows = min(
            tokens, cfg.scheduler_config.max_num_seqs * cfg.uniform_decode_query_len
        )
        # Match the metadata builder's chunk budget. INT8 chunks can fit
        # twice as many logits. Both paths pad BF16 rows to a multiple of 32.
        elem_bytes = 2 if indexer_kv_dtype_for_config(cfg) == "int8" else 4
        self.logits_elements = max(
            envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024 // elem_bytes
            + tokens * 31,
            decode_rows * ((cfg.model_config.max_model_len + 31) // 32 * 32),
        )
        # Reserve before MLA creates its shared q-concat workspace views.
        self.logits_workspace()

    def logits_workspace(self) -> torch.Tensor:
        """Return flat BF16 scratch shared by prefill and decode logits."""
        # One shared scratch allocation, reused only after top-k consumes it.
        # Avoid growing per-chunk allocations at long context, which can
        # exhaust driver memory before a subsequent NCCL send allocates.
        return current_workspace_manager().get_simultaneous(
            ((self.logits_elements,), torch.bfloat16),
        )[0]

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MLAAttentionSpec:
        return MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_dim,
            dtype=torch.uint8,
            cache_dtype_str="origin",
            cache_role=SparseCacheRole.INDEXER,
        )

    @property
    def kv_cache_scale(self) -> list[torch.Tensor | None]:
        return self._kv_cache_scale

    @kv_cache_scale.setter
    def kv_cache_scale(self, scales: list[torch.Tensor | None]) -> None:
        if any(s is not None for s in scales):
            raise ValueError("INT8 indexer scales belong inside the grouped cache")
        self._kv_cache_scale = scales


@triton.jit
def _insert_grouped_int8(
    K, S, C, Slots, D: tl.constexpr, BS: tl.constexpr, BLOCK_STRIDE: tl.constexpr
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    if slot >= 0:
        block = slot // BS
        offset = slot % BS
        col = tl.arange(0, D)
        values = tl.load(K + row * D + col)
        base = C + block * BLOCK_STRIDE
        tl.store(base.to(tl.pointer_type(tl.int8)) + offset * D + col, values)
        scale_base = (base + BS * D).to(tl.pointer_type(tl.float32))
        tl.store(scale_base + offset, tl.load(S + row))


def insert_grouped_int8(
    k: torch.Tensor, scales: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> None:
    """Write INT8 [T, 128] keys and FP32 scales to nonnegative cache slots."""
    if (
        k.ndim != 2
        or k.shape[-1] != 128
        or k.dtype != torch.int8
        or not k.is_cuda
        or not k.is_contiguous()
        or scales.dtype != torch.float32
        or not scales.is_contiguous()
        or cache.ndim != 3
        or cache.dtype != torch.uint8
        or cache.shape[1:] != (64, 132)
        or cache.stride(-1) != 1
        or cache.stride(1) != 132
        or cache.stride(0) < 64 * 132
        or cache.stride(0) % 4
        or cache.data_ptr() % 4
        or slots.ndim != 1
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
        or any(t.device != k.device for t in (scales, cache, slots))
    ):
        raise ValueError(
            "HY4 INT8 indexer requires aligned grouped H128/page64 cache and contiguous inputs"
        )
    n = slots.numel()
    if k.shape[0] < n or scales.numel() < n:
        raise ValueError("HY4 INT8 indexer has fewer quantized rows/scales than slots")
    if n == 0:
        return
    # Nonnegative slots must address allocated cache pages; the scheduler owns
    # this device-side contract. Negative slots are padding and are ignored.
    _insert_grouped_int8[(n,)](
        k,
        scales,
        cache,
        slots,
        k.shape[-1],
        cache.shape[1],
        cache.stride(0),
    )


def hy4_int8_indexer_forward(
    indexer: Indexer,
    hidden_states: torch.Tensor,
    qr: torch.Tensor,
    positions: torch.Tensor,
    rotary_emb: torch.nn.Module,
) -> torch.Tensor:
    """Update the shared INT32 [capacity, topk] buffer and return it in place."""
    _, q, k, weights = indexer.prepare_inputs(hidden_states, qr, positions, rotary_emb)
    topk_indices_buffer = indexer.topk_indices_buffer
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return topk_indices_buffer
    md = metadata.get(indexer.k_cache.prefix)
    if md is None:
        return topk_indices_buffer
    assert isinstance(md, IluDeepseekV32IndexerMetadata)
    if getattr(md, "pcp_world_size", 1) != 1:
        raise NotImplementedError("HYV4 INT8 indexer currently requires PCP=1")
    qi, qs = scaled_int8_quant_for_attn(
        q.contiguous(), 2, transpose_scale=False, backend="ixformer_native"
    )
    weights = weights.float() * qs
    ki, ks = scaled_int8_quant_for_attn(
        k.unsqueeze(1).contiguous(),
        2,
        transpose_scale=False,
        backend="ixformer_native",
    )
    kv_cache = indexer.k_cache.kv_cache
    insert_grouped_int8(ki.squeeze(1), ks, kv_cache, md.slot_mapping.flatten())
    scratch = indexer.k_cache.logits_workspace()

    def logits_view(rows: int, columns: int) -> torch.Tensor:
        stride = (columns + 31) // 32 * 32
        if rows * stride > scratch.numel():
            raise RuntimeError("HYV4 INT8 indexer logits exceed reserved workspace")
        return scratch[: rows * stride].view(rows, stride)[:, :columns]

    topk_tokens = indexer.topk_tokens

    if md.num_prefills > 0:
        assert md.prefill is not None
        for chunk in md.prefill.chunks:
            if chunk.max_context_len == 0:
                topk_indices_buffer[chunk.token_start : chunk.token_end].fill_(-1)
                continue
            logits = dsa_indexer_mqa_logits_with_kvcache(
                qi[chunk.token_start : chunk.token_end],
                chunk.cu_seqlens_q,
                chunk.cu_seq_lens,
                kv_cache,
                chunk.block_table,
                weights[chunk.token_start : chunk.token_end],
                logits=logits_view(
                    chunk.token_end - chunk.token_start, chunk.max_context_len
                ),
                max_q_len=chunk.max_q_len,
                max_kv_len=chunk.max_kv_len,
                max_context_len=chunk.max_context_len,
                valid_lens=chunk.valid_lens,
                backend="ixinfer",
            )
            dsa_update_topk_indices(
                logits,
                chunk.cu_seqlen_ks,
                chunk.cu_seqlen_ke,
                topk_tokens,
                topk_indices_buffer[chunk.token_start : chunk.token_end],
                backend="ixformer_native",
            )

    if md.num_decodes > 0:
        assert md.decode is not None
        num_decode_tokens = md.num_decode_tokens
        if md.decode.max_context_len == 0:
            # Early decode steps can have no KV entries yet: no top-k
            # candidates, and the logits kernel cannot materialize a matrix
            # with zero columns.
            topk_indices_buffer[:num_decode_tokens].fill_(-1)
            return topk_indices_buffer

        logits = dsa_indexer_mqa_logits_with_kvcache(
            qi[:num_decode_tokens],
            md.decode.cu_seqlens_q,
            md.decode.cu_seqlens_kv,
            kv_cache,
            md.decode.block_table,
            weights[:num_decode_tokens],
            logits=logits_view(num_decode_tokens, md.decode.max_context_len),
            max_q_len=md.decode.max_q_len,
            max_kv_len=md.decode.max_kv_len,
            max_context_len=md.decode.max_context_len,
            valid_lens=md.decode.valid_lens,
            backend="ixinfer",
        )
        dsa_update_topk_indices(
            logits,
            md.decode.cu_seqlen_ks,
            md.decode.cu_seqlen_ke,
            topk_tokens,
            topk_indices_buffer[:num_decode_tokens],
            backend="ixformer_native",
        )

    return topk_indices_buffer
