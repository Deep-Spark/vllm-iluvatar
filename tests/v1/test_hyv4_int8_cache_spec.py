# SPDX-License-Identifier: Apache-2.0
"""Mixed HY4 MLA/indexer cache and workspace sizing."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.envs as envs
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from vllm_iluvatar.v1.kv_cache_interface import (
    _mla_attention_scale_page_size_bytes,
    attention_state_content_size_bytes,
)


@pytest.mark.parametrize(
    "dtype,width,expected",
    [
        (torch.uint8, 132, 132),
        (torch.bfloat16, 128, 256),
    ],
)
def test_origin_indexer_is_not_requantized(monkeypatch, dtype, width, expected):
    monkeypatch.setattr(envs, "VLLM_ILU_MLA_ATTN_QUANT_TYPE", "INT8", raising=False)
    monkeypatch.setattr(envs, "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "", raising=False)
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=width,
        dtype=dtype,
        cache_dtype_str="origin",
    )
    for _ in range(2):
        assert attention_state_content_size_bytes(spec) == expected
        assert spec.dtype == dtype
        assert _mla_attention_scale_page_size_bytes(spec) == 0


def test_main_mla_has_two_scale_planes(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_ILU_MLA_ATTN_QUANT_TYPE", "INT8", raising=False)
    monkeypatch.setattr(envs, "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "", raising=False)
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
    )
    for _ in range(2):
        assert attention_state_content_size_bytes(spec) == 576
        assert spec.dtype == torch.int8
        assert _mla_attention_scale_page_size_bytes(spec) == 64 * 2 * 4


@pytest.mark.parametrize(
    "query_len,token_budget,logits_mb,padded_rows",
    [
        (1, 2048, 64, 128),  # Ordinary decode.
        (2, 2048, 64, 256),  # One draft token per request.
        (4, 192, 64, 192),  # The scheduler caps verification rows.
        (2, 2048, 512, 256),  # The existing prefill workspace suffices.
    ],
)
@pytest.mark.parametrize("index_dtype,elem_bytes", [(None, 4), ("int8", 2)])
def test_indexer_workspace_covers_padded_decode(
    monkeypatch,
    query_len,
    token_budget,
    logits_mb,
    padded_rows,
    index_dtype,
    elem_bytes,
):
    for name in (
        "VLLM_ILU_V41_INDEXER_KV_DTYPE",
        "VLLM_ILU_DS4_INDEXER_KV_DTYPE",
        "VLLM_ILU_INDEXER_KV_DTYPE",
    ):
        monkeypatch.delenv(name, raising=False)
    if index_dtype:
        monkeypatch.setenv("VLLM_ILU_INDEXER_KV_DTYPE", index_dtype)
    from vllm_iluvatar.models.hy_v4 import fp8_indexer, int8_indexer

    max_len = 134143  # Last column requires one element of stride padding.
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=token_budget, max_num_seqs=128
        ),
        uniform_decode_query_len=query_len,
        model_config=SimpleNamespace(max_model_len=max_len),
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(block_size=64),
    )
    for module in (fp8_indexer, int8_indexer):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", logits_mb)
    # Meta tensors exercise the actual row-stride calculation without allocating
    # the model-sized workspace or requiring accelerator kernels.
    workspace = SimpleNamespace(
        get_simultaneous=lambda pair: [
            torch.empty(pair[0], dtype=pair[1], device="meta")
        ]
    )
    monkeypatch.setattr(int8_indexer, "current_workspace_manager", lambda: workspace)
    cache = int8_indexer.HYV4Int8IndexerCache(128, "idx", cfg.cache_config)
    spec = cache.get_kv_cache_spec(cfg)
    assert spec.cache_role is SparseCacheRole.INDEXER
    assert spec.cache_dtype_str == "origin"
    prefill = logits_mb * 1024 * 1024 // elem_bytes + token_budget * 31
    assert cache.logits_elements == max(prefill, padded_rows * 134144)

    requests = padded_rows // query_len
    offsets = torch.arange(requests + 1, dtype=torch.int32) * query_len
    offsets[-1] = offsets[-2]  # Last request is graph padding.
    md = object.__new__(int8_indexer.IluDeepseekV32IndexerMetadata)
    md.num_prefills, md.num_decodes, md.num_decode_tokens = 0, requests, padded_rows
    md.slot_mapping = torch.arange(padded_rows, dtype=torch.int64)
    md.slot_mapping[-query_len:] = -1
    md.decode = SimpleNamespace(
        max_context_len=max_len,
        max_kv_len=max_len,
        max_q_len=query_len,
        cu_seqlens_q=offsets,
        cu_seqlens_kv=None,
        cu_seqlen_ks=None,
        cu_seqlen_ke=None,
        block_table=None,
        valid_lens=None,
    )
    monkeypatch.setattr(
        int8_indexer,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"idx": md}),
    )
    q = torch.empty(padded_rows, 32, 128, device="meta", dtype=torch.bfloat16)
    k = q[:, 0]
    weights = torch.empty(padded_rows, 32, device="meta")
    indexer = SimpleNamespace(
        k_cache=cache,
        topk_tokens=2048,
        topk_indices_buffer=torch.empty(
            padded_rows, 2048, dtype=torch.int32, device="meta"
        ),
        prepare_inputs=lambda *a: (None, q, k, weights),
    )
    monkeypatch.setattr(
        int8_indexer,
        "scaled_int8_quant_for_attn",
        lambda x, *a, **kw: (x.to(torch.int8), torch.empty(x.shape[:2], device="meta")),
    )
    monkeypatch.setattr(int8_indexer, "insert_grouped_int8", Mock())
    mqa = Mock(side_effect=lambda *a, **kw: kw["logits"])
    monkeypatch.setattr(int8_indexer, "dsa_indexer_mqa_logits_with_kvcache", mqa)
    monkeypatch.setattr(int8_indexer, "dsa_update_topk_indices", Mock())
    int8_indexer.hy4_int8_indexer_forward(indexer, None, None, None, None)
    logits = mqa.call_args.kwargs["logits"]
    assert logits.shape == (padded_rows, max_len)
    assert logits.dtype == torch.bfloat16 and logits.stride() == (134144, 1)
