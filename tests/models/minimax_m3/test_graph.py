# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 graph and attention contracts."""

from __future__ import annotations

import importlib
import inspect

import pytest
import torch

PACKAGE = "vllm_iluvatar.models.minimax_m3"


def test_reuses_community_common_graph():
    """Indexer / sparse-attention metadata live in community ``common``."""
    indexer = importlib.import_module(f"{PACKAGE}.indexer")
    sparse = importlib.import_module(f"{PACKAGE}.sparse_attention")
    common_indexer = importlib.import_module("vllm.models.minimax_m3.common.indexer")
    common_sparse = importlib.import_module(
        "vllm.models.minimax_m3.common.sparse_attention"
    )

    assert indexer.MiniMaxM3IndexerCache is common_indexer.MiniMaxM3IndexerCache
    assert indexer.MiniMaxM3IndexerMetadata is common_indexer.MiniMaxM3IndexerMetadata
    assert (
        indexer.MiniMaxM3IndexerTritonMetadataBuilder
        is common_indexer.MiniMaxM3IndexerTritonMetadataBuilder
    )
    assert sparse.MiniMaxM3SparseMetadata is common_sparse.MiniMaxM3SparseMetadata
    assert (
        sparse.MiniMaxM3SparseMetadataBuilder
        is common_sparse.MiniMaxM3SparseMetadataBuilder
    )
    assert issubclass(
        indexer.MiniMaxM3IndexerBackend, common_indexer.MiniMaxM3IndexerBackend
    )
    assert issubclass(
        sparse.MiniMaxM3SparseBackend, common_sparse.MiniMaxM3SparseBackend
    )


def test_sparse_decode_is_not_eager_broken():
    """Indexer + sparse attend must stay inside FULL_DECODE_ONLY capture."""
    model = importlib.import_module(f"{PACKAGE}.attention")
    sparse_source = inspect.getsource(model.MiniMaxM3SparseAttention.attention_impl)
    assert "eager_break_during_capture" not in sparse_source


def test_require_unquantized_m3_caches_rejects_fp8():
    from vllm_iluvatar.models.minimax_m3.attention import (
        _require_unquantized_m3_caches,
    )

    _require_unquantized_m3_caches("auto", torch.bfloat16, "bf16")
    _require_unquantized_m3_caches("bfloat16", torch.bfloat16, "bf16")
    with pytest.raises(NotImplementedError, match="kv_cache_dtype"):
        _require_unquantized_m3_caches("fp8", torch.float8_e4m3fn, "bf16")
    with pytest.raises(NotImplementedError, match="indexer_kv_dtype"):
        _require_unquantized_m3_caches("auto", torch.bfloat16, "fp8")
    with pytest.raises(NotImplementedError, match="resolved to"):
        _require_unquantized_m3_caches("auto", torch.float16, "bf16")
