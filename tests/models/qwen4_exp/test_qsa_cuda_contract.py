# SPDX-License-Identifier: Apache-2.0
"""QSA plugin wiring tests; ixformer owns numerical kernel coverage."""

from __future__ import annotations

import inspect

import ixformer._C as ixf_c_ops
import pytest
import torch

from vllm_iluvatar.models.qwen4_exp import attention, indexer, qsa_cache


def test_v2_qsa_backends_negotiate_enum_cache_layouts() -> None:
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
    from vllm.v1.kv_cache_layout import KVCacheLayout

    layouts = get_supported_kv_cache_layouts(
        [
            attention.Qwen4ExpQSAIxformerBackend,
            qsa_cache.QSAStateBackend,
        ]
    )
    assert layouts == [KVCacheLayout.LBHNC]
    assert [layout.name for layout in layouts] == ["LBHNC"]


def test_qsa_runtime_has_no_triton_or_torch_backend() -> None:
    source = "\n".join(
        inspect.getsource(module) for module in (attention, indexer, qsa_cache)
    )
    assert "vllm.triton_utils" not in source
    assert 'backend="torch"' not in source
    assert "build_qsa_metadata_triton" not in source


def test_qsa_runtime_forces_ixformer_native_dispatch() -> None:
    source = inspect.getsource(attention) + inspect.getsource(indexer)
    assert 'backend="ixformer_native"' in source


def test_qsa_decode_block_table_width_matches_runner() -> None:
    """40960 tokens at block size 416 is 99 columns before token alignment."""
    from vllm.v1.worker.block_table import get_block_table_width

    assert get_block_table_width(99, 416, token_alignment=128) == 100
    source = inspect.getsource(qsa_cache.QSAMetadataBuilder.__init__)
    assert "get_block_table_width" in source
    assert "block_table_token_alignment" in source


def test_qsa_required_ixformer_cuda_ops_are_available() -> None:
    required = (
        "qwen_qsa_build_metadata",
        "qwen_qsa_indexer_mqa_logits",
        "qwen_qsa_indexer_q_norm_rope",
        "qwen_qsa_indexer_topk_expand",
        "qwen_qsa_kpool_compress_store",
        "qwen_qsa_kpool_tail_update",
        "qwen_qsa_kv_store",
        "qwen_qsa_qk_norm_rope_gate",
        "qwen_qsa_sparse_paged_fmha",
    )
    missing = [name for name in required if not hasattr(ixf_c_ops.infer, name)]
    assert missing == []


@pytest.mark.parametrize(
    ("rows", "cols", "stride"),
    [(16, 65536, 65536), (128, 65536, 65536), (1024, 257, 258), (1, 0, 2)],
)
def test_qsa_decode_workspace_tracks_current_batch(
    rows: int, cols: int, stride: int
) -> None:
    logits, req_ids, vis_cap = indexer.QSAIndexer._allocate_decode_workspace(
        torch.device("meta"), rows, cols
    )
    assert logits.shape == (rows, stride)
    assert logits.is_contiguous() and logits.dtype == torch.bfloat16
    # A view into a full-size allocation would have the right shape and nbytes.
    assert logits.untyped_storage().nbytes() == rows * stride * 2
    for aux in (req_ids, vis_cap):
        assert aux.shape == (rows,) and aux.dtype == torch.int32
        assert aux.untyped_storage().nbytes() == rows * 4
