# SPDX-License-Identifier: Apache-2.0
"""Prefill scratch must cover the real splitter after the workspace is locked."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_iluvatar.model_executor.layers import indexer_workspace as ws
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    split_indexer_prefill_chunks,
)


@pytest.mark.parametrize("kv_dtype,elem_bytes", [("fp8", 4), ("int8", 2)])
@pytest.mark.parametrize(
    "max_rows,max_cols,ratio", [(33, 4097, 4), (256, 8193, 1), (3, 524289, 1)]
)
def test_locked_prefill_workspace(
    monkeypatch, max_rows, max_cols, ratio, kv_dtype, elem_bytes
):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_rows),
        model_config=SimpleNamespace(max_model_len=max_cols * ratio),
    )
    manager = WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(ws, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(ws.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 1)
    monkeypatch.setattr(ws, "indexer_kv_dtype_for_config", lambda _: kv_dtype)
    elements = ws.prefill_logits_elements(config, ratio)
    assert (
        elements
        <= min(max_rows * max_cols, max(2**20 // elem_bytes, max_cols)) + 31 * max_rows
    )
    ws.reserve_prefill_logits(elements)
    manager.lock()
    ptr = ws.prefill_logits_view(1, 1).data_ptr()
    for cols in (1, 31, 32, 33, 1025, max_cols, 33):
        chunks = split_indexer_prefill_chunks(
            torch.tensor([cols]),
            torch.tensor([max_rows]),
            max_cols,
            2**20,
            logits_elem_bytes=elem_bytes,
        )
        for _, query in chunks:
            rows = query.stop - query.start
            view = ws.prefill_logits_view(rows, cols)
            assert view.dtype == torch.bfloat16 and view.shape == (rows, cols)
            assert view.stride() == (((cols + 31) // 32) * 32, 1)
            assert view.data_ptr() == ptr
