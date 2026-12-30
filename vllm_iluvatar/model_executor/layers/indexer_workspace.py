# SPDX-License-Identifier: Apache-2.0
"""Scratch for BF16 DSA scores consumed immediately by top-k."""

import torch
from vllm import envs
from vllm.config import VllmConfig
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    indexer_kv_dtype_for_config,
)

# ixformer paged MQA requires 64-byte row alignment.
_ROW_ALIGN = 32


def prefill_logits_elements(config: VllmConfig, compress_ratio: int = 1) -> int:
    # Match split_indexer_prefill_chunks, including its single-query minimum.
    # Only the budget varies by indexer type. Both outputs are BF16.
    max_rows = config.scheduler_config.max_num_batched_tokens
    max_cols = config.model_config.max_model_len // compress_ratio
    elem_bytes = 2 if indexer_kv_dtype_for_config(config) == "int8" else 4
    budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024 // elem_bytes
    logical = min(max_rows * max_cols, max(max_cols, budget))
    # The splitter budgets logical columns, but each row may need padding.
    return logical + (_ROW_ALIGN - 1) * max_rows


def reserve_prefill_logits(elements: int) -> None:
    """Account for the maximum request before KV sizing and workspace lock."""
    current_workspace_manager().get_simultaneous(((elements,), torch.bfloat16))


def prefill_logits_view(rows: int, cols: int) -> torch.Tensor:
    """Valid until the next workspace use on this ubatch and lane."""
    stride = (cols + _ROW_ALIGN - 1) // _ROW_ALIGN * _ROW_ALIGN
    (out,) = current_workspace_manager().get_simultaneous(
        ((rows, stride), torch.bfloat16),
    )
    return out[:, :cols]
