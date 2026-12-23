# SPDX-License-Identifier: Apache-2.0
"""Shared float index decode dispatch for MiniMax-M3."""

from functools import lru_cache
from inspect import signature

import ixformer.inference.functions as ixfops
import torch

from vllm_iluvatar.v1.attention.workspace import borrow_workspace_tensors


@lru_cache(maxsize=1)
def _resolve_index_decode_ops():
    try:
        from ixformer.inference.functions.models.minimax_m3.indexer.float import indexer
    except ImportError:
        return ixfops.minimax_m3_index_decode, None
    decode = indexer.minimax_m3_index_decode
    size = getattr(indexer, "index_decode_workspace_size", None)
    return decode, size if callable(size) and "workspace" in signature(
        decode
    ).parameters else None


def decode_with_workspace(
    query: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    num_kv_heads: int,
    decode_query_len: int,
    max_decode_query_len: int,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Reserve score scratch in eager warmup and reuse the active lane during capture."""
    decode, workspace_size = _resolve_index_decode_ops()
    options = {"out": out}
    if workspace_size is not None:
        size = workspace_size(
            query.size(0), num_kv_heads, max_seq_len, block_table.size(1)
        )
        if size:
            (workspace,) = borrow_workspace_tensors(
                ((size,), torch.uint8), device=query.device
            )
            options["workspace"] = workspace
    return decode(
        query,
        cache,
        block_table,
        seq_lens,
        max_seq_len,
        topk,
        init_blocks,
        local_blocks,
        num_kv_heads,
        decode_query_len,
        max_decode_query_len,
        **options,
    )
