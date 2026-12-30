# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 HC token layout adapted from vLLM #56322 and #61471 for 0.31."""

import torch
from torch.nn import functional as F
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.models.utils import sequence_parallel_chunk


def shard_tokens(x: torch.Tensor) -> torch.Tensor:
    """Use the same zero padding and TP rank order as Qwen3Next MoE."""
    return sequence_parallel_chunk(x)


def gather_tokens(x: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Remove TP padding before indexing full-batch metadata or logits."""
    return tensor_model_parallel_all_gather(x.contiguous(), 0)[:num_tokens]


def scatter_attention(x: torch.Tensor) -> torch.Tensor:
    """Sum partial row-parallel projections and keep the local token rows."""
    padding = (-x.shape[0]) % get_tensor_model_parallel_world_size()
    if padding:
        x = F.pad(x, (0, 0, 0, padding))
    return tensor_model_parallel_reduce_scatter(x.contiguous(), 0)
