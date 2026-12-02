# SPDX-License-Identifier: Apache-2.0
"""Iluvatar overrides for ``vllm.model_executor.layers.utils``."""

from __future__ import annotations

import ixformer.inference.functions as ixf_ops
import torch


def process_unquantized_weights_after_loading(
    self: object,
    layer: torch.nn.Module,
) -> None:
    from vllm.model_executor.parameter import ModelWeightParameter

    # Missing stages can forward weight lookup to a module they do not own.
    # Only convert checkpoint parameters registered directly on this layer.
    weight = layer._parameters.get("weight")
    if not isinstance(weight, ModelWeightParameter):
        return

    new_weight = torch.nn.Parameter(
        weight.as_subclass(torch.Tensor),
        requires_grad=weight.requires_grad,
    )
    new_weight.__dict__.update(getattr(weight, "__dict__", {}))
    layer.register_parameter("weight", new_weight)


def default_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    if (
        bias is None
        and x.dtype in (torch.half, torch.bfloat16)
        and weight.dtype == torch.float32
    ):
        return ixf_ops.mixed_type_linear(input=x, weight=layer.weight)
    if x.dtype == torch.float32:
        return torch.nn.functional.linear(x, weight, bias)
    return ixf_ops.linear(x, weight, bias)
