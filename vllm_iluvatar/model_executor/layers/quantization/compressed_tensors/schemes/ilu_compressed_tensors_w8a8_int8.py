# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Iluvatar W8A8 INT8 compressed-tensors linear scheme.

Reusable W8A8 INT8 compute, layout, PERF dispatch, and input-capability checks
live in ``vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear``.
This module retains only the offline compressed-tensors parameter creation entry
and compatibility re-exports.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import ixformer.inference.functions as ixf_ops  # noqa: F401
import torch
from compressed_tensors.quantization import QuantizationStrategy
from vllm import _custom_ops as ops  # noqa: F401
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (  # noqa: E501
    CompressedTensorsScheme,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)

from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
    IluW8A8Int8LinearBackend,
    _w8a8_ixformer_perf,  # noqa: F401
)
from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils
from vllm_iluvatar.model_executor.layers.quantization.common.w8a8_linear import (
    IluW8A8OnlineLinearMethod,  # noqa: F401
)


def _mixed_quantization_strategy(mix_type: str):
    if mix_type.upper() == "TENSOR":
        return QuantizationStrategy.TENSOR
    if mix_type.upper() == "CHANNEL":
        return QuantizationStrategy.CHANNEL
    return None


class IluCompressedTensorsW8A8Int8(IluW8A8Int8LinearBackend, CompressedTensorsScheme):
    """Offline compressed-tensors W8A8 INT8 scheme backed by ``IluW8A8Int8LinearBackend``."""

    def __init__(
        self,
        strategy: str,
        is_static_input_scheme: bool,
        input_symmetric: bool,
        ilu_params: dict[str, Any] | None = None,
    ):
        super().__init__(
            strategy=strategy,
            is_static_input_scheme=is_static_input_scheme,
            input_symmetric=input_symmetric,
            ilu_params=ilu_params,
        )
        # Preserve the exact compressed-tensors enum value on offline instances.
        self.strategy = QuantizationStrategy.CHANNEL

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        layer.logical_widths = output_partition_sizes

        # WEIGHT (TN format on disk)
        weight = ModelWeightParameter(
            data=weight_utils.alloc_for_load(
                (sum(output_partition_sizes), input_size_per_partition), torch.int8
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight", weight)

        # WEIGHT SCALE
        if self.strategy == QuantizationStrategy.CHANNEL:
            weight_scale = ChannelQuantScaleParameter(
                data=weight_utils.alloc_for_load(
                    (sum(output_partition_sizes), 1), torch.float32, scale=True
                ),
                output_dim=0,
                weight_loader=weight_loader,
            )
        else:
            assert self.strategy == QuantizationStrategy.TENSOR
            weight_scale = PerTensorScaleParameter(
                data=weight_utils.alloc_for_load(
                    (len(output_partition_sizes),), torch.float32, scale=True
                ),
                weight_loader=weight_loader,
            )
        layer.register_parameter("weight_scale", weight_scale)

        # INPUT SCALE
        input_zero_point = None
        input_scale = None
        if self.is_static_input_scheme:
            input_scale = BasevLLMParameter(
                data=weight_utils.alloc_for_load((1,), torch.float32, scale=True),
                weight_loader=weight_loader,
            )
            if not self.input_symmetric:
                # Note: compressed-tensors stores the zp using the same dtype
                # as the weights. AZP loaded as int8 but used as int32.
                input_zero_point = BasevLLMParameter(
                    data=weight_utils.alloc_for_load((1,), torch.int8),
                    weight_loader=weight_loader,
                )

        layer.register_parameter("input_zero_point", input_zero_point)
        layer.register_parameter("input_scale", input_scale)
        if not hasattr(layer, "azp_adj"):
            layer.register_parameter("azp_adj", None)
