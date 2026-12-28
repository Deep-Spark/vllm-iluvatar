# SPDX-License-Identifier: Apache-2.0
"""Symmetric compressed-tensors INT4 Linear on ixInfer NN v1."""

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.utils import set_weight_attrs

from .packed_int4_utils import group128_scales, pack_nn_v1


class IluPackedInt4Group128LinearMethod(LinearMethodBase):
    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        k, n = input_size_per_partition, sum(output_partition_sizes)
        if (k, n) != (input_size, output_size) or params_dtype != torch.bfloat16:
            raise ValueError("Packed INT4 Linear requires TP1 and BF16 activations")
        if k % 128 or n % 128:
            raise ValueError(
                f"Packed INT4 Linear requires 128-aligned N,K, got {n},{k}"
            )

        for name, width, dtype in (
            ("weight_packed", k // 8, torch.int32),
            ("weight_scale", k // 128, torch.float32),
        ):
            param = nn.Parameter(
                torch.empty(n, width, dtype=dtype), requires_grad=False
            )
            set_weight_attrs(param, dict(extra_weight_attrs, output_dim=0))
            layer.register_parameter(name, param)

    def process_weights_after_loading(self, layer):
        packed = layer.weight_packed
        scales = group128_scales(layer.weight_scale, packed.size(0), packed.size(1) * 8)
        weight = pack_nn_v1(packed)
        layer.weight_packed = nn.Parameter(weight, requires_grad=False)
        layer.weight_scale = nn.Parameter(scales.contiguous(), requires_grad=False)

    def apply(self, layer, x, bias=None):
        import ixformer.inference.functions as ops

        if bias is not None or x.dtype != torch.bfloat16:
            raise ValueError("Packed INT4 Linear requires bias-free BF16 input")
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], layer.weight_scale.shape[-1]))
        x_q, scales = ops.scaled_int8_quant(x.reshape(-1, x.shape[-1]).contiguous())
        y = ops.w4a8(
            x_q,
            layer.weight_packed,
            scales,
            layer.weight_scale,
            format="NN",
            version=1,
            group_size=128,
            output_dtype=x.dtype,
        )
        return y.view(*x.shape[:-1], y.size(-1))
