# SPDX-License-Identifier: Apache-2.0
"""CQ shared-expert projections for the validated dynamic W8A8 NN layout."""

import contextlib
from typing import NamedTuple

import torch
from dsv41_kernels.ivcore30 import shared_expert
from vllm import _custom_ops as ops

from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes import (
    IluCompressedTensorsW8A8Int8,
)
from vllm_iluvatar.models.deepseek_v4.model import IluDeepseekV4Fp8MLP


class SharedW2Input(NamedTuple):
    values: torch.Tensor
    scales: torch.Tensor
    dtype: torch.dtype
    half_chip: bool = False


def ensure_n32_swizzled(holder, *tensors) -> bool:
    """Permute N-dimension 32-column blocks to [0, 2, ..., 30, 1, 3, ..., 31] once."""
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        return True
    key = tuple((id(t), t.data_ptr()) for t in tensors)
    if getattr(holder, "_cq_swizzled_n32", None) == key:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    with torch.no_grad():
        for t in tensors:
            t.data.copy_(shared_expert.swizzle_n32(t.detach()))
    with contextlib.suppress(AttributeError):
        holder._cq_swizzled_n32 = key
    return True


def _nn_params(linear, device, k, n):
    scheme = getattr(linear, "scheme", None)
    if (
        not isinstance(scheme, IluCompressedTensorsW8A8Int8)
        or scheme.gemm_info.format_str != "NN"
        or scheme.is_static_input_scheme
        or not scheme.input_symmetric
        or linear.bias is not None
    ):
        return None
    weight, channels, static, zero, adjustment = scheme._get_layer_params(linear)
    if (
        static is not None
        or zero is not None
        or adjustment is not None
        or weight.device != device
        or weight.dtype != torch.int8
        or weight.shape != (k, n)
        or not weight.is_contiguous()
        or weight.data_ptr() % 64
        or not _scales(channels, device, n)
    ):
        return None
    context = getattr(linear.quant_method, "context", None)
    if context is not None:
        context.assert_validation_complete()
    return weight, channels


def _scales(value, device, rows):
    return (
        value is not None
        and value.device == device
        and value.dtype == torch.float32
        and value.shape in ((rows,), (rows, 1))
        and value.is_contiguous()
    )


class CQSharedMLP(IluDeepseekV4Fp8MLP):
    def prepare_cq_weights(self) -> None:
        if self.down_proj.reduce_results:
            return
        weight = getattr(self.down_proj, "weight", None)
        if not isinstance(weight, torch.Tensor) or not weight.is_cuda:
            return
        params = _nn_params(self.down_proj, weight.device, 2304, 5120)
        if params is not None:
            ensure_n32_swizzled(self.down_proj, *params)

    def _shared_w13_inputs(self, x, *, max_rows=256):
        prequantized = isinstance(x, tuple)
        if prequantized and (len(x) != 3 or x[2] != torch.bfloat16):
            return None
        data = x[0] if prequantized else x
        if (
            not data.is_cuda
            or data.ndim != 2
            or data.shape[1] != 5120
            or not 0 < data.shape[0] <= max_rows
            or not getattr(self.act_fn, "fuse_quant", False)
            or self.act_fn.swiglu_limit != 10.0
            or self.act_fn.fuse_quant_output_padding
        ):
            return None
        params = _nn_params(self.gate_up_proj, data.device, 5120, 4608)
        if params is None:
            return None
        if prequantized:
            scale = x[1]
            if (
                data.dtype != torch.int8
                or not data.is_contiguous()
                or data.data_ptr() % 64
                or not _scales(scale, data.device, data.shape[0])
            ):
                return None
        else:
            if data.dtype != torch.bfloat16:
                return None
            data, scale, _ = ops.scaled_int8_quant(
                data.contiguous(), None, None, symmetric=True
            )
        return data, scale, *params

    def _shared_w2(self, q, scale, *, half_chip: bool = False):
        rows = q.shape[0]
        if not self.down_proj.reduce_results:
            params = _nn_params(self.down_proj, q.device, 2304, 5120)
            if params is not None:
                weight, channels = params
                swizzled = ensure_n32_swizzled(self.down_proj, weight, channels)
                if rows == 0:
                    return q.new_empty((0, 5120), dtype=torch.bfloat16)
                if (
                    q.is_contiguous()
                    and q.data_ptr() % 64 != 0
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    q = q.clone()
                if q.is_contiguous() and q.data_ptr() % 64 == 0:
                    if rows <= 65536:
                        return shared_expert.shared_w2_nn(
                            q, weight, scale, channels, swizzled, half_chip
                        )
                    out = q.new_empty((rows, 5120), dtype=torch.bfloat16)
                    for start in range(0, rows, 65536):
                        end = min(start + 65536, rows)
                        out[start:end].copy_(
                            shared_expert.shared_w2_nn(
                                q[start:end],
                                weight,
                                scale[start:end],
                                channels,
                                swizzled,
                                False,
                            )
                        )
                    return out
        return self.down_proj((q, scale.reshape(-1, 1), torch.bfloat16))[0]

    def forward(self, x):
        if isinstance(x, SharedW2Input):
            if x.half_chip:
                return self._shared_w2(x.values, x.scales, half_chip=True)
            return self._shared_w2(x.values, x.scales)
        inputs = self._shared_w13_inputs(x)
        if inputs is None:
            data = x[0] if isinstance(x, tuple) else x
            if (
                isinstance(data, torch.Tensor)
                and data.is_cuda
                and not self.down_proj.reduce_results
                and _nn_params(self.down_proj, data.device, 2304, 5120) is not None
            ):
                gate_up, _ = self.gate_up_proj(x)
                act = self.act_fn(gate_up)
                if (
                    isinstance(act, tuple)
                    and len(act) == 3
                    and act[2] == torch.bfloat16
                ):
                    return self._shared_w2(act[0], act[1])
                return self.down_proj(act)[0]
            return super().forward(x)
        q, scale = shared_expert.shared_w13_swiglu_quant(*inputs)
        return self._shared_w2(q, scale)
