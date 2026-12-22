# SPDX-License-Identifier: Apache-2.0
"""Shared weight preparation and execution for dynamic INT8 Linear."""

import ixformer.inference.functions as ixf_ops
import torch
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.layers.quantization.utils import replace_parameter

from vllm_iluvatar.model_executor.layers.quantization.backends.w8a8.linear import (
    IluW8A8Int8LinearBackend,
)


class IluW8A8Int8LinearMethod(LinearMethodBase):
    """Preserve the source loader and convert the assembled rank-local weight."""

    def __init__(
        self,
        original_method: LinearMethodBase,
        *,
        gemm_format: str = "TN",
        mixed_strategy: str = "CHANNEL",
        gemm_mode: str = "PERF",
    ) -> None:
        self.original_method = original_method
        self.scheme = IluW8A8Int8LinearBackend(
            strategy="channel",
            is_static_input_scheme=False,
            input_symmetric=True,
            ilu_params={
                "gemm_format": gemm_format,
                "mixed_strategy": mixed_strategy,
                "gemm_mode": gemm_mode,
            },
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self.original_method.create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        # UnquantizedLinearMethod does not set this, and the scheme reads it to
        # tell a fused module from a plain one.
        layer.logical_widths = output_partition_sizes
        layer.scheme = self.scheme

    def _quantize(self, layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Dense Linear: always run real quantize (upstream DummyModelLoader
        # style). Not carve-out (3) — layer is small vs MoE unpack OOM.
        qweight, channel_scale = self._quantize(layer)
        replace_parameter(layer, "weight", qweight)
        layer.register_parameter(
            "weight_scale",
            torch.nn.Parameter(channel_scale, requires_grad=False),
        )
        # Dynamic symmetric activations: the scheme reads these by name and
        # takes the no-zero-point path when they are absent.
        layer.input_scale = None
        layer.input_zero_point = None
        layer.azp_adj = None
        self.scheme.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.scheme.apply_weights(layer, x, bias)


class IluW8A8OnlineLinearMethod(LinearMethodBase):
    """Load BF16 weights, then delegate execution to the shared W8A8 backend.

    An optional trailing set of output rows stays BF16, for merged projections
    such as KDA QKV/B/F/G. The original method owns checkpoint loading and TP
    sharding; the backend owns packing, activation quantization and dispatch.
    """

    def __init__(
        self, original, quantized_rows: int | None = None, *, cat_output: bool = True
    ):
        self.original = original
        self.quantized_rows = quantized_rows
        self.cat_output = cat_output
        self.scheme = IluW8A8Int8LinearBackend(
            strategy="channel",
            is_static_input_scheme=False,
            input_symmetric=True,
            ilu_params={
                "mixed_strategy": "CHANNEL",
                "gemm_format": "NN",
                "gemm_mode": "PERF",
            },
        )

    def create_weights(self, *args, **kwargs):
        return self.original.create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer):
        self.original.process_weights_after_loading(layer)
        weight = layer.weight.detach()
        if weight.dtype != torch.bfloat16 or weight.ndim != 2:
            raise ValueError("Online W8A8 requires a 2D BF16 weight")
        rows = weight.shape[0] if self.quantized_rows is None else self.quantized_rows
        if not 0 < rows <= weight.shape[0]:
            raise ValueError("Quantized row count must be within the projection weight")
        # Quantize in row chunks to avoid 3x full-matrix FP32 transient peak
        # on large vocabulary heads (e.g. [77440, 6144] -> ~5.4 GiB peak).
        quantized = torch.empty(
            (rows, weight.shape[1]), dtype=torch.int8, device=weight.device
        )
        scale = torch.empty((rows, 1), dtype=torch.float32, device=weight.device)
        chunk_rows = 4096
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            w_chunk = weight[start:end].float()
            s_chunk = w_chunk.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            scale[start:end].copy_(s_chunk)
            quantized[start:end].copy_(
                (w_chunk / s_chunk).round().clamp(-127, 127).to(torch.int8)
            )
            del w_chunk, s_chunk
        if self.quantized_rows is not None:
            layer.register_buffer(
                "bf16_tail_weight", weight[rows:].contiguous().clone()
            )
        layer.weight = torch.nn.Parameter(quantized, requires_grad=False)
        layer.register_parameter(
            "weight_scale", torch.nn.Parameter(scale, requires_grad=False)
        )
        layer.logical_widths = [rows]
        self.scheme.process_weights_after_loading(layer)

    def apply_parts(self, layer, flat):
        """Return the W8A8 output and optional BF16 tail for a 2D input."""
        if flat.ndim != 2:
            raise ValueError("Online W8A8 projection parts require a 2D input")
        w8a8_in = flat
        if (
            self.quantized_rows is None
            and flat.is_cuda
            and flat.is_contiguous()
            and flat.dtype == torch.bfloat16
        ):
            from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
                lookup_activation_prequant,
            )

            prequant = lookup_activation_prequant(flat)
            if (
                prequant is not None
                and prequant[0].dtype == torch.int8
                and prequant[0].shape == flat.shape
            ):
                w8a8_in = (prequant[0], prequant[1], flat.dtype)
        output = self.scheme.apply_weights(layer, w8a8_in, bias=None)
        tail = None
        if self.quantized_rows is not None:
            if flat.is_cuda and self.scheme.arch in ("ivcore30", "ivcore11"):
                tail = ixf_ops.linear(flat, layer.bf16_tail_weight)
            else:
                tail = torch.nn.functional.linear(flat, layer.bf16_tail_weight)
        return output, tail

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("Online W8A8 mixed projections do not support bias")
        flat = x.reshape(-1, x.shape[-1])
        output, tail = self.apply_parts(layer, flat)
        if tail is not None:
            if not self.cat_output:
                return (
                    output.view(*x.shape[:-1], output.shape[-1]),
                    tail.view(*x.shape[:-1], tail.shape[-1]),
                )
            output = torch.cat((output, tail), dim=-1)
        return output.view(*x.shape[:-1], output.shape[-1])
