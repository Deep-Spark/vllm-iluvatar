# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Iluvatar OOT override for the MoE router gate linear layer.

Corresponds to: vllm/model_executor/layers/fused_moe/router/gate_linear.py

Target   : vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear
Baseline : v0.31.0 (db9527a468)
Why      : community GateLinear enables CUDA/Hopper/Blackwell router GEMM
           branches that are NVIDIA-specific; Iluvatar should preserve the
           dispatch semantics but use equivalent torch implementations for
           unsupported kernels.
How      : @GateLinear.register_oot subclass; keep community initialization
           intact and override only forward.  The ixformer bf16×bf16→fp32
           GEMM path replaces community Tier 3 (cuBLAS bf16→fp32).
Scope    : imported during ``apply_oot_registrations()``.
Remove   : when Iluvatar provides compatible router GEMM kernels for these
           GateLinear dispatch branches.
"""

from __future__ import annotations

import torch
from torch.nn.parameter import Parameter
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import IVCORE11, IVCORE30, cuda_arch


@GateLinear.register_oot()
class IluGateLinear(GateLinear):
    """Use community GateLinear dispatch with Iluvatar-safe implementations."""

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        # MiniMax's gate is replicated under TP: K=6144, N=128 on every
        # rank. Keep the checkpoint FP32 weights and select only measured
        # shape ranges. ivcore11's M=7 is a near tie, so prefer torch there.
        arch = cuda_arch() if x.is_cuda else None
        if (
            x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and self.out_dtype == torch.float32
            and self.weight.dtype == torch.float32
            and self.weight.shape == (128, 6144)
            and self.bias is None
            and x.is_contiguous()
            and self.weight.is_contiguous()
            and arch in (IVCORE11, IVCORE30)
        ):
            import ixformer.inference.functions as ixfops

            native_max_m = 6 if arch == IVCORE11 else 32
            if (
                x.shape[0] <= native_max_m
                and x.data_ptr() % 16 == 0
                and self.weight.data_ptr() % 16 == 0
            ):
                return self._return(
                    ixfops.router_gemm_bf16_fp32_fp32(
                        x, self.weight, backend="ixformer_native"
                    )
                )
            if arch == IVCORE11 and 7 <= x.shape[0] <= 32:
                return self._return(
                    ixfops.router_gemm_bf16_fp32_fp32(x, self.weight, backend="torch")
                )
            if arch == IVCORE30 and 128 <= x.shape[0] <= 4096:
                return self._return(ixfops.mixed_type_linear(x, self.weight))

        # A model must explicitly opt in: the shape alone is not a model
        # identity and another model may also use a BF16 [256, 6144] gate.
        # GLM-5.2 decode batches here are one DP rank (bs <= 128), where
        # torch's BF16 GEMM beats the quantized dispatch. The 0.27 server
        # logged this path at bs 16.
        if (
            getattr(self, "use_bf16_small_batch_gate", False)
            and x.dtype == torch.bfloat16
            and self.weight.dtype == x.dtype
            and x.ndim == 2
            and 0 < x.shape[0] <= 128
            and self.weight.shape == (256, 6144)
            and (self.skip_bias_add or self.bias is None or self.bias.dtype == x.dtype)
            and self.out_dtype in (None, torch.bfloat16)
        ):
            bias = None if self.skip_bias_add else self.bias
            if arch == IVCORE30 and torch.cuda.is_current_stream_capturing():
                import ixformer.inference.functions as ixfops

                output = ixfops.linear(x, self.weight, bias)
            else:
                output = torch.nn.functional.linear(x, self.weight, bias)
            output_bias = self.bias if self.skip_bias_add else None
            return (output, output_bias) if self.return_bias else output

        if (
            getattr(self, "use_fp32_router_gate", False)
            and x.is_cuda
            and getattr(self, "is_unquantized", True)
            and getattr(self, "weight", None) is not None
        ):
            bias = (
                None
                if self.skip_bias_add
                else (self.bias.float() if self.bias is not None else None)
            )
            output = torch.nn.functional.linear(x.float(), self.weight.float(), bias)
            if self.out_dtype is not None and self.out_dtype != torch.float32:
                output = output.to(self.out_dtype)
            output_bias = self.bias if self.skip_bias_add else None
            return (output, output_bias) if self.return_bias else output

        if self.out_dtype is not None and x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)

        if (
            self.out_dtype is not None
            and self.out_dtype == torch.float32
            and x.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
        ):
            import ixformer.inference.functions as ixfops

            n = self.weight.shape[0]
            output = None
            from .router_extensions import get_router_extension

            extension = get_router_extension()
            if extension is not None:
                output = extension.gemm(x, self.weight, n)
            if output is None:
                if (
                    hasattr(ixfops, "router_gate_gemm")
                    and n > ilu_envs.VLLM_ILU_ROUTER_GATE_GEMM_N_THRESHOLD
                ):
                    output = ixfops.router_gate_gemm(x, self.weight)
                else:
                    output = ixfops.gemm_bf16_bf16_fp32(x, self.weight, format="TN")
            output_bias = self.bias if self.skip_bias_add else None
            return (output, output_bias) if self.return_bias else output

        result = super(GateLinear, self).forward(x)
        if self.out_dtype is None:
            return result
        if isinstance(result, tuple):
            output, output_bias = result
            return output.to(self.out_dtype), output_bias
        return result.to(self.out_dtype)
