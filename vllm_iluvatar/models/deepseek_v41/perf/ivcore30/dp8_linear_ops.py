# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 DP8 prefill quantization, output reuse, and router GEMM."""

from __future__ import annotations

from contextvars import ContextVar

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

_Q_PROJECTION_OUTPUT: ContextVar[tuple[int, torch.Tensor] | None] = ContextVar(
    "q_projection_output", default=None
)


def _fast_ops_enabled() -> bool:
    return dp8_getenv("DP8_FAST_OPS", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


class DP8LinearExtension:
    @staticmethod
    def quantize(A: torch.Tensor):
        if not (
            A.is_cuda
            and A.dtype == torch.bfloat16
            and A.is_contiguous()
            and A.dim() == 2
            and A.shape[0] >= 128
            and (A.shape[1] % 8 == 0)
            and A.shape[1] <= 8192
            and _fast_ops_enabled()
        ):
            return None
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops

        if not dp8_fast_ops.FAST_FP8_QUANT:
            return None
        a_fp8 = torch.empty(A.shape, dtype=torch.float8_e4m3fn, device=A.device)
        a_scale = torch.empty((A.shape[0],), dtype=torch.float32, device=A.device)
        dp8_fast_ops.fp8_per_token_quant_fast(A, a_fp8, a_scale)
        return a_fp8, a_scale

    @staticmethod
    def output_target(kernel, A: torch.Tensor, B: torch.Tensor):
        if not (
            B.shape[0] == 32768
            and (A.shape[0] > 8192 or _Q_PROJECTION_OUTPUT.get() is not None)
        ):
            return None
        binding = _Q_PROJECTION_OUTPUT.get()
        if binding is None or binding[0] != A.data_ptr():
            return None
        view = binding[1]
        if (
            view.shape == (A.shape[0], B.shape[0])
            and view.is_contiguous()
            and view.device == A.device
            and view.dtype == kernel.config.out_dtype == torch.bfloat16
        ):
            return view
        return None


class DP8RouterExtension:
    @staticmethod
    def gemm(x: torch.Tensor, weight: torch.Tensor, n: int):
        if not (
            x.ndim == 2
            and x.shape[0] > 512
            and 128 < n <= 384
            and x.shape[1] >= 128
            and x.shape[1] % 32 == 0
            and _fast_ops_enabled()
        ):
            return None
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops

        if dp8_fast_ops.FAST_ROUTER_GATE:
            return dp8_fast_ops.router_gate_gemm_prefill(x, weight)
        return None
