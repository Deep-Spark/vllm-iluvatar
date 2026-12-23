# SPDX-License-Identifier: Apache-2.0
"""Compatibility re-exports for GEMM layout and padding helpers.

The canonical implementation lives in
``vllm_iluvatar.model_executor.layers.quantization.common.gemm_info``.
"""

from vllm_iluvatar.model_executor.layers.quantization.common.gemm_info import (
    GemmInfo,
    W4A8GemmInfo,
    W4A8GroupGemmInfo,
    W8A8GemmInfo,
    W8A8GroupGemmInfo,
    align_up,
    hidden_padding,
    pad_tensor,
    replace_with_padded,
    unpad_tensor,
)

__all__ = [
    "GemmInfo",
    "W4A8GemmInfo",
    "W4A8GroupGemmInfo",
    "W8A8GemmInfo",
    "W8A8GroupGemmInfo",
    "align_up",
    "hidden_padding",
    "pad_tensor",
    "replace_with_padded",
    "unpad_tensor",
]
