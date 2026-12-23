# SPDX-License-Identifier: Apache-2.0
"""Compatibility re-export for standard-layout MoE expert base class.

The canonical implementation lives in
``vllm_iluvatar.model_executor.layers.quantization.common.moe_experts``.
"""

from vllm_iluvatar.model_executor.layers.quantization.common.moe_experts import (
    BaseStandardExperts,
)

__all__ = ["BaseStandardExperts"]
