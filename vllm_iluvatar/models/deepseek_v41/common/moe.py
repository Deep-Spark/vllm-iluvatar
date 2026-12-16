# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 router configuration shared by the base and performance models."""

import torch
from vllm import envs
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear


def _packed_int8_dispatch_enabled() -> bool:
    return envs.VLLM_ILU_V41_PACKED_INT8_DISPATCH


def make_moe_gate(config, prefix: str) -> GateLinear:
    gate = GateLinear(
        input_size=config.hidden_size,
        output_size=config.n_routed_experts,
        bias=False,
        out_dtype=torch.float32,
        prefix=f"{prefix}.gate",
    )
    # Keep the runtime switch lazy, including when vLLM enables its env cache.
    gate.packed_int8_dispatch_enabled = _packed_int8_dispatch_enabled
    return gate
