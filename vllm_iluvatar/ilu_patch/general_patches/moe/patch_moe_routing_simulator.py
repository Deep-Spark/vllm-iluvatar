# SPDX-License-Identifier: Apache-2.0
"""Extend vLLM's MoE routing simulator with an opt-in fixed-expert strategy.

Corresponds to: vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py
Target   : RoutingSimulator.register_strategy
Baseline : v0.31.0 (341bf7d4d1)
Why      : the built-in strategies cannot pin tokens to specific experts.
How      : register a strategy through the upstream simulator API.
Scope    : fixed_experts benchmarks with one shared Top-K and valid logical IDs.
Remove   : when upstream supports equivalent fixed routing.
"""

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="MoE routing simulator configuration")


def _apply() -> None:
    from vllm import envs

    if envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY != "fixed_experts":
        return

    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
        RoutingSimulator,
    )

    from vllm_iluvatar.envs import fixed_expert_ids
    from vllm_iluvatar.model_executor.layers.fused_moe.router.fixed_experts import (
        FixedExpertRouting,
    )

    RoutingSimulator.register_strategy(
        "fixed_experts", FixedExpertRouting(fixed_expert_ids())
    )
