# SPDX-License-Identifier: Apache-2.0
"""Content-independent routing for fixed-workload MoE benchmarks."""

import torch
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    _get_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingStrategy,
)

from vllm_iluvatar._custom_ops import _mask_topk_padding


class FixedExpertRouting(RoutingStrategy):
    def __init__(self, expert_ids: tuple[int, ...]):
        if not expert_ids or min(expert_ids) < 0 or len(set(expert_ids)) != len(
            expert_ids
        ):
            raise ValueError("Fixed expert IDs must be nonempty, non-negative and unique")
        self.expert_ids = expert_ids
        self._device_plan: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def route_tokens(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        indices_type: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if top_k != len(self.expert_ids):
            raise ValueError(f"Fixed routing needs {top_k} expert IDs (the model's top-k)")
        if max(self.expert_ids) >= router_logits.shape[-1]:
            raise ValueError(
                f"Fixed expert IDs must be less than {router_logits.shape[-1]}"
            )

        # Match the native router's default used by Iluvatar W4A8.
        dtype = indices_type if indices_type is not None else torch.int32
        key = (hidden_states.device, dtype)
        if key not in self._device_plan:
            # Reuse constants created during warmup; avoid host-to-device copies
            # on the graph-captured decode path.
            ids = torch.tensor(self.expert_ids, dtype=dtype, device=key[0])
            weights = torch.full((top_k,), 1.0 / top_k, dtype=torch.float32, device=key[0])
            self._device_plan[key] = weights, ids
        weights, ids = self._device_plan[key]
        rows = hidden_states.shape[0]
        weights = weights.expand(rows, top_k).clone(memory_format=torch.contiguous_format)
        ids = ids.expand(rows, top_k).clone(memory_format=torch.contiguous_format)
        _mask_topk_padding(weights, ids, _get_padding_mask(rows))
        return weights, ids
