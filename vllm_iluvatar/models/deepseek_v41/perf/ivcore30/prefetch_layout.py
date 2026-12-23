# SPDX-License-Identifier: Apache-2.0
"""Build each chunk's exact expert layout after its AG completes, on a compute stream."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_fast_ops import (
    moe_ep_group_layout_fast,
)


@lru_cache(maxsize=8)
def layout_stream(device):
    return torch.cuda.Stream(device=device)


@lru_cache(maxsize=16)
def staging(device, slot):
    return torch.empty(1, dtype=torch.int32, pin_memory=True), torch.cuda.Event()


@dataclass
class ChunkLayout:
    weights: torch.Tensor
    ids: torch.Tensor
    inverse: torch.Tensor
    order: torch.Tensor
    layout: torch.Tensor
    total: torch.Tensor
    host: torch.Tensor
    done: torch.cuda.Event

    def acquire(self, stream):
        self.done.synchronize()
        for tensor in (
            self.weights,
            self.ids,
            self.inverse,
            self.order,
            self.layout,
            self.total,
        ):
            tensor.record_stream(stream)
        count = int(self.host[0])
        if not 0 <= count <= self.ids.numel():
            raise ValueError(f"Invalid number of expert rows {count}")
        return max(256, (count + 255) // 256 * 256)


def prepare_chunk(comm, handle, slot, expert_map, local_experts, unpack):
    device = expert_map.device
    stream = layout_stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        gathered = comm.wait_ag_zero_copy(handle, stream=stream)
        weights, ids = unpack(gathered, 5120, 6)

        def scratch(name, shape):
            return dp8_fast_ops.get_scratch(
                device, f"early_layout_{slot}_{name}", shape, torch.int32
            )

        inverse = scratch("inverse", ids.shape)
        order = scratch("order", (ids.numel(),))
        layout = scratch("layout", (local_experts, 3))
        total = scratch("total", (1,))
        workspace = scratch("workspace", (128 * local_experts,))
        moe_ep_group_layout_fast(
            ids.contiguous(),
            expert_map.contiguous(),
            inverse,
            order,
            layout,
            total,
            workspace,
            expert_map.numel(),
            local_experts,
            False,
            ids.numel(),
        )
        host, done = staging(device, slot)
        host.copy_(total, non_blocking=True)
        done.record(stream)
    return ChunkLayout(weights, ids, inverse, order, layout, total, host, done)
