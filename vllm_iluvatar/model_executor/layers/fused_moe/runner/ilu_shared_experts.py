# SPDX-License-Identifier: Apache-2.0
"""Iluvatar SharedExperts override.

Baseline : community ``runner/shared_experts.py`` @ v0.31.0 (db9527a468)
Delta    : override ``_disable_shared_experts_overlap`` to always allow
           multi-stream overlap (controlled by VLLM_DISABLE_SHARED_EXPERTS_STREAM
           env var instead of the community eplb / flashinfer checks).
           Dispatch prequantized gated MLPs with the original gate input.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
)
from vllm.utils.torch_utils import aux_stream, current_stream


class GatedSharedInput(NamedTuple):
    original: torch.Tensor
    quantized: tuple[torch.Tensor, torch.Tensor, torch.dtype]


class IluSharedExperts(SharedExperts):
    """Iluvatar override — always allow shared-experts overlap."""

    # [ILU override] _disable_shared_experts_overlap — delta: community checks
    # eplb backend + flashinfer conditions to disable overlap; Iluvatar
    # controls this solely via VLLM_DISABLE_SHARED_EXPERTS_STREAM env var.
    @property
    def _disable_shared_experts_overlap(self) -> bool:
        return False

    def _run_layer(self, inputs):
        if not isinstance(inputs, GatedSharedInput):
            return self._layer(inputs)

        from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP

        layer = self._layer
        if type(layer) is not Qwen2MoeMLP:
            return layer(inputs.original)
        # Match Qwen2MoeMLP.forward, also used by Qwen3Next and Qwen4.
        # Only the merged projection consumes the routed INT8 tuple.
        gate_up, _ = layer.gate_up_proj(inputs.quantized)
        out, _ = layer.down_proj(layer.act_fn(gate_up))
        return torch.sigmoid(layer.expert_gate(inputs.original)[0]) * out

    def begin_dispatch(self, inputs, *, overlap: bool):
        """Start shared work before dispatch; caller keeps inputs through join."""
        assert self._output[self._output_idx] is None
        projection = (
            inputs.quantized if isinstance(inputs, GatedSharedInput) else inputs
        )
        x = projection[0] if isinstance(projection, tuple) else projection
        if x.shape[0] == 0:
            dtype = projection[2] if isinstance(projection, tuple) else x.dtype
            self._output[self._output_idx] = torch.empty_like(x, dtype=dtype)
            return None
        stream = aux_stream() if overlap else None
        if stream is None:
            self._output[self._output_idx] = self._run_layer(inputs)
        else:
            stream.wait_stream(current_stream())
            with torch.cuda.stream(stream):
                self._output[self._output_idx] = self._run_layer(inputs)
        return stream

    def end_dispatch(self, stream):
        """Join immediately after dispatch and consume the normal output slot."""
        if stream is not None:
            current_stream().wait_stream(stream)
        return self.output
