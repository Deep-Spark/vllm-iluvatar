# SPDX-License-Identifier: Apache-2.0
"""Packed INT4 Group128 routed experts for ixInfer and IxMM."""

import torch
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase

from vllm_iluvatar.model_executor.layers.fused_moe import local_expert_range
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEWeightSpec,
    get_moe_backend,
)
from vllm_iluvatar.model_executor.layers.quantization import IluvatarQuantRegistry
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    MoEComputeBindingMixin,
    validate_contiguous_expert_map,
)

from .packed_int4_utils import group128_scales, pack_nn_v1


def load_expert_shard(param, value, num_experts, *, is_scale):
    """Load the local EP range from a fused compressed-tensors weight or scale."""
    start, end = param.local_expert_range
    n, k = param.unpacked_dims
    shape = (num_experts, n, k // (128 if is_scale else 8))
    if tuple(value.shape) != shape or end - start != param.size(0):
        raise ValueError(f"Invalid expert tensor {value.shape}, expected {shape}")
    part = value[start:end]
    if is_scale:
        param.copy_(group128_scales(part, n, k))
    else:
        # Bound unpack workspace even for large EP shards.
        for i, src in enumerate(part.split(4)):
            param[i * 4 : i * 4 + len(src)].copy_(pack_nn_v1(src.to(param.device)))


@IluvatarQuantRegistry.register_method
class IluPackedInt4Group128MoE(MoEComputeBindingMixin, FusedMoEMethodBase):
    """Load compressed-tensors Group128 experts (TP1, BF16 inputs)."""

    compute_source = "Packed INT4"
    required_weight_spec = MoEWeightSpec(
        "packed_int4_group128", "NN", torch.int8, scale_group_size=128
    )

    def __init__(self, config, layer, ilu_params):
        super().__init__(layer.moe_config)
        self.selection = None
        self._compute = self._runtime_weights = None

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **attrs,
    ):
        if self.moe.tp_size != 1 or params_dtype != torch.bfloat16:
            raise ValueError("Packed INT4 requires TP1 and BF16 activations")
        selection = self._select_compute()
        backend = get_moe_backend(selection)
        validate_contiguous_expert_map(backend, layer, num_experts, self.moe)
        config = self._compute_config(layer)
        error = backend.support_error(config, selection)
        if error:
            raise ValueError(error)
        shard = local_expert_range(
            layer.global_num_experts, num_experts, self.moe.ep_rank, self.moe.ep_size
        )
        spec = backend.get_weight_spec(selection.layout, selection.group_size)
        h, i = hidden_size, intermediate_size_per_partition
        for name, n, k in (("w13", 2 * i, h), ("w2", h, i)):
            for suffix, shape, dtype in zip(
                ("_weight", "_weight_scale"),
                spec.shapes(num_experts, n, k),
                (spec.weight_dtype, spec.scale_dtype),
            ):
                param = torch.nn.Parameter(
                    torch.empty(shape, dtype=dtype), requires_grad=False
                )
                param.local_expert_range = shard
                param.unpacked_dims = (n, k)
                layer.register_parameter(name + suffix, param)

    def process_weights_after_loading(self, layer):
        self._bind_compute(layer)
