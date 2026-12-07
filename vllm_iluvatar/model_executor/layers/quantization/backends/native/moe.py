# SPDX-License-Identifier: Apache-2.0
"""Stream native expert shards into the IxInfer W4A8 weight contract."""

from typing import Any

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    get_moe_backend,
)
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    MoEComputeBindingMixin,
    pad_online_w4a8_config,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.registry import (
    IluvatarQuantRegistry,
)

logger = init_logger(__name__)


def _pack_weight(weight, layout, k_start=0, k_size=None, *, padded_shape=None):
    n, k = weight.shape
    value = weight.float()
    # w2's channel scale belongs to the full checkpoint K, including under TP.
    scale = value.abs().amax(dim=1, keepdim=True) / 127
    scale = torch.where(scale == 0, 1.0, scale)
    k_size = k if k_size is None else k_size
    q8 = (value.narrow(1, k_start, k_size) / scale).round().clamp_(-127, 127)
    q4 = (q8 / 18).round().to(torch.int8)
    if padded_shape is not None and padded_shape != (n, k_size):
        padded_n, padded_k = padded_shape
        q4 = torch.nn.functional.pad(q4, (0, padded_k - k_size, 0, padded_n - n))
        scale = torch.nn.functional.pad(scale, (0, 0, 0, padded_n - n), value=1.0)
        n, k_size = padded_shape
    if layout == "NN":
        tiles = q4.T.reshape(k_size // 32, 2, 16, n // 32, 2, 16)
        q4 = tiles.permute(0, 4, 2, 3, 1, 5).reshape(k_size, n)
    pairs = q4.reshape(*q4.shape[:-1], -1, 32)
    packed = ((pairs[..., :16] & 15) | (pairs[..., 16:] << 4)).flatten(-2)
    # IxInfer applies the code multiplier in the kernel.
    return packed, scale.T


@IluvatarQuantRegistry.register_method
class IluNativeToW4A8MoEMethod(MoEComputeBindingMixin, FusedMoEMethodBase):
    """Pack native BF16/FP16 experts into IxInfer W4A8 while loading.

    ``ilu_quant`` selects this class by name. NN v2 versus TN v2 comes from
    ``ilu_compute.moe.mode`` through ``native_moe_compute``. Omitting the mode
    keeps the ivcore11 default, ``ixinfer_w4a8_nn_v2``.
    """

    compute_source = "native W4A8 experts"

    def __init__(self, moe, selection, *, runtime_context=None):
        super().__init__(moe)
        self.selection = selection
        self._runtime_context = runtime_context
        self._runtime_recorded = False
        self._compute = self._runtime_weights = None
        self._loaded = set()

    @classmethod
    def from_ilu_runtime_config(cls, context: Any):
        from vllm.model_executor.layers.fused_moe import RoutedExperts
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )

        from vllm_iluvatar.config.ilu_compute import native_moe_compute
        from vllm_iluvatar.ilu_util.arch import cuda_arch, is_ivcore11
        from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.config import (
            dtype_name,
        )

        group = context.group
        gid = group.group_id
        weights = group.weights
        layer = context.layer
        if not isinstance(layer, RoutedExperts):
            raise TypeError(f"{gid}: native W4A8 only supports RoutedExperts")
        if not isinstance(context.original_method, UnquantizedFusedMoEMethod):
            raise TypeError(
                f"{gid}: native W4A8 requires UnquantizedFusedMoEMethod, got "
                f"{type(context.original_method).__name__}"
            )
        if group.require.original_disposition != "ignored":
            raise ValueError(
                f"{gid}: native W4A8 requires original_disposition=ignored"
            )
        if (
            weights.loading.mode != "transform"
            or weights.loading.stage != "weight_load"
        ):
            raise ValueError(
                f"{gid}: native W4A8 requires loading=transform@weight_load"
            )
        source, target = weights.source, weights.target
        if source.format != "native" or set(source.extra):
            raise ValueError(
                f"{gid}: native W4A8 requires a native source with no extra fields"
            )
        if set(source.dtypes) - {"bfloat16", "float16"} or not source.dtypes:
            raise ValueError(
                f"{gid}: native W4A8 source dtypes must be bfloat16 and/or float16"
            )
        activation = group.input_activations
        if (
            activation is None
            or activation.num_bits != 8
            or activation.type != "int"
            or activation.strategy != "token"
            or not activation.dynamic
            or activation.extra
            or group.output_activations is not None
        ):
            raise ValueError(
                f"{gid}: native W4A8 requires dynamic per-token INT8 activations "
                "and null output_activations"
            )
        if set(group.options):
            raise ValueError(
                f"{gid}: IluNativeToW4A8MoEMethod takes no iluvatar options; "
                "set ilu_compute.moe.mode"
            )
        params_dtype = getattr(layer, "params_dtype", None)
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"{gid}: native W4A8 requires BF16/FP16 expert weights, "
                f"got {params_dtype}"
            )
        if dtype_name(params_dtype) not in group.require.checkpoint_dtypes:
            raise ValueError(
                f"{gid}: params dtype {dtype_name(params_dtype)} is not in "
                f"checkpoint_dtypes {list(group.require.checkpoint_dtypes)}"
            )
        # Schema errors come from compute_options, before the architecture
        # check, so a bad ilu_compute fails the same way as every other model.
        selection = native_moe_compute()
        if not is_ivcore11():
            raise RuntimeError(
                "IluNativeToW4A8MoEMethod requires ivcore11, but the detected "
                f"architecture is {cuda_arch() or 'unknown'}"
            )
        if selection is None:
            raise ValueError(
                f"{gid}: ilu_compute.moe.mode=original keeps BF16 experts; "
                "do not select IluNativeToW4A8MoEMethod"
            )
        if selection.name != "ixinfer_w4a8" or selection.layout not in ("NN", "TN"):
            raise ValueError(
                f"{gid}: native W4A8 resolved {selection.name}/{selection.layout}, "
                "which this packer does not implement"
            )
        expected_format = f"int4-packed-{selection.layout.lower()}"
        if (
            target.format != expected_format
            or target.dtype != "int8"
            or target.strategy != "channel"
            or dict(target.extra) != {"pack_version": 2}
        ):
            raise ValueError(
                f"{gid}: native W4A8 target must be {expected_format} int8 "
                f"channel pack_version 2; ilu_compute.moe.mode resolved {selection.layout}"
            )
        logger.info_once(
            "ILU runtime quant: native routed experts -> %s_%s",
            selection.name,
            selection.layout.lower(),
        )
        return cls(layer.moe_config, selection, runtime_context=context)

    def _compute_config(self, layer):
        config = super()._compute_config(layer)
        return pad_online_w4a8_config(
            config,
            layer.moe_config.intermediate_size_per_partition_unpadded,
            self.selection,
        )

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        if self.moe.has_bias or not self.moe.is_act_and_mul:
            raise ValueError("Native W4A8 requires gated experts without bias")
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Native W4A8 requires BF16/FP16 expert weights")
        hidden = hidden_size
        unpadded = self.moe.intermediate_size_per_partition_unpadded
        intermediate = intermediate_size_per_partition if unpadded is None else unpadded
        compute = self._compute_config(layer)
        backend = get_moe_backend(self.selection)
        layout = self.selection.layout
        error = backend.support_error(compute, self.selection)
        if error is not None:
            raise ValueError(error)
        spec = backend.weight_specs[layout]
        for group, n, k in (
            ("w13", 2 * compute.intermediate, compute.w13_k),
            ("w2", compute.w2_n, compute.w2_k),
        ):
            weight_shape, scale_shape = spec.shapes(num_experts, n, k)
            weight = torch.nn.Parameter(
                torch.empty(weight_shape, dtype=spec.weight_dtype), requires_grad=False
            )
            scale = torch.nn.Parameter(
                torch.empty(scale_shape, dtype=spec.scale_dtype), requires_grad=False
            )
            scale.ilu_derived_at_load = True
            layer.register_parameter(f"{group}_weight", weight)
            layer.register_parameter(f"{group}_weight_scale", scale)
            weight.weight_loader = self._make_loader(
                layer, group, scale, hidden, intermediate, compute
            )
        self._num_experts = num_experts

    def _make_loader(self, layer, group, scale, hidden, intermediate, compute):
        layout = self.selection.layout
        tp = self.moe.moe_parallel_config.tp_size
        rank = self.moe.tp_rank

        def load(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
        ):
            local = layer._map_global_expert_id_to_local_expert_id(expert_id)
            if local < 0:
                return False if return_success else None
            if loaded_weight.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError(f"{weight_name} must contain BF16/FP16 weights")
            if self._runtime_context is not None:
                from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.config import (
                    dtype_name,
                )

                actual = dtype_name(loaded_weight.dtype)
                allowed = self._runtime_context.group.require.checkpoint_dtypes
                if actual not in allowed:
                    raise ValueError(
                        f"{weight_name} dtype {actual} is not in "
                        f"checkpoint_dtypes {list(allowed)}"
                    )
            is_gate_up = group == "w13"
            if is_gate_up:
                if shard_id not in ("w1", "w3") or loaded_weight.shape != (
                    intermediate * tp,
                    hidden,
                ):
                    raise ValueError(
                        f"Invalid gate/up expert shard {weight_name}: {loaded_weight.shape}"
                    )
                source = loaded_weight.narrow(0, rank * intermediate, intermediate)
                runtime_i = compute.intermediate
                offset = 0 if shard_id == "w1" else runtime_i
                target = param.data[local]
                if layout == "NN":
                    target = target.narrow(1, offset // 2, runtime_i // 2)
                else:
                    target = target.narrow(0, offset, runtime_i)
                target_scale = scale.data[local].narrow(1, offset, runtime_i)
                k_start, k_size = 0, hidden
                padded_shape = runtime_i, compute.w13_k
            else:
                if shard_id != "w2" or loaded_weight.shape != (
                    hidden,
                    intermediate * tp,
                ):
                    raise ValueError(
                        f"Invalid down expert shard {weight_name}: {loaded_weight.shape}"
                    )
                source = loaded_weight
                target, target_scale = param.data[local], scale.data[local]
                k_start, k_size = rank * intermediate, intermediate
                padded_shape = compute.w2_n, compute.w2_k
            # Keep the BF16 input and FP32 intermediates on the checkpoint
            # device. Upload only the packed weight and channel scales.
            packed, channel_scale = _pack_weight(
                source, layout, k_start, k_size, padded_shape=padded_shape
            )
            target.copy_(packed)
            target_scale.copy_(channel_scale)
            self._loaded.add((local, shard_id))
            return True if return_success else None

        return load

    def process_weights_after_loading(self, layer):
        from vllm.config import get_current_vllm_config

        if get_current_vllm_config().load_config.load_format != "dummy":
            expected = 3 * self._num_experts
            if len(self._loaded) != expected:
                raise ValueError(
                    f"{layer.layer_name}: loaded {len(self._loaded)} of {expected} expert shards"
                )
        self._bind_compute(layer)
        self._loaded.clear()
        if self._runtime_context is not None and not self._runtime_recorded:
            self._runtime_context.record_shape_result(transformed=True)
            self._runtime_recorded = True

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        if self._runtime_context is not None:
            self._runtime_context.assert_validation_complete()
        return super().apply(
            layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
        )
