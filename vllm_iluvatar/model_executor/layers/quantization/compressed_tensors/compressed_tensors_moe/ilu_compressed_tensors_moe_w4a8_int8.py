# SPDX-License-Identifier: Apache-2.0
"""
Iluvatar W4A8 MoE method for compressed-tensors models.

Selected when a config group has an ``iluvatar`` block and Compressed-Tensors
describes 4-bit weights with 8-bit activations. Layout is taken from
``iluvatar.gemm_format`` and ``iluvatar.pack_version``.
"""

from typing import Any

import ixformer.inference.functions as ixfops  # type: ignore
import torch
import vllm.envs as envs
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
)
from ixformer.inference.functions.ops.moe.float.fused_moe import (
    _prepack_fused_moe_w4a8_tn_weights_,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
    FusedMoEPrepareAndFinalizeModular,
    FusedMoeWeightScaleSupported,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa E501
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.utils import set_weight_attrs

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_util.arch import is_ivcore11
from vllm_iluvatar.model_executor.layers.fused_moe import local_expert_range
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_decode_metadata import (
    _ensure_cuda_graph_safe_dispatch,
    _is_only_decode,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (
    expand_packed_routed_rows,
)
from vllm_iluvatar.model_executor.layers.quantization.common import weight_utils
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    resolve_ep_expert_counts,
    validate_non_empty_ep_shards,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.ilu_w4a8_gemv import (
    w4a8_group_gemv,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.ilu_w4a8_layout import (  # noqa: E501
    repack_w4a8_tn_to_nn,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.ilu_utils import (
    W4A8GroupGemmInfo,
    hidden_padding,
    pad_tensor,
    replace_with_padded,
    unpad_tensor,
)

logger = init_logger(__name__)

_FUSE_W13_ENGAGED_LOGGED = False
_FUSE_W13_SKIP_LOGGED = False
_SUPPORTED_W13_INTERMEDIATES = (256, 512, 1024, 2048)
_SUPPORTED_W13_EXPERTS = (32, 64, 128, 256)
_SUPPORTED_W13_ROWS = (1, 2, 4, 8)


def _get_ilu_output_scale(layer: RoutedExperts) -> float:
    return getattr(layer, "_ilu_output_scale", 1.0)


def _unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """``(..., L // 2)`` packed INT4 -> ``(..., L)`` sign-extended values.

    Inverse of the nibble packing in ixformer's ``quant_repack_int4``: the last
    dim is walked in groups of 32 values / 16 bytes, where byte ``j`` holds
    value ``j`` in the low nibble and value ``j + 16`` in the high nibble.
    """
    *lead, half = packed.shape
    if half % 16:
        raise ValueError(f"packed last dim {half} must be a multiple of 16")
    v = packed.reshape(*lead, half // 16, 16).to(torch.int16)
    low = (v & 0x0F) - ((v & 0x08) << 1)
    high = v >> 4
    return torch.cat([low, high], dim=-1).reshape(*lead, half * 2).to(torch.int8)


def _pack_int4(values: torch.Tensor) -> torch.Tensor:
    """``(..., L)`` INT4 values -> ``(..., L // 2)`` packed. Inverse of
    :func:`_unpack_int4`."""
    *lead, length = values.shape
    if length % 32:
        raise ValueError(f"value last dim {length} must be a multiple of 32")
    v = values.reshape(*lead, length // 32, 32).to(torch.int16)
    low, high = v[..., :16], v[..., 16:]
    packed = ((high & 0x0F) << 4) | (low & 0x0F)
    packed = torch.where(packed > 127, packed - 256, packed)
    return packed.reshape(*lead, length // 2).to(torch.int8)


def _relayout_int4_tn_to_nn(w_tn: torch.Tensor) -> torch.Tensor:
    """``(E, n, k // 2)`` TN-packed INT4 -> ``(E, k, n // 2)`` NN-packed.

    Mirrors the ``format[0] == "N"`` branch of ixformer's
    ``quant_repack_int4``: TN stores the raw ``(n, k)`` values, NN transposes to
    ``(k, n)`` and applies a 32x32 block swizzle before packing along ``n``.
    Converted one expert at a time to bound the INT16 scratch.
    """
    num_experts, n, half_k = w_tn.shape
    k = half_k * 2
    if k % 32 or n % 32:
        raise ValueError(f"TN->NN relayout needs k={k}, n={n} multiples of 32")
    out = w_tn.new_empty((num_experts, k, n // 2))
    for e in range(num_experts):
        vals = _unpack_int4(w_tn[e]).transpose(0, 1).contiguous()
        vals = vals.reshape(k // 32, 2, 16, n // 32, 2, 16)
        vals = vals.permute(0, 4, 2, 3, 1, 5).contiguous().reshape(k, n)
        out[e] = _pack_int4(vals)
    return out


def _fuse_moe_w13_enabled() -> bool:
    return ilu_envs.VLLM_ILU_FUSE_MOE_W13


def _log_fuse_w13_skip(reason: str) -> None:
    global _FUSE_W13_SKIP_LOGGED
    if _FUSE_W13_SKIP_LOGGED:
        return
    logger.debug("fuse_moe_w13 skip: %s", reason)
    _FUSE_W13_SKIP_LOGGED = True


def _log_fuse_w13_engaged(
    num_experts: int, hidden: int, intermediate: int, rows: int
) -> None:
    global _FUSE_W13_ENGAGED_LOGGED
    if _FUSE_W13_ENGAGED_LOGGED:
        return
    logger.debug(
        "fuse_moe_w13 engaged E=%s H=%s I=%s rows=%s",
        num_experts,
        hidden,
        intermediate,
        rows,
    )
    _FUSE_W13_ENGAGED_LOGGED = True


def int4_w4a8_moe_quant_config(
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    g1_alphas: torch.Tensor | None = None,
    g2_alphas: torch.Tensor | None = None,
) -> FusedMoEQuantConfig:
    """Construct the modular MoE quant config for INT8 activations + INT4 weights."""
    return FusedMoEQuantConfig.make(
        torch.int8,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        g1_alphas=g1_alphas,
        g2_alphas=g2_alphas,
        per_act_token_quant=True,
        weight_dtype="int4",
    )


class IluCompressedTensorsW4A8Int8MoEMethod(CompressedTensorsMoEMethod):
    """
    Iluvatar W4A8 MoE method using ixformer native kernels.

    Weights are stored as INT4-packed-in-INT8 (pack_factor=2), halving
    the weight memory compared to full INT8.  Inference uses ixformer's
    moe_w4a8_group_gemm / moe_w4a8_group_gemv kernels directly.
    """

    def __init__(
        self,
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs,
        moe: FusedMoEConfig,
        layer_name: str | None = None,
        ilu_params: dict[str, Any] | None = None,
    ):
        super().__init__(moe)
        ilu_params = ilu_params or {}
        self.has_bias = self.moe.has_bias
        self.weight_quant = weight_quant
        self.input_quant = input_quant

        # Weight can be channel-wise (group_size=None) or group-wise
        self.group_size = (
            weight_quant.group_size if (weight_quant.group_size is not None) else -1
        )

        self.weight_symmetric = self.weight_quant.symmetric
        self.gemm_format = ilu_params.get("gemm_format", "")
        # Allocate in checkpoint layout; optionally switch the loaded runtime copy.
        self._explicit_runtime_layout = bool(ilu_envs.VLLM_ILU_MOE_RUNTIME_LAYOUT)
        self.runtime_gemm_format = (
            ilu_envs.VLLM_ILU_MOE_RUNTIME_LAYOUT or self.gemm_format
        )
        self.version = ilu_params.get("pack_version", -1)
        assert self.version in (1, 2), (
            "IluCompressedTensorsW4A8Int8MoEMethod only supports pack_version 1 or 2"
        )
        assert self.gemm_format in ["TN", "NN"], (
            "IluCompressedTensorsW4A8Int8MoEMethod only supports format TN or NN"
        )
        if self.runtime_gemm_format not in ("TN", "NN"):
            raise ValueError(
                "VLLM_ILU_MOE_RUNTIME_LAYOUT must be TN or NN, got "
                f"{self.runtime_gemm_format!r}"
            )
        if self.runtime_gemm_format != self.gemm_format and not (
            self.gemm_format == "TN" and self.runtime_gemm_format == "NN"
        ):
            raise NotImplementedError(
                "Only packed TN checkpoint to NN runtime conversion is supported"
            )
        if self.runtime_gemm_format != self.gemm_format and (
            self.group_size != -1 or not self.weight_symmetric or self.version != 2
        ):
            raise NotImplementedError(
                "Runtime TN→NN conversion requires symmetric per-channel W4A8 v2"
            )
        if not (
            (
                self.weight_quant.strategy == QuantizationStrategy.CHANNEL
                or self.weight_quant.strategy == QuantizationStrategy.GROUP
            )
            and self.input_quant.strategy == QuantizationStrategy.TOKEN
        ):
            raise ValueError(
                "For INT4 pack2 Fused MoE layers, only per-channel or group "
                "scales for weights and per-token scales for activations are "
                f"supported. Found {self.weight_quant}, {self.input_quant}"
            )
        self.static_input_scales = not self.input_quant.dynamic

        # Grow-only buffer for swigluoai_uninterleave (MiniMax-M3); unused by
        # DeepSeek-V4 silu/swiglu paths.
        self._interleave_buf: torch.Tensor | None = None

        # Decode kernel follows the on-disk layout by default: NN/v1 uses
        # moe_w4a8_group_gemm(enable_cuda_graph=True); TN/v2 stays on
        # moe_w4a8_group_gemv. create_weights keeps the on-disk shapes so
        # loading is unaffected. Opt-in VLLM_ILU_MOE_RUNTIME_LAYOUT=NN can
        # losslessly repack a TN v2 checkpoint for the EP NN GEMV.
        self.decode_group_gemm = (
            self.gemm_format == "NN"
            and self.version == 1
            and self.group_size == -1
            and not self.has_bias
            and self.weight_symmetric
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if (
            getattr(layer, "expert_map", None) is not None
            and getattr(layer, "expert_placement_strategy", "linear") != "linear"
        ):
            raise ValueError(
                f"{type(self).__name__} EP only supports linear expert placement, "
                f"got {layer.expert_placement_strategy!r}"
            )
        weight_dtype = torch.int8
        base_attrs = dict(extra_weight_attrs)

        # [1] Build GEMM metadata and raw (unpadded) tensor shapes.
        self.gemm1_info = W4A8GroupGemmInfo(
            self.gemm_format,
            k=hidden_size,
            n=2 * intermediate_size_per_partition,
        )
        self.gemm2_info = W4A8GroupGemmInfo(
            self.gemm_format,
            k=intermediate_size_per_partition,
            n=hidden_size,
        )
        # IxFormer's moe_w4a8_group_gemm enforces format == 0 (NN) whenever
        # weights.size(0) == 1, whereas fused_moe_w4a8_prefill requires TN and
        # accepts any positive local expert count on supported AG/RS shapes.
        global_num_experts, effective_ep_size, has_ep = resolve_ep_expert_counts(
            layer, num_experts, self.moe
        )
        if has_ep:
            validate_non_empty_ep_shards(
                global_num_experts,
                effective_ep_size,
                num_experts,
                context=type(self).__name__,
            )
        if (
            self.runtime_gemm_format == "TN"
            and has_ep
            and (num_experts < 2 or global_num_experts < 2 * effective_ep_size)
            and not self._can_use_fused_w4a8_prefill(
                layer, hidden_size, intermediate_size_per_partition, params_dtype
            )
        ):
            nn1 = W4A8GroupGemmInfo(
                "NN", k=hidden_size, n=2 * intermediate_size_per_partition
            )
            nn2 = W4A8GroupGemmInfo(
                "NN", k=intermediate_size_per_partition, n=hidden_size
            )
            can_auto_repack_nn = (
                not getattr(self, "_explicit_runtime_layout", False)
                and self.gemm_format == "TN"
                and self.group_size == -1
                and self.weight_symmetric
                and self.version == 2
                and envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO != "FUSED"
                and self.gemm1_info.get_pad_k() == nn1.get_pad_k()
                and self.gemm1_info.get_pad_n() == nn1.get_pad_n()
                and self.gemm2_info.get_pad_k() == nn2.get_pad_k()
                and self.gemm2_info.get_pad_n() == nn2.get_pad_n()
            )
            if can_auto_repack_nn:
                self.runtime_gemm_format = "NN"
                logger.info_once(
                    "[W4A8 runtime layout] Switching TN checkpoint to NN "
                    "runtime layout because global_num_experts=%d with "
                    "ep_size=%d leaves <2 experts on at least one rank",
                    global_num_experts,
                    effective_ep_size,
                )
            else:
                raise ValueError(
                    "W4A8 TN layout requires at least 2 experts per EP rank "
                    f"(got global_num_experts={global_num_experts}, "
                    f"ep_size={effective_ep_size}, "
                    f"local_num_experts={num_experts}); use NN runtime "
                    "layout instead."
                )
        # Keep create_weights on original shapes so checkpoint loading is exact.
        # Padding is deferred to process_weights_after_loading().
        w13_shape = (num_experts, *self.gemm1_info.get_weight_shape())
        w2_shape = (num_experts, *self.gemm2_info.get_weight_shape())
        logger.debug_once(
            f"[W4A8GroupGemmInfo] create gemm13 shape:{w13_shape} "
            f"gemm2 shape:{w2_shape}"
        )

        # [2] Register core expert weights (w13 / w2).
        w13_weight = torch.nn.Parameter(
            torch.empty(w13_shape, dtype=weight_dtype), requires_grad=False
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, base_attrs)
        if self.gemm1_info.format_str == "NN":
            w13_weight.shard_dim = 1

        w2_weight = torch.nn.Parameter(
            torch.empty(w2_shape, dtype=weight_dtype), requires_grad=False
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, base_attrs)
        if self.gemm2_info.format_str == "NN":
            w2_weight.shard_dim = 0

        # [3] Register weight scales (w13_weight_scale / w2_weight_scale).
        scale_groups_w13 = (
            1
            if self.version == 2 or self.group_size == -1
            else self.gemm1_info.get_k() // self.group_size
        )
        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                scale_groups_w13,
                self.gemm1_info.get_n(),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        w13_weight_scale.shard_dim = 1

        scale_groups_w2 = (
            1
            if self.version == 2 or self.group_size == -1
            else self.gemm2_info.get_k() // self.group_size
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                scale_groups_w2,
                self.gemm2_info.get_n(),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        w2_weight_scale.shard_dim = 0

        weight_scale_attrs = {
            **base_attrs,
            "quant_method": (
                FusedMoeWeightScaleSupported.CHANNEL.value
                if self.version == 2 or self.group_size == -1
                else FusedMoeWeightScaleSupported.GROUP.value
            ),
        }
        set_weight_attrs(w13_weight_scale, weight_scale_attrs)
        set_weight_attrs(w2_weight_scale, weight_scale_attrs)

        # [4] Register version-2 INT8->INT4 auxiliary tensors
        #     (i8 scales / i8 zeros).
        aux_scale_attrs = {
            **base_attrs,
            "quant_method": (
                FusedMoeWeightScaleSupported.CHANNEL.value
                if self.group_size == -1
                else FusedMoeWeightScaleSupported.GROUP.value
            ),
        }
        if self.version == 2:
            if self.group_size != -1:
                w13_i8_weight_scale = torch.nn.Parameter(
                    weight_utils.alloc_for_load(
                        (
                            num_experts,
                            self.gemm1_info.get_k() // self.group_size,
                            self.gemm1_info.get_n(),
                        ),
                        torch.int32,
                    ),
                    requires_grad=False,
                )
                layer.register_parameter("w13_i8_weight_scale", w13_i8_weight_scale)
                w13_i8_weight_scale.shard_dim = 1
                set_weight_attrs(w13_i8_weight_scale, aux_scale_attrs)

            if not self.weight_symmetric:
                w13_i8_weight_zero = torch.nn.Parameter(
                    weight_utils.alloc_for_load(
                        (
                            num_experts,
                            (
                                1
                                if self.group_size == -1
                                else self.gemm1_info.get_k() // self.group_size
                            ),
                            self.gemm1_info.get_n(),
                        ),
                        torch.int32,
                    ),
                    requires_grad=False,
                )
                layer.register_parameter("w13_i8_weight_zero", w13_i8_weight_zero)
                w13_i8_weight_zero.shard_dim = 1
                set_weight_attrs(w13_i8_weight_zero, aux_scale_attrs)

            if self.group_size != -1:
                w2_i8_weight_scale = torch.nn.Parameter(
                    weight_utils.alloc_for_load(
                        (
                            num_experts,
                            self.gemm2_info.get_k() // self.group_size,
                            self.gemm2_info.get_n(),
                        ),
                        torch.int32,
                    ),
                    requires_grad=False,
                )
                layer.register_parameter("w2_i8_weight_scale", w2_i8_weight_scale)
                w2_i8_weight_scale.shard_dim = 0
                set_weight_attrs(w2_i8_weight_scale, aux_scale_attrs)

            if not self.weight_symmetric:
                w2_i8_weight_zero = torch.nn.Parameter(
                    weight_utils.alloc_for_load(
                        (
                            num_experts,
                            (
                                1
                                if self.group_size == -1
                                else self.gemm2_info.get_k() // self.group_size
                            ),
                            self.gemm2_info.get_n(),
                        ),
                        torch.int32,
                    ),
                    requires_grad=False,
                )
                layer.register_parameter("w2_i8_weight_zero", w2_i8_weight_zero)
                w2_i8_weight_zero.shard_dim = 0
                set_weight_attrs(w2_i8_weight_zero, aux_scale_attrs)

        if not (self.version == 2 and self.group_size != -1):
            layer.w13_i8_weight_scale = None
            layer.w2_i8_weight_scale = None
        if not (self.version == 2 and not self.weight_symmetric):
            layer.w13_i8_weight_zero = None
            layer.w2_i8_weight_zero = None

        # [5] Register bias and optional static input scales.
        if self.has_bias:
            w13_bias = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    self.gemm1_info.get_n(),
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_bias", w13_bias)
            set_weight_attrs(w13_bias, base_attrs)

            w2_bias = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    self.gemm2_info.get_n(),
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_bias", w2_bias)
            set_weight_attrs(w2_bias, base_attrs)
        else:
            layer.w13_bias = None
            layer.w2_bias = None

        if self.static_input_scales:
            input_scale_attrs = {
                **base_attrs,
                "quant_method": FusedMoeWeightScaleSupported.CHANNEL.value,
            }
            w13_input_scale = torch.nn.Parameter(
                torch.empty(num_experts, self.gemm1_info.get_k(), dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w13_input_scale", w13_input_scale)
            set_weight_attrs(w13_input_scale, input_scale_attrs)

            w2_input_scale = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    self.gemm2_info.get_k(),
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_input_scale", w2_input_scale)
            set_weight_attrs(w2_input_scale, input_scale_attrs)
        else:
            layer.w13_input_scale = None
            layer.w2_input_scale = None

        weight_utils.neutralize_dummy_params(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        def _log_prefix(branch: str, tensor_kind: str) -> str:
            return f"[w4a8][process_weights_after_loading][{branch}][{tensor_kind}]"

        # [1] Pad core expert weights.
        w13_target_shape = (
            layer.w13_weight.shape[0],
            *self.gemm1_info.get_pad_weight_shape(),
        )
        w2_target_shape = (
            layer.w2_weight.shape[0],
            *self.gemm2_info.get_pad_weight_shape(),
        )
        replace_with_padded(
            layer,
            "w13_weight",
            w13_target_shape,
            pad_value=0,
            log_prefix=_log_prefix("w13", "weight"),
        )
        replace_with_padded(
            layer,
            "w2_weight",
            w2_target_shape,
            pad_value=0,
            log_prefix=_log_prefix("w2", "weight"),
        )

        # [2] Pad main weight scales.
        replace_with_padded(
            layer,
            "w13_weight_scale",
            (
                layer.w13_weight_scale.shape[0],
                (
                    1
                    if self.version == 2 or self.group_size == -1
                    else self.gemm1_info.get_pad_k() // self.group_size
                ),
                self.gemm1_info.get_pad_n(),
            ),
            pad_value=1,
            log_prefix=_log_prefix("w13", "weight_scale"),
        )
        replace_with_padded(
            layer,
            "w2_weight_scale",
            (
                layer.w2_weight_scale.shape[0],
                (
                    1
                    if self.version == 2 or self.group_size == -1
                    else self.gemm2_info.get_pad_k() // self.group_size
                ),
                self.gemm2_info.get_pad_n(),
            ),
            pad_value=1,
            log_prefix=_log_prefix("w2", "weight_scale"),
        )

        # [3] Pad version-2 auxiliary i8 scales / zeros.
        if self.version == 2 and self.group_size != -1:
            replace_with_padded(
                layer,
                "w13_i8_weight_scale",
                (
                    layer.w13_i8_weight_scale.shape[0],
                    self.gemm1_info.get_pad_k() // self.group_size,
                    self.gemm1_info.get_pad_n(),
                ),
                pad_value=1,
                log_prefix=_log_prefix("w13", "i8_weight_scale"),
            )
            replace_with_padded(
                layer,
                "w2_i8_weight_scale",
                (
                    layer.w2_i8_weight_scale.shape[0],
                    self.gemm2_info.get_pad_k() // self.group_size,
                    self.gemm2_info.get_pad_n(),
                ),
                pad_value=1,
                log_prefix=_log_prefix("w2", "i8_weight_scale"),
            )

        if self.version == 2 and not self.weight_symmetric:
            replace_with_padded(
                layer,
                "w13_i8_weight_zero",
                (
                    layer.w13_i8_weight_zero.shape[0],
                    (
                        1
                        if self.group_size == -1
                        else self.gemm1_info.get_pad_k() // self.group_size
                    ),
                    self.gemm1_info.get_pad_n(),
                ),
                pad_value=0,
                log_prefix=_log_prefix("w13", "i8_weight_zero"),
            )
            replace_with_padded(
                layer,
                "w2_i8_weight_zero",
                (
                    layer.w2_i8_weight_zero.shape[0],
                    (
                        1
                        if self.group_size == -1
                        else self.gemm2_info.get_pad_k() // self.group_size
                    ),
                    self.gemm2_info.get_pad_n(),
                ),
                pad_value=0,
                log_prefix=_log_prefix("w2", "i8_weight_zero"),
            )

        # [4] Pad bias (if enabled).
        if self.has_bias:
            replace_with_padded(
                layer,
                "w13_bias",
                (layer.w13_bias.shape[0], self.gemm1_info.get_pad_n()),
                pad_value=0,
                log_prefix=_log_prefix("w13", "bias"),
            )
            replace_with_padded(
                layer,
                "w2_bias",
                (layer.w2_bias.shape[0], self.gemm2_info.get_pad_n()),
                pad_value=0,
                log_prefix=_log_prefix("w2", "bias"),
            )

        # [5] Pad optional static input scales.
        if self.static_input_scales:
            replace_with_padded(
                layer,
                "w13_input_scale",
                (layer.w13_input_scale.shape[0], self.gemm1_info.get_pad_k()),
                pad_value=1,
                log_prefix=_log_prefix("w13", "input_scale"),
            )
            replace_with_padded(
                layer,
                "w2_input_scale",
                (layer.w2_input_scale.shape[0], self.gemm2_info.get_pad_k()),
                pad_value=1,
                log_prefix=_log_prefix("w2", "input_scale"),
            )

        if self.runtime_gemm_format == "NN" and self.gemm_format == "TN":
            self._repack_loaded_weights_to_nn(layer)

        if envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO == "FUSED":
            if self.gemm_format != "TN" or self.version != 2 or self.group_size != -1:
                raise NotImplementedError(
                    "ixformer fused MoE requires TN, version=2, group_size=-1"
                )
            _prepack_fused_moe_w4a8_tn_weights_(
                layer.w13_weight,
                layer.w2_weight,
            )

        # The MR NN V1/V2 checkpoints share the packed INT4 layout; V2 scales
        # through ixmm alpha=18 without mutating the checkpoint scales used by
        # prefill.
        layer._use_ixmm_decode = self._supports_ixmm_decode(layer)
        if layer._use_ixmm_decode:
            from ixformer.inference.backend_registry import registry

            registry.resolve("moe_w4a8_group_gemm_ixmm", "ixmm")

    def _supports_ixmm_decode(self, layer: torch.nn.Module) -> bool:
        """Supported NN V1/V2 EP16 layout for the ixformer ixmm decode backend."""
        from ixformer.inference.ixmm_backend import ixmm_available

        return (
            is_ivcore11()
            and ixmm_available()
            and self.weight_symmetric
            and not self.has_bias
            and envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO != "FUSED"
            and self.version in (1, 2)
            and self.group_size == -1
            and self.gemm_format == "NN"
            and self.gemm1_info.format_str == self.gemm2_info.format_str == "NN"
            and getattr(layer, "global_num_experts", None) == 288
            and getattr(layer, "local_num_experts", None) == 18
            and getattr(layer, "top_k", None) == 8
            and self.gemm1_info.get_k() == self.gemm1_info.get_pad_k() == 4096
            and self.gemm1_info.get_n() == self.gemm1_info.get_pad_n() == 4096
            and self.gemm2_info.get_k() == self.gemm2_info.get_pad_k() == 2048
            and self.gemm2_info.get_n() == self.gemm2_info.get_pad_n() == 4096
            and getattr(getattr(layer, "activation", None), "value", None)
            in ("silu", "swiglu")
            and getattr(layer, "swiglu_limit", None) == 10
            and all(
                getattr(layer, name, None) is None
                for name in (
                    "w13_input_scale",
                    "w2_input_scale",
                    "w13_i8_weight_scale",
                    "w2_i8_weight_scale",
                    "w13_i8_weight_zero",
                    "w2_i8_weight_zero",
                    "w13_bias",
                    "w2_bias",
                )
            )
        )

    @torch.no_grad()
    def _repack_loaded_weights_to_nn(self, layer: torch.nn.Module) -> None:
        """Switch real TN checkpoint bytes to ixformer's packed NN layout."""
        if envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO == "FUSED":
            raise NotImplementedError("FUSED MoE requires TN runtime layout")

        nn1 = W4A8GroupGemmInfo(
            "NN", k=self.gemm1_info.get_k(), n=self.gemm1_info.get_n()
        )
        nn2 = W4A8GroupGemmInfo(
            "NN", k=self.gemm2_info.get_k(), n=self.gemm2_info.get_n()
        )
        for name, tn_info, nn_info, shard_dim in (
            ("w13_weight", self.gemm1_info, nn1, 1),
            ("w2_weight", self.gemm2_info, nn2, 0),
        ):
            # Keep the existing scales and workspace geometry unchanged.
            if (
                tn_info.get_pad_k() != nn_info.get_pad_k()
                or tn_info.get_pad_n() != nn_info.get_pad_n()
            ):
                raise NotImplementedError(
                    f"{name}: TN and NN padding differ; this experiment only "
                    "supports the aligned DeepSeek-V4 W4A8 model"
                )
            param = getattr(layer, name)
            if tuple(param.shape) != (
                param.shape[0],
                *tn_info.get_pad_weight_shape(),
            ):
                raise ValueError(
                    f"Unexpected packed TN shape for {name}: {tuple(param.shape)}"
                )
            old_attrs = {
                key: value
                for key, value in vars(param).items()
                if not key.startswith("_")
            }
            nn_weight = repack_w4a8_tn_to_nn(
                param.data,
                logical_n=tn_info.get_n(),
                logical_k=tn_info.get_k(),
                nn_n=nn_info.get_pad_n(),
                nn_k=nn_info.get_pad_k(),
            )
            replace_parameter(
                layer, name, torch.nn.Parameter(nn_weight, requires_grad=False)
            )
            converted = getattr(layer, name)
            for key, value in old_attrs.items():
                setattr(converted, key, value)
            converted.shard_dim = shard_dim
            if tuple(converted.shape) != (
                param.shape[0],
                *nn_info.get_pad_weight_shape(),
            ):
                raise AssertionError(f"Unexpected packed NN shape for {name}")

        self.gemm1_info = nn1
        self.gemm2_info = nn2
        self.gemm_format = "NN"
        logger.info_once(
            "[W4A8 runtime layout] repacked TN checkpoint to NN for "
            "G1 and G2; scales unchanged; kernel format=0"
        )

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return int4_w4a8_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            g1_alphas=layer.w13_i8_weight_scale,
            g2_alphas=layer.w2_i8_weight_scale,
            w1_zp=layer.w13_i8_weight_zero,
            w2_zp=layer.w2_i8_weight_zero,
            w1_bias=layer.w13_bias,
            w2_bias=layer.w2_bias,
        )

    @property
    def supports_packed_int8_prefill(self) -> bool:
        gemm1_info = getattr(self, "gemm1_info", None)
        return (
            gemm1_info is not None
            and self.gemm_format in ("TN", "NN")
            and self.group_size == -1
            and self.weight_symmetric
            and not self.static_input_scales
            and gemm1_info.get_k() == gemm1_info.get_pad_k()
            and envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO != "FUSED"
            and is_ivcore11()
            # Use the group-wide expert count for the TN single-expert limit.
            and (
                self.gemm_format == "NN" or self.moe.num_experts >= 2 * self.moe.ep_size
            )
        )

    @property
    def supports_packed_int8_decode(self) -> bool:
        """Whether ``_apply_ep_packed_ixmm`` accepts pre-quantized INT8 packets.

        Covers offline compressed-tensors W4A8 NN v1/v2 weights (symmetric,
        channel-wise ``group_size == -1``, unpadded K, no bias or static input
        scales; paired with ``layer._use_ixmm_decode`` fixed EP16 layout and
        ``alpha = 18.0`` for v2 / ``1.0`` for v1).
        """
        gemm1_info = getattr(self, "gemm1_info", None)
        gemm2_info = getattr(self, "gemm2_info", None)
        return (
            gemm1_info is not None
            and self.gemm_format == "NN"
            and (
                gemm2_info is None
                or gemm1_info.format_str == gemm2_info.format_str == "NN"
            )
            and self.version in (1, 2)
            and self.group_size == -1
            and self.weight_symmetric
            and not getattr(self, "has_bias", False)
            and not self.static_input_scales
            and gemm1_info.get_k() == gemm1_info.get_pad_k()
            and envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO != "FUSED"
            and is_ivcore11()
        )

    def can_use_packed_int8_decode(
        self, layer: torch.nn.Module, hidden_size: int
    ) -> bool:
        """Layer-level eligibility check for ``IluMoERunner`` packed INT8 decode."""
        gemm1_info = getattr(self, "gemm1_info", None)
        return (
            self.supports_packed_int8_decode
            and gemm1_info is not None
            and gemm1_info.get_k() == hidden_size
            and getattr(layer, "_use_ixmm_decode", False)
            and getattr(layer, "w13_input_scale", None) is None
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor | tuple[torch.Tensor, int, torch.dtype],
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        packed = isinstance(x, tuple)
        if packed and (len(x) != 3 or not isinstance(x[0], torch.Tensor)):
            raise ValueError("Packed INT8 input must be (packet, scale_offset, dtype)")
        shared_experts_input = self._valid_extra_residual(
            x=x[0] if packed else x,
            shared_experts_input=shared_experts_input,
        )
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        use_ep = layer.expert_map is not None
        only_decode = _is_only_decode(attn_metadata)
        is_capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if use_ep and forward_context.dp_metadata is not None and not is_capturing:
            # EP receives tokens from every DP rank. Local attention metadata
            # cannot classify this gathered batch when some ranks still prefill.
            # During startup capture there is no real DP batch to synchronize;
            # the dummy decode metadata defines the graph. Runtime DP
            # coordination only replays that graph when every rank is decode.
            only_decode = bool(forward_context.dp_metadata.all_ranks_decode_only)
        _ensure_cuda_graph_safe_dispatch(only_decode, attn_metadata)

        if packed and (
            not use_ep or (only_decode and not self.supports_packed_int8_decode)
        ):
            raise ValueError(
                "Packed INT8 input requires supported EP Prefill, Mixed, or Decode"
            )

        if use_ep:
            return self._apply_ep(
                layer=layer,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts_input=shared_experts_input,
                run_decode=only_decode,
            )

        # ---- Decode-optimized path ----
        if only_decode:
            return self._apply_decode(
                layer=layer,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts_input=shared_experts_input,
            )

        # ---- General path (prefill or mixed) ----
        return self._apply_general(
            layer=layer,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts_input=shared_experts_input,
        )

    def _can_use_fused_w4a8_prefill(
        self,
        layer: torch.nn.Module,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
    ) -> bool:
        """True iff this layer satisfies IxFormer ``fused_moe_w4a8_prefill`` AG/RS."""
        if envs.VLLM_ILU_MOE_EP_LL_MOE_ALGO != "FUSED":
            return False
        if ilu_envs.VLLM_ILU_DECODE_EP_BACKEND == "deepep_low_latency":
            return False
        if (
            self.gemm_format != "TN"
            or self.version != 2
            or self.group_size != -1
            or not self.weight_symmetric
            or self.has_bias
            or self.static_input_scales
        ):
            return False
        if params_dtype != torch.bfloat16:
            return False
        if (hidden_size, intermediate_size_per_partition) not in (
            (4096, 2048),
            (6144, 2048),
            (6144, 3072),
            (7168, 3072),
        ):
            return False
        activation = getattr(layer, "activation", "silu")
        activation = getattr(activation, "value", activation)
        if activation not in ("silu", "swiglu"):
            return False
        moe_cfg = getattr(layer, "moe_config", None) or self.moe
        parallel_cfg = getattr(moe_cfg, "moe_parallel_config", None)
        if parallel_cfg is None:
            return False
        return (
            getattr(parallel_cfg, "dp_size", 1) > 1
            and getattr(parallel_cfg, "use_ep", False)
            and getattr(parallel_cfg, "pcp_size", 1) == 1
            and getattr(parallel_cfg, "all2all_backend", None)
            in ("naive", "allgather_reducescatter", "ag-rs", "ag_rs")
        )

    def apply_fused_moe(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run the ixformer fused routed-MoE prefill for this EP rank.
        It is called in ilu_fused_moe_ep.py.
        """
        if self.gemm_format != "TN" or self.version != 2 or self.group_size != -1:
            raise NotImplementedError(
                "ixformer fused prefill requires TN, version=2, group_size=-1"
            )
        if x.dtype != torch.bfloat16:
            raise NotImplementedError(
                "ixformer fused prefill requires bfloat16 activations"
            )
        if layer.activation.value not in ("silu", "swiglu"):
            raise NotImplementedError(
                "ixformer fused prefill supports SILU/SwiGLU activation only"
            )
        if any(
            value is not None
            for value in (
                layer.w13_i8_weight_scale,
                layer.w2_i8_weight_scale,
                layer.w13_i8_weight_zero,
                layer.w2_i8_weight_zero,
                layer.w13_bias,
                layer.w2_bias,
            )
        ):
            raise NotImplementedError(
                "ixformer fused prefill does not support bias, zero-point, "
                "or auxiliary weight scales"
            )

        w1_scale = layer.w13_weight_scale
        w2_scale = layer.w2_weight_scale
        if w1_scale.ndim == 3 and w1_scale.shape[1] == 1:
            w1_scale = w1_scale.reshape(w1_scale.shape[0], w1_scale.shape[-1])
            w2_scale = w2_scale.reshape(w2_scale.shape[0], w2_scale.shape[-1])

        start_expert_id, _ = local_expert_range(
            layer.global_num_experts,
            layer.local_num_experts,
            layer.moe_config.ep_rank,
            getattr(layer.moe_config, "ep_size", None),
        )
        output = ixfops.fused_moe_w4a8_prefill(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            start_expert_id=start_expert_id,
            format=self.gemm_format,
            limit=getattr(layer, "swiglu_limit", None),
        )

        output_scale = _get_ilu_output_scale(layer)
        if output_scale != 1.0:
            output.mul_(output_scale)
        return output

    def _use_ep_packed_decode(
        self, layer: RoutedExperts, x: torch.Tensor, run_decode: bool
    ) -> bool:
        # Preserve existing prefill, smooth-quant and padded intermediate paths.
        return (
            run_decode
            and 0 < x.shape[0] <= 512
            and x.dtype == torch.bfloat16
            and x.shape[1] == 4096
            and layer.global_num_experts == 288
            and layer.local_num_experts == 18
            and layer.top_k == 8
            and self.group_size == -1
            and (
                (
                    self.version == 2
                    and self.gemm1_info.format_str == self.gemm2_info.format_str == "TN"
                )
                or (
                    self.version in (1, 2)
                    and self.gemm1_info.format_str == self.gemm2_info.format_str == "NN"
                    and getattr(layer, "_use_ixmm_decode", False)
                )
            )
            and self.gemm1_info.get_n() == self.gemm1_info.get_pad_n()
            and self.gemm2_info.get_k() == self.gemm2_info.get_pad_k()
            and layer.w13_input_scale is None
            and layer.w2_input_scale is None
            and layer.activation.value in ("silu", "swiglu")
            and getattr(layer, "swiglu_limit", None) == 10
        )

    def _apply_ep_packed_decode(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compact EP rows, preserving the mainline TN V2 path."""
        if getattr(layer, "_use_ixmm_decode", False):
            return self._apply_ep_packed_ixmm(
                layer, x, topk_weights, topk_ids, shared_experts_input
            )
        num_tokens = topk_ids.shape[0]
        full = num_tokens * layer.top_k
        start, end = local_expert_range(
            layer.global_num_experts,
            layer.local_num_experts,
            layer.moe_config.ep_rank,
            getattr(layer.moe_config, "ep_size", None),
        )
        # Consumers use inverse routing or the device valid-row count; tail is unread.
        sorted_token_ids = torch.empty((full,), dtype=torch.int32, device=x.device)
        src_to_expert_row, dst_to_packed, weights_packed, offsets, counts, total = (
            ixfops.moe_compute_token_index_ep_packed_for_decode(
                topk_ids=topk_ids,
                num_experts=layer.global_num_experts,
                start_expert_id=start,
                end_expert_id=end,
                topk_weights=topk_weights,
                dst_to_src=sorted_token_ids,
                graph_safe=True,
            )
        )
        act, scales = self._expand_and_quant(
            layer,
            x,
            full,
            sorted_token_ids,
            src_to_expert_row,
            output_format=1,
            check_valid=True,
        )
        act = w4a8_group_gemv(
            input=act,
            weight=layer.w13_weight,
            i_scales=scales,
            w_scales=layer.w13_weight_scale,
            output_dtype=x.dtype,
            tokens_per_experts=counts,
            w_i8scales=layer.w13_i8_weight_scale,
            w_i8zeros=layer.w13_i8_weight_zero,
            bias=layer.w13_bias,
            format=self.gemm1_info.format,
            group_size=self.group_size,
        )
        act, scales = ixfops.activation_dynamic_scaled_int8(
            input=act,
            act_type="swiglu",
            output_format=1,
            expand_tokens_gpu=total,
            limit=layer.swiglu_limit,
        )
        out = w4a8_group_gemv(
            input=act,
            weight=layer.w2_weight,
            i_scales=scales,
            w_scales=layer.w2_weight_scale,
            output_dtype=x.dtype,
            tokens_per_experts=counts,
            w_i8scales=layer.w2_i8_weight_scale,
            w_i8zeros=layer.w2_i8_weight_zero,
            dst_to_src=dst_to_packed,
            bias=layer.w2_bias,
            format=self.gemm2_info.format,
            group_size=self.group_size,
        )
        out = unpad_tensor(out, self.gemm2_info.get_n(), contiguous=False)
        return ixfops.moe_output_reduce_sum_ep(
            input=out,
            token_row_offsets=offsets,
            weights=weights_packed,
            scaling_factor=_get_ilu_output_scale(layer),
            extra_residual=shared_experts_input,
        )

    def _apply_ep_packed_ixmm(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        *,
        packed_hidden_size: int | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dtype = x.dtype if out_dtype is None else out_dtype
        full = topk_ids.shape[0] * layer.top_k
        start, end = local_expert_range(
            layer.global_num_experts,
            layer.local_num_experts,
            layer.moe_config.ep_rank,
            getattr(layer.moe_config, "ep_size", None),
        )
        sorted_ids = torch.empty(full, dtype=torch.int32, device=x.device)
        inverse = torch.empty_like(sorted_ids)
        layout = torch.empty(
            (layer.local_num_experts, 2), dtype=torch.int32, device=x.device
        )
        src, _, weights, offsets, _, total = (
            ixfops.moe_compute_token_index_ep_packed_for_decode(
                topk_ids=topk_ids,
                num_experts=layer.global_num_experts,
                start_expert_id=start,
                end_expert_id=end,
                topk_weights=topk_weights,
                dst_to_src=sorted_ids,
                graph_safe=True,
                group_layout=layout,
                packed_to_expert_row=inverse,
            )
        )
        if packed_hidden_size is not None:
            act, scales = expand_packed_routed_rows(
                x, packed_hidden_size, src, full, layer.top_k
            )
        else:
            act, scales = self._expand_and_quant(
                layer, x, full, sorted_ids, src, output_format=0, check_valid=True
            )
        ixmm_alpha = 18.0 if self.version == 2 else 1.0
        out = torch.empty((full, self.gemm1_info.get_n()), dtype=dtype, device=x.device)
        ixfops.moe_w4a8_group_gemm_ixmm(
            act,
            layer.w13_weight,
            scales,
            layer.w13_weight_scale.reshape(layer.local_num_experts, -1),
            layout,
            output=out,
            group_size=0,
            alpha=ixmm_alpha,
            backend="ixmm",
        )
        act, scales = ixfops.activation_dynamic_scaled_int8(
            input=out,
            act_type="swiglu",
            output_format=0,
            expand_tokens_gpu=total,
            limit=layer.swiglu_limit,
        )
        out = torch.empty((full, self.gemm2_info.get_n()), dtype=dtype, device=x.device)
        ixfops.moe_w4a8_group_gemm_ixmm(
            act,
            layer.w2_weight,
            scales,
            layer.w2_weight_scale.reshape(layer.local_num_experts, -1),
            layout,
            output=out,
            group_size=0,
            alpha=ixmm_alpha,
            backend="ixmm",
        )
        # W2 stays expert-major: the reduction consumes the inverse mapping.
        return ixfops.moe_output_reduce_sum_ep(
            input=out,
            token_row_offsets=offsets,
            weights=weights,
            scaling_factor=_get_ilu_output_scale(layer),
            extra_residual=shared_experts_input,
            packed_to_expert_row=inverse,
        )

    def _apply_ep(
        self,
        layer: RoutedExperts,
        x: torch.Tensor | tuple[torch.Tensor, int, torch.dtype],
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
        run_decode: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        start_eid, end_eid = local_expert_range(
            layer.global_num_experts,
            layer.local_num_experts,
            layer.moe_config.ep_rank,
            getattr(layer.moe_config, "ep_size", None),
        )

        packed = isinstance(x, tuple)
        if packed:
            if len(x) != 3:
                raise ValueError("Invalid packed INT8 input for W4A8 EP")
            x, hidden_size, dtype = x
            packed_eligible = (
                self.supports_packed_int8_decode
                if run_decode
                else self.supports_packed_int8_prefill
            )
            if (
                not packed_eligible
                or layer.w13_input_scale is not None
                or not isinstance(x, torch.Tensor)
                or x.ndim != 2
                or x.dtype != torch.int8
                or not x.is_contiguous()
                or x.shape[0] != topk_ids.shape[0]
                or type(hidden_size) is not int
                or hidden_size != self.gemm1_info.get_k()
                or x.shape[1] < hidden_size + 4
                or x.shape[1] % 16 != 0
                or dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"Invalid packed INT8 input for {self.gemm_format} W4A8 EP"
                )
            if (
                run_decode
                and getattr(layer, "_use_ixmm_decode", False)
                and 0 < x.shape[0] <= 512
            ):
                return self._apply_ep_packed_ixmm(
                    layer,
                    x,
                    topk_weights,
                    topk_ids,
                    shared_experts_input,
                    packed_hidden_size=hidden_size,
                    out_dtype=dtype,
                )
            if run_decode:
                raise ValueError("Packed INT8 decode requires IXMM W4A8 decode")
            logger.info_once(
                "Packed INT8 Prefill active for compressed-tensors W4A8 %s v%d",
                self.gemm_format,
                self.version,
            )
        else:
            hidden_size = x.shape[1]
            dtype = x.dtype
        num_tokens = topk_ids.shape[0]
        num_experts = layer.global_num_experts
        decode_gemm = run_decode and getattr(self, "decode_group_gemm", False)

        if not run_decode and num_tokens == 0:
            if shared_experts_input is not None:
                return shared_experts_input.clone()
            return torch.empty(
                (0, hidden_size),
                device=x.device,
                dtype=dtype,
            )

        if self._use_ep_packed_decode(layer, x, run_decode):
            return self._apply_ep_packed_decode(
                layer, x, topk_weights, topk_ids, shared_experts_input
            )

        if run_decode:
            (
                src_to_dst,
                sorted_token_ids,
                expert_sizes_gpu,
                expert_sizes_cpu,
                expand_tokens,
                dense_expert_sizes_gpu,
            ) = ixfops.moe_compute_token_index_ep(
                topk_ids=topk_ids,
                num_experts=num_experts,
                start_expert_id=start_eid,
                end_expert_id=end_eid,
                graph_safe=run_decode,
                return_dense_expert_sizes=True,
            )
        else:
            dense_expert_sizes_gpu = None
            (
                src_to_dst,
                sorted_token_ids,
                expert_sizes_gpu,
                expert_sizes_cpu,
                expand_tokens,
            ) = ixfops.moe_compute_token_index_ep(
                topk_ids=topk_ids,
                num_experts=num_experts,
                start_expert_id=start_eid,
                end_expert_id=end_eid,
                graph_safe=run_decode,
            )

        # only prefill stage has expert_sizes_cpu info
        if not run_decode and expert_sizes_cpu.sum() == 0:
            if shared_experts_input is not None:
                return shared_experts_input.clone()
            return torch.zeros(
                (num_tokens, hidden_size),
                device=x.device,
                dtype=dtype,
            )

        # for decode, we need to expand the tokens to the full number of tokens
        if run_decode:
            expand_tokens = num_tokens * layer.top_k

        if packed:
            act, a_scale = expand_packed_routed_rows(
                x, hidden_size, src_to_dst, expand_tokens, layer.top_k
            )
        else:
            act, a_scale = self._expand_and_quant(
                layer=layer,
                input=x,
                expand_tokens=expand_tokens,
                sorted_token_ids=sorted_token_ids,
                src_to_dst=src_to_dst,
                output_format=1 if (run_decode and not decode_gemm) else 0,
                check_valid=run_decode,
            )

        if decode_gemm:
            act = self._decode_group_gemm(
                gemm_info=self.gemm1_info,
                act=act,
                a_scale=a_scale,
                weight=layer.w13_weight,
                w_scales=layer.w13_weight_scale,
                expert_sizes_gpu=expert_sizes_gpu,
                rows=expand_tokens,
                dtype=dtype,
            )
            act, a_scale = self._activation_and_quant(
                layer=layer,
                input=act,
                sorted_token_ids=sorted_token_ids,
                output_format=0,
                check_valid=True,
            )
        elif run_decode:
            fused = self._try_fused_w13_swiglu_quant(
                layer=layer,
                act=act,
                a_scale=a_scale,
                dense_expert_sizes_gpu=dense_expert_sizes_gpu,
                aggregate_rows=expand_tokens,
                sorted_token_ids=sorted_token_ids,
            )
            if fused is None:
                act = w4a8_group_gemv(
                    input=act,
                    weight=layer.w13_weight,
                    i_scales=a_scale,
                    w_scales=layer.w13_weight_scale,
                    output_dtype=dtype,
                    tokens_per_experts=expert_sizes_gpu,
                    w_i8scales=layer.w13_i8_weight_scale,
                    w_i8zeros=layer.w13_i8_weight_zero,
                    dst_to_src=None,
                    bias=layer.w13_bias,
                    format=self.gemm1_info.format,
                    group_size=self.group_size,
                    dense_tokens_per_experts=dense_expert_sizes_gpu,
                )
                act, a_scale = self._activation_and_quant(
                    layer=layer,
                    input=act,
                    sorted_token_ids=sorted_token_ids,
                    output_format=1,
                    check_valid=True,
                )
            else:
                act, a_scale = fused
        else:
            if self.gemm1_info.format == 2 and layer.w13_weight.shape[0] == 1:
                raise ValueError(
                    "W4A8 TN moe_w4a8_group_gemm requires at least 2 local experts; "
                    "use NN runtime layout or fused_moe_w4a8_prefill."
                )
            act = ixfops.moe_w4a8_group_gemm(
                input=act,
                weight=layer.w13_weight,
                i_scales=a_scale,
                w_scales=layer.w13_weight_scale,
                output_dtype=dtype,
                tokens_per_experts=expert_sizes_cpu,
                w_i8scales=layer.w13_i8_weight_scale,
                w_i8zeros=layer.w13_i8_weight_zero,
                dst_to_src=None,
                bias=layer.w13_bias,
                format=self.gemm1_info.format,
                group_size=self.group_size,
                version=self.version,
            )
            act, a_scale = self._activation_and_quant(
                layer=layer,
                input=act,
                sorted_token_ids=sorted_token_ids,
                output_format=0,
                check_valid=False,
            )
        out = torch.empty(
            (num_tokens * layer.top_k, self.gemm2_info.get_pad_n()),
            device=x.device,
            dtype=dtype,
        )
        if decode_gemm:
            self._decode_group_gemm(
                gemm_info=self.gemm2_info,
                act=act,
                a_scale=a_scale,
                weight=layer.w2_weight,
                w_scales=layer.w2_weight_scale,
                expert_sizes_gpu=expert_sizes_gpu,
                rows=out.shape[0],
                dtype=dtype,
                dst_to_src=sorted_token_ids,
                output=out,
            )
        elif run_decode:
            w4a8_group_gemv(
                input=act,
                weight=layer.w2_weight,
                i_scales=a_scale,
                w_scales=layer.w2_weight_scale,
                output_dtype=dtype,
                tokens_per_experts=expert_sizes_gpu,
                w_i8scales=layer.w2_i8_weight_scale,
                w_i8zeros=layer.w2_i8_weight_zero,
                dst_to_src=sorted_token_ids,
                bias=layer.w2_bias,
                format=self.gemm2_info.format,
                group_size=self.group_size,
                output=out,
                dense_tokens_per_experts=dense_expert_sizes_gpu,
            )
        else:
            ixfops.moe_w4a8_group_gemm(
                input=act,
                weight=layer.w2_weight,
                i_scales=a_scale,
                w_scales=layer.w2_weight_scale,
                output_dtype=dtype,
                tokens_per_experts=expert_sizes_cpu,
                w_i8scales=layer.w2_i8_weight_scale,
                w_i8zeros=layer.w2_i8_weight_zero,
                dst_to_src=sorted_token_ids,
                bias=layer.w2_bias,
                format=self.gemm2_info.format,
                group_size=self.group_size,
                version=self.version,
                output=out,
            )
        out = unpad_tensor(out, self.gemm2_info.get_n(), contiguous=False)

        reduce_mask = src_to_dst == -1
        return ixfops.moe_output_reduce_sum(
            input=out.view(num_tokens, layer.top_k, -1),
            topk_weight=topk_weights,
            scaling_factor=_get_ilu_output_scale(layer),
            mask=reduce_mask,
            extra_residual=shared_experts_input,
        )

    def _apply_decode(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dtype = x.dtype
        num_tokens = topk_ids.shape[0]
        num_experts = layer.global_num_experts

        expand_tokens = num_tokens * layer.top_k
        (
            src_to_dst,
            sorted_token_ids,
            expert_sizes_gpu,
            dense_expert_sizes_gpu,
        ) = ixfops.moe_compute_token_index_for_decode(
            topk_ids=topk_ids,
            num_experts=num_experts,
            return_dense_expert_sizes=True,
        )

        decode_gemm = getattr(self, "decode_group_gemm", False)
        act, a_scale = self._expand_and_quant(
            layer=layer,
            input=x,
            expand_tokens=expand_tokens,
            sorted_token_ids=sorted_token_ids,
            src_to_dst=src_to_dst,
            output_format=0 if decode_gemm else 1,
        )

        if decode_gemm:
            act = self._decode_group_gemm(
                gemm_info=self.gemm1_info,
                act=act,
                a_scale=a_scale,
                weight=layer.w13_weight,
                w_scales=layer.w13_weight_scale,
                expert_sizes_gpu=expert_sizes_gpu,
                rows=expand_tokens,
                dtype=dtype,
            )
            act, a_scale = self._activation_and_quant(
                layer=layer,
                input=act,
                sorted_token_ids=sorted_token_ids,
                output_format=0,
            )
        else:
            fused = self._try_fused_w13_swiglu_quant(
                layer=layer,
                act=act,
                a_scale=a_scale,
                dense_expert_sizes_gpu=dense_expert_sizes_gpu,
                aggregate_rows=expand_tokens,
                sorted_token_ids=sorted_token_ids,
            )
            if fused is None:
                act = w4a8_group_gemv(
                    input=act,
                    weight=layer.w13_weight,
                    i_scales=a_scale,
                    w_scales=layer.w13_weight_scale,
                    output_dtype=dtype,
                    tokens_per_experts=expert_sizes_gpu,
                    w_i8scales=layer.w13_i8_weight_scale,
                    w_i8zeros=layer.w13_i8_weight_zero,
                    dst_to_src=None,
                    bias=layer.w13_bias,
                    format=self.gemm1_info.format,
                    group_size=self.group_size,
                    dense_tokens_per_experts=dense_expert_sizes_gpu,
                )
                act, a_scale = self._activation_and_quant(
                    layer=layer,
                    input=act,
                    sorted_token_ids=sorted_token_ids,
                    output_format=1,
                )
            else:
                act, a_scale = fused

        if decode_gemm:
            act = self._decode_group_gemm(
                gemm_info=self.gemm2_info,
                act=act,
                a_scale=a_scale,
                weight=layer.w2_weight,
                w_scales=layer.w2_weight_scale,
                expert_sizes_gpu=expert_sizes_gpu,
                rows=expand_tokens,
                dtype=dtype,
                dst_to_src=sorted_token_ids,
            )
        else:
            act = w4a8_group_gemv(
                input=act,
                weight=layer.w2_weight,
                i_scales=a_scale,
                w_scales=layer.w2_weight_scale,
                output_dtype=dtype,
                tokens_per_experts=expert_sizes_gpu,
                w_i8scales=layer.w2_i8_weight_scale,
                w_i8zeros=layer.w2_i8_weight_zero,
                dst_to_src=sorted_token_ids,
                bias=layer.w2_bias,
                format=self.gemm2_info.format,
                group_size=self.group_size,
                dense_tokens_per_experts=dense_expert_sizes_gpu,
            )
        act = unpad_tensor(act, self.gemm2_info.get_n(), contiguous=False)

        return ixfops.moe_output_reduce_sum(
            input=act.view(num_tokens, layer.top_k, -1),
            topk_weight=topk_weights,
            scaling_factor=_get_ilu_output_scale(layer),
            extra_residual=shared_experts_input,
        )

    def _apply_general(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        dtype = x.dtype
        num_tokens = topk_ids.shape[0]
        num_experts = layer.global_num_experts

        expand_tokens = num_tokens * layer.top_k
        (
            src_to_dst,
            sorted_token_ids,
            expert_sizes_gpu,
            expert_sizes_cpu,
        ) = ixfops.moe_compute_token_index(
            topk_ids=topk_ids,
            num_experts=num_experts,
        )

        expert_sizes_cpu = expert_sizes_gpu.cpu()
        act, a_scale = self._expand_and_quant(
            layer=layer,
            input=x,
            expand_tokens=expand_tokens,
            sorted_token_ids=sorted_token_ids,
            src_to_dst=src_to_dst,
        )

        act = ixfops.moe_w4a8_group_gemm(
            input=act,
            weight=layer.w13_weight,
            i_scales=a_scale,
            w_scales=layer.w13_weight_scale,
            output_dtype=dtype,
            tokens_per_experts=expert_sizes_cpu,
            w_i8scales=layer.w13_i8_weight_scale,
            w_i8zeros=layer.w13_i8_weight_zero,
            dst_to_src=None,
            bias=layer.w13_bias,
            format=self.gemm1_info.format,
            group_size=self.group_size,
            version=self.version,
        )

        act, a_scale = self._activation_and_quant(
            layer=layer,
            input=act,
            sorted_token_ids=sorted_token_ids,
        )

        act = ixfops.moe_w4a8_group_gemm(
            input=act,
            weight=layer.w2_weight,
            i_scales=a_scale,
            w_scales=layer.w2_weight_scale,
            output_dtype=dtype,
            tokens_per_experts=expert_sizes_cpu,
            w_i8scales=layer.w2_i8_weight_scale,
            w_i8zeros=layer.w2_i8_weight_zero,
            dst_to_src=sorted_token_ids,
            bias=layer.w2_bias,
            format=self.gemm2_info.format,
            group_size=self.group_size,
            version=self.version,
        )
        act = unpad_tensor(act, self.gemm2_info.get_n(), contiguous=False)

        result = ixfops.moe_output_reduce_sum(
            input=act.view(num_tokens, layer.top_k, -1),
            topk_weight=topk_weights,
            scaling_factor=_get_ilu_output_scale(layer),
            extra_residual=shared_experts_input,
        )
        return result

    # expand + quant + pad
    def _decode_group_gemm(
        self,
        gemm_info: W4A8GroupGemmInfo,
        act: torch.Tensor,
        a_scale: torch.Tensor,
        weight: torch.Tensor,
        w_scales: torch.Tensor,
        expert_sizes_gpu: torch.Tensor,
        rows: int,
        dtype: torch.dtype,
        dst_to_src: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode W4A8 GEMM via the CUDA-graph group GEMM.

        Stands in for ``moe_w4a8_group_gemv``: the graph kernel reads the
        per-expert token counts from device memory, so the whole decode step
        stays capturable with no host-side shape decision. Requires a native
        NN/v1 checkpoint, and a pre-allocated output (``enable_cuda_graph``
        derives its row count from ``output.shape[0]``, i.e. the worst-case
        ``num_tokens * topk``).
        """
        if output is None:
            output = torch.empty(
                (rows, gemm_info.get_pad_n()), device=act.device, dtype=dtype
            )
        ixfops.moe_w4a8_group_gemm(
            input=act,
            weight=weight,
            i_scales=a_scale.reshape(-1).contiguous(),
            w_scales=w_scales,
            output_dtype=dtype,
            tokens_per_experts=expert_sizes_gpu,
            dst_to_src=dst_to_src,
            format=gemm_info.format,
            version=self.version,
            group_size=self.group_size,
            output=output,
            enable_cuda_graph=True,
        )
        return output

    def _try_fused_w13_swiglu_quant(
        self,
        layer: RoutedExperts,
        act: torch.Tensor,
        a_scale: torch.Tensor,
        dense_expert_sizes_gpu: torch.Tensor,
        aggregate_rows: int,
        sorted_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Fail-closed compact-row W13+SwiGLU+INT8 fusion; None → split path."""
        if not _fuse_moe_w13_enabled():
            return None
        if dense_expert_sizes_gpu is None:
            _log_fuse_w13_skip("missing dense_expert_sizes")
            return None
        if self.version != 2 or self.group_size != -1:
            _log_fuse_w13_skip(f"version={self.version} group_size={self.group_size}")
            return None
        if self.gemm1_info.format_str != "TN":
            _log_fuse_w13_skip(f"format={self.gemm1_info.format_str}")
            return None
        if getattr(layer, "w13_bias", None) is not None:
            _log_fuse_w13_skip("w13_bias present")
            return None
        if getattr(layer, "w13_i8_weight_zero", None) is not None:
            _log_fuse_w13_skip("w13_i8_weight_zero present")
            return None
        if getattr(layer, "w2_input_scale", None) is not None:
            _log_fuse_w13_skip("w2_input_scale present")
            return None
        act_value = layer.activation.value
        if act_value not in ("silu", "swiglu"):
            _log_fuse_w13_skip(f"activation={act_value}")
            return None

        num_experts = int(layer.w13_weight.shape[0])
        hidden_size = int(act.shape[-1])
        intermediate_size = int(layer.w13_weight_scale.shape[-1] // 2)
        rows = int(aggregate_rows)
        if hidden_size != 6144:
            _log_fuse_w13_skip(f"H={hidden_size}")
            return None
        if intermediate_size not in _SUPPORTED_W13_INTERMEDIATES:
            _log_fuse_w13_skip(f"I={intermediate_size}")
            return None
        if num_experts not in _SUPPORTED_W13_EXPERTS:
            _log_fuse_w13_skip(f"E={num_experts}")
            return None
        if rows not in _SUPPORTED_W13_ROWS:
            _log_fuse_w13_skip(f"M={rows}")
            return None
        if act.shape[0] != rows or a_scale.numel() != rows:
            _log_fuse_w13_skip(
                f"act/scale rows mismatch act={tuple(act.shape)} "
                f"scale={a_scale.numel()} M={rows}"
            )
            return None

        try:
            fused = ixfops.moe_w4a8_group_gemv_swiglu_quant
        except AttributeError:
            _log_fuse_w13_skip("ixformer op unavailable")
            return None

        limit = getattr(layer, "swiglu_limit", None)
        try:
            i8_out, scales = fused(
                input=act,
                weight=layer.w13_weight,
                i_scales=a_scale,
                w_scales=layer.w13_weight_scale,
                dense_tokens_per_experts=dense_expert_sizes_gpu,
                aggregate_rows=rows,
                limit=limit,
            )
        except Exception as exc:  # noqa: BLE001 — fail-closed
            _log_fuse_w13_skip(f"runtime error: {exc}")
            return None

        # moe_w4a8_group_gemv_swiglu_quant returns [M, I] and has no
        # output_padding; keep the follow-up pad so W2 still sees pad_k.
        if i8_out.shape[-1] != self.gemm2_info.pad_k:
            i8_out = pad_tensor(i8_out, self.gemm2_info.pad_k)
        # Keep sorted_token_ids referenced so callers stay symmetric with
        # the split activation path (check_valid / mask semantics).
        del sorted_token_ids
        _log_fuse_w13_engaged(num_experts, hidden_size, intermediate_size, rows)
        return i8_out, scales

    def _expand_and_quant(
        self,
        layer,
        input,
        expand_tokens,
        sorted_token_ids,
        src_to_dst,
        output_format=0,
        check_valid=False,
    ):
        output, scale = ixfops.moe_expand_input_dynamic_scaled_int8(
            hidden_states=input,
            dst_to_src=sorted_token_ids,
            dst_tokens=expand_tokens,
            topk=layer.top_k,
            src_to_dst=src_to_dst,
            topk_ids=None,
            smooth_scales=layer.w13_input_scale,
            output_format=output_format,
            output_padding=hidden_padding(input.shape[-1], self.gemm1_info.pad_k),
            check_valid=check_valid,
        )

        return output, scale

    def select_gemm_impl(
        self,
        prepare_finalize: FusedMoEPrepareAndFinalizeModular,
        layer: torch.nn.Module,
    ) -> FusedMoEExpertsModular:
        experts_kwargs = dict(
            moe_config=self.moe,
            quant_config=self.moe_quant_config,
            quant_mode="w4a8",
            gemm1_info=self.gemm1_info,
            gemm2_info=self.gemm2_info,
            w13_input_scale=layer.w13_input_scale,
            w2_input_scale=layer.w2_input_scale,
            runner_scaling_factor=_get_ilu_output_scale(layer),
            format=self.gemm1_info.format_str,
            version=self.version,
            group_size=self.group_size,
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            max_num_tokens=prepare_finalize.max_num_tokens_per_rank(),
            num_dispatchers=prepare_finalize.num_dispatchers(),
        )

        if (
            prepare_finalize.activation_format
            == FusedMoEActivationFormat.BatchedExperts
        ):
            from .ilu_moe_batch_experts_w4a8 import IluMoEBatchedExpertsW4A8

            return IluMoEBatchedExpertsW4A8(**experts_kwargs)

        if prepare_finalize.activation_format == FusedMoEActivationFormat.Standard:
            from .ilu_moe_standard_experts_w4a8 import IluMoEStandardExpertsW4A8

            return IluMoEStandardExpertsW4A8(**experts_kwargs)

        raise NotImplementedError(
            f"Unsupported activation format: {prepare_finalize.activation_format}"
        )

    @staticmethod
    def _valid_extra_residual(
        x: torch.Tensor,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if shared_experts_input is None:
            return None
        if shared_experts_input.shape[0] == x.shape[0]:
            return shared_experts_input
        # Naive DP/EP gathers routed inputs across DP ranks before the W4A8
        # kernel, while shared experts are still combined separately per rank.
        return None

    def _halves_to_interleaved(self, x: torch.Tensor) -> torch.Tensor:
        """Convert packed ``[gates; ups]`` to interleaved ``[g0,u0,g1,u1,...]``.

        Uses a grow-only persistent buffer so FULL CUDA graph capture does not
        allocate via ``torch.stack`` (MiniMax-M3 ``swigluoai_uninterleave``).
        DeepSeek-V4 silu/swiglu paths never call this.
        """
        d = x.shape[-1] // 2
        n = x.shape[0]
        need_shape = (n, x.shape[-1])
        buf = self._interleave_buf
        if (
            buf is None
            or buf.device != x.device
            or buf.dtype != x.dtype
            or buf.shape[0] < n
            or buf.shape[1] != x.shape[-1]
        ):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "W4A8 MoE interleave buffer undersized during CUDA graph "
                    "capture; pre-size outside capture "
                    f"(need={need_shape}, have="
                    f"{None if buf is None else tuple(buf.shape)})"
                )
            cap_n = max(n, 1 if buf is None else buf.shape[0] * 2)
            self._interleave_buf = torch.empty(
                cap_n, x.shape[-1], device=x.device, dtype=x.dtype
            )
            buf = self._interleave_buf
        out = buf[:n]
        gate = x[..., :d]
        up = x[..., d:]
        out[..., 0::2].copy_(gate)
        out[..., 1::2].copy_(up)
        return out

    # act + quant + pad
    def _activation_and_quant(
        self,
        layer,
        input,
        sorted_token_ids,
        output_format=None,
        check_valid=False,
        expand_tokens_gpu=None,
    ):
        # unpad
        input = unpad_tensor(input, self.gemm1_info.get_n(), contiguous=True)

        # ---- DeepSeek-V4 swiglu + clamp(limit) preprocessing -----------------
        # V4's MoE expert activation is:
        #   gate = clamp(x[..., :d], max=swiglu_limit)
        #   up   = clamp(x[..., d:], min=-swiglu_limit, max=+swiglu_limit)
        #   y    = silu(gate) * up
        # i.e. SiluAndMulWithClamp followed by dynamic int8 quant.
        #
        # The legacy call below does not request a clamp on
        # ``activation_dynamic_scaled_int8``; the packed decode path uses its
        # optional limit together with the device valid-row count.
        # ``activation_swigluoai_dynamic_scaled_int8`` clamps but uses the
        # OpenAI formula ``(clamp_up + 1) * sigmoid(alpha * clamp_gate) *
        # clamp_gate`` which is *not* the DeepSeek-V4 formula. When
        # ``swiglu_limit`` is set and the activation is silu/swiglu, we use
        # the fused ``swiglu_limit_dynamic_scaled_int8`` op that bakes the
        # clamp into the same kernel as the dynamic int8 quant.
        swiglu_limit = getattr(layer, "swiglu_limit", None)
        act_value = layer.activation.value
        use_fused_swiglu_limit = swiglu_limit is not None and act_value in (
            "silu",
            "swiglu",
        )

        kwargs = dict(
            input=input,
            smooth_scales=layer.w2_input_scale,
            dst_to_src=sorted_token_ids,
            topk_ids=None,
        )
        if output_format is not None:
            kwargs["output_format"] = output_format
        kwargs["check_valid"] = check_valid
        # SwiGLU halves gemm1.N; fuse K-align pad into the quant kernel
        # instead of a follow-up pad_tensor launch.
        kwargs["output_padding"] = hidden_padding(
            self.gemm1_info.get_n() // 2, self.gemm2_info.pad_k
        )

        # Explicit dispatch with whitelist — unknown activations must raise
        # rather than silently falling back to ``swiglu`` and producing wrong
        # results. ixformer's W4A8 MoE path supports exactly these gated
        # activations:
        #   - "silu" / "swiglu" : silu_and_mul; when swiglu_limit is set
        #                         we use the fused clamp+swiglu+quant op,
        #                         otherwise the plain swiglu kernel.
        #   - "swiglustep"      : silu(gate) * (up + 1)
        #   - "swigluoai"       : OpenAI/GPT-OSS variant (interleaved) + clamp
        #   - "swigluoai_uninterleave" : same OAI math on packed [gates; ups]
        #                         (MiniMax-M3); layout is converted first.
        # Other ``MoEActivation`` values (gelu, relu2, *_no_mul) are NOT
        # implemented by the W4A8 kernel.
        if (
            use_fused_swiglu_limit
            and expand_tokens_gpu is not None
            and self.gemm_format == "NN"
        ):
            output, scale = ixfops.activation_dynamic_scaled_int8(
                act_type="swiglu",
                limit=float(swiglu_limit),
                expand_tokens_gpu=expand_tokens_gpu,
                backend="ixformer_perf",
                **kwargs,
            )
        elif use_fused_swiglu_limit:
            output, scale = ixfops.swiglu_limit_dynamic_scaled_int8(
                limit=float(swiglu_limit), **kwargs
            )
        elif act_value == "swigluoai":
            kwargs["bias"] = None
            output, scale = ixfops.activation_swigluoai_dynamic_scaled_int8(**kwargs)
        elif act_value == "swigluoai_uninterleave":
            # OAI fused kernel is interleaved-only; MiniMax packs halves.
            kwargs["bias"] = None
            kwargs["input"] = self._halves_to_interleaved(input)
            output, scale = ixfops.activation_swigluoai_dynamic_scaled_int8(**kwargs)
        elif act_value == "swiglustep":
            kwargs["bias"] = None
            kwargs["act_type"] = "swiglustep"
            if expand_tokens_gpu is not None:
                kwargs["expand_tokens_gpu"] = expand_tokens_gpu
            output, scale = ixfops.activation_dynamic_scaled_int8(**kwargs)
        elif act_value in ("silu", "swiglu"):
            kwargs["bias"] = None
            kwargs["act_type"] = "swiglu"
            if expand_tokens_gpu is not None:
                kwargs["expand_tokens_gpu"] = expand_tokens_gpu
            output, scale = ixfops.activation_dynamic_scaled_int8(**kwargs)
        else:
            raise ValueError(
                f"IluCompressedTensorsW4A8Int8MoEMethod: unsupported MoE "
                f"activation {act_value!r}. Supported activations: "
                f"'silu', 'swiglu', 'swiglustep', 'swigluoai', "
                f"'swigluoai_uninterleave'."
            )

        return output, scale
