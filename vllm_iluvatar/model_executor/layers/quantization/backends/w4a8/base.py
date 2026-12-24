# SPDX-License-Identifier: Apache-2.0
"""Shared W4A8 MoE quant-config, residual, and activation+quantization helpers."""

from __future__ import annotations

import ixformer.inference.functions as ixfops
import torch
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    MoEActivation,
)

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
    w4a8_nn_weight_kn,
)
from vllm_iluvatar.model_executor.layers.quantization.common.gemm_info import (
    W4A8GroupGemmInfo,
    hidden_padding,
    unpad_tensor,
)
from vllm_iluvatar.model_executor.layers.quantization.common.moe_experts import (
    BaseStandardExperts,
)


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


def w4a8_activation_and_quant(
    *,
    input: torch.Tensor,
    gemm1_info: W4A8GroupGemmInfo,
    gemm2_info: W4A8GroupGemmInfo,
    act_value: str,
    swiglu_limit: float | None,
    smooth_scales: torch.Tensor | None,
    sorted_token_ids: torch.Tensor | None,
    output_format: int | None = None,
    check_valid: bool = False,
    expand_tokens_gpu: torch.Tensor | None = None,
    gemm_format: str | None = None,
    halves_to_interleaved=None,
    ops=None,
    error_prefix: str = "IluW4A8MoE",
):
    """Run W4A8 MoE gated activation + dynamic INT8 quant + W2 K-padding."""
    if ops is None:
        ops = ixfops

    input = unpad_tensor(input, gemm1_info.get_n(), contiguous=True)
    use_fused_swiglu_limit = swiglu_limit is not None and act_value in (
        "silu",
        "swiglu",
    )

    kwargs = dict(
        input=input,
        smooth_scales=smooth_scales,
        dst_to_src=sorted_token_ids,
        topk_ids=None,
    )
    if output_format is not None:
        kwargs["output_format"] = output_format
    kwargs["check_valid"] = check_valid
    kwargs["output_padding"] = hidden_padding(gemm1_info.get_n() // 2, gemm2_info.pad_k)

    if use_fused_swiglu_limit and expand_tokens_gpu is not None and gemm_format == "NN":
        output, scale = ops.activation_dynamic_scaled_int8(
            act_type="swiglu",
            limit=float(swiglu_limit),
            expand_tokens_gpu=expand_tokens_gpu,
            backend="ixformer_perf",
            **kwargs,
        )
    elif use_fused_swiglu_limit:
        output, scale = ops.swiglu_limit_dynamic_scaled_int8(
            limit=float(swiglu_limit), **kwargs
        )
    elif act_value == "swigluoai":
        kwargs["bias"] = None
        output, scale = ops.activation_swigluoai_dynamic_scaled_int8(**kwargs)
    elif act_value == "swigluoai_uninterleave" and halves_to_interleaved is not None:
        kwargs["bias"] = None
        kwargs["input"] = halves_to_interleaved(input)
        output, scale = ops.activation_swigluoai_dynamic_scaled_int8(**kwargs)
    elif act_value == "swiglustep":
        kwargs["bias"] = None
        kwargs["act_type"] = "swiglustep"
        if expand_tokens_gpu is not None:
            kwargs["expand_tokens_gpu"] = expand_tokens_gpu
        output, scale = ops.activation_dynamic_scaled_int8(**kwargs)
    elif act_value in ("silu", "swiglu"):
        kwargs["bias"] = None
        kwargs["act_type"] = "swiglu"
        if expand_tokens_gpu is not None:
            kwargs["expand_tokens_gpu"] = expand_tokens_gpu
        output, scale = ops.activation_dynamic_scaled_int8(**kwargs)
    else:
        supported = (
            "'silu', 'swiglu', 'swiglustep', 'swigluoai', 'swigluoai_uninterleave'"
            if halves_to_interleaved is not None
            else "'silu', 'swiglu', 'swiglustep', 'swigluoai'"
        )
        raise ValueError(
            f"{error_prefix}: unsupported MoE activation {act_value!r}. "
            f"Supported activations: {supported}."
        )

    return output, scale


class IluW4A8MoEBaseMethod(FusedMoEMethodBase):
    """Shared base for Iluvatar W4A8 MoE methods (online and offline)."""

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
        buf = getattr(self, "_interleave_buf", None)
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

    def _activation_and_quant(
        self,
        layer,
        input,
        sorted_token_ids,
        output_format=None,
        check_valid=False,
        expand_tokens_gpu=None,
    ):
        return w4a8_activation_and_quant(
            input=input,
            gemm1_info=self.gemm1_info,
            gemm2_info=self.gemm2_info,
            act_value=layer.activation.value,
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            smooth_scales=layer.w2_input_scale,
            sorted_token_ids=sorted_token_ids,
            output_format=output_format,
            check_valid=check_valid,
            expand_tokens_gpu=expand_tokens_gpu,
            gemm_format=getattr(self, "gemm_format", None),
            halves_to_interleaved=self._halves_to_interleaved,
            ops=ixfops,
            error_prefix=type(self).__name__,
        )


class IluMoEStandardExpertsW4A8Base(BaseStandardExperts):
    """Shared standard-layout W4A8 MoE expert helpers (online NN and offline)."""

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        # BaseStandardExperts assumes 3D weights and reads N from w1.shape[1] (K for NN).
        if w1.ndim == 4 or w2.ndim == 4:
            a1_2d = a1.reshape(-1, a1.shape[-1])
            w4a8_nn_weight_kn(w1)
            w4a8_nn_weight_kn(w2)
            return (
                int(w1.size(0)),
                int(a1_2d.size(0)),
                self.gemm1_info.get_pad_n(),
                int(a1_2d.size(-1)),
                int(topk_ids.size(1)),
            )
        experts, tokens, _, hidden, topk = super().moe_problem_size(
            a1, w1, w2, topk_ids
        )
        return experts, tokens, self.gemm1_info.get_pad_n(), hidden, topk

    def _activation_and_quant(
        self,
        input,
        sorted_token_ids,
        output_format=None,
        activation: MoEActivation = None,
        check_valid: bool = False,
        expand_tokens_gpu: torch.Tensor | None = None,
    ):
        return w4a8_activation_and_quant(
            input=input,
            gemm1_info=self.gemm1_info,
            gemm2_info=self.gemm2_info,
            act_value=activation.value,
            swiglu_limit=self.swiglu_limit,
            smooth_scales=self.w2_input_scale,
            sorted_token_ids=sorted_token_ids,
            output_format=output_format,
            check_valid=check_valid,
            expand_tokens_gpu=expand_tokens_gpu,
            ops=ixfops,
            error_prefix=type(self).__name__,
        )
