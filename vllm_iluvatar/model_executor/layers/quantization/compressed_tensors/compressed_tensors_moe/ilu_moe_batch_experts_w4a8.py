# SPDX-License-Identifier: Apache-2.0
"""Iluvatar batched W4A8 MoE expert implementation.

Corresponds to: vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/*
Target   : W4A8 batched expert kernel for Iluvatar MoE.
Baseline : v0.31.0 (db9527a468) plugin runtime source
Why      : Iluvatar DP+EP MoE uses ixformer grouped kernels and fork metadata
           for W4A8 expert dispatch.
How      : subclass ``BaseBatchExperts`` and route W4A8 compute through ixformer
           inference functions.
Scope    : Iluvatar compressed-tensors MoE W4A8 paths.
Remove   : when community compressed-tensors MoE supports this vendor kernel.
"""

import ixformer.inference.functions as ixff
import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe import MoEActivation

from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.ilu_moe_batch_experts import (
    MOE_ALGO,
    BaseBatchExperts,
    _group_gemv_format,
    grouped_act_int8,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.ilu_w4a8_gemv import (
    w4a8_group_gemv,
)
from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.ilu_utils import (
    hidden_padding,
)

_SWIGLUOAI_ACTIVATIONS = ("swigluoai", "swigluoai_uninterleave")


def _native_grouped_swigluoai_quant_ready() -> bool:
    if not hasattr(ixff, "moe_group_gemv_swigluoai_quant"):
        return False
    try:
        import ixformer._C as native_c

        return hasattr(native_c.infer, "moe_group_gemv_swigluoai_quant")
    except Exception:
        return False


class IluMoEBatchedExpertsW4A8(BaseBatchExperts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.quant_mode != "w4a8":
            raise ValueError(
                f"IluMoEBatchedExpertsW4A8 requires quant_mode='w4a8', got {self.quant_mode!r}"
            )
        # Grow-only buffer used only when the grouped OAI kernel is unavailable.
        self._interleave_buf = None

    def _halves_to_interleaved(self, x: torch.Tensor) -> torch.Tensor:
        """Convert packed ``[gates; ups]`` to interleaved ``[g0,u0,g1,u1,...]``."""
        d = x.shape[-1] // 2
        n = x.shape[0]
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
                    "W4A8 batched OAI interleave buffer undersized during CUDA "
                    f"graph capture (need={(n, x.shape[-1])}, have="
                    f"{None if buf is None else tuple(buf.shape)})"
                )
            cap_n = max(n, 1 if buf is None else buf.shape[0] * 2)
            self._interleave_buf = torch.empty(
                cap_n, x.shape[-1], device=x.device, dtype=x.dtype
            )
            buf = self._interleave_buf
        out = buf[:n]
        out[..., 0::2].copy_(x[..., :d])
        out[..., 1::2].copy_(x[..., d:])
        return out

    def _batched_activation_quant(
        self,
        intermediate: torch.Tensor,
        activation: MoEActivation,
        expert_num_tokens: torch.Tensor,
        max_num_tokens_per_expert: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GEMM1 output -> INT8 for W2. Batched LL keeps ``dst_to_src=None``."""
        act_value = getattr(activation, "value", activation)
        if act_value in (None, "silu", "swiglu"):
            return ixff.moe_group_gemv_swiglu_quant(
                input=intermediate,
                expert_num_tokens=expert_num_tokens,
                max_num_tokens_per_expert=max_num_tokens_per_expert,
                limit=self.swiglu_limit,
            )
        if act_value not in _SWIGLUOAI_ACTIVATIONS:
            raise ValueError(
                "IluMoEBatchedExpertsW4A8: unsupported MoE activation "
                f"{act_value!r}. Supported activations: "
                "'silu', 'swiglu', 'swigluoai', 'swigluoai_uninterleave'."
            )
        if getattr(self, "w2_input_scale", None) is not None:
            raise NotImplementedError(
                "IluMoEBatchedExpertsW4A8: SwiGLU-OAI grouped GEMV does not "
                "support static w2_input_scale smooth scales"
            )
        uninterleave = act_value == "swigluoai_uninterleave"
        swiglu_limit = getattr(self, "swiglu_limit", None)
        limit = 7.0 if swiglu_limit is None else float(swiglu_limit)
        alpha = getattr(self, "swiglu_alpha", None)
        beta = getattr(self, "swiglu_beta", None)
        alpha = 1.702 if alpha is None else float(alpha)
        beta = 1.0 if beta is None else float(beta)
        if not _native_grouped_swigluoai_quant_ready():
            kwargs = dict(
                input=intermediate,
                smooth_scales=self.w2_input_scale,
                dst_to_src=None,
                topk_ids=None,
                bias=None,
                uninterleave=uninterleave,
                alpha=alpha,
                beta=beta,
                limit=limit,
            )
            gemm2_info = getattr(self, "gemm2_info", None)
            if gemm2_info is not None:
                kwargs["output_padding"] = hidden_padding(
                    intermediate.shape[-1] // 2, gemm2_info.get_pad_k()
                )
            return ixff.activation_swigluoai_dynamic_scaled_int8(**kwargs)
        gemm1 = intermediate
        gemm2_info = getattr(self, "gemm2_info", None)
        if gemm2_info is not None:
            logical = gemm1.shape[-1] // 2
            pad = hidden_padding(logical, gemm2_info.get_pad_k())
            if pad:
                if uninterleave:
                    gemm1 = torch.nn.functional.pad(
                        gemm1.view(-1, 2, logical), (0, pad)
                    ).flatten(1)
                else:
                    gemm1 = torch.nn.functional.pad(gemm1, (0, 2 * pad))
        return ixff.moe_group_gemv_swigluoai_quant(
            input=gemm1,
            expert_num_tokens=expert_num_tokens,
            max_num_tokens_per_expert=max_num_tokens_per_expert,
            uninterleave=uninterleave,
            alpha=alpha,
            beta=beta,
            limit=limit,
        )

    def _batched_activation_quant_gemm(
        self,
        intermediate: torch.Tensor,
        activation: MoEActivation,
        num_tokens_per_expert,
        max_num_tokens_per_expert: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GEMM1 output -> INT8 for W2 (grouped GEMM format-0 layout)."""
        act_value = getattr(activation, "value", activation)
        if act_value not in _SWIGLUOAI_ACTIVATIONS:
            raise ValueError(
                "IluMoEBatchedExpertsW4A8: unsupported grouped GEMM activation "
                f"{act_value!r}. Supported activations: "
                "'swigluoai', 'swigluoai_uninterleave'."
            )
        if getattr(self, "w2_input_scale", None) is not None:
            raise NotImplementedError(
                "IluMoEBatchedExpertsW4A8: grouped GEMM SwiGLU-OAI does not "
                "support static w2_input_scale smooth scales"
            )
        logical = intermediate.shape[-1] // 2
        gemm2_info = getattr(self, "gemm2_info", None)
        pad = (
            hidden_padding(logical, gemm2_info.get_pad_k())
            if gemm2_info is not None
            else 0
        )
        if pad != 0:
            raise NotImplementedError(
                "IluMoEBatchedExpertsW4A8: grouped GEMM SwiGLU-OAI requires "
                f"non-padded W2 input (logical={logical}, pad={pad}); the "
                "expert token offset table assumes inter_size // 2 channels"
            )
        uninterleave = act_value == "swigluoai_uninterleave"
        swiglu_limit = getattr(self, "swiglu_limit", None)
        limit = 7.0 if swiglu_limit is None else float(swiglu_limit)
        alpha = getattr(self, "swiglu_alpha", None)
        beta = getattr(self, "swiglu_beta", None)
        alpha = 1.702 if alpha is None else float(alpha)
        beta = 1.0 if beta is None else float(beta)

        rows = intermediate.shape[0]
        output_2 = torch.empty(
            (rows, logical + pad), dtype=torch.int8, device=intermediate.device
        )
        a2_scale = torch.empty(
            (rows,), dtype=torch.float32, device=intermediate.device
        )
        if isinstance(num_tokens_per_expert, torch.Tensor):
            counts = num_tokens_per_expert.tolist()
        else:
            counts = list(num_tokens_per_expert)
        for e, n in enumerate(counts):
            n = int(n)
            if n <= 0:
                continue
            if n > max_num_tokens_per_expert:
                raise ValueError(
                    "IluMoEBatchedExpertsW4A8: expert token count exceeds "
                    f"capacity (expert={e}, n={n}, capacity="
                    f"{max_num_tokens_per_expert})"
                )
            start = e * max_num_tokens_per_expert
            if start + n > rows:
                raise ValueError(
                    "IluMoEBatchedExpertsW4A8: expert token slice out of "
                    f"bounds (expert={e}, start={start}, n={n}, rows={rows})"
                )
            ixff.activation_swigluoai_dynamic_scaled_int8(
                input=intermediate[start : start + n],
                output_format=0,
                output_padding=pad,
                i8_output=output_2[start : start + n],
                output_scales=a2_scale[start : start + n],
                uninterleave=uninterleave,
                alpha=alpha,
                beta=beta,
                limit=limit,
                bias=None,
                dst_to_src=None,
                topk_ids=None,
            )
        return output_2, a2_scale

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        # BaseBatchExperts reads N from w1.shape[1], which is K for packed NN.
        experts, tokens, _, hidden, topk = super().moe_problem_size(
            a1, w1, w2, topk_ids
        )
        return experts, tokens, self.gemm1_info.get_pad_n(), hidden, topk

    def apply(self, *args, **kwargs):
        if MOE_ALGO == "FUSED":
            return self.apply_fused(*args, **kwargs)
        if MOE_ALGO == "GEMV":
            return self.apply_group_gemv(*args, **kwargs)
        if MOE_ALGO == "GEMM":
            return self.apply_group_gemm(*args, **kwargs)
        raise RuntimeError(
            f"not support MoE Algo: {MOE_ALGO}, expect: GEMM, GEMV, FUSED"
        )

    def apply_fused(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None = None,
        apply_router_weight_on_input: bool = False,
    ):
        del (
            topk_weights,
            topk_ids,
            global_num_experts,
            expert_map,
            a2_scale,
            workspace13,
            workspace2,
            apply_router_weight_on_input,
        )

        if activation != MoEActivation.SILU:
            raise NotImplementedError(
                "ixformer fused W4A8 MoE supports SILU activation only"
            )
        if expert_tokens_meta is None:
            raise ValueError("expert_tokens_meta is required for fused decode MoE")
        if any(
            value is not None
            for value in (
                self.g1_alphas,
                self.g2_alphas,
                self.w1_zp,
                self.w2_zp,
                self.w1_bias,
                self.w2_bias,
            )
        ):
            raise NotImplementedError(
                "ixformer fused W4A8 MoE does not support bias, zero-point, "
                "or auxiliary weight scales"
            )
        assert self.quant_mode == "w4a8", "only support w4a8 for fused moe."
        if self.version != 2 or self.group_size != -1:
            raise NotImplementedError(
                "ixformer fused W4A8 MoE requires version=2 and group_size=-1"
            )
        if self.out_dtype != torch.bfloat16:
            raise NotImplementedError(
                "ixformer fused W4A8 MoE requires bfloat16 output"
            )

        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        output = output.reshape(-1, output.shape[-1])

        num_experts = w1.size(0)
        num_tokens, _ = hidden_states.shape
        assert num_tokens % num_experts == 0
        max_num_tokens_per_expert = num_tokens // num_experts

        w1_scale = self.w1_scale
        w2_scale = self.w2_scale
        if w1_scale.ndim == 3 and w1_scale.shape[1] == 1:
            w1_scale = w1_scale.reshape(w1_scale.shape[0], w1_scale.shape[-1])
            w2_scale = w2_scale.reshape(w2_scale.shape[0], w2_scale.shape[-1])

        kwargs = dict(
            hidden_states=hidden_states,
            a1q_scale=a1q_scale,
            w1=w1,
            w2=w2,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            expert_num_tokens=expert_tokens_meta.expert_num_tokens,
            max_num_tokens_per_expert=max_num_tokens_per_expert,
            format=self.format,
            output=output,
            limit=self.swiglu_limit,
        )

        return ixff.fused_moe_w4a8(**kwargs)

    def apply_group_gemv(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None = None,
        apply_router_weight_on_input: bool = False,
    ):
        del global_num_experts, expert_map, a2_scale, workspace13, workspace2

        assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
        assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
        assert output.is_contiguous(), "Output must be contiguous"
        assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
        assert w2.stride(-1) == 1, "Stride of last dimension must be 1"

        if self.quant_mode != "w4a8":
            raise NotImplementedError(
                f"Unsupported quant_mode for GEMV path: {self.quant_mode}"
            )
        if self.version != 2 or self.group_size != -1:
            raise NotImplementedError(
                "GEMV path currently supports version=2 and group_size=-1 only"
            )

        gemv_format = _group_gemv_format(self.format)
        if gemv_format not in (0, 2):
            raise NotImplementedError(
                f"moe_w4a8_group_gemv only supports NN/TN format, got {self.format!r}"
            )

        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        output = output.reshape(-1, output.shape[-1])
        num_tokens, _ = hidden_states.shape
        if num_tokens == 0:
            return output

        num_experts = w1.size(0)
        assert num_tokens % num_experts == 0
        max_num_tokens_per_expert = num_tokens // num_experts

        if expert_tokens_meta is None:
            expert_num_tokens_gpu = torch.full(
                [num_experts],
                max_num_tokens_per_expert,
                dtype=torch.int32,
                device=hidden_states.device,
            )
        else:
            expert_num_tokens_gpu = expert_tokens_meta.expert_num_tokens.to(
                device=hidden_states.device,
                dtype=torch.int32,
                non_blocking=True,
            ).contiguous()

        if expert_num_tokens_gpu.numel() != num_experts:
            raise ValueError(
                f"expert_num_tokens must have {num_experts} values, "
                f"got {expert_num_tokens_gpu.numel()}"
            )

        if hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]:
            hidden_states, a1q_scale = ixff.scaled_int8_quant(hidden_states)
            a1q_scale = a1q_scale.flatten()
        elif a1q_scale is None:
            raise ValueError("a1q_scale is required when hidden_states is already int8")

        assert hidden_states.dtype == torch.int8
        a1q_scale = a1q_scale.reshape(-1).contiguous()
        assert hidden_states.shape[0] == a1q_scale.shape[0], (
            f"got hidden_states: {hidden_states.shape}, scales: {a1q_scale.shape}"
        )

        (
            input_1,
            scale_1,
            dense_tokens_per_experts,
        ) = ixff.moe_group_gemv_reformat_input_fused_dense(
            input=hidden_states,
            input_scales=a1q_scale,
            expert_num_tokens=expert_num_tokens_gpu,
            max_num_tokens_per_expert=max_num_tokens_per_expert,
        )

        w1_bias = self.w1_bias
        w2_bias = self.w2_bias

        output_1 = w4a8_group_gemv(
            input=input_1,
            weight=w1,
            i_scales=scale_1,
            w_scales=self.w1_scale,
            w_i8scales=self.g1_alphas,
            w_i8zeros=self.w1_zp,
            output_dtype=self.out_dtype,
            tokens_per_experts=expert_num_tokens_gpu,
            dst_to_src=None,
            bias=w1_bias,
            format=gemv_format,
            group_size=self.group_size,
            dense_tokens_per_experts=dense_tokens_per_experts,
        )

        output_2, a2_scale = self._batched_activation_quant(
            output_1,
            activation,
            expert_num_tokens_gpu,
            max_num_tokens_per_expert,
        )

        w4a8_group_gemv(
            input=output_2,
            weight=w2,
            i_scales=a2_scale,
            w_scales=self.w2_scale,
            w_i8scales=self.g2_alphas,
            w_i8zeros=self.w2_zp,
            output_dtype=self.out_dtype,
            tokens_per_experts=expert_num_tokens_gpu,
            dst_to_src=None,
            bias=w2_bias,
            format=gemv_format,
            group_size=self.group_size,
            output=output,
            dense_tokens_per_experts=dense_tokens_per_experts,
        )

        return output

    def apply_group_gemm(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None = None,
        apply_router_weight_on_input: bool = False,
    ):
        assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
        assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
        assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
        assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
        assert hidden_states.dtype in [
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int8,
        ]

        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])

        num_tokens, hidden_size = hidden_states.size()
        if num_tokens == 0:
            return hidden_states

        num_experts, N, _ = w1.size()

        max_num_tokens_per_expert = hidden_states.shape[0] // num_experts
        num_tokens_per_local_experts = expert_tokens_meta.expert_num_tokens.cpu()

        if self.quant_mode != "w4a8":
            raise NotImplementedError(
                f"Unsupported quant_mode for W4A8 batch experts: {self.quant_mode}"
            )
        inter_size = self.w1_scale.shape[-1]

        self._prepare_group_gemm_offset(
            num_experts=num_experts,
            max_num_tokens=max_num_tokens_per_expert,
            hidden_size=hidden_size,
            inter_size=inter_size,
        )

        if hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]:
            hidden_states, a1q_scale = ixff.scaled_int8_quant(hidden_states)
            a1q_scale = a1q_scale.flatten()

        assert hidden_states.shape[0] == a1q_scale.shape[0], (
            f"got hidden_states: {hidden_states.shape}, scales: {a1q_scale.shape}"
        )
        assert hidden_states.dtype == torch.int8

        output_1 = ixff.moe_w4a8_group_gemm(
            input=hidden_states,
            weight=w1,
            i_scales=a1q_scale,
            w_scales=self.w1_scale,
            w_i8scales=self.g1_alphas,
            w_i8zeros=self.w1_zp,
            output_dtype=self.out_dtype,
            tokens_per_experts=num_tokens_per_local_experts,
            dst_to_src=None,
            format=self.format,
            group_size=self.group_size,
            input_expert_token_offset=self.input_expert_token_offset_l1,
            output_expert_token_offset=self.output_expert_token_offset_l1,
        )

        act_value = getattr(activation, "value", activation)
        if act_value in _SWIGLUOAI_ACTIVATIONS:
            output_2, a2_scale = self._batched_activation_quant_gemm(
                output_1,
                activation,
                num_tokens_per_local_experts,
                max_num_tokens_per_expert,
            )
        else:
            output_2, a2_scale = grouped_act_int8(
                input=output_1,
                num_tokens_per_expert=num_tokens_per_local_experts,
                max_num_tokens_per_expert=max_num_tokens_per_expert,
                act=activation,
                swiglu_limit=self.swiglu_limit,
            )

        output = output.reshape(-1, output.shape[-1])
        ixff.moe_w4a8_group_gemm(
            input=output_2,
            weight=w2,
            i_scales=a2_scale,
            w_scales=self.w2_scale,
            w_i8scales=self.g2_alphas,
            w_i8zeros=self.w2_zp,
            output_dtype=self.out_dtype,
            tokens_per_experts=num_tokens_per_local_experts,
            dst_to_src=None,
            format=self.format,
            group_size=self.group_size,
            output=output,
            input_expert_token_offset=self.input_expert_token_offset_l2,
            output_expert_token_offset=self.output_expert_token_offset_l2,
        )
