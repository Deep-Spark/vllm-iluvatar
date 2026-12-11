# SPDX-License-Identifier: Apache-2.0
"""Native 128x128 block-scaled FP8 routed experts on Iluvatar ivcore30."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from vllm.model_executor.utils import replace_parameter

from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
    _e8m0_to_fp32,
    _fp8_e8m0_enabled,
    _tp16_fp32_reduce_enabled,
    fp8_block_scaled_linear,
    requant_weight_ue8m0_inplace_fast,
)

logger = init_logger(__name__)


class IluFp8BlockScaledMoEMethod(Fp8MoEMethod):
    """Native 8-bit 128x128 block-FP8 MoE using ixformer fp8_block_scaled_mm.

    Preserves the full 8-bit E4M3 weights and 128x128 float32 block scales from
    the checkpoint (no online FP4 requantization). Designed for TP=EP (DP=1)
    where each GPU holds local routed experts and executes deterministic FP32
    per-token expert accumulation.
    """

    def __init__(self, quant_config: Fp8Config, layer: RoutedExperts) -> None:
        FusedMoEMethodBase.__init__(self, layer.moe_config)
        self.quant_config = quant_config
        self.weight_block_size = quant_config.weight_block_size
        if (
            self.weight_block_size is None
            or list(self.weight_block_size) != [128, 128]
        ):
            raise ValueError(
                "IluFp8BlockScaledMoEMethod requires weight_block_size=[128, 128], "
                f"got {self.weight_block_size!r}"
            )
        self.block_quant = True
        self.weight_scale_name = "weight_scale_inv"
        self.moe_block_shape = list(self.weight_block_size)
        self.weight_scale_refine = None
        self.fp8_backend = None
        self.moe_kernel = None
        self.supports_pre_processed_weights = False
        logger.info_once(
            "Using native 128x128 block-FP8 MoE (IluFp8BlockScaledMoEMethod)."
        )

    @property
    def is_monolithic(self) -> bool:
        return False

    @property
    def supports_eplb(self) -> bool:
        return False

    @property
    def supports_prequantized_input(self) -> bool:
        return False

    @property
    def supports_packed_int8_input(self) -> bool:
        return False

    @property
    def supports_decode_packed_fp8_dispatch(self) -> bool:
        return False

    @property
    def supports_prequant_fp8_dispatch(self) -> bool:
        return False

    def get_fused_moe_quant_config(self, layer: RoutedExperts):
        return None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        if w13.shape[-1] % 128 != 0 or w2.shape[-1] % 128 != 0:
            raise ValueError(
                "IluFp8BlockScaledMoEMethod requires K % 128 == 0, got "
                f"w13={tuple(w13.shape)}, w2={tuple(w2.shape)}"
            )
        if not w13.is_contiguous():
            replace_parameter(layer, "w13_weight", w13.data.contiguous())
        if not w2.is_contiguous():
            replace_parameter(layer, "w2_weight", w2.data.contiguous())

        for w_attr, s_attr in (
            ("w13_weight", "w13_weight_scale_inv"),
            ("w2_weight", "w2_weight_scale_inv"),
        ):
            w_t = getattr(layer, w_attr).data
            s = getattr(layer, s_attr).data
            if s.dtype == torch.float8_e8m0fnu:
                s = _e8m0_to_fp32(s)
            else:
                s = s.to(torch.float32)
                if _fp8_e8m0_enabled():
                    requant_weight_ue8m0_inplace_fast(w_t, s, (128, 128))
            # [E, ceil(N/128), K//128] -> [E, K//128, ceil(N/128)] contiguous
            s_kn = s.transpose(1, 2).clone(memory_format=torch.contiguous_format)
            replace_parameter(layer, s_attr, s_kn)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(x, tuple):
            raise ValueError(
                "IluFp8BlockScaledMoEMethod does not accept prequantized tuple input"
            )
        num_tokens, hidden_size = int(x.shape[0]), int(x.shape[1])
        out_dtype = x.dtype
        if num_tokens == 0:
            ret_dtype = torch.float32 if _tp16_fp32_reduce_enabled() else out_dtype
            out = torch.empty((0, hidden_size), dtype=ret_dtype, device=x.device)
            if (
                shared_experts is not None
                and isinstance(shared_experts_input, torch.Tensor)
                and shared_experts_input.shape == out.shape
            ):
                out = out + shared_experts_input
            return out

        w13 = layer.w13_weight
        w2 = layer.w2_weight
        w13_s = layer.w13_weight_scale_inv
        w2_s = layer.w2_weight_scale_inv
        num_local_experts = int(w13.shape[0])
        top_k = int(topk_ids.shape[1])
        apply_weight_on_input = bool(getattr(layer, "apply_router_weight_on_input", False))
        clamp_limit = getattr(layer, "swiglu_limit", None)

        if layer.expert_map is not None:
            local_ids = layer.expert_map[topk_ids.long()]
        else:
            local_ids = topk_ids.long()

        flat_e = local_ids.reshape(-1)
        valid_pos = torch.nonzero(flat_e >= 0, as_tuple=False).squeeze(-1)

        acc = torch.zeros((num_tokens, hidden_size), dtype=torch.float32, device=x.device)
        if valid_pos.numel() > 0:
            valid_e = flat_e.index_select(0, valid_pos)
            counts_list = torch.bincount(valid_e, minlength=num_local_experts).tolist()
            order = torch.argsort(valid_e, stable=True)
            sorted_pos = valid_pos.index_select(0, order)
            sorted_tok = torch.div(sorted_pos, top_k, rounding_mode="floor")
            sorted_w = topk_weights.reshape(-1).index_select(0, sorted_pos).float()

            offset = 0
            for e, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                end = offset + cnt
                tok_e = sorted_tok[offset:end]
                w_e = sorted_w[offset:end]
                offset = end
                x_e = x.index_select(0, tok_e)

                if apply_weight_on_input:
                    x_e = (x_e.float() * w_e.unsqueeze(-1)).to(out_dtype)

                h13 = fp8_block_scaled_linear(x_e, w13[e], w13_s[e], out_dtype=out_dtype)
                gate, up = h13.chunk(2, dim=-1)
                gate_f = gate.float()
                up_f = up.float()
                if clamp_limit is not None:
                    lim = float(clamp_limit)
                    gate_f = gate_f.clamp(max=lim)
                    up_f = up_f.clamp(min=-lim, max=lim)
                act = (F.silu(gate_f) * up_f).to(out_dtype)
                h2_val = fp8_block_scaled_linear(act, w2[e], w2_s[e], out_dtype=out_dtype).float()
                if apply_weight_on_input:
                    acc.index_add_(0, tok_e, h2_val)
                else:
                    acc.index_add_(0, tok_e, h2_val * w_e.unsqueeze(-1))

        output_scale = float(getattr(layer, "_ilu_output_scale", 1.0))
        if output_scale != 1.0:
            acc.mul_(output_scale)

        if _tp16_fp32_reduce_enabled():
            if (
                shared_experts is not None
                and isinstance(shared_experts_input, torch.Tensor)
                and shared_experts_input.shape == acc.shape
            ):
                acc = acc + shared_experts_input.float()
            return acc
        out = acc.to(out_dtype)
        if (
            shared_experts is not None
            and isinstance(shared_experts_input, torch.Tensor)
            and shared_experts_input.shape == out.shape
        ):
            out = out + shared_experts_input.to(out_dtype)
        return out
