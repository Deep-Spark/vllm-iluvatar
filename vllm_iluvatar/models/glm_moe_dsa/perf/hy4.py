# SPDX-License-Identifier: Apache-2.0
"""Matched HY4 FP8 weight preparation and MLA projection consumers."""

import ixformer.inference.functions as ixf_ops
import torch
from vllm.logger import init_logger

from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.linear.fp8_to_glm_kv_b_w8a16 import (
    IluFp8ToGlmKVBProjW8A16Method,
)

from ..attention import IluGlmMoeDsaSparseMLA

logger = init_logger(__name__)


class _Hy4KVMethod(IluFp8ToGlmKVBProjW8A16Method):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        geom = getattr(layer, "bmm_geom", None)
        assert geom is not None, (
            "IluFp8ToGlmKVBProjW8A16Method requires layer.bmm_geom before "
            "process_weights_after_loading."
        )
        heads: int = geom.num_heads
        nope: int = geom.qk_nope_head_dim
        v: int = geom.v_head_dim
        lora: int = geom.kv_lora_rank

        weight = layer.weight.data
        scale = getattr(layer, "weight_scale_inv", None)
        if scale is None:
            raise RuntimeError("block-FP8 kv_b_proj scale is missing")
        block_scale = scale.data.float()
        n, k = weight.shape
        bn, bk = self.block_shape
        assert (n, k) == (heads * (nope + v), lora), (
            f"kv_b_proj weight shape {(n, k)} != ({heads * (nope + v)}, {lora})"
        )
        full_scale = block_scale.repeat_interleave(bn, dim=0)[:n].repeat_interleave(
            bk, dim=1
        )[:, :k]
        w_f32 = (weight.float() * full_scale).view(heads, nope + v, lora)
        del full_scale

        fp8_dtype = torch.float8_e4m3fn
        fp8_max = float(torch.finfo(fp8_dtype).max)

        # v-up: [H, v, lora] (G=H, D=v, R=lora)
        wv = w_f32[:, nope:, :]
        vs = (wv.abs().amax(dim=-1) / fp8_max).clamp_min(1e-12)
        layer.W_UV_FP8 = (
            (wv / vs.unsqueeze(-1)).clamp_(-fp8_max, fp8_max).to(fp8_dtype)
        ).contiguous()
        layer.W_UV_FP8_S = ixf_ops.alloc_readsafe_scale(heads, v, device=weight.device)
        layer.W_UV_FP8_S.copy_(vs)

        # k-up: transpose to [H, lora, nope] (G=H, D=lora, R=nope)
        wk = w_f32[:, :nope, :].transpose(1, 2).contiguous()
        ks = (wk.abs().amax(dim=-1) / fp8_max).clamp_min(1e-12)
        layer.W_UK_FP8 = (
            (wk / ks.unsqueeze(-1)).clamp_(-fp8_max, fp8_max).to(fp8_dtype)
        ).contiguous()
        layer.W_UK_FP8_S = ixf_ops.alloc_readsafe_scale(
            heads, lora, device=weight.device
        )
        layer.W_UK_FP8_S.copy_(ks)

        delattr(layer, "weight")
        del layer._parameters["weight_scale_inv"]
        logger.info_once(
            "GLM DSA kv_b_proj: built FP8 W_UK_FP8 %s / W_UV_FP8 %s for "
            "hy4_kv_up_gate (T<=48) + fp8_per_channel_einsum fallback",
            tuple(layer.W_UK_FP8.shape),
            tuple(layer.W_UV_FP8.shape),
        )


class Hy4SparseMLA(IluGlmMoeDsaSparseMLA):
    """Select this only for runtime conversion from a block-FP8 checkpoint."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        proj = self.kv_b_proj
        proj.quant_method = _Hy4KVMethod(proj.quant_method.context)

    @staticmethod
    def _can_use_hy4_kv_up(x: torch.Tensor, w: torch.Tensor) -> bool:
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and 1 <= x.shape[0] <= 48
            and x.stride(2) == 1
            and (x.stride(0) & 7) == 0
            and (x.stride(1) & 7) == 0
            and (x.shape[2] & 63) == 0
            and x.shape[2] <= 512
            and (w.shape[1] & 15) == 0
        )

    def _k_up_proj(self, q_nope: torch.Tensor) -> torch.Tensor:
        proj = self.kv_b_proj
        if self._can_use_hy4_kv_up(q_nope, proj.W_UK_FP8) and hasattr(
            ixf_ops, "hy4_kv_up_gate"
        ):
            return ixf_ops.hy4_kv_up_gate(q_nope, proj.W_UK_FP8, proj.W_UK_FP8_S)
        a, a_s = ixf_ops.fp8_grouped_per_token_quant(q_nope, q_nope.shape[1])
        return ixf_ops.fp8_per_channel_einsum(a, proj.W_UK_FP8, a_s, proj.W_UK_FP8_S)

    def _v_up_proj(self, x: torch.Tensor, outputs=None) -> torch.Tensor:
        proj = self.kv_b_proj
        out = (
            outputs.view(*x.shape[:2], proj.W_UV_FP8.shape[1])
            if outputs is not None
            else None
        )
        if (
            self._can_use_hy4_kv_up(x, proj.W_UV_FP8)
            and (out is None or out.is_contiguous())
            and hasattr(ixf_ops, "hy4_kv_up_gate")
        ):
            res = ixf_ops.hy4_kv_up_gate(x, proj.W_UV_FP8, proj.W_UV_FP8_S, out=out)
            return outputs if outputs is not None else res
        a, a_s = ixf_ops.fp8_grouped_per_token_quant(x, x.shape[1])
        res = ixf_ops.fp8_per_channel_einsum(
            a, proj.W_UV_FP8, a_s, proj.W_UV_FP8_S, out=out
        )
        return outputs if outputs is not None else res
