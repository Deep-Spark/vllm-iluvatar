# SPDX-License-Identifier: Apache-2.0
"""Native 128x128 block-scaled FP8 routed experts on Iluvatar ivcore30."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from vllm.model_executor.utils import replace_parameter

from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
    _act_ue8m0_enabled,
    _e8m0_to_fp32,
    _fp8_e8m0_enabled,
    _tp16_fp32_reduce_enabled,
    fp8_block_scaled_linear,
    quant_act_1x128_fp8,
    requant_weight_ue8m0_inplace_fast,
)
from vllm_iluvatar.model_executor.layers.fused_moe.activation import swiglustep_limit

logger = init_logger(__name__)

# Maximum token count routed through the zero-sync CUDA-graphable 3D batched
# ixmm path. Covers all decode / CUDA-graph batch sizes while keeping long
# prefills (e.g. 4K-16K tokens) on the exact per-expert dynamic path.
_BATCHED_GRAPH_MAX_TOKENS = 256
# Bound dense [E_local, T, H] 3D workspace (~450 MiB worst case for GLM-5.4):
# supports E_local=16 up to T=256 (4096) and E_local=256 up to T=64 (16384).
_BATCHED_GRAPH_MAX_EXPERT_TOKENS = 16384


def max_batched_graph_tokens(num_local_experts: int) -> int:
    """Maximum token batch size supported by the zero-sync 3D CUDA-graphable path."""
    return min(
        _BATCHED_GRAPH_MAX_TOKENS,
        _BATCHED_GRAPH_MAX_EXPERT_TOKENS // max(int(num_local_experts), 1),
    )


@functools.lru_cache(maxsize=1)
def _get_triton_kernels():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _moe_route_pack_meta_kernel(
        topk_ids_ptr,
        topk_ids_stride_t,
        expert_map_ptr,
        num_global_experts,
        slot_tok_ptr,
        tok_slot_ptr,
        T,
        M_slot,
        TOP_K: tl.constexpr,
        HAS_MAP: tl.constexpr,
    ):
        """Build deterministic per-expert token slots on GPU with zero D2H sync."""
        e = tl.program_id(0)
        cnt = 0
        for t in range(T):
            for k in range(TOP_K):
                gid = tl.load(topk_ids_ptr + t * topk_ids_stride_t + k).to(tl.int32)
                if HAS_MAP:
                    valid_gid = (gid >= 0) & (gid < num_global_experts)
                    loc = tl.load(expert_map_ptr + gid, mask=valid_gid, other=-1).to(
                        tl.int32
                    )
                else:
                    loc = gid
                if loc == e and cnt < M_slot:
                    em = e * M_slot + cnt
                    tl.store(slot_tok_ptr + em, t)
                    tl.store(tok_slot_ptr + t * TOP_K + k, em)
                    cnt += 1
        for m in range(cnt, M_slot):
            tl.store(slot_tok_ptr + e * M_slot + m, -1)

    @triton.jit
    def _moe_gather_fp8_3d_kernel(
        x_fp8_ptr,
        x_fp8_stride_t,
        x_s_ptr,
        x_s_stride_g,
        slot_tok_ptr,
        a_fp8_ptr,
        a_s_ptr,
        M_slot,
        G,
        K,
        BLOCK: tl.constexpr,
    ):
        """Gather quantized [T, K] FP8 activations into [E, M_slot, K] & [E, G, M_slot]."""
        em = tl.program_id(0)
        g = tl.program_id(1)
        e = em // M_slot
        m = em % M_slot
        t = tl.load(slot_tok_ptr + em).to(tl.int32)
        cols = tl.arange(0, BLOCK)
        dst_q = a_fp8_ptr + em.to(tl.int64) * K + g.to(tl.int64) * BLOCK + cols
        dst_s = a_s_ptr + (e.to(tl.int64) * G + g.to(tl.int64)) * M_slot + m
        if t >= 0:
            q = tl.load(
                x_fp8_ptr
                + t.to(tl.int64) * x_fp8_stride_t
                + g.to(tl.int64) * BLOCK
                + cols
            )
            s = tl.load(x_s_ptr + g.to(tl.int64) * x_s_stride_g + t)
            tl.store(dst_q, q)
            tl.store(dst_s, s)
        else:
            z = tl.zeros((BLOCK,), dtype=a_fp8_ptr.dtype.element_ty)
            tl.store(dst_q, z)
            tl.store(dst_s, 1.0)

    @triton.jit
    def _moe_swiglu_quant_1x128_3d_kernel(
        h13_ptr,
        slot_tok_ptr,
        act_fp8_ptr,
        act_s_ptr,
        M_slot,
        G2,
        INTER,
        HAS_CLAMP: tl.constexpr,
        CLAMP_AFTER_SILU: tl.constexpr,
        CLAMP_LIM: tl.constexpr,
        USE_UE8M0: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused FP32 SwiGLU + 1x128 FP8 quant on [E, M_slot, 2*INTER] -> [E, M_slot, INTER]."""
        em = tl.program_id(0)
        g = tl.program_id(1)
        e = em // M_slot
        m = em % M_slot
        t = tl.load(slot_tok_ptr + em).to(tl.int32)
        cols = tl.arange(0, BLOCK)
        dst_q = act_fp8_ptr + em.to(tl.int64) * INTER + g.to(tl.int64) * BLOCK + cols
        dst_s = act_s_ptr + (e.to(tl.int64) * G2 + g.to(tl.int64)) * M_slot + m
        if t < 0:
            z = tl.zeros((BLOCK,), dtype=act_fp8_ptr.dtype.element_ty)
            tl.store(dst_q, z)
            tl.store(dst_s, 1.0)
            return

        row_base = em.to(tl.int64) * (2 * INTER) + g.to(tl.int64) * BLOCK
        gate = tl.load(h13_ptr + row_base + cols).to(tl.float32)
        up = tl.load(h13_ptr + row_base + INTER + cols).to(tl.float32)
        if HAS_CLAMP:
            if CLAMP_AFTER_SILU:
                gate_act = tl.minimum(gate * tl.sigmoid(gate), CLAMP_LIM)
            else:
                gate_c = tl.minimum(gate, CLAMP_LIM)
                gate_act = gate_c * tl.sigmoid(gate_c)
            up = tl.clamp(up, -CLAMP_LIM, CLAMP_LIM)
        else:
            gate_act = gate * tl.sigmoid(gate)
        # Match BF16 intermediate before FP8 quant for exact parity with reference path.
        val = (gate_act * up).to(tl.bfloat16).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(val)), 1e-10)
        scale_raw = amax * (1.0 / 448.0)
        s = tl.math.exp2(tl.ceil(tl.log2(scale_raw))) if USE_UE8M0 else scale_raw
        q = tl.clamp(val / s, -448.0, 448.0).to(act_fp8_ptr.dtype.element_ty)
        tl.store(dst_q, q)
        tl.store(dst_s, s)

    @triton.jit
    def _moe_weighted_combine_kernel(
        h2_ptr,
        tok_slot_ptr,
        topk_w_ptr,
        topk_w_stride_t,
        shared_ptr,
        shared_stride_t,
        out_ptr,
        out_stride_t,
        H,
        output_scale,
        TOP_K: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        OUT_FP32: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Deterministic FP32 weighted combine over local routed slots + optional shared expert."""
        t = tl.program_id(0)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < H
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in range(TOP_K):
            s_idx = tl.load(tok_slot_ptr + t * TOP_K + k).to(tl.int32)
            if s_idx >= 0:
                w = tl.load(topk_w_ptr + t * topk_w_stride_t + k).to(tl.float32)
                v = tl.load(
                    h2_ptr + s_idx.to(tl.int64) * H + d_offs, mask=d_mask, other=0.0
                ).to(tl.float32)
                acc += v * w
        if output_scale != 1.0:
            acc *= output_scale
        if HAS_SHARED:
            sh = tl.load(
                shared_ptr + t.to(tl.int64) * shared_stride_t + d_offs,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            if OUT_FP32:
                acc = acc + sh
            else:
                acc = acc.to(tl.bfloat16).to(tl.float32) + sh.to(tl.bfloat16).to(
                    tl.float32
                )
        if OUT_FP32:
            tl.store(out_ptr + t.to(tl.int64) * out_stride_t + d_offs, acc, mask=d_mask)
        else:
            tl.store(
                out_ptr + t.to(tl.int64) * out_stride_t + d_offs,
                acc.to(out_ptr.dtype.element_ty),
                mask=d_mask,
            )

    return (
        triton,
        _moe_route_pack_meta_kernel,
        _moe_gather_fp8_3d_kernel,
        _moe_swiglu_quant_1x128_3d_kernel,
        _moe_weighted_combine_kernel,
    )


class IluFp8BlockScaledMoEMethod(Fp8MoEMethod):
    """Native 8-bit 128x128 block-FP8 MoE using ixformer fp8_block_scaled_mm.

    Preserves the full 8-bit E4M3 weights and 128x128 float32/UE8M0 block scales
    from the checkpoint (no online FP4 requantization). Uses a zero-sync,
    CUDA-graphable 3D batched ixmm path for small/decode batches (T <= 256) and
    an exact per-expert dynamic path for large prefills.
    """

    def __init__(self, quant_config: Fp8Config, layer: RoutedExperts) -> None:
        FusedMoEMethodBase.__init__(self, layer.moe_config)
        self.quant_config = quant_config
        self.weight_block_size = quant_config.weight_block_size
        if self.weight_block_size is None or list(self.weight_block_size) != [128, 128]:
            raise ValueError(
                "IluFp8BlockScaledMoEMethod requires weight_block_size=[128, 128], "
                f"got {self.weight_block_size!r}"
            )
        if getattr(layer.moe_config, "has_bias", False):
            raise NotImplementedError(
                "IluFp8BlockScaledMoEMethod does not support expert biases"
            )
        if not getattr(layer.moe_config, "is_act_and_mul", True):
            raise NotImplementedError(
                "IluFp8BlockScaledMoEMethod requires gated act-and-mul activation"
            )
        activation = getattr(layer, "activation", None)
        if activation is None:
            activation = getattr(layer.moe_config, "activation", "silu")
        activation = getattr(activation, "value", activation)
        if activation not in ("silu", "swiglustep"):
            raise NotImplementedError(
                "IluFp8BlockScaledMoEMethod supports only silu/swiglustep, "
                f"got activation={activation!r}"
            )
        self.activation = activation
        self.block_quant = True
        self.weight_scale_name = "weight_scale_inv"
        self.moe_block_shape = list(self.weight_block_size)
        self.weight_scale_refine = None
        self.fp8_backend = None
        self.moe_kernel = None
        self.supports_pre_processed_weights = False
        logger.info_once(
            "Using native 128x128 block-FP8 MoE (IluFp8BlockScaledMoEMethod, 3D-batched CUDA-graph ready)."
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

    def _apply_batched_3d_graphable(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """Zero-sync, CUDA-graphable 3D batched block-FP8 MoE path (T <= 256)."""
        import ixformer.inference.functions as ixfops

        (
            triton,
            _moe_route_pack_meta_kernel,
            _moe_gather_fp8_3d_kernel,
            _moe_swiglu_quant_1x128_3d_kernel,
            _moe_weighted_combine_kernel,
        ) = _get_triton_kernels()

        num_tokens, hidden_size = int(x.shape[0]), int(x.shape[1])
        out_dtype = x.dtype
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        w13_s = layer.w13_weight_scale_inv
        w2_s = layer.w2_weight_scale_inv
        num_local_experts = int(w13.shape[0])
        inter_size = int(w2.shape[2])
        top_k = int(topk_ids.shape[1])
        m_slot = num_tokens
        g1 = hidden_size // 128
        g2 = inter_size // 128
        dev = x.device

        # 1. Deterministic zero-sync expert slot packing on GPU.
        slot_tok = torch.empty(
            (num_local_experts, m_slot), dtype=torch.int32, device=dev
        )
        tok_slot = torch.full((num_tokens, top_k), -1, dtype=torch.int32, device=dev)
        has_map = layer.expert_map is not None
        expert_map = layer.expert_map if has_map else slot_tok
        num_global_experts = int(layer.expert_map.numel()) if has_map else 0
        _moe_route_pack_meta_kernel[(num_local_experts,)](
            topk_ids,
            topk_ids.stride(0),
            expert_map,
            num_global_experts,
            slot_tok,
            tok_slot,
            num_tokens,
            m_slot,
            TOP_K=top_k,
            HAS_MAP=has_map,
            num_warps=1,
        )

        # 2. Quantize x once [T, K] -> gather into [E, M_slot, K] + [E, G1, M_slot].
        use_ue8m0 = _act_ue8m0_enabled()
        x_fp8, x_s = quant_act_1x128_fp8(x, use_ue8m0=use_ue8m0)
        a_fp8 = torch.empty(
            (num_local_experts, m_slot, hidden_size),
            dtype=torch.float8_e4m3fn,
            device=dev,
        )
        a_s = torch.empty(
            (num_local_experts, g1, m_slot), dtype=torch.float32, device=dev
        )
        _moe_gather_fp8_3d_kernel[(num_local_experts * m_slot, g1)](
            x_fp8,
            x_fp8.stride(0),
            x_s,
            x_s.stride(0),
            slot_tok,
            a_fp8,
            a_s,
            m_slot,
            g1,
            hidden_size,
            BLOCK=128,
            num_warps=2,
        )
        del x_fp8, x_s

        # 3. Single 3D batched w13 GEMM across all local experts.
        h13 = ixfops.fp8_block_scaled_mm(
            a_fp8, w13, a_s, w13_s, block_size=(128, 128), backend="ixmm"
        )
        del a_fp8, a_s

        # 4. Fused FP32 SwiGLU + 1x128 FP8 quant into [E, M_slot, INTER] + [E, G2, M_slot].
        clamp_limit = self._resolve_clamp_limit(layer)
        has_clamp = clamp_limit is not None
        clamp_val = float(clamp_limit) if has_clamp else 0.0
        act_fp8 = torch.empty(
            (num_local_experts, m_slot, inter_size),
            dtype=torch.float8_e4m3fn,
            device=dev,
        )
        act_s = torch.empty(
            (num_local_experts, g2, m_slot), dtype=torch.float32, device=dev
        )
        _moe_swiglu_quant_1x128_3d_kernel[(num_local_experts * m_slot, g2)](
            h13,
            slot_tok,
            act_fp8,
            act_s,
            m_slot,
            g2,
            inter_size,
            HAS_CLAMP=has_clamp,
            CLAMP_AFTER_SILU=(self.activation == "swiglustep"),
            CLAMP_LIM=clamp_val,
            USE_UE8M0=use_ue8m0,
            BLOCK=128,
            num_warps=4,
        )
        del h13

        # 5. Single 3D batched w2 GEMM across all local experts.
        h2 = ixfops.fp8_block_scaled_mm(
            act_fp8, w2, act_s, w2_s, block_size=(128, 128), backend="ixmm"
        )
        del act_fp8, act_s

        # 6. Deterministic FP32 weighted combine + optional shared expert fusion.
        fp32_out = _tp16_fp32_reduce_enabled()
        has_shared = (
            shared_experts is not None
            and isinstance(shared_experts_input, torch.Tensor)
            and shared_experts_input.shape == (num_tokens, hidden_size)
        )
        ret_dtype = torch.float32 if fp32_out else out_dtype
        out = torch.empty((num_tokens, hidden_size), dtype=ret_dtype, device=dev)
        shared_t = shared_experts_input if has_shared else out
        output_scale = float(getattr(layer, "_ilu_output_scale", 1.0))
        block_d = 256
        _moe_weighted_combine_kernel[(num_tokens, triton.cdiv(hidden_size, block_d))](
            h2,
            tok_slot,
            topk_weights,
            topk_weights.stride(0),
            shared_t,
            shared_t.stride(0),
            out,
            out.stride(0),
            hidden_size,
            output_scale,
            TOP_K=top_k,
            HAS_SHARED=has_shared,
            OUT_FP32=fp32_out,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    def _resolve_clamp_limit(self, layer: RoutedExperts) -> float | None:
        raw = getattr(layer, "swiglu_limit", None)
        if self.activation == "swiglustep":
            return swiglustep_limit(raw)
        if raw is None:
            return None
        lim = float(raw)
        if not math.isfinite(lim) or lim <= 0.0:
            raise ValueError(f"swiglu_limit must be finite and positive, got {raw!r}")
        return lim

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
                out = out + shared_experts_input.to(ret_dtype)
            return out

        w13 = layer.w13_weight
        w2 = layer.w2_weight
        w13_s = layer.w13_weight_scale_inv
        w2_s = layer.w2_weight_scale_inv
        num_local_experts = int(w13.shape[0])
        apply_weight_on_input = bool(
            getattr(layer, "apply_router_weight_on_input", False)
        )
        graph_max_tokens = max_batched_graph_tokens(num_local_experts)
        if (
            x.is_cuda
            and num_tokens <= graph_max_tokens
            and not apply_weight_on_input
            and x.dtype == torch.bfloat16
        ):
            return self._apply_batched_3d_graphable(
                layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            hint = (
                "Lower max_cudagraph_capture_size or use eager mode."
                if x.dtype == torch.bfloat16 and not apply_weight_on_input
                else "Use eager mode (enforce_eager=True or cudagraph_mode=NONE)."
            )
            raise RuntimeError(
                "IluFp8BlockScaledMoEMethod dynamic fallback cannot run inside CUDA graph "
                f"capture (num_tokens={num_tokens}, num_local_experts={num_local_experts}, "
                f"dtype={x.dtype}, apply_weight_on_input={apply_weight_on_input}; "
                f"3D graphable requires bfloat16, apply_weight_on_input=False, "
                f"T <= {graph_max_tokens}). {hint}"
            )

        top_k = int(topk_ids.shape[1])
        clamp_limit = self._resolve_clamp_limit(layer)

        gid = topk_ids.long()
        if layer.expert_map is not None:
            num_global = int(layer.expert_map.shape[0])
            if num_global == 0:
                local_ids = torch.full_like(gid, -1)
            else:
                valid_gid = (gid >= 0) & (gid < num_global)
                safe_gid = gid.clamp(0, num_global - 1)
                local_ids = torch.where(
                    valid_gid,
                    layer.expert_map[safe_gid].long(),
                    torch.full_like(gid, -1),
                )
        else:
            local_ids = gid

        flat_e = local_ids.reshape(-1)
        valid_pos = torch.nonzero(
            (flat_e >= 0) & (flat_e < num_local_experts), as_tuple=False
        ).squeeze(-1)

        acc = torch.zeros(
            (num_tokens, hidden_size), dtype=torch.float32, device=x.device
        )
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

                h13 = fp8_block_scaled_linear(
                    x_e, w13[e], w13_s[e], out_dtype=out_dtype
                )
                gate, up = h13.chunk(2, dim=-1)
                gate_f = gate.float()
                up_f = up.float()
                if clamp_limit is not None:
                    lim = float(clamp_limit)
                    if self.activation == "swiglustep":
                        gate_act = F.silu(gate_f).clamp(max=lim)
                    else:
                        gate_act = F.silu(gate_f.clamp(max=lim))
                    up_f = up_f.clamp(min=-lim, max=lim)
                else:
                    gate_act = F.silu(gate_f)
                act = (gate_act * up_f).to(out_dtype)
                h2_val = fp8_block_scaled_linear(
                    act, w2[e], w2_s[e], out_dtype=out_dtype
                ).float()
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
