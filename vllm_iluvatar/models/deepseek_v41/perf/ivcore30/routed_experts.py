# SPDX-License-Identifier: Apache-2.0
"""CQ W4A8 routed experts for the V4.1 target and DSpark draft."""

import inspect

import torch
from dsv41_kernels.ivcore30 import ep_comm, routed_expert
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
    _get_ilu_output_scale,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.mxfp4_to_w4a8_nn import (
    IluMxfp4ToW4A8NNMoEMethod,
)

from . import online_eplb, settings

logger = init_logger(__name__)


def _op_supports_call(op, call_arity: int) -> bool:
    default = getattr(op, "default", op)
    schema = getattr(default, "_schema", None)
    if schema is not None:
        args = getattr(schema, "arguments", None)
        if args is None or len(args) < call_arity:
            return False
        for arg in args[call_arity:]:
            has_default = getattr(arg, "has_default_value", None)
            if callable(has_default):
                if not has_default():
                    return False
            elif not getattr(arg, "has_default", False):
                return False
        return True
    try:
        sig = inspect.signature(op)
    except (TypeError, ValueError):
        return True
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    pos = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(pos) < call_arity:
        return False
    return all(p.default is not inspect.Parameter.empty for p in pos[call_arity:])


def _prepare_eplb_packet(
    packet: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    tokens = packet.size(0)
    packet_ptr = packet.data_ptr()
    embedded = (
        packet.is_contiguous()
        and (
            tokens == 1
            or (ids.stride(0) == 5184 // 4 and weights.stride(0) == 5184 // 4)
        )
        and ids.stride(1) == 1
        and weights.stride(1) == 1
        and weights.data_ptr() == packet_ptr + 5124
        and ids.data_ptr() == packet_ptr + 5148
    )
    if embedded and packet_ptr % 64 == 0 and packet.stride() == (5184, 1):
        return packet
    # Normalize stride to (5184, 1) and 64B alignment so all EP ranks stay on the
    # same EPLB ownership path regardless of local view layout or T==1 strides.
    packet_in = torch.empty((tokens, 5184), dtype=packet.dtype, device=packet.device)
    packet_in.copy_(packet)
    if not embedded:
        w_end = 5124 + 4 * top_k
        i_end = 5148 + 4 * top_k
        packet_in[:, 5124:w_end].view(torch.float32).copy_(weights[:, :top_k])
        packet_in[:, 5148:i_end].view(torch.int32).copy_(ids[:, :top_k])
        if top_k < 6:
            packet_in[:, w_end:5148].zero_()
            packet_in[:, i_end:5172].view(torch.int32).fill_(-1)
    return packet_in


def _prepare_draft_eplb(packet_in, meta, hist, eplb_slots: int, rows: int):
    op = ep_comm.prepare_moe_eplb
    if _op_supports_call(op, 6):
        return op(packet_in, meta, hist, eplb_slots, None, 3)
    # Legacy prepare_moe_eplb scans all 6 route lanes; explicitly invalidate unused
    # lanes 3..5 on a copy even when packet_in arrived with embedded routes.
    safe_pkt = torch.empty(
        (packet_in.size(0), 5184), dtype=packet_in.dtype, device=packet_in.device
    )
    safe_pkt.copy_(packet_in)
    safe_pkt[:, 5136:5148].zero_()
    safe_pkt[:, 5160:5172].view(torch.int32).fill_(-1)
    expanded, scales, layout, offsets, mapping, packed_w, valid = op(
        safe_pkt, meta, hist, eplb_slots
    )
    return (
        expanded[:rows],
        scales[:rows],
        layout,
        offsets,
        mapping[:rows],
        packed_w[:rows],
        valid,
    )


def _eplb_hist_for_call(packet: torch.Tensor, hist):
    """Record histogram hits only during FULL CUDA graph capture so histogram
    totals stay aligned with on_eplb_replay() step accounting."""
    if hist is None:
        return None
    if not packet.is_cuda and not torch.cuda.is_initialized():
        return None
    return hist if torch.cuda.is_current_stream_capturing() else None


def _call_grouped_16(op, *args, global_experts: int) -> None:
    if _op_supports_call(op, 10):
        op(*args, global_experts)
    else:
        op(*args)


def _nn_weight(panels):
    """Restore the canonical NN INT4 operand for a call that the panel GEMM cannot serve."""
    return routed_expert.unpack_moe_panels(panels)


class CQOnlineW4A8(IluMxfp4ToW4A8NNMoEMethod):
    @torch.no_grad()
    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        n = layer.local_num_experts
        if (layer.top_k, layer.global_num_experts, n) not in (
            (6, 384, 48),
            (6, 384, 24),
            (3, 128, 16),
            (3, 128, 8),
        ):
            raise ValueError("V4.1 CQ requires linear EP8 or EP16 expert shards")
        weight1, weight2 = layer.w13_weight, layer.w2_weight
        for weight, scale, width in (
            (weight1, layer.w13_weight_scale, 4608),
            (weight2, layer.w2_weight_scale, 5120),
        ):
            if (
                weight.requires_grad
                or not weight.is_contiguous()
                or not weight.is_cuda
                or scale.device != weight.device
                or scale.dtype != torch.float32
                or scale.numel() != n * width
                or not scale.is_contiguous()
            ):
                raise ValueError(
                    "V4.1 CQ requires device NN weights and per-channel FP32 scales"
                )
        panels1 = routed_expert.pack_moe_w13_panels(weight1, allow_any_experts=True)
        panels2 = routed_expert.pack_moe_w2(weight2, allow_any_experts=True)
        # Preserve registered Parameter identities; keep one storage per operand.
        weight1.data = panels1
        weight2.data = panels2
        del panels1, panels2
        layer.w13_weight_scale.data.copy_(
            routed_expert.swizzle_n32(layer.w13_weight_scale.detach())
        )
        layer.w2_weight_scale.data.copy_(
            routed_expert.swizzle_n32(layer.w2_weight_scale.detach())
        )
        start = layer.moe_config.ep_rank * n
        if (layer.top_k == 6 and layer.global_num_experts == 384 and n in (24, 48)) or (
            layer.top_k == 3 and layer.global_num_experts == 128 and n in (8, 16)
        ):
            if layer.top_k == 6:
                # Slot 63 marks a non-local expert. A replication count of one
                # preserves the checkpoint's fixed, contiguous expert placement.
                slots = torch.full((384,), 63, device=weight1.device, dtype=torch.int32)
                slots[start : start + n] = torch.arange(n, device=slots.device)
                layer.register_buffer(
                    "_cq_ep16_slots", slots | (1 << 10), persistent=False
                )
            from vllm.config import get_current_vllm_config

            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
                cq_online_eplb_eligible,
            )

            try:
                cur_cfg = get_current_vllm_config()
            except AssertionError:
                cur_cfg = None
            if cq_online_eplb_eligible(cur_cfg):
                online_eplb.register_layer(layer)
        logger.info(
            "V4.1 CQ W4A8 panels ready: layer=%s ep_rank=%d experts=[%d,%d) converted=%d w13=%s w2=%s",
            layer.layer_name,
            layer.moe_config.ep_rank,
            start,
            start + n,
            len(self._converted),
            tuple(weight1.shape),
            tuple(weight2.shape),
        )

    def _group_gemm(
        self,
        gemm_info,
        act,
        a_scale,
        weight,
        w_scales,
        group_layout,
        rows,
        dtype,
        output=None,
    ):
        if weight.ndim == 4:
            if (
                dtype == torch.bfloat16
                and output is None
                and rows <= (2**31 - 1) // (2 * gemm_info.get_pad_n())
                and act.is_contiguous()
                and a_scale.is_contiguous()
                and group_layout.is_contiguous()
                and act.data_ptr() % 64 == 0
                and group_layout.data_ptr() % 8 == 0
            ):
                gemm = (
                    routed_expert.moe_grouped_w13
                    if gemm_info is self.gemm1_info
                    else routed_expert.moe_grouped_w2
                )
                return gemm(
                    act,
                    a_scale.view(-1),
                    group_layout,
                    weight,
                    w_scales.view(weight.shape[0], -1),
                )
            weight = _nn_weight(weight)
            w_scales = routed_expert.unswizzle_n32(w_scales)
        return super()._group_gemm(
            gemm_info, act, a_scale, weight, w_scales, group_layout, rows, dtype, output
        )

    def _apply_group_gemm(self, layer, x, topk_weights, topk_ids, shared_experts_input):
        packet, offset, dtype = self._unpack_input(x)
        tokens = packet.shape[0]
        has_eplb = getattr(layer, "_eplb_meta", None) is not None
        if not (
            type(offset) is int
            and offset == 5120
            and dtype == torch.bfloat16
            and packet.size(1) == 5184
            and 0 < tokens <= 8192
            and (has_eplb or packet.data_ptr() % 16 == 0)
            and layer.swiglu_limit == 10
            and layer.activation.value in ("silu", "swiglu")
            and shared_experts_input is None
            and topk_ids.dtype == torch.int32
            and topk_weights.dtype == torch.float32
            and topk_ids.shape == topk_weights.shape == (tokens, layer.top_k)
            and topk_ids.device == topk_weights.device == packet.device
        ):
            return super()._apply_group_gemm(
                layer,
                x,
                topk_weights.contiguous(),
                topk_ids.contiguous(),
                shared_experts_input,
            )

        n = layer.local_num_experts
        start = layer.moe_config.ep_rank * n
        if layer.top_k == 3:
            return self._draft_packet(layer, packet, topk_weights, topk_ids, start)
        prep_eplb = getattr(ep_comm, "prepare_moe_eplb", None)
        if has_eplb:
            packet_in = _prepare_eplb_packet(packet, topk_weights, topk_ids, 6)
            eplb_slots = int(layer._eplb_w13.shape[0])
            eplb_hist = _eplb_hist_for_call(packet_in, layer._eplb_hist)
            prepared = prep_eplb(packet_in, layer._eplb_meta, eplb_hist, eplb_slots)
            w13_w, w13_s = layer._eplb_w13, layer._eplb_s13
            w2_w, w2_s = layer._eplb_w2, layer._eplb_s2
        elif (
            n == 24
            and prep_eplb is not None
            and _op_supports_call(prep_eplb, 4)
            and packet.is_contiguous()
            and packet.data_ptr() % 64 == 0
            and topk_ids.stride() == topk_weights.stride() == (1296, 1)
            and topk_weights.data_ptr() == packet.data_ptr() + 5124
            and topk_ids.data_ptr() == packet.data_ptr() + 5148
        ):
            prepared = prep_eplb(packet, layer._cq_ep16_slots, None, n)
            w13_w, w13_s = layer.w13_weight, layer.w13_weight_scale
            w2_w, w2_s = layer.w2_weight, layer.w2_weight_scale
        else:
            prepared = routed_expert.prepare_moe(
                packet, topk_ids, topk_weights, start, n
            )
            w13_w, w13_s = layer.w13_weight, layer.w13_weight_scale
            w2_w, w2_s = layer.w2_weight, layer.w2_weight_scale
        act, scale, layout, offsets, mapping, weights, valid = prepared
        if (
            layer.top_k == 6
            and torch.cuda.is_current_stream_capturing()
            and settings.VLLM_ILU_DSV41_EP_SWAP is not False
        ):
            from vllm.distributed import get_dp_group

            if getattr(get_dp_group(), "_cq_swap", None) is not None:
                layer._cq_swap_layout = layout
        projected = self._group_gemm(
            self.gemm1_info,
            act,
            scale,
            w13_w,
            w13_s,
            layout,
            act.size(0),
            dtype,
        )
        act, scale = routed_expert.routed_swiglu_quant(projected, valid)
        out = self._group_gemm(
            self.gemm2_info,
            act,
            scale,
            w2_w,
            w2_s,
            layout,
            act.size(0),
            dtype,
        )
        return routed_expert.ep8_weighted_bf16(
            out, offsets, mapping, weights, _get_ilu_output_scale(layer)
        )

    def _draft_packet(self, layer, packet, weights, ids, start):
        tokens = packet.size(0)
        rows = tokens * 3
        n = layer.local_num_experts
        use_eplb = (
            getattr(layer, "_eplb_meta", None) is not None
            and getattr(ep_comm, "prepare_moe_eplb", None) is not None
        )
        if use_eplb:
            packet_in = _prepare_eplb_packet(packet, weights, ids, 3)
            eplb_slots = int(layer._eplb_w13.shape[0])
            eplb_hist = _eplb_hist_for_call(packet_in, layer._eplb_hist)
            expanded, scales, layout, offsets, mapping, packed_weights, valid = (
                _prepare_draft_eplb(
                    packet_in, layer._eplb_meta, eplb_hist, eplb_slots, rows
                )
            )
            w13_w, w13_s = layer._eplb_w13, layer._eplb_s13
            w2_w, w2_s = layer._eplb_w2, layer._eplb_s2
            slots = eplb_slots
        else:
            expanded = packet.new_empty((rows, 5120))
            scales = weights.new_empty(rows)
            layout = ids.new_empty((n, 2))
            offsets, mapping = ids.new_empty(tokens + 1), ids.new_empty(rows)
            packed_weights, valid = weights.new_empty(rows), ids.new_empty(1)
            header = (
                packet.is_contiguous()
                and packet.stride() == (5184, 1)
                and packet.data_ptr() % 64 == 0
                and (
                    tokens == 1
                    or (ids.stride(0) == 5184 // 4 and weights.stride(0) == 5184 // 4)
                )
                and ids.stride(1) == 1
                and weights.stride(1) == 1
                and weights.data_ptr() == packet.data_ptr() + 5124
                and ids.data_ptr() == packet.data_ptr() + 5148
            )
            routed_expert.draft_moe_prepare_16_top3(
                None if header else ids.contiguous(),
                None if header else weights.contiguous(),
                packet,
                expanded,
                scales,
                layout,
                offsets,
                mapping,
                packed_weights,
                valid,
                None,
                tokens,
                5184,
                start,
                n,
                header,
            )
            w13_w, w13_s = layer.w13_weight, layer.w13_weight_scale
            w2_w, w2_s = layer.w2_weight, layer.w2_weight_scale
            slots = n
            if (
                torch.cuda.is_current_stream_capturing()
                and settings.VLLM_ILU_DSV41_EP_SWAP is not False
            ):
                from vllm.distributed import get_dp_group

                if getattr(get_dp_group(), "_cq_swap", None) is not None:
                    layer._cq_swap_layout = layout
        global_exp = int(getattr(layer, "global_num_experts", 128))
        w13 = packet.new_empty((rows, 4608), dtype=torch.bfloat16)
        _call_grouped_16(
            routed_expert.draft_grouped_w13_16,
            expanded,
            scales,
            w13_w,
            w13_s.view(slots, 4608),
            layout,
            w13,
            rows,
            True,
            -1,
            global_experts=global_exp,
        )
        intermediate = packet.new_empty((rows, 2304))
        row_scales = weights.new_empty(rows)
        routed_expert.draft_routed_swiglu_2304(
            w13, valid, intermediate, row_scales, rows, -1
        )
        w2 = w13.new_empty((rows, 5120))
        _call_grouped_16(
            routed_expert.draft_grouped_w2_16,
            intermediate,
            row_scales,
            w2_w,
            w2_s.view(slots, 5120),
            layout,
            w2,
            rows,
            True,
            -1,
            global_experts=global_exp,
        )
        out = w13.new_empty((tokens, 5120))
        routed_expert.draft_weighted_reduce_bf16(
            w2,
            offsets,
            mapping,
            packed_weights,
            None,
            out,
            tokens,
            _get_ilu_output_scale(layer),
        )
        return out


class CQRoutedExperts(RoutedExperts):
    def _get_quant_method(self, prefix, quant_config, moe_config):
        # Resolve and validate the configured loader before allocating weights.
        base = super()._get_quant_method(prefix, quant_config, moe_config)
        if type(base) is not IluMxfp4ToW4A8NNMoEMethod:
            raise ValueError(
                "V4.1 CQ routed experts require MXFP4 to W4A8 NN conversion"
            )
        return CQOnlineW4A8(
            self,
            runtime_context=base._runtime_context,
            max_pending_shards=base.max_pending_shards,
        )
