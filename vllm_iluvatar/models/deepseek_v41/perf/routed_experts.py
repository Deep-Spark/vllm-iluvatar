# SPDX-License-Identifier: Apache-2.0
"""CQ W4A8 routed experts for the V4.1 target and DSpark draft."""

import dsv41_kernels as kernels
import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts

from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
    _get_ilu_output_scale,
)
from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.moe.mxfp4_to_w4a8_nn import (
    IluMxfp4ToW4A8NNMoEMethod,
)

logger = init_logger(__name__)


def draft_ops():
    return torch.ops.dsv41_draft_opt


def _nn_weight(panels):
    """Restore the canonical NN INT4 operand for a call that the panel GEMM cannot serve."""
    return kernels.unpack_moe_panels(panels)


class CQOnlineW4A8(IluMxfp4ToW4A8NNMoEMethod):
    def apply_owner(self, layer, packet, mailbox, bank):
        if self._runtime_context is not None:
            self._runtime_context.assert_validation_complete()
        return mailbox.routed(
            packet,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            _get_ilu_output_scale(layer),
            bank,
        )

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
        panels1 = kernels.pack_moe_w13_panels(weight1, allow_any_experts=True)
        panels2 = kernels.pack_moe_w2(weight2, allow_any_experts=True)
        # Preserve registered Parameter identities; keep one storage per operand.
        weight1.data = panels1
        weight2.data = panels2
        layer.w13_weight_scale.data.copy_(
            kernels.swizzle_n32(layer.w13_weight_scale.detach())
        )
        layer.w2_weight_scale.data.copy_(
            kernels.swizzle_n32(layer.w2_weight_scale.detach())
        )
        start = layer.moe_config.ep_rank * n
        if layer.top_k == 6 and n == 24:
            # Slot 63 marks a non-local expert. A replication count of one
            # preserves the checkpoint's fixed, contiguous expert placement.
            slots = torch.full((384,), 63, device=weight1.device, dtype=torch.int32)
            slots[start : start + n] = torch.arange(n, device=slots.device)
            layer.register_buffer("_cq_ep16_slots", slots | (1 << 10), persistent=False)
            try:
                from dsv41_kernels import online_eplb

                online_eplb.register_layer(layer)
            except ImportError:
                pass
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
                    kernels.moe_grouped_w13
                    if gemm_info is self.gemm1_info
                    else kernels.moe_grouped_w2
                )
                return gemm(
                    act,
                    a_scale.view(-1),
                    group_layout,
                    weight,
                    w_scales.view(weight.shape[0], -1),
                )
            weight = _nn_weight(weight)
            w_scales = kernels.unswizzle_n32(w_scales)
        return super()._group_gemm(
            gemm_info, act, a_scale, weight, w_scales, group_layout, rows, dtype, output
        )

    def _apply_group_gemm(self, layer, x, topk_weights, topk_ids, shared_experts_input):
        packet, offset, dtype = self._unpack_input(x)
        tokens = packet.shape[0]
        if not (
            type(offset) is int
            and offset == 5120
            and dtype == torch.bfloat16
            and packet.size(1) == 5184
            and 0 < tokens <= 8192
            and packet.data_ptr() % 16 == 0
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
        if (
            n == 24
            and packet.is_contiguous()
            and packet.data_ptr() % 64 == 0
            and topk_ids.stride() == topk_weights.stride() == (1296, 1)
            and topk_weights.data_ptr() == packet.data_ptr() + 5124
            and topk_ids.data_ptr() == packet.data_ptr() + 5148
        ):
            if getattr(layer, "_eplb_meta", None) is not None:
                prepared = torch.ops.dsv41_ep_p2p.prepare_moe_eplb(
                    packet, layer._eplb_meta, layer._eplb_hist, 32
                )
                w13_w, w13_s = layer._eplb_w13, layer._eplb_s13
                w2_w, w2_s = layer._eplb_w2, layer._eplb_s2
            else:
                prepared = torch.ops.dsv41_ep_p2p.prepare_moe_eplb(
                    packet, layer._cq_ep16_slots, None, n
                )
                w13_w, w13_s = layer.w13_weight, layer.w13_weight_scale
                w2_w, w2_s = layer.w2_weight, layer.w2_weight_scale
        else:
            prepared = kernels.prepare_moe(packet, topk_ids, topk_weights, start, n)
            w13_w, w13_s = layer.w13_weight, layer.w13_weight_scale
            w2_w, w2_s = layer.w2_weight, layer.w2_weight_scale
        act, scale, layout, offsets, mapping, weights, valid = prepared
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
        act, scale = kernels.routed_swiglu_quant(projected, valid)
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
        return kernels.ep8_weighted_bf16(
            out, offsets, mapping, weights, _get_ilu_output_scale(layer)
        )

    def _draft_packet(self, layer, packet, weights, ids, start):
        ops = draft_ops()
        tokens = packet.size(0)
        rows = tokens * 3
        n = layer.local_num_experts
        expanded = packet.new_empty((rows, 5120))
        scales = weights.new_empty(rows)
        layout = ids.new_empty((n, 2))
        offsets, mapping = ids.new_empty(tokens + 1), ids.new_empty(rows)
        packed_weights, valid = weights.new_empty(rows), ids.new_empty(1)
        header = (
            ids.stride() == weights.stride() == (5184 // 4, 1)
            and weights.data_ptr() == packet.data_ptr() + 5124
            and ids.data_ptr() == packet.data_ptr() + 5148
        )
        ops.moe_prepare_16_top3(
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
            ids.new_empty(tokens * 6) if header else None,
            tokens,
            5184,
            start,
            n,
            header,
        )
        w13 = packet.new_empty((rows, 4608), dtype=torch.bfloat16)
        ops.grouped_w13_16(
            expanded,
            scales,
            layer.w13_weight,
            layer.w13_weight_scale.view(n, 4608),
            layout,
            w13,
            rows,
            True,
            -1,
        )
        intermediate = packet.new_empty((rows, 2304))
        row_scales = weights.new_empty(rows)
        ops.routed_swiglu_2304(w13, valid, intermediate, row_scales, rows, -1)
        w2 = w13.new_empty((rows, 5120))
        ops.grouped_w2_16(
            intermediate,
            row_scales,
            layer.w2_weight,
            layer.w2_weight_scale.view(n, 5120),
            layout,
            w2,
            rows,
            True,
            -1,
        )
        out = w13.new_empty((tokens, 5120))
        ops.weighted_reduce_bf16(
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
