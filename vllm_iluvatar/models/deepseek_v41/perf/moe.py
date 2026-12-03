"""CQ V4.1 decode routing over the model's existing DP/EP groups."""

from functools import lru_cache

import dsv41_kernels as kernels
import torch
import torch.nn.functional as F
from dsv41_kernels.owner import ROWS as OWNER_ROWS
from vllm import envs
from vllm.distributed import get_dp_group, get_tp_group
from vllm.forward_context import get_forward_context

from vllm_iluvatar.model_executor.layers.fused_moe.runner.ilu_moe_runner import (
    GATHER_BEFORE_GATE_DEFAULT,
    IluMoERunner,
    ZeroExpertRouter,
    _unpack,
)

from .routed_experts import CQOnlineW4A8, CQRoutedExperts, draft_ops
from .shared_expert import CQSharedMLP, SharedW2Input


@lru_cache
def _gate_workspace(top_k, device, stream_id):
    # Each stream consumes the counters in launch order. Kernels reset them.
    if top_k == 6:
        return kernels.make_mega_gate_workspace(512, device)
    return (
        torch.empty(8 * 256 * 128, dtype=torch.float32, device=device),
        torch.zeros(16, dtype=torch.int32, device=device),
    )


def _use_compact_packet(top_k, dp_metadata):
    if dp_metadata is None or not dp_metadata.all_ranks_decode_only:
        return False
    # Every participant must select the same wire format before AllGather.
    limit = 256 if top_k == 3 else 512
    return int(dp_metadata.num_tokens_across_dp_cpu.max()) <= limit


@lru_cache
def _shared_activation_scratch(device, stream_id):
    return torch.empty((256, 2304), dtype=torch.float32, device=device)


class CQMoERunner(IluMoERunner):
    # The CQ runner owns the local INT8 gather plus BF16 reduce-scatter.
    _ilu_fused_ep_combine = False
    routed_experts_cls = CQRoutedExperts
    shared_mlp_cls = CQSharedMLP
    owner_mailbox = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        *,
        return_uncombined_outputs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not return_uncombined_outputs or not isinstance(hidden_states, tuple):
            return super().forward(hidden_states, router_logits, input_ids)
        assert len(hidden_states) == 3, (
            "Expected hidden_states tuple of "
            "(quantized_output, output_scales, fp_output)"
        )
        shared_experts_input = (
            *hidden_states[:2],
            hidden_states[-1].dtype,
        )
        hidden_states = hidden_states[-1]
        hidden_states, _ = self.apply_routed_input_transform(hidden_states)
        # Pass None so community _maybe_pad_hidden_states skips
        # .shape[-1] on the tuple; safe because routed_output_transform
        # is None on Iluvatar.
        hidden_states, og_pre, og_post = self._maybe_pad_hidden_states(
            None, hidden_states
        )

        result = self._forward_entry(
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids,
            self._encode_layer_name(),
            (
                self.moe_config.hidden_dim_unpadded
                if self._quant_method.has_unpadded_output
                else 0
            ),
        )

        shared_output, fused_output = _unpack(result)

        if og_pre is not None:
            fused_output = fused_output[..., :og_pre]

        shared_output = self._maybe_reduce_shared_expert_output(shared_output)

        shared_output, fused_output = self._maybe_apply_routed_scale_to_output(
            shared_output, fused_output
        )

        fused_output = self.apply_routed_output_transform(fused_output)

        if (
            shared_output is not None
            and self.moe_config.tp_size == 1
            and get_tp_group().world_size == 1
            and not self.moe_config.is_sequence_parallel
            and not isinstance(self.router, ZeroExpertRouter)
            and shared_output.shape == fused_output.shape
            and fused_output.ndim == 2
            and og_post in (None, fused_output.shape[-1])
            and shared_output.dtype == fused_output.dtype == torch.bfloat16
            and shared_output.is_contiguous()
            and fused_output.is_contiguous()
        ):
            # Both transforms have run and no final reduction or slicing remains.
            return shared_output, fused_output
        if shared_output is not None:
            result = shared_output + fused_output
        else:
            result = fused_output

        result = self._maybe_reduce_final_output(result, og_post)
        return self._maybe_add_zero_expert_output(result)

    def _supports_packed_int8_dispatch(self) -> bool:
        return (
            getattr(self._quant_method, "supports_packed_int8_input", False) is True
            and self.gate is not None
            and getattr(self.gate, "out_dtype", None) == torch.float32
            and self.moe_config.moe_parallel_config.use_ep
            and self.moe_config.pcp_size == 1
            and self.moe_config.tp_size == 1
            # Expert TP is always one under EP; also exclude attention TP.
            and self.moe_config.ep_size == self.moe_config.dp_size
            and not self.moe_config.is_sequence_parallel
            and not self._ilu_elastic_ep
            and not self._fse_fuse_gate
            and not getattr(self.gate, "gather_before_gate", GATHER_BEFORE_GATE_DEFAULT)
            and self.routed_input_transform is None
            and self.routed_experts.custom_routing_function is None
            and self.do_naive_dispatch_combine
        )

    def _can_pack_int8_dispatch(self):
        return self._supports_packed_int8_dispatch()

    def _compact_gate_supported(self):
        router = self.router
        experts = {3: 128, 6: 384}.get(router.top_k)
        return (
            self._can_pack_int8_dispatch()
            and experts is not None
            and self.gate.weight.shape == (experts, 5120)
            and self.gate.weight.dtype == torch.bfloat16
            and router.scoring_func == "sqrtsoftplus"
            and router.renormalize
            and router.e_score_correction_bias is not None
            and (router.top_k == 6 or getattr(router, "bias_vl", None) is None)
            and router._hash_indices_table is None
            and not router.num_fused_shared_experts
            and router.capture_fn is None
            and not self.moe_config.moe_parallel_config.enable_eplb
            and not self._kernel_handles_own_dispatch
            and not self._quant_method.is_monolithic
            and self._shared_experts is not None
            and self._shared_can_reuse_routed_quant()
            and self.moe_config.moe_parallel_config.all2all_backend
            in ("allgather_reducescatter", "ag-rs", "ag_rs")
        )

    def _local_packet(self, x, q, scale, padding, input_ids):
        rows = x.shape[0]
        top_k = self.router.top_k
        scratch, counters = _gate_workspace(
            top_k, x.device, torch.cuda.current_stream(x.device).cuda_stream
        )
        bias = self.router.e_score_correction_bias
        factor = self.router.routed_scaling_factor
        if top_k == 6:
            return kernels.mega_gate_packet(
                x,
                self.gate.weight,
                bias,
                q,
                scale,
                scratch,
                counters,
                factor,
                padding,
                input_ids,
                getattr(self.router, "bias_vl", None),
                getattr(self.router, "image_sentinel_lo", 0),
            )
        weights = x.new_empty((rows, 3), dtype=torch.float32)
        ids = x.new_empty((rows, 3), dtype=torch.int32)
        if rows:
            draft_ops().mega_gate_128(
                x,
                self.gate.weight,
                bias,
                scratch[: 8 * rows * 128],
                counters,
                weights,
                ids,
                None,
                factor,
            )
        # The wire format has six routes in every row. Inactive routes carry
        # zero weight and an invalid expert. The draft GEMM consumes three.
        return kernels.pack_moe_packet(
            q,
            scale,
            F.pad(weights, (0, 3)),
            F.pad(ids, (0, 3), value=-1),
            padding,
            input_ids,
        )

    def _forward_impl(
        self, hidden_states, router_logits, shared_experts_input, input_ids=None
    ):
        ctx = get_forward_context()
        if not (
            _use_compact_packet(self.router.top_k, ctx.dp_metadata)
            and self._compact_gate_supported()
        ):
            return super()._forward_impl(
                hidden_states, router_logits, shared_experts_input, input_ids
            )
        self.routed_experts._ensure_moe_quant_config_init()
        x = hidden_states.contiguous()
        q, scale, dtype = self._prepare_routed_input(x, shared_experts_input)
        ids = None if input_ids is None else input_ids.reshape(-1).contiguous()
        padding = ctx.is_padding if envs.VLLM_MOE_SKIP_PADDING else None
        if padding is not None:
            padding = padding[: x.shape[0]].contiguous()
        with self._sequence_parallel_context():
            group = get_dp_group()
            sizes = ctx.dp_metadata.get_chunk_sizes_across_dp_rank()
            if (
                len(sizes) != group.world_size
                or sizes[group.rank_in_group] != x.shape[0]
            ):
                raise ValueError(
                    "V4.1 CQ packet rows do not match DP contribution sizes"
                )
            shared_input = (q.contiguous(), scale.contiguous(), dtype)
            joint = self._joint_gate_shared(x, shared_input, padding, ids)
            if joint is None:
                packet = self._local_packet(
                    x, shared_input[0], shared_input[1], padding, ids
                )
                joint_w2 = None
            else:
                packet, joint_w2 = joint
                shared_input = joint_w2
            try:
                from dsv41_kernels import ep_p2p

                layer = self.routed_experts
                saved_hist = getattr(layer, "_eplb_hist", None)
                suppress_hist = isinstance(saved_hist, torch.Tensor) and (
                    (
                        not (isinstance(packet, torch.Tensor) and packet.is_cuda)
                        and not torch.cuda.is_initialized()
                    )
                    or not torch.cuda.is_current_stream_capturing()
                )
                if suppress_hist:
                    layer._eplb_hist = None
                try:
                    p2p_out = ep_p2p.try_run_ep_p2p_moe(
                        self,
                        packet,
                        joint_w2,
                        (q.contiguous(), scale.contiguous(), dtype),
                        self._shared_experts is not None,
                        sizes,
                    )
                finally:
                    if suppress_hist:
                        layer._eplb_hist = saved_hist
                if p2p_out is not None:
                    # P2P returns routed rows already combined for this rank.
                    return p2p_out
            except ImportError:
                pass
            overlap_w2 = self._ag_shared_overlap_enabled or (
                joint is not None
                and len(sizes) >= 2
                and x.shape[0] > 0
                and all(n == x.shape[0] for n in sizes)
            )
            if (
                overlap_w2
                and isinstance(shared_input, SharedW2Input)
                and self.router.top_k == 6
                and 17 <= x.shape[0] <= 96
            ):
                shared_input = SharedW2Input(
                    shared_input.values, shared_input.scales, shared_input.dtype, True
                )
            stream = self._shared_experts.begin_dispatch(
                shared_input, overlap=overlap_w2
            )
            gathered = group.all_gatherv(packet, dim=0, sizes=sizes)
            shared = self._shared_experts.end_dispatch(stream)
            top_k = self.router.top_k
            if isinstance(self._quant_method, CQOnlineW4A8):
                if (
                    self.owner_mailbox is not None
                    and top_k == 6
                    and dtype == torch.bfloat16
                    and x.shape[0] in OWNER_ROWS
                    and all(n == x.shape[0] for n in sizes)
                    and self.routed_experts.swiglu_limit == 10
                    and self.routed_experts.activation.value in ("silu", "swiglu")
                    and torch.cuda.is_current_stream_capturing()
                ):
                    routed = self._quant_method.apply_owner(
                        self.routed_experts,
                        gathered,
                        self.owner_mailbox,
                        self.owner_bank,
                    )
                    if self.owner_last_layer:
                        self.owner_mailbox.check_errors(x.shape[0])
                    return shared, routed
                footer = gathered[:, 5124:5172].view(torch.float32)
                weights = footer[:, :top_k]
                expert_ids = footer[:, 6 : 6 + top_k].view(torch.int32)
            else:
                weights, expert_ids = kernels.unpack_moe_packet(gathered)
                weights = weights[:, :top_k].contiguous()
                expert_ids = expert_ids[:, :top_k].contiguous()
            routed = self.routed_experts.forward_modular(
                x=(gathered, 5120, dtype),
                topk_weights=weights,
                topk_ids=expert_ids,
                shared_experts=None,
                shared_experts_input=None,
            )
            return self._maybe_combine(shared, routed)

    def _joint_gate_shared(self, x, shared_input, padding, ids):
        rows = x.shape[0]
        top_k = self.router.top_k
        full_target = top_k == 6 and rows in getattr(
            kernels, "FULL_TARGET_GATE_SHARED_ROWS", ()
        )
        if (
            top_k not in (3, 6)
            or self._ag_shared_overlap_enabled
            or not (full_target or 0 < rows <= (32 if top_k == 6 else 256))
            or x.dtype != torch.bfloat16
            or x.shape != (rows, 5120)
            or x.data_ptr() % 16
        ):
            return None
        layer = self._shared_experts._layer
        if not isinstance(layer, CQSharedMLP):
            return None
        inputs = (
            layer._shared_w13_inputs(shared_input, max_rows=rows)
            if full_target or top_k == 3
            else layer._shared_w13_inputs(shared_input)
        )
        if inputs is None:
            return None
        q, scale, w13, channels = inputs
        gate, bias = self.gate.weight, self.router.e_score_correction_bias
        if (
            gate.device != x.device
            or not gate.is_contiguous()
            or gate.data_ptr() % 16
            or bias.device != x.device
            or bias.dtype != torch.float32
            or bias.shape != ((384,) if top_k == 6 else (128,))
            or not bias.is_contiguous()
            or (
                padding is not None
                and (
                    padding.shape != (rows,)
                    or padding.device != x.device
                    or padding.dtype != torch.bool
                )
            )
            or (
                ids is not None
                and (
                    ids.shape != (rows,)
                    or ids.device != x.device
                    or ids.dtype not in (torch.int32, torch.int64)
                )
            )
        ):
            return None
        stream_id = torch.cuda.current_stream(x.device).cuda_stream
        scratch, counters = _gate_workspace(top_k, x.device, stream_id)
        act = _shared_activation_scratch(x.device, stream_id)
        if top_k == 6:
            vision_bias = getattr(self.router, "bias_vl", None)
            if channels.data_ptr() % 16 or (vision_bias is not None and ids is None):
                return None
            packet, values, scales = kernels.gate_shared_nn_packet(
                x,
                gate,
                bias,
                q,
                scale,
                w13,
                channels,
                scratch,
                act[:rows],
                self.router.routed_scaling_factor,
                padding,
                ids,
                vision_bias,
                getattr(self.router, "image_sentinel_lo", 0),
            )
            return packet, SharedW2Input(values, scales, torch.bfloat16)
        packet = q.new_empty((rows, 5184))
        values = q.new_empty((rows, 2304))
        scales = scale.new_empty(rows)
        draft_ops().gate_shared_packet_128(
            x,
            None,
            None,
            q,
            scale.view(-1),
            gate,
            w13,
            channels.view(-1),
            bias,
            padding,
            ids,
            scratch,
            act[:rows],
            counters,
            packet,
            values,
            scales,
            1e-20,
            self.router.routed_scaling_factor,
            -1,
        )
        return packet, SharedW2Input(values, scales, torch.bfloat16)
