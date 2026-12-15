# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 decode dispatch with one packed FP8 AllGather."""

from functools import cache

import ixformer.distributed as ixfd
import ixformer.inference.functions as ops
import torch
import triton
import triton.language as tl
from vllm import envs
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs

logger = init_logger(__name__)
_IDENTITY_ROUTES = {}
# One FP8 activation row, one FP32 scale, then top-k INT32 IDs and FP32 weights.
_HIDDEN_SIZE = 5120
_TOP_K = 6
_PACKET_BYTES = _HIDDEN_SIZE + 4 + 2 * _TOP_K * 4


@triton.jit
def _pack_quantized_routes(
    quantized_input,
    input_scales,
    expert_indices,
    expert_weights,
    output,
    hidden_size: tl.constexpr,
    packet_stride: tl.constexpr,
    block_size: tl.constexpr,
):
    metadata_bytes: tl.constexpr = packet_stride - hidden_size
    id_bytes: tl.constexpr = (metadata_bytes - 4) // 2
    weights_offset: tl.constexpr = 4 + id_bytes
    row = tl.program_id(0)
    columns = tl.program_id(1) * block_size + tl.arange(0, block_size)
    quantized_values = tl.load(
        quantized_input + row * hidden_size + columns, columns < hidden_size, other=0
    )
    scale_values = tl.load(
        input_scales + row * 4 + columns - hidden_size,
        (columns >= hidden_size) & (columns < hidden_size + 4),
        other=0,
    )
    index_values = tl.load(
        expert_indices + row * id_bytes + columns - hidden_size - 4,
        (columns >= hidden_size + 4) & (columns < hidden_size + weights_offset),
        other=0,
    )
    weight_values = tl.load(
        expert_weights + row * id_bytes + columns - hidden_size - weights_offset,
        (columns >= hidden_size + weights_offset) & (columns < packet_stride),
        other=0,
    )
    tl.store(
        output + row * packet_stride + columns,
        tl.where(
            columns < hidden_size,
            quantized_values,
            tl.where(
                columns < hidden_size + 4,
                scale_values,
                tl.where(
                    columns < hidden_size + weights_offset, index_values, weight_values
                ),
            ),
        ),
        columns < packet_stride,
    )


@triton.jit
def _unpack_route_metadata(
    packet,
    input_scales,
    expert_indices,
    expert_weights,
    hidden_size: tl.constexpr,
    packet_stride: tl.constexpr,
):
    metadata_bytes: tl.constexpr = packet_stride - hidden_size
    id_bytes: tl.constexpr = (metadata_bytes - 4) // 2
    weights_offset: tl.constexpr = 4 + id_bytes
    row = tl.program_id(0)
    columns = tl.arange(0, triton.next_power_of_2(metadata_bytes))
    value = tl.load(
        packet + row * packet_stride + hidden_size + columns,
        columns < metadata_bytes,
        other=0,
    )
    tl.store(input_scales + row * 4 + columns, value, columns < 4)
    tl.store(
        expert_indices + row * id_bytes + columns - 4,
        value,
        (columns >= 4) & (columns < weights_offset),
    )
    tl.store(
        expert_weights + row * id_bytes + columns - weights_offset,
        value,
        (columns >= weights_offset) & (columns < metadata_bytes),
    )


@triton.jit
def _expand_quantized_rows(
    quantized_input,
    input_scales,
    routing_map,
    output,
    output_scales,
    hidden_size: tl.constexpr,
    top_k: tl.constexpr,
    block_size: tl.constexpr,
    input_stride: tl.constexpr,
    scale_stride: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * block_size + tl.arange(0, block_size)
    route = tl.load(routing_map + row)
    token = tl.maximum(route, 0) // top_k
    value = tl.load(
        quantized_input + token.to(tl.int64) * input_stride + columns,
        (route >= 0) & (columns < hidden_size),
        other=0,
    )
    tl.store(
        output + row.to(tl.int64) * hidden_size + columns, value, columns < hidden_size
    )
    if tl.program_id(1) == 0:
        tl.store(
            output_scales + row,
            tl.load(
                input_scales + token.to(tl.int64) * scale_stride, route >= 0, other=1.0
            ),
        )


@triton.jit
def _quantize_and_pack_routes(
    hidden_states,
    expert_indices,
    expert_weights,
    output,
    hidden_size: tl.constexpr,
    packet_stride: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, block_size)
    values = tl.load(
        hidden_states + row * hidden_size + columns, columns < hidden_size, other=0
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0) * (1.0 / 448.0), 1.0e-12)
    quantized_input = tl.minimum(
        tl.maximum(tl.div_rn(values, scale), -448.0), 448.0
    ).to(tl.float8e4nv)
    tl.store(
        (output + row * packet_stride).to(tl.pointer_type(tl.float8e4nv)) + columns,
        quantized_input,
        columns < hidden_size,
    )
    tl.store(
        (output + row * packet_stride + hidden_size).to(tl.pointer_type(tl.float32)),
        scale,
    )
    top_k: tl.constexpr = (packet_stride - hidden_size - 4) // 8
    route_columns = tl.arange(0, triton.next_power_of_2(top_k))
    expert_indices = tl.load(
        expert_indices + row * top_k + route_columns, route_columns < top_k, other=0
    )
    expert_weights = tl.load(
        expert_weights + row * top_k + route_columns, route_columns < top_k, other=0
    )
    tl.store(
        (output + row * packet_stride + hidden_size + 4).to(tl.pointer_type(tl.int32))
        + route_columns,
        expert_indices,
        route_columns < top_k,
    )
    tl.store(
        (output + row * packet_stride + hidden_size + 4 + top_k * 4).to(
            tl.pointer_type(tl.float32)
        )
        + route_columns,
        expert_weights,
        route_columns < top_k,
    )


def expand_prequantized_input(quantized_input, input_scales, mapping, topk):
    rows = mapping.numel()
    hidden = quantized_input.shape[1]
    output = torch.empty(
        (rows, hidden), device=quantized_input.device, dtype=torch.float8_e4m3fn
    )
    output_scales = torch.empty(
        rows, device=quantized_input.device, dtype=torch.float32
    )
    _expand_quantized_rows[(rows, triton.cdiv(hidden, 1024))](
        quantized_input.view(torch.uint8),
        input_scales,
        mapping,
        output.view(torch.uint8),
        output_scales,
        hidden,
        topk,
        1024,
        quantized_input.stride(0),
        input_scales.stride(0),
    )
    return output, output_scales


_MEGA_GATE_WS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


@cache
def _get_mega_gate_module():
    if not ilu_envs.VLLM_ILU_V41_MEGA_GATE:
        return None
    try:
        from dsv41_kernels.ivcore30 import router
    except (ImportError, AttributeError, OSError):
        return None
    if hasattr(router, "draft_mega_gate_128") and hasattr(
        router, "make_mega_gate_workspace"
    ):
        return router
    return None


def _get_mega_gate_workspace(device: torch.device):
    mod = _get_mega_gate_module()
    if mod is None:
        return None
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (device.index, stream_id)
    ws = _MEGA_GATE_WS.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ws = mod.make_mega_gate_workspace(256, device)
        _MEGA_GATE_WS[key] = ws
    return ws


def _try_mega_gate(hidden_states: torch.Tensor, gate, router_obj, top_k: int, ctx):
    """Fused ivcore30 draft router GEMM + sqrt-softplus top-k for DeepSeek-V4.1 DSpark."""
    if router_obj is None or top_k != 3:
        return None
    m = hidden_states.shape[0]
    if (
        m <= 0
        or m > 256
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
    ):
        return None
    if (
        getattr(router_obj, "bias_vl", None) is not None
        or getattr(gate, "bias_vl", None) is not None
    ):
        return None
    if getattr(router_obj, "_hash_indices_table", None) is not None:
        return None
    if getattr(router_obj, "scoring_func", None) != "sqrtsoftplus":
        return None
    if not getattr(router_obj, "renormalize", False):
        return None
    if (
        getattr(gate, "bias", None) is not None
        or getattr(router_obj, "capture_fn", None) is not None
    ):
        return None
    mod = _get_mega_gate_module()
    if mod is None:
        return None
    weight = getattr(gate, "weight", None)
    bias = getattr(router_obj, "e_score_correction_bias", None)
    if bias is None:
        bias = getattr(gate, "e_score_correction_bias", None)
    if (
        weight is None
        or bias is None
        or weight.device != hidden_states.device
        or bias.device != hidden_states.device
        or hidden_states.data_ptr() % 16
        or weight.data_ptr() % 16
        or weight.dtype != torch.bfloat16
        or bias.dtype != torch.float32
        or not weight.is_contiguous()
        or not bias.is_contiguous()
        or weight.shape != (128, _HIDDEN_SIZE)
        or bias.shape != (128,)
    ):
        return None
    scale = float(getattr(router_obj, "routed_scaling_factor", 1.0))
    ws = _get_mega_gate_workspace(hidden_states.device)
    if ws is None:
        return None
    partials, counters = ws
    weights = torch.empty((m, 3), dtype=torch.float32, device=hidden_states.device)
    ids = torch.empty((m, 3), dtype=torch.int32, device=hidden_states.device)
    mod.draft_mega_gate_128(
        hidden_states, weight, bias, partials, counters, weights, ids, None, scale
    )
    logger.info_once(
        "V4.1 draft MoE using dsv41_kernels.ivcore30.router.draft_mega_gate_128"
    )
    is_padding = getattr(ctx, "is_padding", None)
    if is_padding is not None:
        from vllm_iluvatar._custom_ops import _mask_topk_padding

        _mask_topk_padding(weights, ids, is_padding)
    return weights, ids


def apply_packed_fp8_experts(layer, packet, hidden_size, top_k, compute_dtype):
    output, _ = _apply_packed_with_ids(layer, packet, hidden_size, top_k, compute_dtype)
    return output


def _apply_packed_with_ids(layer, packet, hidden_size, top_k, compute_dtype):
    weights, ids = ops.moe_ep_unpack_fp8_routed_meta(packet, hidden_size, top_k)
    output = layer.forward_modular(
        x=(packet.view(torch.float8_e4m3fn), hidden_size, compute_dtype),
        topk_weights=weights,
        topk_ids=ids,
        shared_experts=None,
        shared_experts_input=None,
    )
    return output, ids


def maybe_packed_experts(owner, hidden_states, input_ids, ctx, group, sizes):
    """Return (output, gathered route IDs) or None before starting a collective."""
    runner = owner.experts
    layer = runner.routed_experts
    # Every collective decision uses replicated configuration/global DP state.
    if not (
        type(owner).__module__ == "vllm_iluvatar.models.deepseek_v41.model"
        and ctx.dp_metadata is not None
        and ctx.dp_metadata.all_ranks_decode_only
        and not getattr(ctx, "_ilu_is_padding_gathered", False)
        and not runner.moe_config.is_sequence_parallel
        and not runner.moe_config.moe_parallel_config.enable_eplb
        and getattr(runner._quant_method, "ilu_compute_backend", None) == "ixmm_fp4fp8"
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape[1] == _HIDDEN_SIZE
        and getattr(layer, "w13_bias", None) is None
        and getattr(layer, "w2_bias", None) is None
        and sizes
        and all(n == sizes[0] for n in sizes)
    ):
        return None
    tp_size = get_tensor_model_parallel_world_size()
    quant = runner._quant_method
    top_k = getattr(runner.moe_config, "experts_per_token", 0)
    native = (
        hasattr(ops, "moe_ep_pack_fp8_routed")
        and hasattr(ops, "moe_ep_unpack_fp8_routed_meta")
        and callable(getattr(layer, "forward_modular", None))
    )
    if not (0 < sizes[0] <= 256 and top_k in (3, 6) and group.world_size == len(sizes)):
        return None
    if len(sizes) == 8:
        if tp_size != 1 or not native:
            return None
    elif not (
        len(sizes) == 4
        and tp_size == 2
        and type(quant).__name__ == "IluMxfp4MoEMethod"
        and layer.w13_weight.dtype == torch.uint8
        and group.device_communicator is not None
        and group.device_communicator.ixfd_group is not None
        and (native or (24 <= sizes[0] <= 96 and top_k == _TOP_K))
    ):
        return None
    # A rank-local stride must not choose a different collective from peers.
    # Normalize locally instead of taking a rank-local BF16 fallback.
    hidden_states = hidden_states.contiguous()
    gate = runner.gate if runner.gate is not None else owner.gate
    fused_route = _try_mega_gate(hidden_states, gate, runner.router, top_k, ctx)
    if fused_route is not None:
        local_weights, local_expert_indices = fused_route
    else:
        logits, _ = gate(hidden_states)
        # Keep the local padding mask and local hash/vision token IDs here.
        local_weights, local_expert_indices = runner.router.select_experts(
            hidden_states=hidden_states,
            router_logits=logits,
            topk_indices_dtype=torch.int32,
            input_ids=owner._router_input_ids(runner, input_ids),
        )
        local_expert_indices = local_expert_indices.to(torch.int32).contiguous()
        local_weights = local_weights.float().contiguous()
    if native:
        packet, _, _ = ops.moe_ep_pack_fp8_routed(
            hidden_states, local_weights, local_expert_indices
        )
        if tp_size == 1:
            gathered = group.all_gatherv(packet, dim=0, sizes=sizes)
        else:
            gathered = packet.new_empty((sum(sizes), packet.shape[1]))
            ixfd.all_gather_into_tensor(
                gathered,
                packet,
                group=group.device_communicator.ixfd_group,
                async_op=True,
            )
        logger.info_once(
            "V4.1 DP%dxTP%d packed FP8 dispatch active", len(sizes), tp_size
        )
        return _apply_packed_with_ids(
            layer, gathered, _HIDDEN_SIZE, top_k, hidden_states.dtype
        )

    from .ilu_mxfp4_fused_moe import _ilu_mxfp4_fused_experts_ixformer

    local_tokens = hidden_states.shape[0]
    total_tokens = sum(sizes)
    packet = torch.empty(
        (local_tokens, _PACKET_BYTES), device=hidden_states.device, dtype=torch.uint8
    )
    gathered = torch.empty(
        (total_tokens, _PACKET_BYTES), device=hidden_states.device, dtype=torch.uint8
    )
    if envs.VLLM_ILU_V41_PACKED_FP8_FUSED_QUANT:
        _quantize_and_pack_routes[(local_tokens,)](
            hidden_states,
            local_expert_indices,
            local_weights,
            packet,
            _HIDDEN_SIZE,
            _PACKET_BYTES,
            triton.next_power_of_2(_HIDDEN_SIZE),
            num_warps=8,
        )
    else:
        key = (hidden_states.device, local_tokens)
        if key not in _IDENTITY_ROUTES:
            _IDENTITY_ROUTES[key] = torch.arange(
                local_tokens, device=hidden_states.device, dtype=torch.int32
            )
        quantized_input, input_scales = ops.moe_expand_input_dynamic_scaled_fp8(
            hidden_states, _IDENTITY_ROUTES[key], 1
        )
        _pack_quantized_routes[(local_tokens, triton.cdiv(_PACKET_BYTES, 1024))](
            quantized_input.view(torch.uint8),
            input_scales.view(torch.uint8),
            local_expert_indices.view(torch.uint8),
            local_weights.view(torch.uint8),
            packet,
            _HIDDEN_SIZE,
            _PACKET_BYTES,
            1024,
        )
    ixfd.all_gather_into_tensor(
        gathered, packet, group=group.device_communicator.ixfd_group, async_op=True
    )
    full_scales = torch.empty(
        total_tokens, device=hidden_states.device, dtype=torch.float32
    )
    expert_indices = torch.empty(
        (total_tokens, _TOP_K), device=hidden_states.device, dtype=torch.int32
    )
    expert_weights = torch.empty(
        (total_tokens, _TOP_K), device=hidden_states.device, dtype=torch.float32
    )
    _unpack_route_metadata[(total_tokens,)](
        gathered,
        full_scales.view(torch.uint8),
        expert_indices.view(torch.uint8),
        expert_weights.view(torch.uint8),
        _HIDDEN_SIZE,
        _PACKET_BYTES,
    )
    logger.info_once("V4.1 packed FP8 dispatch active")
    # Only shape/device/dtype are consumed when prequantized input is provided.
    shape_view = hidden_states[:1].expand(total_tokens, -1)
    mode = 1 if envs.VLLM_ILU_V41_DECODE_MOE_MODE1 and total_tokens <= 768 else None
    output = _ilu_mxfp4_fused_experts_ixformer(
        shape_view,
        layer.w13_weight,
        layer.w13_weight_scale,
        layer.w2_weight,
        layer.w2_weight_scale,
        expert_weights,
        expert_indices,
        swiglu_limit=layer.swiglu_limit,
        expert_map=layer.expert_map,
        output_scale=getattr(layer, "_ilu_output_scale", 1.0),
        extra_residual=None,
        w13_bias=None,
        w2_bias=None,
        gemm_backend="ixmm",
        gemm_mode=mode,
        skip_moe_sort=(
            getattr(layer, "_ilu_v41_skip_sort_supported", False)
            and envs.VLLM_ILU_V41_MOE_SKIP_SORT
        ),
        swiglu_variant="dsv4_clamp",
        quantized_input=(
            gathered[:, :_HIDDEN_SIZE].view(torch.float8_e4m3fn),
            full_scales,
        ),
    )
    return output, None
