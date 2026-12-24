# SPDX-License-Identifier: Apache-2.0
"""End-to-end routed-expert execution for eager Prefill/Mixed packed INT8 dispatch.

Covers eager Prefill and Prefill/Decode mixed batches
(``dp_metadata.all_ranks_decode_only is False``) on ivcore11 with W4A8 v1/v2
experts: local routing, dynamic INT8 quantization matching
the expert baseline, 512-byte rank-aligned DP packet gather, metadata unpack,
and routed expert execution through ``RoutedExperts.forward_modular``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import ixformer.distributed as ixfd
import ixformer.inference.functions as ops
import torch
import triton
import triton.language as tl
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger

logger = init_logger(__name__)

_ROW_ALIGN_BYTES = 16
_WIRE_ALIGN_BYTES = 512
_ROUTER_GATE_SPLIT_K_MAX_ROWS = 512
DECODE_INDEX_MAX_TOKENS = 512
PACKED_INT8_DECODE_MAX_TOKENS = 2048
_IDENTITY_CACHE: dict[torch.device, torch.Tensor] = {}


def _align(size: int, boundary: int) -> int:
    return (size + boundary - 1) // boundary * boundary


def _empty_aligned_bytes(
    nbytes: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Allocate a contiguous 1D byte buffer whose start pointer is 512-byte aligned."""
    if dtype not in (torch.int8, torch.uint8):
        raise ValueError(f"_empty_aligned_bytes requires 1-byte dtype, got {dtype}")
    if nbytes == 0:
        return torch.empty(0, device=device, dtype=dtype)
    buf = torch.empty(nbytes, device=device, dtype=dtype)
    if buf.data_ptr() % _WIRE_ALIGN_BYTES == 0:
        return buf
    raw = torch.empty(nbytes + _WIRE_ALIGN_BYTES, device=device, dtype=dtype)
    offset = (-raw.data_ptr()) % _WIRE_ALIGN_BYTES
    return raw[offset : offset + nbytes]


def _ensure_aligned_send_buffer(buf: torch.Tensor) -> torch.Tensor:
    """Ensure a contiguous 1D send buffer starts on a 512-byte boundary."""
    if buf.numel() == 0 or buf.data_ptr() % _WIRE_ALIGN_BYTES == 0:
        return buf
    if buf.is_cuda:
        cloned = buf.clone()
        if cloned.data_ptr() % _WIRE_ALIGN_BYTES == 0:
            return cloned
    aligned = _empty_aligned_bytes(buf.numel(), device=buf.device, dtype=buf.dtype)
    aligned.copy_(buf)
    return aligned


def _identity_indices(rows: int, device: torch.device) -> torch.Tensor:
    """Return a contiguous ``[0, 1, ..., rows - 1]`` int32 tensor on ``device``."""
    if rows == 0:
        return torch.empty(0, device=device, dtype=torch.int32)
    # Never read or mutate the eager cache during CUDA graph capture: a cached
    # eager tensor can be evicted and its storage reused when a later larger
    # eager batch grows _IDENTITY_CACHE, corrupting subsequent graph replays.
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return torch.arange(rows, device=device, dtype=torch.int32)
    cached = _IDENTITY_CACHE.get(device)
    if cached is None or cached.numel() < rows:
        cached = torch.arange(rows, device=device, dtype=torch.int32)
        _IDENTITY_CACHE[device] = cached
    return cached[:rows]


@dataclass(frozen=True)
class RoutedPacketLayout:
    """Single source of truth for per-token packed INT8 + routing byte offsets."""

    hidden_bytes: int
    top_k: int
    scale_offset: int
    ids_offset: int
    weights_offset: int
    payload_bytes: int
    row_bytes: int

    @classmethod
    def from_dims(
        cls, hidden: int, top_k: int, row_align: int = _ROW_ALIGN_BYTES
    ) -> RoutedPacketLayout:
        if (
            hidden <= 0
            or hidden % 4 != 0
            or top_k <= 0
            or row_align <= 0
            or row_align % 4 != 0
        ):
            raise ValueError(
                f"Invalid routed packet dims: hidden={hidden}, top_k={top_k}, "
                f"row_align={row_align}"
            )
        scale_offset = hidden
        ids_offset = scale_offset + 4
        weights_offset = ids_offset + 4 * top_k
        payload_bytes = weights_offset + 4 * top_k
        row_bytes = _align(payload_bytes, row_align)
        return cls(
            hidden_bytes=hidden,
            top_k=top_k,
            scale_offset=scale_offset,
            ids_offset=ids_offset,
            weights_offset=weights_offset,
            payload_bytes=payload_bytes,
            row_bytes=row_bytes,
        )


@dataclass(frozen=True)
class PackedRoutedRows:
    """Packed 2D token rows backed by a 512-byte pre-aligned 1D wire buffer."""

    packet: torch.Tensor
    wire_buffer: torch.Tensor
    layout: RoutedPacketLayout


def _should_use_all_gather(wire_bytes_per_rank: Sequence[int]) -> bool:
    """Use padded AllGather when chunks are equal or fill >= (W - 1) / W.

    Ring AllGather transfers ``(W - 1) * max_wire`` bytes per rank in a single
    collective, whereas sequential Broadcast transfers ``sum(wire_bytes)``
    across ``nonempty_ranks`` calls. Choosing padded AllGather whenever
    ``nonempty_ranks >= 2`` and ``sum(wire_bytes) >= (W - 1) * max_wire``
    matches the 16-GPU BI-V150 crossover with zero regression.
    """
    world_size = len(wire_bytes_per_rank)
    if world_size <= 1:
        return False
    max_wire = max(wire_bytes_per_rank)
    if max_wire == 0:
        return False
    if all(size == max_wire for size in wire_bytes_per_rank):
        return True
    nonempty = sum(1 for size in wire_bytes_per_rank if size > 0)
    return nonempty >= 2 and sum(wire_bytes_per_rank) >= (world_size - 1) * max_wire


def _uses_ragged_broadcast(rows_per_rank: Sequence[int], row_bytes: int) -> bool:
    """Match ``aligned_packet_gather``'s exact condition for taking Broadcast."""
    if len(rows_per_rank) <= 1:
        return False
    wire_bytes_per_rank = [
        _align(count * row_bytes, _WIRE_ALIGN_BYTES) for count in rows_per_rank
    ]
    return any(wire_bytes_per_rank) and not _should_use_all_gather(wire_bytes_per_rank)


def aligned_packet_gather(
    packet: torch.Tensor | PackedRoutedRows,
    rows_per_rank: Sequence[int],
    group_global_ranks: Sequence[int],
    rank_in_group: int,
    ixfd_group,
    *,
    wire_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather rank-local packets in DP order, omitting all wire padding."""
    if isinstance(packet, PackedRoutedRows):
        if wire_buffer is None:
            wire_buffer = packet.wire_buffer
        packet = packet.packet

    if not isinstance(packet, torch.Tensor) or packet.ndim != 2:
        raise ValueError("Packed Prefill packet must be a 2D tensor")
    if len(rows_per_rank) == 0 or len(rows_per_rank) != len(group_global_ranks):
        raise ValueError("rows_per_rank must match group_global_ranks")
    if not (0 <= rank_in_group < len(rows_per_rank)):
        raise ValueError(
            f"rank_in_group={rank_in_group} out of range for {len(rows_per_rank)} ranks"
        )
    row_bytes = packet.shape[1]
    if (
        row_bytes <= 0
        or any(count < 0 for count in rows_per_rank)
        or packet.shape[0] != rows_per_rank[rank_in_group]
        or packet.dtype not in (torch.int8, torch.uint8)
        or not packet.is_contiguous()
    ):
        raise ValueError("Packed Prefill packets must match the replicated DP sizes")
    if len(rows_per_rank) == 1 or not any(rows_per_rank):
        return packet

    payload_bytes_per_rank = [count * row_bytes for count in rows_per_rank]
    wire_bytes_per_rank = [
        _align(payload_bytes, _WIRE_ALIGN_BYTES)
        for payload_bytes in payload_bytes_per_rank
    ]
    total_rows = sum(rows_per_rank)
    total_payload_bytes = sum(payload_bytes_per_rank)
    local = packet.view(-1)
    local_payload_bytes = payload_bytes_per_rank[rank_in_group]

    if _should_use_all_gather(wire_bytes_per_rank):
        max_wire_bytes = max(wire_bytes_per_rank)
        slot_bytes_per_rank = [max_wire_bytes] * len(rows_per_rank)
        wire = _empty_aligned_bytes(
            len(rows_per_rank) * max_wire_bytes,
            device=packet.device,
            dtype=packet.dtype,
        )
        if local_payload_bytes == max_wire_bytes:
            send_buf = _ensure_aligned_send_buffer(local)
        else:
            can_reuse_wire = (
                wire_buffer is not None
                and wire_buffer.ndim == 1
                and wire_buffer.dtype == packet.dtype
                and wire_buffer.device == packet.device
                and wire_buffer.is_contiguous()
                and wire_buffer.numel() >= max_wire_bytes
                and wire_buffer.data_ptr() == packet.data_ptr()
                and wire_buffer.data_ptr() % _WIRE_ALIGN_BYTES == 0
            )
            if can_reuse_wire:
                # Tail padding bytes [local_payload_bytes:max_wire_bytes] need
                # no zeroing: all_gather_into_tensor moves raw bytes and the
                # receiver slices each rank back to its payload_bytes.
                send_buf = wire_buffer[:max_wire_bytes]
            else:
                send_buf = _empty_aligned_bytes(
                    max_wire_bytes, device=packet.device, dtype=packet.dtype
                )
                if local_payload_bytes:
                    send_buf[:local_payload_bytes].copy_(local)
        ixfd.all_gather_into_tensor(wire, send_buf, group=ixfd_group, async_op=True)
        chunks = None
    else:
        # All ranks visit the same roots on the current CUDA stream. Independent
        # padded slices keep both message counts and receive offsets aligned.
        slot_bytes_per_rank = wire_bytes_per_rank
        wire = _empty_aligned_bytes(
            sum(wire_bytes_per_rank), device=packet.device, dtype=packet.dtype
        )
        chunks = wire.split(wire_bytes_per_rank)
        local_chunk = chunks[rank_in_group]
        local_pad_bytes = wire_bytes_per_rank[rank_in_group] - local_payload_bytes
        if local_payload_bytes:
            local_chunk[:local_payload_bytes].copy_(local)
        if local_pad_bytes:
            local_chunk[local_payload_bytes:].zero_()
        for root, chunk in zip(group_global_ranks, chunks, strict=True):
            if chunk.numel():
                ixfd.broadcast(chunk, root, group=ixfd_group, async_op=True)

    last_nonempty = max(
        i for i, payload_bytes in enumerate(payload_bytes_per_rank) if payload_bytes > 0
    )
    if all(
        slot_bytes_per_rank[i] == payload_bytes_per_rank[i]
        for i in range(last_nonempty)
    ):
        return wire[:total_payload_bytes].view(total_rows, row_bytes)
    if len(set(rows_per_rank)) == 1:
        return (
            wire.view(len(rows_per_rank), slot_bytes_per_rank[0])[
                :, : payload_bytes_per_rank[0]
            ]
            .contiguous()
            .view(total_rows, row_bytes)
        )
    if chunks is None:
        chunks = wire.split(slot_bytes_per_rank)
    return torch.cat(
        [
            chunk[:payload_bytes].view(count, row_bytes)
            for chunk, payload_bytes, count in zip(
                chunks, payload_bytes_per_rank, rows_per_rank, strict=True
            )
            if count > 0
        ],
        dim=0,
    )


@triton.jit
def _pack_routed_rows_kernel(
    q_ptr,
    scale_ptr,
    ids_ptr,
    w_ptr,
    pkt_ptr,
    q_stride: int,
    scale_stride: int,
    ids_stride_r: int,
    ids_stride_k: int,
    w_stride_r: int,
    w_stride_k: int,
    pkt_stride: int,
    h_i32: int,
    scale_i32_off: int,
    ids_i32_off: int,
    weights_i32_off: int,
    top_k: int,
    BLOCK_I32: tl.constexpr,
    META_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1)
    cols = pid_b * BLOCK_I32 + tl.arange(0, BLOCK_I32)
    mask = cols < h_i32
    q_vals = tl.load(q_ptr + row * q_stride + cols, mask=mask, other=0)
    tl.store(pkt_ptr + row * pkt_stride + cols, q_vals, mask=mask)
    if pid_b == 0:
        scale_val = tl.load(scale_ptr + row * scale_stride).to(tl.int32, bitcast=True)
        tl.store(pkt_ptr + row * pkt_stride + scale_i32_off, scale_val)
        k_cols = tl.arange(0, META_BLOCK)
        k_mask = k_cols < top_k
        ids_vals = tl.load(
            ids_ptr + row * ids_stride_r + k_cols * ids_stride_k,
            mask=k_mask,
            other=0,
        )
        w_vals = tl.load(
            w_ptr + row * w_stride_r + k_cols * w_stride_k,
            mask=k_mask,
            other=0.0,
        ).to(tl.int32, bitcast=True)
        tl.store(
            pkt_ptr + row * pkt_stride + ids_i32_off + k_cols, ids_vals, mask=k_mask
        )
        tl.store(
            pkt_ptr + row * pkt_stride + weights_i32_off + k_cols,
            w_vals,
            mask=k_mask,
        )


@triton.jit
def _unpack_routed_metadata_kernel(
    pkt_ptr,
    out_w_ptr,
    out_ids_ptr,
    pkt_stride: int,
    ids_i32_off: int,
    weights_i32_off: int,
    top_k: int,
    META_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_cols = tl.arange(0, META_BLOCK)
    k_mask = k_cols < top_k
    ids_vals = tl.load(
        pkt_ptr + row * pkt_stride + ids_i32_off + k_cols, mask=k_mask, other=0
    )
    w_vals = tl.load(
        pkt_ptr + row * pkt_stride + weights_i32_off + k_cols, mask=k_mask, other=0
    ).to(tl.float32, bitcast=True)
    tl.store(out_ids_ptr + row * top_k + k_cols, ids_vals, mask=k_mask)
    tl.store(out_w_ptr + row * top_k + k_cols, w_vals, mask=k_mask)


def _is_i32_row_viewable(t: torch.Tensor) -> bool:
    return (
        t.is_cuda
        and t.stride(-1) == 1
        and t.shape[-1] % 4 == 0
        and (t.ndim < 2 or t.stride(-2) % 4 == 0)
        and t.data_ptr() % 4 == 0
    )


def pack_routed_rows(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> PackedRoutedRows:
    """Dynamically quantize BF16 activations to INT8 and pack routing metadata."""
    if hidden_states.ndim != 2:
        raise ValueError(
            f"hidden_states must be 2D [rows, hidden], got shape {tuple(hidden_states.shape)}"
        )
    rows, hidden = hidden_states.shape
    if topk_weights.ndim != 2 or topk_ids.ndim != 2:
        raise ValueError("topk_weights and topk_ids must be 2D [rows, top_k]")
    if topk_weights.shape != topk_ids.shape or topk_weights.shape[0] != rows:
        raise ValueError(
            f"Routing tensor shapes {tuple(topk_weights.shape)} / "
            f"{tuple(topk_ids.shape)} must match hidden_states rows={rows}"
        )
    if topk_weights.dtype != torch.float32:
        raise ValueError(
            f"topk_weights must be torch.float32, got {topk_weights.dtype}"
        )
    if topk_ids.dtype != torch.int32:
        raise ValueError(f"topk_ids must be torch.int32, got {topk_ids.dtype}")
    if (
        topk_weights.device != hidden_states.device
        or topk_ids.device != hidden_states.device
    ):
        raise ValueError("hidden_states, topk_weights, and topk_ids must share device")

    layout = RoutedPacketLayout.from_dims(hidden, topk_ids.shape[1])
    payload_bytes = rows * layout.row_bytes
    wire_bytes = _align(payload_bytes, _WIRE_ALIGN_BYTES) if rows else 0
    # The native EP expansion reads a 16-byte aligned activation row and the
    # inline FP32 scale at K. Pre-allocating a 512-byte aligned wire buffer
    # lets equal-size AllGather avoid an extra F.pad copy when rows % 8 != 0.
    wire_buffer = _empty_aligned_bytes(
        wire_bytes, device=hidden_states.device, dtype=torch.int8
    )
    packet = wire_buffer[:payload_bytes].view(rows, layout.row_bytes)
    if rows:
        identity = _identity_indices(rows, hidden_states.device)
        hs_contig = (
            hidden_states
            if hidden_states.is_contiguous()
            else hidden_states.contiguous()
        )
        # Reuse the routed-expert FP32 multiply and rounding. The generic
        # packed quantizer multiplies in BF16 and produces different INT8 codes.
        quantized, scale = ops.moe_expand_input_dynamic_scaled_int8(
            hs_contig,
            dst_to_src=identity,
            dst_tokens=rows,
            topk=1,
        )
        top_k = topk_ids.shape[1]
        if (
            _is_i32_row_viewable(packet)
            and _is_i32_row_viewable(quantized)
            and scale.is_cuda
            and scale.dtype == torch.float32
            and scale.data_ptr() % 4 == 0
            and scale.shape in ((rows,), (rows, 1))
            and topk_ids.is_cuda
            and topk_ids.data_ptr() % 4 == 0
            and topk_weights.is_cuda
            and topk_weights.data_ptr() % 4 == 0
        ):
            q_i32 = quantized.view(torch.int32)
            pkt_i32 = packet.view(torch.int32)
            h_i32 = layout.hidden_bytes // 4
            block_i32 = 256
            meta_block = triton.next_power_of_2(top_k)
            grid = (rows, triton.cdiv(h_i32, block_i32))
            _pack_routed_rows_kernel[grid](
                q_i32,
                scale,
                topk_ids,
                topk_weights,
                pkt_i32,
                q_i32.stride(0),
                scale.stride(0),
                topk_ids.stride(0),
                topk_ids.stride(1),
                topk_weights.stride(0),
                topk_weights.stride(1),
                pkt_i32.stride(0),
                h_i32,
                layout.scale_offset // 4,
                layout.ids_offset // 4,
                layout.weights_offset // 4,
                top_k,
                BLOCK_I32=block_i32,
                META_BLOCK=meta_block,
            )
        else:
            packet[:, : layout.hidden_bytes].copy_(quantized)
            packet[:, layout.scale_offset : layout.ids_offset].view(
                torch.float32
            ).copy_(scale.reshape(rows, 1))
            packet[:, layout.ids_offset : layout.weights_offset].view(
                torch.int32
            ).copy_(topk_ids)
            packet[:, layout.weights_offset : layout.payload_bytes].view(
                torch.float32
            ).copy_(topk_weights)
    return PackedRoutedRows(packet=packet, wire_buffer=wire_buffer, layout=layout)


def unpack_routed_metadata(
    packet: torch.Tensor, hidden: int, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``(topk_weights, topk_ids)`` from gathered packed INT8 rows."""
    layout = RoutedPacketLayout.from_dims(hidden, top_k)
    if (
        not isinstance(packet, torch.Tensor)
        or packet.ndim != 2
        or packet.dtype not in (torch.int8, torch.uint8)
        or packet.shape[1] < layout.payload_bytes
    ):
        raise ValueError(
            "Packed Prefill metadata unpack requires a 2D byte tensor with "
            f"width >= {layout.payload_bytes}"
        )
    rows = packet.shape[0]
    if rows == 0:
        return (
            packet.new_empty((0, top_k), dtype=torch.float32),
            packet.new_empty((0, top_k), dtype=torch.int32),
        )
    if _is_i32_row_viewable(packet):
        pkt_i32 = packet.view(torch.int32)
        topk_weights = packet.new_empty((rows, top_k), dtype=torch.float32)
        topk_ids = packet.new_empty((rows, top_k), dtype=torch.int32)
        meta_block = triton.next_power_of_2(top_k)
        _unpack_routed_metadata_kernel[(rows,)](
            pkt_i32,
            topk_weights,
            topk_ids,
            pkt_i32.stride(0),
            layout.ids_offset // 4,
            layout.weights_offset // 4,
            top_k,
            META_BLOCK=meta_block,
        )
        return topk_weights, topk_ids
    topk_weights = (
        packet[:, layout.weights_offset : layout.payload_bytes]
        .view(torch.float32)
        .contiguous()
    )
    topk_ids = (
        packet[:, layout.ids_offset : layout.weights_offset]
        .view(torch.int32)
        .contiguous()
    )
    return topk_weights, topk_ids


def expand_packed_routed_rows(
    packet: torch.Tensor,
    scale_offset: int,
    src_to_expert_row: torch.Tensor,
    expand_tokens: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter the INT8 rows and inline FP32 scales into local expert order."""
    quantized = packet.new_empty((expand_tokens, scale_offset), dtype=torch.int8)
    scale = packet.new_empty(expand_tokens, dtype=torch.float32)
    ops.moe_expand_input_ep(
        hidden_states=packet,
        src_to_expert_row=src_to_expert_row,
        expand_tokens=expand_tokens,
        topk=top_k,
        output=quantized,
        output_scale=scale,
        packed_scale_offset=scale_offset,
    )
    return quantized, scale


def _packed_gate_logits(gate, hidden_states, rows_per_rank, rank_in_group):
    """Preserve baseline router Gate GEMM accumulation for small local batches."""
    rows = hidden_states.shape[0]
    if rows == 0:
        raise ValueError("hidden_states must be non-empty for _packed_gate_logits")
    gathered_rows = sum(rows_per_rank)
    if rows > _ROUTER_GATE_SPLIT_K_MAX_ROWS or rows == gathered_rows:
        logits, _ = gate(hidden_states)
        return logits

    # IxFormer's router_gate_gemm and cuinfer_gemm switch kernels at M=512.
    # For M >= 513 cuinfer_gemm is bitwise invariant to M and row offset, so
    # tail-padding to 513 avoids allocating and running a multi-thousand-row
    # gate GEMM on small decode ranks during mixed batches. For gathered_rows
    # <= 512, preserve the baseline M and row offset (<= 512 rows) so sub-512
    # GEMM/GEMV tiers also remain bitwise identical.
    if gathered_rows > _ROUTER_GATE_SPLIT_K_MAX_ROWS:
        pad_rows = _ROUTER_GATE_SPLIT_K_MAX_ROWS + 1 - rows
        padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, pad_rows))
        logits, _ = gate(padded)
        return logits[:rows]

    start = sum(rows_per_rank[:rank_in_group])
    stop = start + rows
    padded = torch.nn.functional.pad(hidden_states, (0, 0, start, gathered_rows - stop))
    logits, _ = gate(padded)
    return logits[start:stop]


def maybe_run_packed_prefill_experts(
    moe_layer, hidden_states, input_ids, ctx, dist_group, rows_per_rank
):
    """Run local routing + packed INT8 gather + routed experts when eligible."""
    runner = moe_layer.experts
    layer = runner.routed_experts
    # Inspect the exact quant_method that RoutedExperts.forward_modular will
    # invoke (never unwrap old_quant_method): wrappers like FusedMoEModularMethod
    # do not accept the packed 3-tuple and must fail closed here.
    method = getattr(layer, "quant_method", None)
    gemm1_info = getattr(method, "gemm1_info", None)
    communicator = dist_group.device_communicator
    is_capturing = (
        torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    )
    # Eligibility is common across the DP group; local zero-row contributions
    # and tensor strides never switch a rank to the BF16 collective.
    if not (
        getattr(method, "supports_packed_int8_prefill", False) is True
        and not getattr(method, "is_monolithic", False)
        and not getattr(runner, "_ilu_elastic_ep", False)
        and getattr(layer, "expert_map", None) is not None
        and (gemm1_info is None or gemm1_info.get_k() == hidden_states.shape[1])
        and runner.moe_config.pcp_size == 1
        and ctx.dp_metadata is not None
        and getattr(ctx.dp_metadata, "all_ranks_decode_only", None) is False
        and ctx.cudagraph_runtime_mode == CUDAGraphMode.NONE
        and not is_capturing
        and not runner.moe_config.is_sequence_parallel
        and not envs.VLLM_MOE_SKIP_PADDING
        and not runner.moe_config.moe_parallel_config.enable_eplb
        and layer.custom_routing_function is None
        and getattr(layer, "w13_input_scale", None) is None
        and communicator is not None
        and communicator.ixfd_group is not None
        and hidden_states.dtype == torch.bfloat16
    ):
        return None

    gate = runner.gate if runner.gate is not None else moe_layer.gate
    top_k = layer.top_k
    if hidden_states.shape[0]:
        logits = _packed_gate_logits(
            gate, hidden_states, rows_per_rank, dist_group.rank_in_group
        )
        topk_weights, topk_ids = runner.router.select_experts(
            hidden_states=hidden_states,
            router_logits=logits,
            topk_indices_dtype=torch.int32,
            input_ids=moe_layer._router_input_ids(runner, input_ids),
        )
    else:
        topk_weights = hidden_states.new_empty((0, top_k), dtype=torch.float32)
        topk_ids = hidden_states.new_empty((0, top_k), dtype=torch.int32)
    packed = pack_routed_rows(hidden_states, topk_weights, topk_ids)
    layout = packed.layout
    gathered = aligned_packet_gather(
        packed,
        rows_per_rank,
        dist_group.ranks,
        dist_group.rank_in_group,
        communicator.ixfd_group,
    )
    topk_weights, topk_ids = unpack_routed_metadata(
        gathered, hidden_states.shape[1], top_k
    )
    logger.info_once("Packed INT8 Prefill dispatch active with 512-byte rank alignment")
    if _uses_ragged_broadcast(rows_per_rank, layout.row_bytes):
        logger.info_once("Packed INT8 Prefill ragged dispatch active")
    return runner.routed_experts.forward_modular(
        x=(gathered, layout.scale_offset, hidden_states.dtype),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_experts=None,
        shared_experts_input=None,
    )
