# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Packed INT8 Prefill dispatch and compute contracts."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_iluvatar.model_executor.layers.fused_moe import (
    ilu_int8_packed_prefill_dispatch as packed_mod,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
    ilu_ixinfer_w4a8 as ixinfer_mod,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
    MoEComputeConfig,
    MoEComputeSelection,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixinfer_w4a8 import (
    IxInferW4A8Backend,
    IxInferW4A8NNV1Backend,
)
from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
    IxMMW4A8Backend,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (
    PackedRoutedRows,
    RoutedPacketLayout,
    aligned_packet_gather,
    maybe_run_packed_prefill_experts,
    pack_routed_rows,
    unpack_routed_metadata,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.fp8_moe import (
    IluFp8MoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.mxfp4_moe import (
    IluMxfp4MoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.fp4.nvfp4_moe import (
    IluModelOptNvFp4MoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.mxfp8.moe import (
    IluMxFp8MoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.backends.native.moe import (
    IluNativeToW4A8MoEMethod,
)
from vllm_iluvatar.model_executor.layers.quantization.common.moe_compute_binding import (
    MoEComputeBindingMixin,
)


def _mock_quantize(monkeypatch):
    calls = []

    def fake_quant(hidden_states, *, dst_to_src, dst_tokens, topk, **kwargs):
        calls.append(
            {
                "shape": tuple(hidden_states.shape),
                "dst_to_src": dst_to_src,
                "dst_tokens": dst_tokens,
                "topk": topk,
                "kwargs": kwargs,
            }
        )
        rows, hidden = hidden_states.shape
        q = (
            (torch.arange(rows * hidden, dtype=torch.int32) % 251 - 125)
            .to(torch.int8)
            .view(rows, hidden)
        )
        scale = torch.linspace(0.25, 1.75, rows, dtype=torch.float32)
        return q, scale

    monkeypatch.setattr(
        packed_mod.ops, "moe_expand_input_dynamic_scaled_int8", fake_quant
    )
    return calls


def _make_fake_ixfd(monkeypatch, peer_packets: list[torch.Tensor], rank_in_group: int):
    """Simulate DP collectives on CPU from one rank's viewpoint."""
    events: list[dict] = []

    def fake_all_gather(wire, send_buf, group=None, async_op=True):
        assert wire.data_ptr() % 512 == 0
        assert send_buf.data_ptr() % 512 == 0
        chunk_bytes = send_buf.numel()
        assert wire.numel() == len(peer_packets) * chunk_bytes
        events.append(
            {
                "op": "all_gather",
                "wire": wire,
                "send_buf": send_buf,
                "group": group,
                "async_op": async_op,
            }
        )
        for idx, peer in enumerate(peer_packets):
            flat = peer.contiguous().view(-1)
            dst = wire[idx * chunk_bytes : (idx + 1) * chunk_bytes]
            if idx == rank_in_group:
                dst.copy_(send_buf)
            else:
                dst[: flat.numel()].copy_(flat)
                if flat.numel() < chunk_bytes:
                    dst[flat.numel() :].zero_()

    def fake_broadcast(chunk, root, group=None, async_op=True):
        assert chunk.data_ptr() % 512 == 0
        assert chunk.numel() > 0 and chunk.numel() % 512 == 0
        events.append(
            {
                "op": "broadcast",
                "chunk": chunk,
                "root": root,
                "group": group,
                "async_op": async_op,
            }
        )
        peer_idx = group["ranks"].index(root)
        flat = peer_packets[peer_idx].contiguous().view(-1)
        if peer_idx != rank_in_group:
            chunk[: flat.numel()].copy_(flat)
            if flat.numel() < chunk.numel():
                chunk[flat.numel() :].zero_()

    monkeypatch.setattr(packed_mod.ixfd, "all_gather_into_tensor", fake_all_gather)
    monkeypatch.setattr(packed_mod.ixfd, "broadcast", fake_broadcast)
    return events


def _pattern(rows: int, row_bytes: int, seed: int, dtype=torch.int8) -> torch.Tensor:
    grid = torch.arange(rows * row_bytes, dtype=torch.int32)
    vals = ((grid * 17 + seed * 31) % 251).to(torch.uint8).view(rows, row_bytes)
    return vals.view(dtype)


# ---------------------------------------------------------------------------
# RoutedPacketLayout
# ---------------------------------------------------------------------------


def test_routed_packet_layout_dims():
    layout = RoutedPacketLayout.from_dims(5120, 6)
    assert layout.hidden_bytes == 5120
    assert layout.top_k == 6
    assert layout.scale_offset == 5120
    assert layout.ids_offset == 5124
    assert layout.weights_offset == 5148
    assert layout.payload_bytes == 5172
    assert layout.row_bytes == 5184

    small = RoutedPacketLayout.from_dims(256, 3)
    assert small.scale_offset == 256
    assert small.ids_offset == 260
    assert small.weights_offset == 272
    assert small.payload_bytes == 284
    assert small.row_bytes == 288


@pytest.mark.parametrize(
    ("hidden", "top_k", "row_align"),
    [
        (0, 6, 16),
        (-16, 6, 16),
        (5122, 6, 16),
        (256, 0, 16),
        (256, -1, 16),
        (256, 6, 0),
        (256, 6, 6),
    ],
)
def test_routed_packet_layout_rejects_invalid_dims(hidden, top_k, row_align):
    with pytest.raises(ValueError):
        RoutedPacketLayout.from_dims(hidden, top_k, row_align=row_align)


# ---------------------------------------------------------------------------
# pack_routed_rows & unpack_routed_metadata
# ---------------------------------------------------------------------------


def test_pack_and_unpack_roundtrip_and_prealigned_wire_buffer(monkeypatch):
    packed_mod._IDENTITY_CACHE.clear()
    calls = _mock_quantize(monkeypatch)
    rows, hidden, top_k = 5, 64, 6
    hidden_states = torch.randn((rows, hidden), dtype=torch.bfloat16)
    topk_weights = torch.rand((rows, top_k), dtype=torch.float32)
    topk_ids = torch.arange(rows * top_k, dtype=torch.int32).view(rows, top_k)

    packed = pack_routed_rows(hidden_states, topk_weights, topk_ids)
    assert isinstance(packed, PackedRoutedRows)
    assert packed.layout == RoutedPacketLayout.from_dims(hidden, top_k)
    assert packed.packet.shape == (rows, packed.layout.row_bytes)
    assert packed.packet.dtype == torch.int8
    assert packed.wire_buffer.ndim == 1
    assert packed.wire_buffer.numel() % 512 == 0
    assert packed.wire_buffer.data_ptr() % 512 == 0
    assert packed.packet.data_ptr() == packed.wire_buffer.data_ptr()

    # No check_valid kwarg forwarded to moe_expand_input_dynamic_scaled_int8.
    assert len(calls) == 1
    assert "check_valid" not in calls[0]["kwargs"]
    assert torch.equal(calls[0]["dst_to_src"], torch.arange(rows, dtype=torch.int32))

    # Identity cache reuses storage for smaller/equal rows and grows when needed.
    first_id_ptr = calls[0]["dst_to_src"].data_ptr()
    pack_routed_rows(hidden_states[:3], topk_weights[:3], topk_ids[:3])
    assert calls[1]["dst_to_src"].data_ptr() == first_id_ptr

    # Verify activations, scale, and (topk_weights, topk_ids) order roundtrip.
    expected_q = (
        (torch.arange(rows * hidden, dtype=torch.int32) % 251 - 125)
        .to(torch.int8)
        .view(rows, hidden)
    )
    expected_scale = torch.linspace(0.25, 1.75, rows, dtype=torch.float32)
    assert torch.equal(packed.packet[:, :hidden], expected_q)
    packed_scale = (
        packed.packet[:, packed.layout.scale_offset : packed.layout.ids_offset]
        .view(torch.float32)
        .squeeze(-1)
    )
    assert torch.equal(packed_scale, expected_scale)
    unpacked_weights, unpacked_ids = unpack_routed_metadata(
        packed.packet, hidden, top_k
    )
    assert unpacked_weights.dtype == torch.float32
    assert unpacked_ids.dtype == torch.int32
    assert torch.equal(unpacked_weights, topk_weights)
    assert torch.equal(unpacked_ids, topk_ids)


def test_pack_routed_rows_empty_skips_quant(monkeypatch):
    calls = _mock_quantize(monkeypatch)
    hidden, top_k = 64, 6
    packed = pack_routed_rows(
        torch.empty((0, hidden), dtype=torch.bfloat16),
        torch.empty((0, top_k), dtype=torch.float32),
        torch.empty((0, top_k), dtype=torch.int32),
    )
    assert calls == []
    assert packed.packet.shape == (
        0,
        RoutedPacketLayout.from_dims(hidden, top_k).row_bytes,
    )
    assert packed.wire_buffer.numel() == 0


def test_pack_routed_rows_validation():
    h = torch.randn((4, 64), dtype=torch.bfloat16)
    w = torch.rand((4, 6), dtype=torch.float32)
    ids = torch.zeros((4, 6), dtype=torch.int32)

    # Swapped (topk_ids, topk_weights) must fail loudly instead of silent truncation.
    with pytest.raises(ValueError, match="topk_weights must be torch.float32"):
        pack_routed_rows(h, ids, w)
    with pytest.raises(ValueError, match="topk_ids must be torch.int32"):
        pack_routed_rows(h, w, ids.to(torch.int64))
    with pytest.raises(ValueError, match="2D"):
        pack_routed_rows(h.reshape(-1), w, ids)
    with pytest.raises(ValueError, match="Invalid routed packet dims"):
        pack_routed_rows(torch.randn((4, 62), dtype=torch.bfloat16), w, ids)
    with pytest.raises(ValueError, match="match hidden_states rows"):
        pack_routed_rows(h, w[:2], ids[:2])
    with pytest.raises(ValueError, match="match hidden_states rows"):
        pack_routed_rows(h, w[:, :4], ids)

    with pytest.raises(ValueError):
        unpack_routed_metadata(torch.zeros((4, 60), dtype=torch.int8), 64, 6)
    with pytest.raises(ValueError):
        unpack_routed_metadata(torch.zeros((4, 128), dtype=torch.float32), 64, 6)
    with pytest.raises(ValueError):
        unpack_routed_metadata(torch.zeros((128,), dtype=torch.int8), 64, 6)


# ---------------------------------------------------------------------------
# aligned_packet_gather
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("packet", "rows_per_rank", "ranks", "rank_in_group"),
    [
        (torch.zeros((16,), dtype=torch.int8), [1, 1], [0, 1], 0),  # 1D
        (torch.zeros((1, 2, 4), dtype=torch.int8), [1, 1], [0, 1], 0),  # 3D
        (torch.zeros((1, 16), dtype=torch.int8), [], [], 0),  # empty group
        (torch.zeros((1, 16), dtype=torch.int8), [1, 1], [0], 0),  # length mismatch
        (torch.zeros((1, 16), dtype=torch.int8), [1, 1], [0, 1], -1),  # negative rank
        (torch.zeros((1, 16), dtype=torch.int8), [1, 1], [0, 1], 2),  # oob rank
        (torch.zeros((1, 0), dtype=torch.int8), [1, 1], [0, 1], 0),  # row_bytes == 0
        (torch.zeros((1, 16), dtype=torch.int8), [1, -1], [0, 1], 0),  # negative count
        (torch.zeros((2, 16), dtype=torch.int8), [1, 1], [0, 1], 0),  # row mismatch
        (torch.zeros((1, 16), dtype=torch.float32), [1, 1], [0, 1], 0),  # bad dtype
        (
            torch.zeros((2, 32), dtype=torch.int8)[:, ::2],
            [2, 2],
            [0, 1],
            0,
        ),  # non-contiguous
    ],
)
def test_aligned_packet_gather_validation(packet, rows_per_rank, ranks, rank_in_group):
    with pytest.raises(ValueError):
        aligned_packet_gather(packet, rows_per_rank, ranks, rank_in_group, None)


def test_empty_aligned_bytes_rejects_multi_byte_dtype():
    with pytest.raises(ValueError, match="1-byte dtype"):
        packed_mod._empty_aligned_bytes(
            512, device=torch.device("cpu"), dtype=torch.float32
        )


def test_aligned_packet_gather_single_rank_and_all_zero(monkeypatch):
    def fail_collective(*args, **kwargs):
        raise AssertionError("collective should not be called")

    monkeypatch.setattr(packed_mod.ixfd, "all_gather_into_tensor", fail_collective)
    monkeypatch.setattr(packed_mod.ixfd, "broadcast", fail_collective)

    single = _pattern(3, 64, seed=1)
    assert aligned_packet_gather(single, [3], [0], 0, None) is single

    zero = torch.empty((0, 64), dtype=torch.int8)
    assert aligned_packet_gather(zero, [0, 0, 0, 0], [0, 4, 8, 12], 1, None) is zero


def test_aligned_packet_gather_equal_aligned_and_prealigned_reuse(monkeypatch):
    _mock_quantize(monkeypatch)
    ranks = [0, 4, 8, 12]

    # Case 1: Equal rows already 512B aligned (8 * 64 = 512) -> zero-copy receive.
    peers = [_pattern(8, 64, seed=i) for i in range(4)]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=1)
    out = aligned_packet_gather(peers[1], [8, 8, 8, 8], ranks, 1, {"ranks": ranks})
    assert [e["op"] for e in events] == ["all_gather"]
    assert torch.equal(out, torch.cat(peers, dim=0))
    assert (
        out.untyped_storage().data_ptr()
        == events[0]["wire"].untyped_storage().data_ptr()
    )
    assert out.data_ptr() == events[0]["wire"].data_ptr()

    # Case 2: Equal rows with tail > 0 using PackedRoutedRows -> zero-copy reuse of wire_buffer.
    rows, hidden, top_k = 5, 64, 6
    packed_peers = [
        pack_routed_rows(
            torch.randn((rows, hidden), dtype=torch.bfloat16),
            torch.rand((rows, top_k), dtype=torch.float32),
            torch.full((rows, top_k), i, dtype=torch.int32),
        )
        for i in range(4)
    ]
    events = _make_fake_ixfd(
        monkeypatch, [p.packet for p in packed_peers], rank_in_group=2
    )
    out = aligned_packet_gather(packed_peers[2], [rows] * 4, ranks, 2, {"ranks": ranks})
    assert [e["op"] for e in events] == ["all_gather"]
    assert events[0]["send_buf"].data_ptr() == packed_peers[2].wire_buffer.data_ptr()
    assert torch.equal(out, torch.cat([p.packet for p in packed_peers], dim=0))


def test_aligned_packet_gather_equal_fallback_fpad_and_single_contiguous(monkeypatch):
    ranks = [0, 4, 8, 12]
    # 5 * 64 = 320 -> pad 192 bytes, plain 2D tensor falls back to F.pad.
    peers = [_pattern(5, 64, seed=i) for i in range(4)]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=0)

    cat_called = False
    orig_cat = torch.cat

    def spy_cat(*args, **kwargs):
        nonlocal cat_called
        cat_called = True
        return orig_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", spy_cat)
    out = aligned_packet_gather(peers[0], [5, 5, 5, 5], ranks, 0, {"ranks": ranks})
    assert [e["op"] for e in events] == ["all_gather"]
    assert events[0]["send_buf"].numel() == 512
    assert events[0]["send_buf"].data_ptr() % 512 == 0
    assert not cat_called
    assert torch.equal(out, orig_cat(peers, dim=0))


def test_aligned_packet_gather_misaligned_pointer_fallback(monkeypatch):
    ranks = [0, 4, 8, 12]
    # Allocate a 512B-aligned backing buffer, then slice row [1:9] (offset 64B).
    raw = packed_mod._empty_aligned_bytes(
        10 * 64, device=torch.device("cpu"), dtype=torch.int8
    )
    raw.copy_(torch.arange(10 * 64, dtype=torch.int32).remainder(127).to(torch.int8))
    misaligned = raw.view(10, 64)[1:9]
    assert misaligned.is_contiguous()
    assert misaligned.numel() == 512  # tail == 0
    assert misaligned.data_ptr() % 512 == 64

    peers = [_pattern(8, 64, seed=i) for i in range(4)]
    peers[1] = misaligned
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=1)
    out = aligned_packet_gather(misaligned, [8, 8, 8, 8], ranks, 1, {"ranks": ranks})
    assert [e["op"] for e in events] == ["all_gather"]
    sent = events[0]["send_buf"]
    assert sent.data_ptr() % 512 == 0
    assert sent.data_ptr() != misaligned.data_ptr()
    assert torch.equal(out, torch.cat(peers, dim=0))


def test_aligned_packet_gather_uneven_rows_equal_wire_uses_all_gather(monkeypatch):
    ranks = [0, 4, 8, 12]
    rows_per_rank = [1, 2, 3, 4]
    peers = [
        _pattern(r, 17, seed=i, dtype=torch.uint8) for i, r in enumerate(rows_per_rank)
    ]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=2)
    out = aligned_packet_gather(peers[2], rows_per_rank, ranks, 2, {"ranks": ranks})
    assert [e["op"] for e in events] == ["all_gather"]
    assert torch.equal(out, torch.cat(peers, dim=0))


@pytest.mark.parametrize("rank_in_group", [0, 1])
def test_aligned_packet_gather_ragged_broadcast_skips_empty_ranks(
    monkeypatch, rank_in_group
):
    ranks = [0, 4, 8, 12]
    rows_per_rank = [0, 9, 0, 17]
    peers = [_pattern(r, 64, seed=i) for i, r in enumerate(rows_per_rank)]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=rank_in_group)
    out = aligned_packet_gather(
        peers[rank_in_group], rows_per_rank, ranks, rank_in_group, {"ranks": ranks}
    )
    assert [e["op"] for e in events] == ["broadcast", "broadcast"]
    assert [e["root"] for e in events] == [4, 12]
    assert torch.equal(out, torch.cat(peers, dim=0))


@pytest.mark.parametrize(
    ("rows_per_rank", "row_bytes", "rank_in_group", "expected_op"),
    [
        ([0, 0, 513, 0], 1, 2, "broadcast"),
        ([4088, 4088, 0, 17], 5184, 3, "broadcast"),
        ([4088, 4088, 4088, 17], 5184, 3, "all_gather"),
        ([4088, 4088, 4088, 0], 5184, 3, "all_gather"),
    ],
    ids=[
        "single-nonempty-rank-broadcast",
        "trailing-unaligned-rank-broadcast",
        "trailing-unaligned-rank-padded-allgather",
        "trailing-empty-rank-padded-allgather",
    ],
)
def test_aligned_packet_gather_zero_copy_when_no_internal_holes(
    monkeypatch, rows_per_rank, row_bytes, rank_in_group, expected_op
):
    ranks = [0, 4, 8, 12]
    peers = [
        torch.full((r, row_bytes), (i + 1) * 7, dtype=torch.int8)
        for i, r in enumerate(rows_per_rank)
    ]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=rank_in_group)
    out = aligned_packet_gather(
        peers[rank_in_group], rows_per_rank, ranks, rank_in_group, {"ranks": ranks}
    )
    assert all(e["op"] == expected_op for e in events)
    wire_tensor = (
        events[0]["wire"] if expected_op == "all_gather" else events[0]["chunk"]
    )
    assert out.untyped_storage().data_ptr() == wire_tensor.untyped_storage().data_ptr()
    assert out.shape == (sum(rows_per_rank), row_bytes)
    assert torch.equal(out, torch.cat(peers, dim=0))


@pytest.mark.parametrize(
    ("rows_per_rank", "row_bytes", "expect_all_gather"),
    [
        # DP4: threshold is sum(wire) >= 3 * max(wire) (fill >= 0.75)
        ([4088, 4088, 4088, 4080], 5184, True),
        ([4088, 4088, 4088, 17], 5184, True),
        ([0, 4088, 4088, 4088], 5184, True),
        ([4088, 4088, 2048, 2048], 5184, True),
        ([4088, 2560, 2560, 2560], 5184, False),
        ([1152, 2304, 2304, 3456], 5184, False),
        ([4088, 0, 0, 0], 5184, False),
        # DP2: any two non-empty ranks satisfy sum(wire) >= 1 * max(wire)
        ([16, 4], 64, True),
        ([16, 0], 64, False),
        # DP8: threshold is sum(wire) >= 7 * max(wire) (fill >= 0.875)
        ([1024] * 7 + [6], 4176, True),
        ([1024] * 7 + [0], 4176, True),
        ([1024] * 6 + [6, 6], 4176, False),
    ],
)
def test_aligned_packet_gather_routing_policy(
    rows_per_rank, row_bytes, expect_all_gather
):
    wire_bytes = [
        packed_mod._align(r * row_bytes, packed_mod._WIRE_ALIGN_BYTES)
        for r in rows_per_rank
    ]
    assert packed_mod._should_use_all_gather(wire_bytes) is expect_all_gather
    assert packed_mod._uses_ragged_broadcast(rows_per_rank, row_bytes) is (
        not expect_all_gather
    )


@pytest.mark.parametrize("rank_in_group", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "rows_per_rank",
    [
        [0, 16, 16, 16],  # leading empty rank under padded all_gather
        [16, 8, 16, 16],  # internal hole (all 512B-aligned payloads, must strip!)
        [13, 14, 15, 16],  # unaligned ragged payloads
    ],
)
def test_aligned_packet_gather_padded_allgather_strips_internal_holes(
    monkeypatch, rows_per_rank, rank_in_group
):
    ranks = [0, 4, 8, 12]
    row_bytes = 64  # 8 rows == 512 B
    peers = [_pattern(r, row_bytes, seed=i) for i, r in enumerate(rows_per_rank)]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=rank_in_group)
    out = aligned_packet_gather(
        peers[rank_in_group], rows_per_rank, ranks, rank_in_group, {"ranks": ranks}
    )
    assert [e["op"] for e in events] == ["all_gather"]
    assert events[0]["send_buf"].numel() == 16 * row_bytes
    assert events[0]["send_buf"].data_ptr() % 512 == 0
    assert (
        out.untyped_storage().data_ptr()
        != events[0]["wire"].untyped_storage().data_ptr()
    )
    assert torch.equal(out, torch.cat(peers, dim=0))


def test_aligned_packet_gather_padded_allgather_reuses_max_rank_wire_buffer(
    monkeypatch,
):
    _mock_quantize(monkeypatch)
    ranks = [0, 4, 8, 12]
    rows_per_rank = [13, 14, 15, 17]
    hidden, top_k = 64, 6
    packed_peers = [
        pack_routed_rows(
            torch.randn((r, hidden), dtype=torch.bfloat16),
            torch.rand((r, top_k), dtype=torch.float32),
            torch.full((r, top_k), i, dtype=torch.int32),
        )
        for i, r in enumerate(rows_per_rank)
    ]
    # Max rank (rank 3, 17 rows) reuses its pre-aligned wire_buffer zero-copy.
    events_max = _make_fake_ixfd(
        monkeypatch, [p.packet for p in packed_peers], rank_in_group=3
    )
    out_max = aligned_packet_gather(
        packed_peers[3], rows_per_rank, ranks, 3, {"ranks": ranks}
    )
    assert [e["op"] for e in events_max] == ["all_gather"]
    assert (
        events_max[0]["send_buf"].data_ptr() == packed_peers[3].wire_buffer.data_ptr()
    )
    assert torch.equal(out_max, torch.cat([p.packet for p in packed_peers], dim=0))

    # Shorter rank (rank 0, 13 rows) allocates a padded 512B-aligned send_buf.
    events_short = _make_fake_ixfd(
        monkeypatch, [p.packet for p in packed_peers], rank_in_group=0
    )
    out_short = aligned_packet_gather(
        packed_peers[0], rows_per_rank, ranks, 0, {"ranks": ranks}
    )
    assert [e["op"] for e in events_short] == ["all_gather"]
    assert events_short[0]["send_buf"].numel() == packed_peers[3].wire_buffer.numel()
    assert events_short[0]["send_buf"].data_ptr() % 512 == 0
    assert torch.equal(out_short, torch.cat([p.packet for p in packed_peers], dim=0))


# ---------------------------------------------------------------------------
# maybe_run_packed_prefill_experts gating & end-to-end orchestration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sizes, rank, expected_gate_rows, expected_start",
    [
        # gathered_rows <= 512: pad to gathered_rows at baseline row offset.
        ([8, 0, 11, 1], 2, 20, 8),
        # gathered_rows > 512 and local <= 512: tail-pad to 513 at offset 0.
        ([8, 17, 0, 499], 1, 513, 0),
        ([8, 512, 0, 1], 1, 513, 0),
        ([4088, 4088, 4088, 17], 3, 513, 0),
        # local > 512 or local == gathered_rows: run directly with zero copy.
        ([8, 513, 0, 1], 1, 513, 0),
        ([0, 17, 0, 0], 1, 17, 0),
    ],
)
def test_packed_gate_keeps_small_ranks_on_baseline_batch_shape(
    sizes, rank, expected_gate_rows, expected_start
):
    rows = sizes[rank]
    hidden = torch.arange(rows * 4, dtype=torch.bfloat16).reshape(rows, 4)

    def gate(x):
        return x.float() + x.shape[0], None

    mock_gate = MagicMock(side_effect=gate)
    logits = packed_mod._packed_gate_logits(mock_gate, hidden, sizes, rank)

    (gate_input,) = mock_gate.call_args.args
    assert gate_input.shape == (expected_gate_rows, 4)
    if rows != expected_gate_rows:
        assert torch.equal(gate_input[expected_start : expected_start + rows], hidden)
        assert not gate_input[:expected_start].count_nonzero()
        assert not gate_input[expected_start + rows :].count_nonzero()
    else:
        assert gate_input is hidden
    assert torch.equal(logits, hidden.float() + expected_gate_rows)


def test_packed_gate_rejects_empty_local_rows():
    mock_gate = MagicMock()
    with pytest.raises(ValueError, match="non-empty"):
        packed_mod._packed_gate_logits(
            mock_gate, torch.empty((0, 4), dtype=torch.bfloat16), [0, 17], 0
        )
    mock_gate.assert_not_called()


def test_expand_packed_routed_rows_allocates_and_forwards(monkeypatch):
    recorded = {}

    def fake_expand(**kwargs):
        recorded.update(kwargs)
        kwargs["output"].fill_(7)
        kwargs["output_scale"].fill_(0.5)

    monkeypatch.setattr(packed_mod.ops, "moe_expand_input_ep", fake_expand)
    packet = torch.zeros((4, 288), dtype=torch.int8)
    src_to_expert = torch.arange(8, dtype=torch.int32)
    q, scale = packed_mod.expand_packed_routed_rows(packet, 256, src_to_expert, 6, 2)
    assert q.shape == (6, 256) and q.dtype == torch.int8
    assert scale.shape == (6,) and scale.dtype == torch.float32
    assert torch.all(q == 7)
    assert torch.all(scale == 0.5)
    assert recorded["hidden_states"] is packet
    assert recorded["src_to_expert_row"] is src_to_expert
    assert recorded["expand_tokens"] == 6
    assert recorded["topk"] == 2
    assert recorded["packed_scale_offset"] == 256


def _make_stub_moe_layer(*, top_k=6, hidden=64, supports_packed=True):
    method = SimpleNamespace(
        supports_packed_int8_prefill=supports_packed,
        is_monolithic=False,
    )
    routed_experts = SimpleNamespace(
        top_k=top_k,
        quant_method=method,
        expert_map=torch.arange(4),
        custom_routing_function=None,
        forward_modular=MagicMock(
            side_effect=lambda x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input: torch.zeros((x[0].shape[0], hidden), dtype=x[2])
        ),
    )
    router = SimpleNamespace(
        select_experts=MagicMock(
            side_effect=lambda hidden_states,
            router_logits,
            topk_indices_dtype,
            input_ids: (
                torch.full((hidden_states.shape[0], top_k), 0.5, dtype=torch.float32),
                torch.zeros((hidden_states.shape[0], top_k), dtype=topk_indices_dtype),
            )
        )
    )
    gate = MagicMock(
        side_effect=lambda x: (torch.zeros((x.shape[0], 16), dtype=torch.float32), None)
    )
    moe_config = SimpleNamespace(
        pcp_size=1,
        is_sequence_parallel=False,
        moe_parallel_config=SimpleNamespace(enable_eplb=False),
    )
    runner = SimpleNamespace(
        _quant_method=method,
        routed_experts=routed_experts,
        router=router,
        gate=gate,
        moe_config=moe_config,
        _ilu_elastic_ep=False,
    )
    moe_layer = SimpleNamespace(
        experts=runner,
        gate=gate,
        _router_input_ids=lambda r, ids: ids,
    )
    ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(all_ranks_decode_only=False),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    ranks = [0, 4]
    dist_group = SimpleNamespace(
        ranks=ranks,
        rank_in_group=0,
        device_communicator=SimpleNamespace(ixfd_group={"ranks": ranks}),
    )
    return moe_layer, ctx, dist_group


@pytest.mark.parametrize(
    "ineligible_reason",
    [
        "unsupported_method",
        "wrapped_modular_method",
        "monolithic_method",
        "no_expert_map",
        "hidden_mismatch",
        "skip_padding",
        "elastic_ep",
        "pcp",
        "no_dp_metadata",
        "decode_only",
        "decode_none",
        "cudagraph_mode",
        "stream_capturing",
        "sequence_parallel",
        "eplb",
        "custom_routing",
        "smooth_scales",
        "no_comm",
        "no_ixfd_group",
        "non_bf16",
    ],
)
def test_maybe_run_packed_prefill_experts_gating_matrix(monkeypatch, ineligible_reason):
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    moe_layer, ctx, dist_group = _make_stub_moe_layer()
    hidden_states = torch.randn((4, 64), dtype=torch.bfloat16)

    if ineligible_reason == "unsupported_method":
        moe_layer.experts.routed_experts.quant_method.supports_packed_int8_prefill = (
            False
        )
    elif ineligible_reason == "wrapped_modular_method":
        inner = moe_layer.experts.routed_experts.quant_method
        wrapped = SimpleNamespace(old_quant_method=inner, is_monolithic=False)
        moe_layer.experts.routed_experts.quant_method = wrapped
        moe_layer.experts._quant_method = wrapped
    elif ineligible_reason == "monolithic_method":
        moe_layer.experts.routed_experts.quant_method.is_monolithic = True
    elif ineligible_reason == "no_expert_map":
        moe_layer.experts.routed_experts.expert_map = None
    elif ineligible_reason == "hidden_mismatch":
        moe_layer.experts.routed_experts.quant_method.gemm1_info = SimpleNamespace(
            get_k=lambda: 128
        )
    elif ineligible_reason == "skip_padding":
        monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    elif ineligible_reason == "elastic_ep":
        moe_layer.experts._ilu_elastic_ep = True
    elif ineligible_reason == "pcp":
        moe_layer.experts.moe_config.pcp_size = 2
    elif ineligible_reason == "no_dp_metadata":
        ctx.dp_metadata = None
    elif ineligible_reason == "decode_only":
        ctx.dp_metadata.all_ranks_decode_only = True
    elif ineligible_reason == "decode_none":
        ctx.dp_metadata.all_ranks_decode_only = None
    elif ineligible_reason == "cudagraph_mode":
        ctx.cudagraph_runtime_mode = CUDAGraphMode.FULL
    elif ineligible_reason == "stream_capturing":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif ineligible_reason == "sequence_parallel":
        moe_layer.experts.moe_config.is_sequence_parallel = True
    elif ineligible_reason == "eplb":
        moe_layer.experts.moe_config.moe_parallel_config.enable_eplb = True
    elif ineligible_reason == "custom_routing":
        moe_layer.experts.routed_experts.custom_routing_function = lambda *a: a
    elif ineligible_reason == "smooth_scales":
        moe_layer.experts.routed_experts.w13_input_scale = torch.ones((1, 64))
    elif ineligible_reason == "no_comm":
        dist_group.device_communicator = None
    elif ineligible_reason == "no_ixfd_group":
        dist_group.device_communicator.ixfd_group = None
    elif ineligible_reason == "non_bf16":
        hidden_states = hidden_states.to(torch.float16)

    result = maybe_run_packed_prefill_experts(
        moe_layer, hidden_states, None, ctx, dist_group, [4, 4]
    )
    assert result is None
    moe_layer.experts.gate.assert_not_called()
    moe_layer.experts.routed_experts.forward_modular.assert_not_called()


def test_maybe_run_packed_prefill_local_zero_rows_and_fixed_ragged_log(monkeypatch):
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    _mock_quantize(monkeypatch)
    moe_layer, ctx, dist_group = _make_stub_moe_layer(top_k=6, hidden=64)
    layout = RoutedPacketLayout.from_dims(64, 6)
    peers = [
        torch.empty((0, layout.row_bytes), dtype=torch.int8),
        _pattern(4, layout.row_bytes, seed=3),
    ]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=0)
    info_once_calls = []
    monkeypatch.setattr(
        packed_mod.logger,
        "info_once",
        lambda *args, **kwargs: info_once_calls.append((args, kwargs)),
    )

    hidden_states = torch.empty((0, 64), dtype=torch.bfloat16)
    out = maybe_run_packed_prefill_experts(
        moe_layer, hidden_states, None, ctx, dist_group, [0, 4]
    )
    assert out is not None
    assert out.shape == (4, 64)
    assert out.dtype == torch.bfloat16
    # Local 0 rows skips gate/router but still participates in collective & forward_modular.
    moe_layer.experts.gate.assert_not_called()
    moe_layer.experts.router.select_experts.assert_not_called()
    assert [e["op"] for e in events] == ["broadcast"]

    fm_kwargs = moe_layer.experts.routed_experts.forward_modular.call_args.kwargs
    packet_arg, scale_offset_arg, out_dtype_arg = fm_kwargs["x"]
    assert packet_arg.shape == (4, layout.row_bytes)
    assert scale_offset_arg == 64
    assert out_dtype_arg == torch.bfloat16
    assert fm_kwargs["topk_weights"].shape == (4, 6)
    assert fm_kwargs["topk_ids"].shape == (4, 6)
    assert fm_kwargs["shared_experts"] is None
    assert fm_kwargs["shared_experts_input"] is None

    # Ragged log uses a fixed message without dynamic sizes args.
    assert (
        ("Packed INT8 Prefill ragged dispatch active",),
        {},
    ) in info_once_calls


def test_maybe_run_packed_prefill_equal_wire_does_not_log_ragged(monkeypatch):
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    _mock_quantize(monkeypatch)
    moe_layer, ctx, dist_group = _make_stub_moe_layer(top_k=6, hidden=64)
    layout = RoutedPacketLayout.from_dims(64, 6)
    # 1 * 128 = 128 -> wire 512; 2 * 128 = 256 -> wire 512 (equal wire => AllGather, not ragged).
    peers = [
        _pattern(1, layout.row_bytes, seed=1),
        _pattern(2, layout.row_bytes, seed=2),
    ]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=0)
    info_once_calls = []
    monkeypatch.setattr(
        packed_mod.logger,
        "info_once",
        lambda *args, **kwargs: info_once_calls.append(args),
    )

    out = maybe_run_packed_prefill_experts(
        moe_layer,
        torch.randn((1, 64), dtype=torch.bfloat16),
        None,
        ctx,
        dist_group,
        [1, 2],
    )
    assert out is not None
    assert [e["op"] for e in events] == ["all_gather"]
    assert all("ragged" not in call[0] for call in info_once_calls)


def test_maybe_run_packed_prefill_high_fill_ragged_uses_allgather_no_ragged_log(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    _mock_quantize(monkeypatch)
    moe_layer, ctx, dist_group = _make_stub_moe_layer(top_k=6, hidden=64)
    ranks = [0, 4, 8, 12]
    dist_group.ranks = ranks
    dist_group.rank_in_group = 0
    dist_group.device_communicator.ixfd_group = {"ranks": ranks}
    layout = RoutedPacketLayout.from_dims(64, 6)
    # 16*128=2048, 12*128=1536 -> sum=7680 >= 3*2048=6144 => padded AllGather.
    rows_per_rank = [16, 16, 16, 12]
    peers = [_pattern(r, layout.row_bytes, seed=i) for i, r in enumerate(rows_per_rank)]
    events = _make_fake_ixfd(monkeypatch, peers, rank_in_group=0)
    info_once_calls = []
    monkeypatch.setattr(
        packed_mod.logger,
        "info_once",
        lambda *args, **kwargs: info_once_calls.append(args),
    )

    out = maybe_run_packed_prefill_experts(
        moe_layer,
        torch.randn((16, 64), dtype=torch.bfloat16),
        None,
        ctx,
        dist_group,
        rows_per_rank,
    )
    assert out is not None
    assert out.shape == (sum(rows_per_rank), 64)
    assert [e["op"] for e in events] == ["all_gather"]
    assert all("ragged" not in call[0] for call in info_once_calls)


# ---------------------------------------------------------------------------
# IxInferW4A8Backend and shared online MoE Method contracts
# ---------------------------------------------------------------------------


def _make_backend(
    cls,
    arch: str,
    layout: str,
    *,
    w13_k_padded=None,
    w2_k_padded=None,
    local_num_experts: int = 2,
    global_num_experts: int = 4,
    activation: str = "silu",
    limit: float | None = 7.0,
):
    config = MoEComputeConfig(
        hidden=256,
        intermediate=256,
        local_num_experts=local_num_experts,
        global_num_experts=global_num_experts,
        ep_rank=0,
        activation=activation,
        limit=limit,
        w13_k_padded=w13_k_padded,
        w2_k_padded=w2_k_padded,
    )
    selection = MoEComputeSelection(cls.name, layout, arch)
    return cls(config, selection)


def test_backend_packed_prefill_capability_flags():
    nn_v2 = _make_backend(IxInferW4A8Backend, "ivcore11", "NN")
    padded_nn_v2 = _make_backend(IxInferW4A8Backend, "ivcore11", "NN", w13_k_padded=320)
    tn_v2_11 = _make_backend(IxInferW4A8Backend, "ivcore11", "TN")
    tn_v2_single_local = _make_backend(
        IxInferW4A8Backend,
        "ivcore11",
        "TN",
        local_num_experts=1,
        global_num_experts=4,
    )
    tn_v2_30 = _make_backend(IxInferW4A8Backend, "ivcore30", "TN")
    nn_v1 = _make_backend(IxInferW4A8NNV1Backend, "ivcore11", "NN")
    ixmm = _make_backend(IxMMW4A8Backend, "ivcore11", "NN")

    assert nn_v2.supports_packed_int8_prefill is True
    assert nn_v2.supports_prequantized_int8 is True
    assert nn_v1.supports_prequantized_int8 is False
    assert padded_nn_v2.supports_packed_int8_prefill is False
    assert tn_v2_11.supports_packed_int8_prefill is True
    assert tn_v2_single_local.supports_packed_int8_prefill is False
    assert tn_v2_30.supports_packed_int8_prefill is False
    assert nn_v1.supports_packed_int8_prefill is True
    assert ixmm.supports_packed_int8_prefill is False
    assert ixmm.supports_prequantized_int8 is True


@pytest.mark.parametrize(("layout", "expected"), [("TN", False), ("NN", True)])
@pytest.mark.parametrize(("ep_rank", "local_experts"), [(0, 2), (1, 1)])
def test_single_expert_on_peer_capability_by_layout(
    layout, expected, ep_rank, local_experts
):
    method = IluMxfp4MoEMethod.__new__(IluMxfp4MoEMethod)
    method.selection = MoEComputeSelection("ixinfer_w4a8", layout, "ivcore11")
    moe_config = SimpleNamespace(
        hidden_dim=256,
        intermediate_size_per_partition=256,
        intermediate_size_per_partition_unpadded=256,
        ep_rank=ep_rank,
        ep_size=2,
        num_experts=3,
    )
    method.moe = moe_config
    layer = SimpleNamespace(
        moe_config=moe_config,
        local_num_experts=local_experts,
        global_num_experts=3,
        activation="silu",
        apply_router_weight_on_input=False,
    )
    method._compute = IxInferW4A8Backend(
        method._compute_config(layer), method.selection
    )
    assert method.supports_packed_int8_prefill is expected
    if layout == "TN" and local_experts >= 2:
        moe_config.num_experts = 4
        assert method.supports_packed_int8_prefill is True


@pytest.mark.parametrize(
    "method_cls",
    [
        IluMxfp4MoEMethod,
        IluFp8MoEMethod,
        IluMxFp8MoEMethod,
        IluModelOptNvFp4MoEMethod,
        IluNativeToW4A8MoEMethod,
    ],
)
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16])
def test_shared_method_apply_packed_tuple_protocol(method_cls, output_dtype):
    method = method_cls.__new__(method_cls)
    method._compute = None
    assert method.supports_packed_int8_prefill is False
    method._runtime_weights = object()

    captured = {}

    class StubCompute:
        hidden = 256
        selection = MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11")
        supports_packed_int8_prefill = True
        supports_prequantized_int8 = False
        supports_prequantized_fp8 = False

        def workspace_spec(self, rows, dtype, *, skip_sort):
            captured["workspace_args"] = (rows, dtype, skip_sort)
            return SimpleNamespace(allocate=lambda device: ("ws", device))

        def run_standard(self, x, weights, topk_weights, topk_ids, expert_map, **kw):
            captured["run_standard"] = (
                x,
                weights,
                topk_weights,
                topk_ids,
                expert_map,
                kw,
            )
            return kw["output"]

    method._compute = StubCompute()
    assert method.supports_packed_int8_prefill is True
    layer = SimpleNamespace(expert_map=None)
    packet = torch.zeros((4, 288), dtype=torch.int8)
    weights = torch.ones((4, 6), dtype=torch.float32)
    ids = torch.zeros((4, 6), dtype=torch.int32)

    out = method.apply(layer, (packet, 256, output_dtype), weights, ids, None, None)
    assert out.shape == (4, 256)
    assert out.dtype == output_dtype
    assert captured["workspace_args"] == (24, output_dtype, False)
    kw = captured["run_standard"][5]
    assert kw["quantized_input"] == (packet, 256)
    assert kw["output"] is out

    method._compute.supports_packed_int8_prefill = False
    assert method.supports_packed_int8_prefill is False


def test_shared_method_apply_rejects_invalid_packed_inputs():
    method = MoEComputeBindingMixin()
    method._runtime_weights = object()
    method._compute = SimpleNamespace(
        hidden=256,
        supports_packed_int8_prefill=True,
        supports_prequantized_int8=False,
        supports_prequantized_fp8=False,
    )
    layer = SimpleNamespace(expert_map=None)
    weights = torch.ones((4, 6), dtype=torch.float32)
    ids = torch.zeros((4, 6), dtype=torch.int32)
    valid_packet = torch.zeros((4, 288), dtype=torch.int8)

    bad_inputs = [
        (valid_packet, 256),  # wrong tuple length
        (valid_packet.to(torch.uint8), 256, torch.bfloat16),  # wrong dtype
        (valid_packet.view(-1), 256, torch.bfloat16),  # non-2D
        (
            torch.zeros((4, 576), dtype=torch.int8)[:, ::2],
            256,
            torch.bfloat16,
        ),  # non-contig
        (valid_packet, 128, torch.bfloat16),  # wrong scale offset
        (valid_packet, torch.ones(4), torch.bfloat16),  # non-int scale offset
        (
            torch.zeros((4, 256), dtype=torch.int8),
            256,
            torch.bfloat16,
        ),  # width < hidden+4
        (
            torch.zeros((4, 264), dtype=torch.int8),
            256,
            torch.bfloat16,
        ),  # width % 16 != 0
        (valid_packet, 256, torch.float32),  # unsupported output dtype
    ]
    for bad_x in bad_inputs:
        with pytest.raises(ValueError):
            method.apply(layer, bad_x, weights, ids, None, None)

    method._compute.supports_packed_int8_prefill = False
    with pytest.raises(ValueError):
        method.apply(
            layer, (valid_packet, 256, torch.bfloat16), weights, ids, None, None
        )

    method._compute = None
    with pytest.raises(RuntimeError, match="weights have not been finalized"):
        method.apply(
            layer, (valid_packet, 256, torch.bfloat16), weights, ids, None, None
        )


def _make_stub_weights(backend):
    w13_shape, w13_scale_shape = backend.weight_spec.shapes(2, 512, 256)
    w2_shape, w2_scale_shape = backend.weight_spec.shapes(2, 256, 256)
    return SimpleNamespace(
        w13_weight=torch.zeros(w13_shape, dtype=torch.int8),
        w13_weight_scale=torch.ones(w13_scale_shape, dtype=torch.float32),
        w2_weight=torch.zeros(w2_shape, dtype=torch.int8),
        w2_weight_scale=torch.ones(w2_scale_shape, dtype=torch.float32),
    )


@pytest.mark.parametrize("backend_cls", [IxInferW4A8NNV1Backend, IxInferW4A8Backend])
def test_ixinfer_w4a8_run_standard_packed_validation_and_empty(
    monkeypatch, backend_cls
):
    backend = _make_backend(backend_cls, "ivcore11", "NN")
    weights = _make_stub_weights(backend)

    packet = torch.zeros((4, 288), dtype=torch.int8)
    topk_w = torch.ones((4, 2), dtype=torch.float32)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    out_buf = torch.empty((4, 256), dtype=torch.bfloat16)
    ws = backend.workspace_spec(topk_ids.numel(), torch.bfloat16).allocate(
        packet.device
    )

    unsupported = _make_backend(backend_cls, "ivcore11", "NN", w13_k_padded=320)
    with pytest.raises(ValueError, match="does not support packed INT8 prefill"):
        unsupported.run_standard(
            packet,
            weights,
            topk_w,
            topk_ids,
            None,
            workspace=ws,
            output=out_buf,
            quantized_input=(packet, 256),
        )
    with pytest.raises(ValueError):
        backend.run_standard(
            packet,
            weights,
            topk_w,
            topk_ids,
            None,
            workspace=ws,
            output=None,
            quantized_input=(packet, 256),
        )
    with pytest.raises(ValueError):
        backend.run_standard(
            packet,
            weights,
            topk_w,
            topk_ids,
            None,
            workspace=ws,
            output=out_buf,
            quantized_input=(packet[:, :264].contiguous(), 256),
        )
    with pytest.raises(ValueError):
        backend.run_standard(
            packet,
            weights,
            topk_w,
            topk_ids,
            None,
            workspace=ws,
            output=out_buf,
            quantized_input=(packet, 128),
        )
    non_contig_out = torch.empty((4, 512), dtype=torch.bfloat16)[:, ::2]
    assert not non_contig_out.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        backend.run_standard(
            packet,
            weights,
            topk_w,
            topk_ids,
            None,
            workspace=ws,
            output=non_contig_out,
            quantized_input=(packet, 256),
        )

    # Empty input x.shape[0] == 0 returns empty (0, hidden) with output dtype.
    empty_packet = torch.empty((0, 288), dtype=torch.int8)
    empty_out = torch.empty((0, 256), dtype=torch.bfloat16)
    res_empty = backend.run_standard(
        empty_packet,
        weights,
        torch.empty((0, 2), dtype=torch.float32),
        torch.empty((0, 2), dtype=torch.int32),
        None,
        workspace=ws,
        output=empty_out,
        quantized_input=(empty_packet, 256),
    )
    assert res_empty is empty_out
    assert res_empty.shape == (0, 256)
    assert res_empty.dtype == torch.bfloat16

    # decode=True with quantized_input raises ValueError.
    decode_ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(all_ranks_decode_only=True),
        attn_metadata=None,
    )
    monkeypatch.setattr(ixinfer_mod, "get_forward_context", lambda: decode_ctx)
    with pytest.raises(ValueError, match="Prefill/Mixed"):
        backend.run_standard(
            packet,
            weights,
            topk_w,
            topk_ids,
            None,
            workspace=ws,
            output=out_buf,
            quantized_input=(packet, 256),
        )

    # host_counts.sum() == 0 returns zeroed [N, hidden] BF16 output.
    prefill_ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(all_ranks_decode_only=False),
        attn_metadata=None,
    )
    monkeypatch.setattr(ixinfer_mod, "get_forward_context", lambda: prefill_ctx)
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "moe_compute_token_index_ep",
        lambda **kw: (
            torch.full((8,), -1, dtype=torch.int32),
            torch.zeros((0,), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int32),
            0,
        ),
    )
    out_buf.fill_(9.0)
    res_zero = backend.run_standard(
        packet,
        weights,
        topk_w,
        topk_ids,
        None,
        workspace=ws,
        output=out_buf,
        quantized_input=(packet, 256),
    )
    assert res_zero is out_buf
    assert res_zero.shape == (4, 256)
    assert res_zero.dtype == torch.bfloat16
    assert torch.count_nonzero(res_zero) == 0


@pytest.mark.parametrize(
    ("backend_cls", "layout", "gemm_format", "version"),
    [
        (IxInferW4A8NNV1Backend, "NN", 0, 1),
        (IxInferW4A8Backend, "NN", 0, 2),
        (IxInferW4A8Backend, "TN", 2, 2),
    ],
)
def test_ixinfer_w4a8_run_standard_packed_gemm_forwarding(
    monkeypatch, backend_cls, layout, gemm_format, version
):
    backend = _make_backend(backend_cls, "ivcore11", layout)
    weights = _make_stub_weights(backend)
    packet = torch.zeros((4, 288), dtype=torch.int8)
    topk_w = torch.ones((4, 2), dtype=torch.float32)
    topk_ids = torch.zeros((4, 2), dtype=torch.int32)
    out_buf = torch.empty((4, 256), dtype=torch.bfloat16)
    ws = backend.workspace_spec(topk_ids.numel(), torch.bfloat16).allocate(
        packet.device
    )
    prefill_ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(all_ranks_decode_only=False),
        attn_metadata=None,
    )
    monkeypatch.setattr(ixinfer_mod, "get_forward_context", lambda: prefill_ctx)

    recorded = {}
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "moe_compute_token_index_ep",
        lambda **kw: (
            torch.arange(8, dtype=torch.int32),
            torch.arange(8, dtype=torch.int32),
            torch.tensor([4, 4], dtype=torch.int32),
            torch.tensor([4, 4], dtype=torch.int32),
            8,
        ),
    )
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "moe_expand_input_ep",
        lambda **kw: recorded.setdefault("expand", kw),
    )
    gemm = MagicMock(
        side_effect=lambda **kw: (
            kw["output"]
            if kw["output"] is not None
            else torch.zeros((8, 512), dtype=kw["output_dtype"])
        )
    )
    monkeypatch.setattr(ixinfer_mod.ops, "moe_w4a8_group_gemm", gemm)
    w2_input = torch.zeros((8, 256), dtype=torch.int8)
    w2_scales = torch.ones(8, dtype=torch.float32)
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "swiglu_limit_dynamic_scaled_int8",
        lambda **kw: (w2_input, w2_scales),
    )
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "moe_output_reduce_sum",
        lambda **kw: (recorded.setdefault("reduce", kw), kw["output"].fill_(1.5))[1],
    )
    res = backend.run_standard(
        packet,
        weights,
        topk_w,
        topk_ids,
        None,
        workspace=ws,
        output=out_buf,
        quantized_input=(packet, 256),
    )
    assert res is out_buf
    assert recorded["expand"]["hidden_states"] is packet
    assert recorded["expand"]["packed_scale_offset"] == 256
    assert recorded["expand"]["expand_tokens"] == 8
    w13, w2 = (call.kwargs for call in gemm.call_args_list)
    assert w13["input"] is recorded["expand"]["output"]
    assert w13["i_scales"] is recorded["expand"]["output_scale"]
    assert w2["input"] is w2_input and w2["i_scales"] is w2_scales
    assert w13["weight"] is weights.w13_weight and w2["weight"] is weights.w2_weight
    assert w13["w_scales"] is weights.w13_weight_scale
    assert w2["w_scales"] is weights.w2_weight_scale
    for args in (w13, w2):
        assert args["format"] == gemm_format
        assert args["version"] == version
        assert args.get("enable_cuda_graph", False) is False
        assert args["group_size"] == -1
        assert args["output_dtype"] == torch.bfloat16
    assert recorded["reduce"]["output"] is out_buf


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_identity_indices_capture_does_not_corrupt_shared_graph_pool():
    """Capturing larger then smaller graph on a shared pool must not poison _IDENTITY_CACHE."""
    device = torch.device("cuda")
    packed_mod._IDENTITY_CACHE.clear()
    try:
        # Warmup creates a small entry (n=8).
        warm = packed_mod._identity_indices(8, device)
        assert torch.equal(warm.cpu(), torch.arange(8, dtype=torch.int32))
        cache_ptr_before = packed_mod._IDENTITY_CACHE[device].data_ptr()

        pool = torch.cuda.graph_pool_handle()
        # Capture g64 (needs n=64 > 8) then g32 (needs n=32) on the same pool.
        g64 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g64, pool=pool):
            idx64 = packed_mod._identity_indices(64, device)
            out64 = idx64.clone()
        # Cache must NOT have been replaced by a graph-pool tensor.
        assert packed_mod._IDENTITY_CACHE[device].data_ptr() == cache_ptr_before
        assert packed_mod._IDENTITY_CACHE[device].numel() == 8

        g32 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g32, pool=pool):
            idx32 = packed_mod._identity_indices(32, device)
            out32 = idx32.clone()

        # Replay g32 BEFORE g64 ever replays: must produce exact range(32).
        g32.replay()
        torch.cuda.synchronize()
        assert torch.equal(out32.cpu(), torch.arange(32, dtype=torch.int32))
        g64.replay()
        torch.cuda.synchronize()
        assert torch.equal(out64.cpu(), torch.arange(64, dtype=torch.int32))
    finally:
        packed_mod._IDENTITY_CACHE.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_is_i32_row_viewable_rejects_non_4_divisible_width():
    backing = torch.zeros((2, 64), dtype=torch.int8, device="cuda")
    sliced = backing[:, :50]
    assert sliced.stride() == (64, 1)
    assert packed_mod._is_i32_row_viewable(sliced) is False
    # Width divisible by 4 with 4-byte-aligned stride remains viewable.
    aligned_slice = backing[:, :48]
    assert packed_mod._is_i32_row_viewable(aligned_slice) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("non_contiguous", [False, True])
@pytest.mark.parametrize("scale_2d", [False, True])
def test_triton_pack_and_unpack_matches_fallback(monkeypatch, non_contiguous, scale_2d):
    """Triton pack/unpack must match fallback bitwise, including strided inputs."""
    device = torch.device("cuda")
    rows, hidden, top_k = 19, 1024, 8
    torch.manual_seed(17)
    q_ref = torch.randint(-127, 128, (rows, hidden), dtype=torch.int8, device=device)
    scale_base = torch.linspace(
        -1.75, 2.25, rows * 2, dtype=torch.float32, device=device
    )
    scale_base[0] = -0.0
    if non_contiguous:
        scale_ref = scale_base[::2]
        if scale_2d:
            scale_ref = scale_ref.unsqueeze(1)
        assert not scale_ref.is_contiguous()
    else:
        scale_ref = scale_base[:rows].contiguous()
        if scale_2d:
            scale_ref = scale_ref.unsqueeze(1)

    w_base = torch.randn((rows, top_k * 2), dtype=torch.float32, device=device)
    w_base[0, 0] = -0.0
    ids_base = torch.randint(
        0, 288, (rows, top_k * 2), dtype=torch.int32, device=device
    )
    if non_contiguous:
        topk_weights = w_base[:, ::2]
        topk_ids = ids_base[:, ::2]
        assert topk_weights.stride(-1) == 2
        assert topk_ids.stride(-1) == 2
    else:
        topk_weights = w_base[:, :top_k].contiguous()
        topk_ids = ids_base[:, :top_k].contiguous()

    hidden_states = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
    monkeypatch.setattr(
        packed_mod.ops,
        "moe_expand_input_dynamic_scaled_int8",
        lambda *args, **kwargs: (q_ref, scale_ref),
    )

    triton_packed = pack_routed_rows(hidden_states, topk_weights, topk_ids)
    triton_w, triton_ids = unpack_routed_metadata(triton_packed.packet, hidden, top_k)

    with monkeypatch.context() as patch:
        patch.setattr(packed_mod, "_is_i32_row_viewable", lambda t: False)
        fb_packed = pack_routed_rows(hidden_states, topk_weights, topk_ids)
        fb_w, fb_ids = unpack_routed_metadata(fb_packed.packet, hidden, top_k)

    payload = triton_packed.layout.payload_bytes
    assert torch.equal(triton_packed.packet[:, :payload], fb_packed.packet[:, :payload])
    assert torch.equal(triton_w.view(torch.int32), fb_w.view(torch.int32))
    assert torch.equal(
        triton_w.view(torch.int32), topk_weights.contiguous().view(torch.int32)
    )
    assert torch.equal(triton_ids, fb_ids)
    assert torch.equal(triton_ids, topk_ids.contiguous())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_triton_pack_and_unpack_cuda_graph_replay(monkeypatch):
    """Triton pack_routed_rows + unpack_routed_metadata must replay cleanly in CUDA graph."""
    device = torch.device("cuda")
    rows, hidden, top_k = 24, 512, 8
    q_buf = torch.randint(-120, 120, (rows, hidden), dtype=torch.int8, device=device)
    scale_buf = torch.rand((rows,), dtype=torch.float32, device=device) + 0.1
    hs_buf = torch.zeros((rows, hidden), dtype=torch.bfloat16, device=device)
    w_buf = torch.rand((rows, top_k), dtype=torch.float32, device=device)
    ids_buf = torch.randint(0, 288, (rows, top_k), dtype=torch.int32, device=device)

    monkeypatch.setattr(
        packed_mod.ops,
        "moe_expand_input_dynamic_scaled_int8",
        lambda *args, **kwargs: (q_buf, scale_buf),
    )

    # Warmup outside capture so Triton kernels & _IDENTITY_CACHE are ready.
    warm = pack_routed_rows(hs_buf, w_buf, ids_buf)
    unpack_routed_metadata(warm.packet, hidden, top_k)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = pack_routed_rows(hs_buf, w_buf, ids_buf)
        cg_w, cg_ids = unpack_routed_metadata(captured.packet, hidden, top_k)

    # Mutate all inputs and replay.
    q_buf.copy_(
        torch.randint(-120, 120, (rows, hidden), dtype=torch.int8, device=device)
    )
    scale_buf.copy_(torch.linspace(0.5, 3.5, rows, dtype=torch.float32, device=device))
    w_buf.copy_(torch.randn((rows, top_k), dtype=torch.float32, device=device))
    ids_buf.copy_(
        torch.randint(0, 288, (rows, top_k), dtype=torch.int32, device=device)
    )
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(captured.packet[:, :hidden], q_buf)
    packed_scale = (
        captured.packet[:, captured.layout.scale_offset : captured.layout.ids_offset]
        .view(torch.float32)
        .squeeze(-1)
    )
    assert torch.equal(packed_scale, scale_buf)
    assert torch.equal(cg_w.view(torch.int32), w_buf.view(torch.int32))
    assert torch.equal(cg_ids, ids_buf)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_v41_packed_prefill_triton_matches_fallback_across_ranks(monkeypatch):
    """DeepSeek-V4.1 Prefill/Mixed (PACKED_INT8_DECODE=0, V41_PACKED_PREFILL_DISPATCH=1)
    hits Triton pack/unpack and matches fallback bitwise across multi-rank gather."""
    device = torch.device("cuda")
    monkeypatch.setattr(packed_mod.envs, "VLLM_ILU_MOE_PACKED_INT8_DECODE", False)
    monkeypatch.setattr(packed_mod.envs, "VLLM_ILU_V41_PACKED_PREFILL_DISPATCH", True)
    monkeypatch.setattr(packed_mod.envs, "VLLM_MOE_SKIP_PADDING", False)

    rows_per_rank = [7, 13, 0, 5]
    rank_in_group = 1
    hidden, top_k = 1024, 8
    layout = RoutedPacketLayout.from_dims(hidden, top_k)

    torch.manual_seed(99101)
    peer_packets: list[torch.Tensor] = []
    local_hs = torch.randn(
        (rows_per_rank[rank_in_group], hidden), dtype=torch.bfloat16, device=device
    )
    local_tw = torch.softmax(
        torch.randn(
            (rows_per_rank[rank_in_group], top_k), dtype=torch.float32, device=device
        ),
        dim=-1,
    )
    local_ti = torch.randint(
        0, 256, (rows_per_rank[rank_in_group], top_k), dtype=torch.int32, device=device
    )

    for r, nrows in enumerate(rows_per_rank):
        pkt = torch.zeros((nrows, layout.row_bytes), dtype=torch.int8, device=device)
        if nrows and r != rank_in_group:
            pkt[:, :hidden].copy_(
                torch.randint(
                    -127, 128, (nrows, hidden), dtype=torch.int8, device=device
                )
            )
            pkt[:, layout.scale_offset : layout.ids_offset].view(torch.float32).copy_(
                torch.rand((nrows, 1), dtype=torch.float32, device=device) + 0.1
            )
            pkt[:, layout.ids_offset : layout.weights_offset].view(torch.int32).copy_(
                torch.randint(0, 256, (nrows, top_k), dtype=torch.int32, device=device)
            )
            pkt[:, layout.weights_offset : layout.payload_bytes].view(
                torch.float32
            ).copy_(
                torch.softmax(
                    torch.randn((nrows, top_k), dtype=torch.float32, device=device),
                    dim=-1,
                )
            )
        peer_packets.append(pkt)

    _make_fake_ixfd(monkeypatch, peer_packets, rank_in_group)

    q_local = torch.randint(
        -127,
        128,
        (rows_per_rank[rank_in_group], hidden),
        dtype=torch.int8,
        device=device,
    )
    scale_local = torch.linspace(
        0.25, 1.75, rows_per_rank[rank_in_group], dtype=torch.float32, device=device
    )
    monkeypatch.setattr(
        packed_mod.ops,
        "moe_expand_input_dynamic_scaled_int8",
        lambda *args, **kwargs: (q_local, scale_local),
    )

    def run_once(*, use_triton: bool):
        captured: dict[str, object] = {}
        kernel_hits = {"pack": 0, "unpack": 0}

        def fake_forward_modular(*, x, topk_weights, topk_ids, **kwargs):
            gathered, scale_off, out_dtype = x
            scales = (
                gathered[:, scale_off : scale_off + 4].view(torch.float32).squeeze(-1)
            )
            acts = gathered[:, :hidden].float() * scales[:, None]
            moe_out = (acts * topk_weights.sum(dim=-1, keepdim=True)).to(out_dtype)
            captured["gathered"] = gathered[:, : layout.payload_bytes].clone()
            captured["scales"] = scales.clone()
            captured["topk_weights"] = topk_weights.clone()
            captured["topk_ids"] = topk_ids.clone()
            return moe_out

        method = SimpleNamespace(
            supports_packed_int8_prefill=True,
            is_monolithic=False,
            gemm1_info=SimpleNamespace(get_k=lambda: hidden),
        )
        routed_experts = SimpleNamespace(
            quant_method=method,
            expert_map=torch.arange(64, device=device),
            custom_routing_function=None,
            w13_input_scale=None,
            top_k=top_k,
            forward_modular=fake_forward_modular,
        )
        runner = SimpleNamespace(
            routed_experts=routed_experts,
            _ilu_elastic_ep=False,
            moe_config=SimpleNamespace(
                pcp_size=1,
                is_sequence_parallel=False,
                moe_parallel_config=SimpleNamespace(enable_eplb=False),
            ),
            gate=lambda x: (
                torch.zeros((x.shape[0], 256), dtype=torch.float32, device=device),
                None,
            ),
            router=SimpleNamespace(
                select_experts=lambda **kw: (local_tw, local_ti),
            ),
        )
        moe_layer = SimpleNamespace(
            experts=runner,
            gate=runner.gate,
            _router_input_ids=lambda _r, _ids: None,
        )
        ctx = SimpleNamespace(
            dp_metadata=SimpleNamespace(all_ranks_decode_only=False),
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        )
        dist_group = SimpleNamespace(
            ranks=[0, 1, 2, 3],
            rank_in_group=rank_in_group,
            device_communicator=SimpleNamespace(ixfd_group={"ranks": [0, 1, 2, 3]}),
        )

        orig_pack_k = packed_mod._pack_routed_rows_kernel
        orig_unpack_k = packed_mod._unpack_routed_metadata_kernel

        class _CountingKernel:
            def __init__(self, inner, key):
                self._inner = inner
                self._key = key

            def __getitem__(self, grid):
                kernel_hits[self._key] += 1
                return self._inner[grid]

        with monkeypatch.context() as patch:
            patch.setattr(
                packed_mod,
                "_pack_routed_rows_kernel",
                _CountingKernel(orig_pack_k, "pack"),
            )
            patch.setattr(
                packed_mod,
                "_unpack_routed_metadata_kernel",
                _CountingKernel(orig_unpack_k, "unpack"),
            )
            if not use_triton:
                patch.setattr(packed_mod, "_is_i32_row_viewable", lambda _t: False)
            out = maybe_run_packed_prefill_experts(
                moe_layer, local_hs, None, ctx, dist_group, rows_per_rank
            )
        return out, captured, kernel_hits

    triton_out, triton_cap, triton_hits = run_once(use_triton=True)
    fb_out, fb_cap, fb_hits = run_once(use_triton=False)

    assert triton_hits == {"pack": 1, "unpack": 1}
    assert fb_hits == {"pack": 0, "unpack": 0}
    assert torch.equal(triton_cap["gathered"], fb_cap["gathered"])
    assert torch.equal(
        triton_cap["scales"].view(torch.int32), fb_cap["scales"].view(torch.int32)
    )
    assert torch.equal(triton_cap["topk_ids"], fb_cap["topk_ids"])
    assert torch.equal(
        triton_cap["topk_weights"].view(torch.int32),
        fb_cap["topk_weights"].view(torch.int32),
    )
    assert torch.equal(triton_out, fb_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_identity_indices_capture_survives_eager_cache_eviction():
    """CUDA graph capture must not depend on _IDENTITY_CACHE storage evicted by later eager calls."""
    device = torch.device("cuda")
    packed_mod._IDENTITY_CACHE.clear()
    try:
        # Warmup populates eager cache with size 32.
        warm = packed_mod._identity_indices(32, device)
        assert torch.equal(warm.cpu(), torch.arange(32, dtype=torch.int32))
        old_ptr = packed_mod._IDENTITY_CACHE[device].data_ptr()

        # Capture a smaller graph (rows=16 <= 32). Must NOT alias old_ptr.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_idx = packed_mod._identity_indices(16, device)
            captured_out = captured_idx.clone()
        assert captured_idx.data_ptr() != old_ptr

        # Drop local reference and grow eager cache to evict the 32-element tensor.
        del warm
        eager_large = packed_mod._identity_indices(256, device)
        assert eager_large.numel() == 256
        assert packed_mod._IDENTITY_CACHE[device].data_ptr() != old_ptr

        # Reclaim & clobber freed caching-allocator blocks of the old size.
        clobber = [
            torch.full((32,), 0x5A5A5A5A, dtype=torch.int32, device=device)
            for _ in range(32)
        ]
        torch.cuda.synchronize()

        # Replay must still yield exact [0, 1, ..., 15].
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured_out.cpu(), torch.arange(16, dtype=torch.int32))
        del clobber
    finally:
        packed_mod._IDENTITY_CACHE.clear()


def test_backend_packed_decode_capability_flags(monkeypatch):
    nn_v2 = _make_backend(IxInferW4A8Backend, "ivcore11", "NN")
    nn_v2._ixmm_decode_available = True
    padded_k = _make_backend(IxInferW4A8Backend, "ivcore11", "NN", w13_k_padded=320)
    padded_k._ixmm_decode_available = True
    padded_w2 = _make_backend(IxInferW4A8Backend, "ivcore11", "NN", w2_k_padded=320)
    padded_w2._ixmm_decode_available = True
    step_act = _make_backend(
        IxInferW4A8Backend, "ivcore11", "NN", activation="swiglustep", limit=7.0
    )
    step_act._ixmm_decode_available = True
    tn_v2 = _make_backend(IxInferW4A8Backend, "ivcore11", "TN")
    tn_v2_30 = _make_backend(IxInferW4A8Backend, "ivcore30", "TN")
    nn_v1 = _make_backend(IxInferW4A8NNV1Backend, "ivcore11", "NN")
    nn_v1._ixmm_decode_available = True
    ixmm_11 = _make_backend(IxMMW4A8Backend, "ivcore11", "NN")
    ixmm_11_pad = _make_backend(IxMMW4A8Backend, "ivcore11", "NN", w13_k_padded=320)
    ixmm_30 = _make_backend(IxMMW4A8Backend, "ivcore30", "NN")

    monkeypatch.setattr(ixinfer_mod.envs, "VLLM_ILU_MOE_EP_LL_MOE_ALGO", "GEMV")
    assert nn_v2.supports_packed_int8_decode is True
    assert nn_v1.supports_packed_int8_decode is True
    assert padded_k.supports_packed_int8_decode is False
    assert padded_w2.supports_packed_int8_decode is False
    assert step_act.supports_packed_int8_decode is False
    assert tn_v2.supports_packed_int8_decode is False
    assert tn_v2_30.supports_packed_int8_decode is False
    assert ixmm_11.supports_packed_int8_decode is True
    assert ixmm_11_pad.supports_packed_int8_decode is False
    assert ixmm_30.supports_packed_int8_decode is False

    nn_v2._nn_perf = True
    assert nn_v2.supports_packed_int8_decode is False
    nn_v2._nn_perf = False
    monkeypatch.setattr(ixinfer_mod.envs, "VLLM_ILU_MOE_EP_LL_MOE_ALGO", "FUSED")
    assert nn_v2.supports_packed_int8_decode is False
    monkeypatch.setattr(ixinfer_mod.envs, "VLLM_ILU_MOE_EP_LL_MOE_ALGO", "GEMV")

    method = MoEComputeBindingMixin()
    method._compute = nn_v2
    assert method.supports_packed_int8_decode is True
    assert method.can_use_packed_int8_decode(SimpleNamespace(), 256) is True
    assert method.can_use_packed_int8_decode(SimpleNamespace(), 512) is False
    method._compute = ixmm_11
    assert method.supports_packed_int8_decode is True
    assert method.can_use_packed_int8_decode(SimpleNamespace(), 256) is True
    method._compute = None
    assert method.supports_packed_int8_decode is False
    assert method.can_use_packed_int8_decode(SimpleNamespace(), 256) is False


@pytest.mark.parametrize(
    ("backend_cls", "expected_alpha"),
    [(IxInferW4A8Backend, 18.0), (IxInferW4A8NNV1Backend, 1.0)],
)
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("rows", [4, 720])
def test_ixinfer_w4a8_run_standard_ep_ixmm_decode_forwarding(
    monkeypatch, backend_cls, expected_alpha, packed, rows
):
    """EP decode on ivcore11 NN v1/v2 routes BF16 (<=512) and packed INT8 (<=2048) via IXMM."""
    if not packed and rows > 512:
        pytest.skip("unpacked BF16 >512 intentionally uses prefill/GEMV path")
    backend = _make_backend(backend_cls, "ivcore11", "NN", limit=10.0)
    backend._ixmm_decode_available = True
    backend._nn_perf = False
    monkeypatch.setattr(ixinfer_mod.envs, "VLLM_ILU_MOE_EP_LL_MOE_ALGO", "GEMV")
    weights = _make_stub_weights(backend)
    expert_map = torch.tensor([0, 1], dtype=torch.int32)
    topk_w = torch.ones((rows, 2), dtype=torch.float32)
    topk_ids = torch.zeros((rows, 2), dtype=torch.int32)
    full = rows * 2
    out_buf = torch.empty((rows, 256), dtype=torch.bfloat16)
    ws = backend.workspace_spec(topk_ids.numel(), torch.bfloat16).allocate(
        out_buf.device
    )
    decode_ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(all_ranks_decode_only=True),
        attn_metadata=None,
    )
    monkeypatch.setattr(ixinfer_mod, "get_forward_context", lambda: decode_ctx)

    recorded = {"ixmm_calls": []}

    def fake_index(**kw):
        recorded["index"] = kw
        return (
            torch.arange(full, dtype=torch.int32),
            torch.arange(full, dtype=torch.int32),
            torch.ones(full, dtype=torch.float32),
            torch.arange(rows + 1, dtype=torch.int32) * 2,
            torch.tensor([rows, rows], dtype=torch.int32),
            torch.tensor(full, dtype=torch.int32),
        )

    index_op_name = (
        "moe_compute_token_index_ep_packed_for_decode"
        if rows <= 512
        else "moe_compute_token_index_ep_packed"
    )
    monkeypatch.setattr(ixinfer_mod.ops, index_op_name, fake_index)
    monkeypatch.setattr(
        ixinfer_mod,
        "expand_packed_routed_rows",
        lambda src, off, inv, n_rows, topk: (
            recorded.setdefault("expand_packed", (src, off, n_rows, topk)),
            (torch.zeros((n_rows, 256), dtype=torch.int8), torch.ones(n_rows)),
        )[1],
    )
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "moe_expand_input_dynamic_scaled_int8",
        lambda **kw: (
            recorded.setdefault("expand_bf16", kw),
            (
                torch.zeros((kw["dst_tokens"], 256), dtype=torch.int8),
                torch.ones(kw["dst_tokens"]),
            ),
        )[1],
    )

    def fake_ixmm(*args, **kw):
        recorded["ixmm_calls"].append((args, kw))
        return kw["output"]

    monkeypatch.setattr(ixinfer_mod.ops, "moe_w4a8_group_gemm_ixmm", fake_ixmm)
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "activation_dynamic_scaled_int8",
        lambda **kw: (
            recorded.setdefault("act", kw),
            (torch.zeros((full, 256), dtype=torch.int8), torch.ones(full)),
        )[1],
    )
    monkeypatch.setattr(
        ixinfer_mod.ops,
        "moe_output_reduce_sum_ep",
        lambda **kw: (recorded.setdefault("reduce", kw), kw["output"].fill_(2.5))[1],
    )

    if packed:
        x = torch.zeros((rows, 288), dtype=torch.int8)
        q_in = (x, 256)
    else:
        x = torch.zeros((rows, 256), dtype=torch.bfloat16)
        q_in = None

    res = backend.run_standard(
        x,
        weights,
        topk_w,
        topk_ids,
        expert_map,
        workspace=ws,
        output=out_buf,
        quantized_input=q_in,
    )
    assert res is out_buf
    assert ("expand_packed" in recorded) is packed
    assert ("expand_bf16" in recorded) is (not packed)
    assert len(recorded["ixmm_calls"]) == 2
    for _, kw in recorded["ixmm_calls"]:
        assert kw["alpha"] == expected_alpha
        assert kw["backend"] == "ixmm"
        assert kw["group_size"] == 0
    assert recorded["act"]["act_type"] == "swiglu"
    assert recorded["act"]["limit"] == 10.0
    assert recorded["reduce"]["output"] is out_buf


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_online_w4a8_ep_ixmm_decode_gpu_parity_and_cudagraph(monkeypatch):
    """GPU parity + CUDA graph replay for online IxInferW4A8Backend NN v2 & IxMMW4A8Backend."""
    from vllm_iluvatar.ilu_util.arch import is_ivcore11
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        MoEWeights,
    )

    if not is_ivcore11():
        pytest.skip("ivcore11 W4A8 NN IXMM decode test")

    device = torch.device("cuda")
    torch.manual_seed(99225)
    e_global, e_local, hidden, inter, top_k, m = 32, 4, 512, 256, 4, 24
    cfg = MoEComputeConfig(
        hidden=hidden,
        intermediate=inter,
        local_num_experts=e_local,
        global_num_experts=e_global,
        activation="silu",
        limit=10.0,
    )
    expert_map = torch.full((e_global,), -1, dtype=torch.int32, device=device)
    expert_map[:e_local] = torch.arange(e_local, dtype=torch.int32, device=device)
    x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.5
    topk_ids = torch.randint(0, e_global, (m, top_k), dtype=torch.int32, device=device)
    topk_w = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    )

    decode_ctx = SimpleNamespace(
        dp_metadata=SimpleNamespace(all_ranks_decode_only=True),
        attn_metadata={
            "layer0": SimpleNamespace(
                num_prefills=0,
                num_decodes=m,
                num_prefill_tokens=0,
                num_decode_tokens=m,
            )
        },
    )
    monkeypatch.setattr(ixinfer_mod, "get_forward_context", lambda: decode_ctx)

    # 1. IxInferW4A8Backend NN v2: IXMM decode (BF16 + packed INT8) vs ixinfer GEMV baseline.
    ixinfer_sel = MoEComputeSelection("ixinfer_w4a8", "NN", "ivcore11")
    ixinfer_backend = IxInferW4A8Backend(cfg, ixinfer_sel)
    assert ixinfer_backend.supports_packed_int8_decode is True
    w13 = torch.randint(
        -128, 128, (e_local, hidden, inter), dtype=torch.int8, device=device
    )
    w13_s = (
        torch.rand((e_local, 1, 2 * inter), dtype=torch.float32, device=device) * 0.01
        + 0.002
    )
    w2 = torch.randint(
        -128, 128, (e_local, inter, hidden // 2), dtype=torch.int8, device=device
    )
    w2_s = (
        torch.rand((e_local, 1, hidden), dtype=torch.float32, device=device) * 0.01
        + 0.002
    )
    weights = MoEWeights(ixinfer_backend.weight_spec, w13, w13_s, w2, w2_s)

    # Baseline via ixinfer GEMV (temporarily disable IXMM decode).
    ixinfer_backend._ixmm_decode_available = False
    ws_ref = ixinfer_backend.workspace_spec(topk_ids.numel(), torch.bfloat16).allocate(
        device
    )
    ref_out = ixinfer_backend.run_standard(
        x, weights, topk_w, topk_ids, expert_map, workspace=ws_ref
    )

    # Re-enable IXMM decode: unpacked BF16 and packed INT8.
    ixinfer_backend._ixmm_decode_available = True
    ws_bf16 = ixinfer_backend.workspace_spec(topk_ids.numel(), torch.bfloat16).allocate(
        device
    )
    ixmm_bf16_out = ixinfer_backend.run_standard(
        x, weights, topk_w, topk_ids, expert_map, workspace=ws_bf16
    )

    packed = pack_routed_rows(x, topk_w, topk_ids)
    tw_u, ti_u = unpack_routed_metadata(packed.packet, hidden, top_k)
    ws_pkt = ixinfer_backend.workspace_spec(ti_u.numel(), torch.bfloat16).allocate(
        device
    )
    ixmm_pkt_out = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
    ixinfer_backend.run_standard(
        packed.packet,
        weights,
        tw_u,
        ti_u,
        expert_map,
        workspace=ws_pkt,
        output=ixmm_pkt_out,
        quantized_input=(packed.packet, packed.layout.scale_offset),
    )
    torch.cuda.synchronize()
    assert (
        torch.nn.functional.cosine_similarity(
            ref_out.float().flatten(), ixmm_bf16_out.float().flatten(), dim=0
        ).item()
        > 0.9999
    )
    assert (
        torch.nn.functional.cosine_similarity(
            ref_out.float().flatten(), ixmm_pkt_out.float().flatten(), dim=0
        ).item()
        > 0.9999
    )

    # CUDA Graph replay for packed INT8 decode through IxInferW4A8Backend.
    x_buf = x.clone()
    tw_buf = topk_w.clone()
    ti_buf = topk_ids.clone()
    cg_out = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_pkt = pack_routed_rows(x_buf, tw_buf, ti_buf)
        cg_tw, cg_ti = unpack_routed_metadata(cg_pkt.packet, hidden, top_k)
        cg_ws = ixinfer_backend.workspace_spec(cg_ti.numel(), torch.bfloat16).allocate(
            device
        )
        ixinfer_backend.run_standard(
            cg_pkt.packet,
            weights,
            cg_tw,
            cg_ti,
            expert_map,
            workspace=cg_ws,
            output=cg_out,
            quantized_input=(cg_pkt.packet, cg_pkt.layout.scale_offset),
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_out, ixmm_pkt_out)

    # 2. IxMMW4A8Backend NN: packed INT8 decode matches unpacked BF16 decode.
    ixmm_sel = MoEComputeSelection("ixmm_w4a8", "NN", "ivcore11")
    ixmm_backend = IxMMW4A8Backend(cfg, ixmm_sel)
    assert ixmm_backend.supports_packed_int8_decode is True
    ixmm_weights = MoEWeights(
        ixmm_backend.weight_spec, w13, w13_s * 18.0, w2, w2_s * 18.0
    )
    ws_m1 = ixmm_backend.workspace_spec(topk_ids.numel(), torch.bfloat16).allocate(
        device
    )
    m_ref = ixmm_backend.run_standard(
        x, ixmm_weights, topk_w, topk_ids, expert_map, workspace=ws_m1
    )
    ws_m2 = ixmm_backend.workspace_spec(ti_u.numel(), torch.bfloat16).allocate(device)
    m_pkt = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)
    ixmm_backend.run_standard(
        packed.packet,
        ixmm_weights,
        tw_u,
        ti_u,
        expert_map,
        workspace=ws_m2,
        output=m_pkt,
        quantized_input=(packed.packet, packed.layout.scale_offset),
    )
    torch.cuda.synchronize()
    assert (
        torch.nn.functional.cosine_similarity(
            m_ref.float().flatten(), m_pkt.float().flatten(), dim=0
        ).item()
        > 0.999
    )
