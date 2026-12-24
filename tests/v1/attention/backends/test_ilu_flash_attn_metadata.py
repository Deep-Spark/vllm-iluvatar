# SPDX-License-Identifier: Apache-2.0
"""Decode bounds must be built without reading device scalars."""

import itertools
from types import SimpleNamespace

import pytest
import torch
from conftest import requires_cuda
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import KVQuantMode, SlidingWindowSpec

import vllm_iluvatar.v1.attention.backends.ilu_flash_attn as ilu_flash_attn
from vllm_iluvatar.v1.attention.backends.ilu_flash_attn import (
    IluFlashAttentionMetadataBuilder,
)


class RejectDeviceScalar(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            assert args[0].device.type == "cpu", "metadata attempted a D2H scalar read"
        return func(*args, **(kwargs or {}))


def make_builder(
    device, graph, n_spec, *, method="mtp", non_causal=False, kv_cache_spec=None
):
    # The tested build path needs no distributed process group or model weights.
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 8,
            get_num_kv_heads=lambda _: 2,
            get_head_size=lambda: 128,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
        cache_config=SimpleNamespace(),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
            if graph
            else CUDAGraphMode.NONE,
            max_cudagraph_capture_size=128,
        ),
        attention_config=SimpleNamespace(use_non_causal=non_causal),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=n_spec,
            parallel_drafting=False,
            method=method,
        )
        if n_spec
        else None,
        use_v2_model_runner=True,
    )
    return IluFlashAttentionMetadataBuilder(
        kv_cache_spec or SimpleNamespace(dtype=torch.bfloat16, block_size=128),
        [],
        config,
        torch.device(device),
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("cpu_bound", [False, True])
@pytest.mark.parametrize(
    "lengths,seqs,n_spec,num_decodes",
    [
        ([1, 1, 1], [127, 256, 33], 0, 3),
        ([7, 7], [134, 263], 7, 2),  # causal draft
        ([8, 8, 0, 0], [135, 264, 0, 0], 7, 4),  # target/padded graph
        ([8, 8, 64], [135, 264, 1024], 7, 2),  # mixed batch
        ([64, 128], [64, 256], 7, 0),
    ],
)
def test_decode_bounds_and_device_lengths(
    device, graph, cpu_bound, lengths, seqs, n_spec, num_decodes
):
    builder = make_builder(device, graph, n_spec)
    cu_cpu = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)
    # Deliberately optimistic CPU lengths exercise async-spec upper-bound semantics.
    upper = torch.tensor([s + 7 if s else 0 for s in seqs], dtype=torch.int32)
    common = CommonAttentionMetadata(
        num_reqs=len(lengths),
        num_actual_tokens=sum(lengths),
        query_start_loc=cu_cpu.to(device),
        query_start_loc_cpu=cu_cpu,
        seq_lens=torch.tensor(seqs, dtype=torch.int32, device=device),
        max_query_len=max(lengths),
        max_seq_len=max(seqs) + 64,
        block_table_tensor=torch.zeros(
            len(lengths), 16, dtype=torch.int32, device=device
        ),
        slot_mapping=torch.full((sum(lengths),), -1, dtype=torch.int64, device=device),
        seq_lens_cpu_upper_bound=upper if cpu_bound else None,
    )
    with RejectDeviceScalar():
        result = builder.build(0, common)
    assert result.num_decodes == num_decodes
    if not num_decodes:
        assert result.decode is None
        return
    decode = result.decode
    assert decode.max_query_len == max(lengths[:num_decodes])
    expected_bound = (
        2048
        if graph and sum(lengths) <= 128
        else max(upper[:num_decodes]).item()
        if cpu_bound
        else common.max_seq_len
    )
    assert decode.max_decode_seq_len == expected_bound
    assert decode.seq_lens.data_ptr() == common.seq_lens.data_ptr()
    torch.testing.assert_close(
        decode.seq_lens.cpu(), torch.tensor(seqs[:num_decodes], dtype=torch.int32)
    )
    torch.testing.assert_close(decode.cu_seqlens_q.cpu(), cu_cpu[: num_decodes + 1])
    expected_k = torch.tensor(
        [0, *itertools.accumulate(seqs[:num_decodes])], dtype=torch.int32
    )
    torch.testing.assert_close(decode.cu_seqlens_k.cpu(), expected_k)


@requires_cuda
def test_builder_capture_and_replay_does_not_read_device_scalars():
    builder = make_builder("cuda", True, 7)
    cu_cpu = torch.tensor([0, 7, 14, 14], dtype=torch.int32)
    common = CommonAttentionMetadata(
        num_reqs=3,
        num_actual_tokens=14,
        max_query_len=7,
        max_seq_len=512,
        query_start_loc_cpu=cu_cpu,
        query_start_loc=cu_cpu.cuda(),
        seq_lens=torch.tensor([127, 255, 0], dtype=torch.int32, device="cuda"),
        block_table_tensor=torch.zeros(3, 16, dtype=torch.int32, device="cuda"),
        slot_mapping=torch.full((14,), -1, dtype=torch.int64, device="cuda"),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), RejectDeviceScalar():
        builder.build(0, common)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), RejectDeviceScalar():
        result = builder.build(0, common)
    for seqs in ([513, 1025, 0], [2047, 1999, 0]):
        common.seq_lens.copy_(torch.tensor(seqs, device="cuda", dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        assert result.decode.max_decode_seq_len == 2048
        torch.testing.assert_close(
            result.decode.cu_seqlens_k.cpu(),
            torch.tensor([0, *itertools.accumulate(seqs)], dtype=torch.int32),
        )


def make_dflash_metadata(device, lengths, seqs):
    cu_cpu = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)
    return CommonAttentionMetadata(
        num_reqs=len(lengths),
        num_actual_tokens=sum(lengths),
        max_query_len=max(lengths),
        max_seq_len=2048,
        query_start_loc_cpu=cu_cpu,
        query_start_loc=cu_cpu.to(device),
        seq_lens=torch.tensor(seqs, dtype=torch.int32, device=device),
        block_table_tensor=torch.zeros(
            len(lengths), 16, dtype=torch.int32, device=device
        ),
        slot_mapping=torch.full((sum(lengths),), -1, dtype=torch.int64, device=device),
        causal=False,
    )


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize(
    "n_spec,method,non_causal,persistent",
    [
        (0, "mtp", False, False),  # ordinary target
        (7, "mtp", False, False),  # another speculative method
        (7, "mtp", True, False),  # unrelated non-causal model
        (7, "dflash", False, False),  # DFlash target
        (7, "dflash", True, True),  # DFlash / DFlash2 draft
        (7, "dspark", False, False),  # DSpark target
        (7, "dspark", True, True),  # DSpark draft
    ],
)
def test_prefill_buffer_scope_and_metadata_lifetime(
    graph, n_spec, method, non_causal, persistent
):
    builder = make_builder("cpu", graph, n_spec, method=method, non_causal=non_causal)
    assert (builder.dflash_prefill_buffers is not None) == persistent
    # Large queries take the prefill path in both causal and non-causal cases.
    first_common = make_dflash_metadata("cpu", [16, 32], [127, 255])
    first_common.causal = not non_causal
    first = builder.build(0, first_common)
    saved_q = first.prefill.query_start_loc.clone()
    saved_k = first.prefill.key_start_loc.clone()
    next_common = make_dflash_metadata("cpu", [32, 48], [513, 1025])
    next_common.causal = not non_causal
    second = builder.build(0, next_common)
    for field, saved in [("query_start_loc", saved_q), ("key_start_loc", saved_k)]:
        old = getattr(first.prefill, field)
        new = getattr(second.prefill, field)
        assert (old.data_ptr() == new.data_ptr()) == persistent
        torch.testing.assert_close(old, new if persistent else saved)
    # The intermediate cumulative lengths keep their original per-build lifetime.
    assert first.key_start_loc.data_ptr() != second.key_start_loc.data_ptr()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("method", ["dflash", "dspark"])
def test_dflash_metadata_reuses_live_cumulative_lengths(device, method):
    builder = make_builder(device, True, 7, method=method, non_causal=True)
    first = builder.build(0, make_dflash_metadata(device, [8, 8, 0], [127, 255, 0]))
    assert first.num_decodes == 0
    assert first.num_prefills == 3
    assert first.decode is None
    q_ptr = first.prefill.query_start_loc.data_ptr()
    k_ptr = first.prefill.key_start_loc.data_ptr()

    # Rebuild outside the graph, including a smaller batch then the captured
    # shape again. Captured readers must observe updated values, not old tensors.
    for lengths, seqs in [([8, 8], [513, 1025]), ([8, 8, 8], [1000, 2000, 30])]:
        with RejectDeviceScalar():
            result = builder.build(0, make_dflash_metadata(device, lengths, seqs))
        assert result.prefill.query_start_loc.data_ptr() == q_ptr
        assert result.prefill.key_start_loc.data_ptr() == k_ptr
        torch.testing.assert_close(
            first.prefill.key_start_loc[: len(seqs) + 1].cpu(),
            torch.tensor([0, *itertools.accumulate(seqs)], dtype=torch.int32),
        )
        torch.testing.assert_close(
            first.prefill.query_start_loc[: len(lengths) + 1].cpu(),
            torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32),
        )


@requires_cuda
@pytest.mark.parametrize("method", ["dflash", "dspark"])
def test_dflash_graph_reads_metadata_rebuilt_outside_capture(method):
    builder = make_builder("cuda", True, 7, method=method, non_causal=True)
    captured = builder.build(0, make_dflash_metadata("cuda", [8, 8, 0], [127, 255, 0]))
    observed_q = torch.empty_like(captured.prefill.query_start_loc)
    observed_k = torch.empty_like(captured.prefill.key_start_loc)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    # V2 captures the forward only; build() is called outside capture/replay.
    with torch.cuda.graph(graph):
        observed_q.copy_(captured.prefill.query_start_loc)
        observed_k.copy_(captured.prefill.key_start_loc)

    for lengths, seqs in [([8, 8, 8], [513, 1025, 17]), ([8, 8, 0], [2047, 1999, 0])]:
        with RejectDeviceScalar():
            builder.build(0, make_dflash_metadata("cuda", lengths, seqs))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            observed_q.cpu(),
            torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32),
        )
        torch.testing.assert_close(
            observed_k.cpu(),
            torch.tensor([0, *itertools.accumulate(seqs)], dtype=torch.int32),
        )


def make_fp8_swa_builder(device, method, non_causal=True):
    spec = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        head_size_v=128,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        sliding_window=64,
    )
    return make_builder(
        device, True, 7, method=method, non_causal=non_causal, kv_cache_spec=spec
    )


def make_swa_metadata(device, page, seq=300):
    common = make_dflash_metadata(device, [8, 8], [seq, seq])
    common.block_table_tensor = torch.full(
        (2, 64), page, dtype=torch.int32, device=device
    )
    return common


def _fake_compact_swa_block_table(
    block_table, seq_lens, query_start_loc, compact_table, block_size, window_size
):
    compact_table.copy_(block_table[:, : compact_table.shape[1]])
    return seq_lens.clone()


@pytest.mark.parametrize("method", ["dflash", "dspark"])
def test_non_causal_fp8_swa_compact_table_is_persistent(monkeypatch, method):
    monkeypatch.setattr(
        ilu_flash_attn, "_compact_swa_block_table", _fake_compact_swa_block_table
    )
    builder = make_fp8_swa_builder("cpu", method)
    first = builder.build(0, make_swa_metadata("cpu", 3))
    second = builder.build(0, make_swa_metadata("cpu", 42))
    table = first.prefill.block_table
    assert table.data_ptr() == second.prefill.block_table.data_ptr()
    assert table.is_contiguous()
    assert (table == 42).all()
    assert first.prefill.max_seq_len == table.shape[1] * 16

    # Wider queries and unrelated builders keep per-build compact tables.
    wide = make_dflash_metadata("cpu", [512], [1024])
    wide.block_table_tensor = torch.zeros(1, 128, dtype=torch.int32)
    assert builder.build(0, wide).prefill.block_table.data_ptr() != table.data_ptr()
    other = make_fp8_swa_builder("cpu", "mtp", non_causal=False)
    wide.causal = True
    other_a = other.build(0, wide)
    other_b = other.build(0, wide)
    assert other_a.prefill.block_table.data_ptr() != (
        other_b.prefill.block_table.data_ptr()
    )


@requires_cuda
@pytest.mark.parametrize("method", ["dflash", "dspark"])
def test_fp8_swa_graph_reads_rebuilt_compact_table(method):
    builder = make_fp8_swa_builder("cuda", method)
    captured = builder.build(0, make_swa_metadata("cuda", 3))
    table = captured.prefill.block_table
    assert (table == 3).any()
    observed = torch.empty_like(table)
    observed_k = torch.empty_like(captured.prefill.key_start_loc)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        observed.copy_(table)
        observed_k.copy_(captured.prefill.key_start_loc)

    rebuilt = builder.build(0, make_swa_metadata("cuda", 42, seq=405))
    assert rebuilt.prefill.block_table.data_ptr() == table.data_ptr()
    assert rebuilt.prefill.max_seq_len == captured.prefill.max_seq_len
    graph.replay()
    torch.cuda.synchronize()
    assert (observed == 42).any()
    assert not (observed == 3).any()
    # 405 - 8 - 63 = 334, rebased to page start 320: 85 live keys per row.
    torch.testing.assert_close(
        observed_k.cpu(), torch.tensor([0, 85, 170], dtype=torch.int32)
    )
