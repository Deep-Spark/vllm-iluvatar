# SPDX-License-Identifier: Apache-2.0
"""Unit tests for pinned ring-buffer indexer prefill metadata and step cache."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from vllm_iluvatar.v1.attention.backends.mla.attn_step_cache import (
    attn_metadata_step_scope,
    get_attn_step_cache,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadataBuilder,
    split_indexer_prefill_chunks,
)


def _make_stub_builder(
    compress_ratio: int,
    max_prefill_buffer_size: int = 262144,
    device: torch.device | None = None,
) -> IluDeepseekV32IndexerMetadataBuilder:
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    builder = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    builder.device = device
    builder.compress_ratio = compress_ratio
    builder.max_prefill_buffer_size = max_prefill_buffer_size
    builder._prefill_ring_size = 4
    builder._prefill_ring_idx = 0
    builder._prefill_pin_ring = None
    builder._empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
    return builder


def _assert_chunks_equal(fast_chunks, ref_chunks) -> None:
    assert len(fast_chunks) == len(ref_chunks)
    for idx, (fc, rc) in enumerate(zip(fast_chunks, ref_chunks)):
        assert torch.equal(fc.cu_seqlen_ks.cpu(), rc.cu_seqlen_ks.cpu()), idx
        assert torch.equal(fc.cu_seqlen_ke.cpu(), rc.cu_seqlen_ke.cpu()), idx
        assert torch.equal(fc.valid_lens.cpu(), rc.valid_lens.cpu()), idx
        assert torch.equal(fc.cu_seq_lens.cpu(), rc.cu_seq_lens.cpu()), idx
        assert torch.equal(fc.cu_seqlens_q.cpu(), rc.cu_seqlens_q.cpu()), idx
        assert torch.equal(fc.block_table.cpu(), rc.block_table.cpu()), idx
        assert int(fc.total_seq_lens) == int(rc.total_seq_lens), idx
        assert fc.token_start == rc.token_start, idx
        assert fc.token_end == rc.token_end, idx
        assert fc.num_reqs == rc.num_reqs, idx
        assert fc.max_context_len == rc.max_context_len, idx
        assert fc.max_q_len == rc.max_q_len, idx
        assert fc.max_kv_len == rc.max_kv_len, idx
        assert fc.skip_kv_gather == rc.skip_kv_gather, idx
        assert fc.context_lower_bound == rc.context_lower_bound, idx
        assert fc.cu_seqlens_q_cpu == rc.cu_seqlens_q_cpu, idx
        assert fc.seq_lens_comp_cpu == rc.seq_lens_comp_cpu, idx


@pytest.mark.parametrize("compress_ratio", [1, 2, 4])
@pytest.mark.parametrize(
    "case",
    [
        # 2x 131072-ctx requests with 4096 new tokens each (triggers M-subchunking).
        ([0, 4096, 8192], [131072, 131072], 0, 256 * 1024 * 1024),
        # Mixed decode prefix + multiple ragged prefill requests.
        ([0, 1, 2, 130, 514, 1538], [100, 200, 128, 8192, 65536], 2, 64 * 1024 * 1024),
        # Single long request with small logits budget -> many M-subchunks.
        ([0, 8192], [131072], 0, 128 * 1024 * 1024),
        # Multi-request chunk packed together.
        ([0, 64, 192, 320, 448], [512, 1024, 2048, 4096], 0, 512 * 1024 * 1024),
        # Small-M uniform context_lower_bound trigger path.
        ([0, 16, 32], [32768, 32768], 0, 512 * 1024 * 1024),
    ],
)
def test_build_prefill_chunks_fast_matches_legacy(compress_ratio, case):
    qsl_list, sl_list, num_decodes, max_logits_bytes = case
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    builder = _make_stub_builder(compress_ratio=compress_ratio, device=device)

    qsl_cpu = torch.tensor(qsl_list, dtype=torch.int32)
    sl_cpu = torch.tensor(sl_list, dtype=torch.int32)
    num_reqs = len(sl_list)
    block_table = torch.arange(num_reqs * 64, dtype=torch.int32, device=device).view(
        num_reqs, 64
    )

    prefill_q_lens = torch.diff(qsl_cpu[num_decodes:])
    comp_sl = sl_cpu // compress_ratio if compress_ratio > 1 else sl_cpu
    chunk_specs = split_indexer_prefill_chunks(
        comp_sl[num_decodes:],
        prefill_q_lens,
        builder.max_prefill_buffer_size,
        max_logits_bytes,
        request_offset=num_decodes,
    )

    ref_chunks = [
        builder.build_one_prefill_chunk(
            req_slice,
            query_slice,
            qsl_cpu,
            sl_cpu,
            block_table,
            skip_kv_gather=query_slice.start > 0,
        )
        for req_slice, query_slice in chunk_specs
    ]
    # Exercise ring wraparound (> 4 steps) and capacity growth.
    for _ in range(6):
        fast_chunks = builder._build_prefill_chunks_fast(
            chunk_specs, qsl_cpu, sl_cpu, block_table
        )
        _assert_chunks_equal(fast_chunks, ref_chunks)


def test_attn_step_cache_scope_and_cross_group_block_table_swap():
    assert get_attn_step_cache() is None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    builder = _make_stub_builder(compress_ratio=2, device=device)
    qsl_cpu = torch.tensor([0, 4096, 8192], dtype=torch.int32)
    sl_cpu = torch.tensor([131072, 131072], dtype=torch.int32)
    bt_group0 = torch.full((2, 32), 7, dtype=torch.int32, device=device)
    bt_group1 = torch.full((2, 32), 99, dtype=torch.int32, device=device)

    chunk_specs = split_indexer_prefill_chunks(
        sl_cpu // 2,
        torch.diff(qsl_cpu),
        builder.max_prefill_buffer_size,
        256 * 1024 * 1024,
        request_offset=0,
    )

    with attn_metadata_step_scope() as cache:
        assert get_attn_step_cache() is cache
        chunks_g0 = builder._build_prefill_chunks_fast(
            chunk_specs, qsl_cpu, sl_cpu, bt_group0
        )
        cache["k"] = (chunks_g0, chunk_specs)

        cached_chunks, cached_specs = get_attn_step_cache()["k"]
        chunks_g1 = [
            replace(c, block_table=bt_group1[req_slice])
            for c, (req_slice, _) in zip(cached_chunks, cached_specs)
        ]
        for c0, c1 in zip(chunks_g0, chunks_g1):
            assert c0.cu_seqlen_ks.data_ptr() == c1.cu_seqlen_ks.data_ptr()
            assert torch.all(c0.block_table == 7)
            assert torch.all(c1.block_table == 99)

    assert get_attn_step_cache() is None
