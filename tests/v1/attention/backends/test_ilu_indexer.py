# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for Iluvatar DeepSeek V3.2 sparse-indexer metadata helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadataBuilder,
    _indexer_page_size,
    _prefill_context_lower_bound,
    get_max_decode_context_len,
    get_max_prefill_buffer_size,
    kv_spans_from_batches,
    kv_spans_from_batches_device,
    split_indexer_prefill_chunks,
)


@pytest.mark.parametrize(
    "query_starts,seq_lens,q_slice,ratio,expected",
    [
        ([0, 21], [85909], (0, 21), 1, 85889),
        ([0, 6869], [85909], (0, 64), 1, 79041),
        ([0, 6869], [85909], (2048, 2112), 1, 81089),
        ([0, 6869], [85909], (6848, 6869), 1, 85889),
        ([0, 21], [21], (0, 21), 1, 1),
        ([0, 5], [33], (0, 5), 4, 7),
        ([0, 0, 9], [0, 20000], (0, 9), 1, 19992),
        ([0, 21, 42], [85909, 10000], (0, 42), 1, 9980),
        ([0, 21, 42], [85909, 10000], (21, 42), 1, 9980),
        ([0, 21, 42], [100, 300], (20, 22), 1, 100),
        ([0, 21], [128], (0, 21), 1, 108),
        ([0, 0], [0], (0, 0), 1, 0),
        ([0, 2], [2], (0, 2), 4, 0),
    ],
)
def test_prefill_context_bound_uses_exact_cpu_query_positions(
    query_starts, seq_lens, q_slice, ratio, expected
):
    result = _prefill_context_lower_bound(
        torch.tensor(query_starts), torch.tensor(seq_lens), slice(*q_slice), ratio
    )
    assert result == expected


def test_prefill_context_bound_refuses_device_metadata():
    with pytest.raises(ValueError, match="CPU metadata"):
        _prefill_context_lower_bound(
            torch.empty(2, device="meta"), torch.tensor([21]), slice(0, 21), 1
        )


@pytest.mark.parametrize(
    "query_lens,seq_lens,q_slice,ratio,expected",
    [
        ([21], [85909], (0, 21), 1, 85889),
        ([6869], [85909], (2048, 2112), 1, 81089),
        ([21, 21], [85909, 10000], (0, 42), 1, 9980),
        ([21, 20], [85909, 10000], (0, 41), 1, 0),  # nonuniform
        ([90], [85909], (0, 90), 1, 0),  # already enough Q CTAs
        ([8], [85909], (0, 8), 1, 0),  # decode policy is unchanged
        ([21], [128], (0, 21), 1, 0),  # long capacity is not long live context
        ([21], [85909], (0, 21), 4, 21472),
    ],
)
def test_prefill_builder_propagates_only_supported_context_bounds(
    query_lens, seq_lens, q_slice, ratio, expected
):
    builder = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.compress_ratio = ratio
    builder.max_prefill_buffer_size = 1_000_000
    starts = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(0)
    chunk = builder.build_one_prefill_chunk(
        slice(0, len(query_lens)),
        slice(*q_slice),
        starts,
        torch.tensor(seq_lens, dtype=torch.int32),
        torch.zeros(len(query_lens), 4096, dtype=torch.int32),
    )
    assert chunk.context_lower_bound == expected
    if expected:
        assert expected == int(chunk.valid_lens.min())


def _spans_device(start_seq_loc, seq_len_per_batch, compress_ratio):
    """Call the device variant with the arange the builder caches for it."""
    num_tokens = int(start_seq_loc[-1].item())
    return kv_spans_from_batches_device(
        cu_seqlens_q=start_seq_loc.int(),
        seq_len_per_batch=seq_len_per_batch.int(),
        token_arange_p1=torch.arange(1, num_tokens + 9, dtype=torch.int32),
        num_tokens=num_tokens,
        compress_ratio=compress_ratio,
    )


def _slice_tuple(chunk: tuple[slice, slice]) -> tuple[tuple[int, int], tuple[int, int]]:
    req_slice, query_slice = chunk
    return (
        (req_slice.start, req_slice.stop),
        (query_slice.start, query_slice.stop),
    )


def test_split_indexer_prefill_chunks_respects_workspace_and_logits_budget():
    chunks = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([5, 7, 11]),
        query_lens_cpu=torch.tensor([2, 3, 4]),
        workspace_size=12,
        max_logits_bytes=12 * 4,
        request_offset=10,
    )

    assert [_slice_tuple(chunk) for chunk in chunks] == [
        ((10, 11), (0, 2)),
        ((11, 12), (0, 1)),
        ((11, 12), (1, 2)),
        ((11, 12), (2, 3)),
        ((12, 13), (0, 1)),
        ((12, 13), (1, 2)),
        ((12, 13), (2, 3)),
        ((12, 13), (3, 4)),
    ]


def test_split_indexer_prefill_chunks_respects_logits_elem_bytes():
    chunks_bf16 = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([12]),
        query_lens_cpu=torch.tensor([4]),
        workspace_size=16,
        max_logits_bytes=12 * 4 * 2,
        logits_elem_bytes=2,
    )
    chunks_fp32 = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([12]),
        query_lens_cpu=torch.tensor([4]),
        workspace_size=16,
        max_logits_bytes=12 * 4 * 2,
        logits_elem_bytes=4,
    )
    assert [_slice_tuple(chunk) for chunk in chunks_bf16] == [((0, 1), (0, 4))]
    assert [_slice_tuple(chunk) for chunk in chunks_fp32] == [
        ((0, 1), (0, 2)),
        ((0, 1), (2, 4)),
    ]


def test_split_indexer_prefill_chunks_respects_logits_width_align():
    budget_bytes = 32 * 1024 * 1024
    kv_len = 8193
    aligned_kv = ((kv_len + 31) // 32) * 32
    assert aligned_kv == 8224

    chunks_unaligned = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([kv_len]),
        query_lens_cpu=torch.tensor([2048]),
        workspace_size=262144,
        max_logits_bytes=budget_bytes,
        logits_elem_bytes=2,
    )
    assert [_slice_tuple(c) for c in chunks_unaligned] == [
        ((0, 1), (0, 2047)),
        ((0, 1), (2047, 2048)),
    ]
    assert 2047 * aligned_kv * 2 > budget_bytes

    chunks_aligned = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([kv_len]),
        query_lens_cpu=torch.tensor([2048]),
        workspace_size=262144,
        max_logits_bytes=budget_bytes,
        logits_elem_bytes=2,
        logits_width_align=32,
    )
    assert [_slice_tuple(c) for c in chunks_aligned] == [
        ((0, 1), (0, 2040)),
        ((0, 1), (2040, 2048)),
    ]
    for _, qs in chunks_aligned:
        assert (qs.stop - qs.start) * aligned_kv * 2 <= budget_bytes

    # Workspace constraint stays on raw (unaligned) sequence lengths.
    ws_chunks = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([50, 50]),
        query_lens_cpu=torch.tensor([1, 1]),
        workspace_size=100,
        max_logits_bytes=1024 * 1024,
        logits_elem_bytes=2,
        logits_width_align=32,
    )
    assert [_slice_tuple(c) for c in ws_chunks] == [((0, 2), (0, 2))]

    # Multi-request packing enforces aligned width on the logits budget.
    pack_unaligned = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([17, 17]),
        query_lens_cpu=torch.tensor([1, 1]),
        workspace_size=64,
        max_logits_bytes=254,
        logits_elem_bytes=2,
    )
    pack_aligned = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([17, 17]),
        query_lens_cpu=torch.tensor([1, 1]),
        workspace_size=64,
        max_logits_bytes=254,
        logits_elem_bytes=2,
        logits_width_align=32,
    )
    assert [_slice_tuple(c) for c in pack_unaligned] == [((0, 2), (0, 2))]
    assert [_slice_tuple(c) for c in pack_aligned] == [
        ((0, 1), (0, 1)),
        ((1, 2), (0, 1)),
    ]

    # Zero-length sequence stays unaligned and does not divide by zero.
    zero_chunks = split_indexer_prefill_chunks(
        seq_lens_cpu=torch.tensor([0]),
        query_lens_cpu=torch.tensor([4]),
        workspace_size=64,
        max_logits_bytes=64,
        logits_elem_bytes=2,
        logits_width_align=32,
    )
    assert [_slice_tuple(c) for c in zero_chunks] == [((0, 1), (0, 4))]

    for bad_align in (0, -32):
        with pytest.raises(ValueError, match="logits_width_align"):
            split_indexer_prefill_chunks(
                seq_lens_cpu=torch.tensor([16]),
                query_lens_cpu=torch.tensor([1]),
                workspace_size=64,
                max_logits_bytes=64,
                logits_width_align=bad_align,
            )
    with pytest.raises(ValueError, match="logits_elem_bytes"):
        split_indexer_prefill_chunks(
            seq_lens_cpu=torch.tensor([16]),
            query_lens_cpu=torch.tensor([1]),
            workspace_size=64,
            max_logits_bytes=64,
            logits_elem_bytes=0,
        )


def test_kv_spans_from_batches_token_domain():
    starts, ends = kv_spans_from_batches(
        start_seq_loc=torch.tensor([0, 2, 5]),
        seq_len_per_batch=torch.tensor([5, 9]),
        device=torch.device("cpu"),
        compress_ratio=1,
    )

    assert starts.tolist() == [0, 0, 5, 5, 5]
    assert ends.tolist() == [4, 5, 12, 13, 14]
    assert starts.dtype == torch.int32
    assert ends.dtype == torch.int32


def test_kv_spans_from_batches_compressed_domain():
    starts, ends = kv_spans_from_batches(
        start_seq_loc=torch.tensor([0, 2, 5]),
        seq_len_per_batch=torch.tensor([8, 12]),
        device=torch.device("cpu"),
        compress_ratio=4,
    )

    assert starts.tolist() == [0, 0, 2, 2, 2]
    assert ends.tolist() == [1, 2, 4, 4, 5]


def test_kv_spans_from_batches_handles_empty_selection():
    starts, ends = kv_spans_from_batches(
        start_seq_loc=torch.tensor([0, 0, 0]),
        seq_len_per_batch=torch.tensor([5, 9]),
        device=torch.device("cpu"),
        compress_ratio=1,
    )

    assert starts.tolist() == []
    assert ends.tolist() == []
    assert starts.dtype == torch.int32
    assert ends.dtype == torch.int32


def test_kv_spans_device_matches_host_variant():
    """The decode path builds ks/ke on device to dodge a per-draft-step D2H;
    it must stay bit-identical to the host builder the prefill path still uses.
    """
    cases = [
        # token domain, ragged selection
        (torch.tensor([0, 2, 5]), torch.tensor([5, 9]), 1),
        # compressed domain (V4)
        (torch.tensor([0, 2, 5]), torch.tensor([8, 12]), 4),
        # uniform MTP decode: next_n=4 tokens per request
        (torch.tensor([0, 4, 8, 12]), torch.tensor([131, 4096, 77]), 4),
        # CUDA-graph padding: trailing requests carry query_len == 0
        (torch.tensor([0, 4, 8, 8, 8]), torch.tensor([64, 4096, 0, 0]), 4),
        # plain single-token decode
        (torch.tensor([0, 1, 2, 3]), torch.tensor([17, 33, 65]), 1),
        # a request in the *middle* contributes no token: the duplicate entry
        # it leaves in cu_seqlens_q must not capture any of its neighbours.
        (torch.tensor([0, 2, 2, 5, 6]), torch.tensor([100, 55, 4096, 7]), 1),
        (torch.tensor([0, 2, 2, 5, 6]), torch.tensor([100, 55, 4096, 7]), 4),
    ]
    for start_seq_loc, seq_lens, ratio in cases:
        host_s, host_e = kv_spans_from_batches(
            start_seq_loc=start_seq_loc,
            seq_len_per_batch=seq_lens,
            device=torch.device("cpu"),
            compress_ratio=ratio,
        )
        dev_s, dev_e = _spans_device(start_seq_loc, seq_lens, ratio)

        assert dev_s.tolist() == host_s.tolist(), (start_seq_loc, seq_lens, ratio)
        assert dev_e.tolist() == host_e.tolist(), (start_seq_loc, seq_lens, ratio)
        assert dev_s.dtype == torch.int32
        assert dev_e.dtype == torch.int32


def test_kv_spans_device_handles_empty_selection():
    starts, ends = _spans_device(
        torch.tensor([0, 0, 0]), torch.tensor([5, 9]), compress_ratio=1
    )

    assert starts.tolist() == []
    assert ends.tolist() == []
    assert starts.dtype == torch.int32
    assert ends.dtype == torch.int32


def test_kv_spans_device_needs_no_cpu_copy_of_seq_lens():
    """Regression: the builder must not touch ``seq_lens`` on the host.

    ``.cpu()`` / ``.item()`` on the device seq_lens is what cost a blocking
    16-byte D2H per draft step, so fail loudly if the implementation reaches
    for it again.
    """

    class NoHostAccess(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        def cpu(self, *args, **kwargs):  # noqa: D102
            raise AssertionError("seq_lens must not be copied to host")

        def tolist(self):  # noqa: D102
            raise AssertionError("seq_lens must not be copied to host")

    seq_lens = NoHostAccess(torch.tensor([64, 4096, 0, 0], dtype=torch.int32))
    starts, ends = kv_spans_from_batches_device(
        cu_seqlens_q=torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32),
        seq_len_per_batch=seq_lens,
        token_arange_p1=torch.arange(1, 33, dtype=torch.int32),
        num_tokens=8,
        compress_ratio=4,
    )

    assert starts.numel() == 8
    assert ends.numel() == 8


def test_get_max_prefill_buffer_size_scales_with_model_len():
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=163840),
    )

    assert get_max_prefill_buffer_size(vllm_config) == 163840 * 40


def test_get_max_decode_context_len_uses_cache_domain_upper_bound():
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4097),
    )

    assert get_max_decode_context_len(vllm_config, compress_ratio=1) == 4097
    assert get_max_decode_context_len(vllm_config, compress_ratio=4) == 1025


def test_storage_block_size_is_scoped_to_compressed_build():
    spec = SimpleNamespace(block_size=256, storage_block_size=128, num_states=64)
    assert _indexer_page_size(spec, 1) == 256
    assert _indexer_page_size(spec, 4) == 128
    assert spec.block_size == 256


def test_storage_block_size_falls_back_to_num_states_then_ratio():
    spec = SimpleNamespace(block_size=128, storage_block_size=None, tokens_per_state=2)
    assert _indexer_page_size(spec, 2) == 64
    spec.num_states = 32
    assert _indexer_page_size(spec, 2) == 32


def test_pcp_dual_chunk_causal_spans_and_query_subchunks():
    """Runner represents each PCP segment as a request ending at its own position."""
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerMetadataBuilder,
    )

    builder = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.compress_ratio = 1
    builder.max_prefill_buffer_size = 100
    # One request with cached prefix 8, local segments [8,9] and [14,15].
    starts = torch.tensor([0, 2, 4], dtype=torch.int32)
    ends = torch.tensor([10, 16], dtype=torch.int32)
    blocks = torch.tensor([[3], [3]], dtype=torch.int32)
    chunk = builder.build_one_prefill_chunk(
        slice(0, 2), slice(0, 4), starts, ends, blocks
    )
    assert chunk.valid_lens.tolist() == [9, 10, 15, 16]
    assert chunk.cu_seqlens_q.tolist() == [0, 2, 4]
    sub = builder.build_one_prefill_chunk(
        slice(1, 2), slice(0, 1), starts, ends, blocks
    )
    assert sub.valid_lens.tolist() == [15]
    assert (sub.token_start, sub.token_end) == (2, 3)


def test_pcp_single_token_prefill_is_not_a_replicated_decode(monkeypatch):
    from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer as mod

    builder = object.__new__(mod.IluDeepseekV32IndexerMetadataBuilder)
    builder.pcp_world_size = 2
    builder.compress_ratio = 1
    builder.use_flattening = False
    builder.max_prefill_buffer_size = 100
    builder.device = torch.device("cpu")
    # build() feeds this buffer to CommonAttentionMetadata.token_to_req_indices
    # (allocated unconditionally in __init__ since the V4.1 landing).
    builder.req_id_per_token_buffer = torch.empty(16, dtype=torch.int32)
    builder.kv_cache_spec = SimpleNamespace(num_states=64)
    monkeypatch.setattr(mod.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 1)
    cm = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=9,
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([9], dtype=torch.int32),
        seq_lens=torch.tensor([9], dtype=torch.int32),
        slot_mapping=torch.tensor([8, 9]),
        block_table_tensor=torch.tensor([[0]]),
        is_prefilling=torch.tensor([True]),
    )

    def token_to_req_indices(buffer):
        # Stand-in for CommonAttentionMetadata.token_to_req_indices: one real
        # token from request 0 -> req id 0.
        return torch.zeros(cm.num_actual_tokens, dtype=torch.int32)

    cm.token_to_req_indices = token_to_req_indices
    meta = builder.build(0, cm)
    assert meta.num_decode_tokens == 0
    assert meta.num_prefill_tokens == 1
    assert meta.prefill.chunks[0].valid_lens.tolist() == [9]
    assert meta.pcp_world_size == 2


@pytest.mark.parametrize("seq_lens", [[0], [0, 0], [7, 0]])
def test_split_prefill_chunks_no_local_queries(seq_lens):
    assert (
        split_indexer_prefill_chunks(
            torch.tensor(seq_lens),
            torch.zeros(len(seq_lens), dtype=torch.int32),
            workspace_size=32,
            max_logits_bytes=64,
        )
        == []
    )


def test_split_indexer_prefill_chunks_int8_bf16_wave_aligned():
    # 110K context with 128 MiB BF16 (2 B/elem) logits budget and 256-query wave alignment:
    # max_q = floor(67,108,864 / 112,640) = 595 -> aligned down to 512 -> exact 4 x 512 chunks.
    chunks = split_indexer_prefill_chunks(
        torch.tensor([112640], dtype=torch.int32),
        torch.tensor([2048], dtype=torch.int32),
        workspace_size=131072,
        max_logits_bytes=128 * 1024 * 1024,
        logits_elem_bytes=2,
        subchunk_q_align=256,
    )
    assert chunks == [
        (slice(0, 1), slice(0, 512)),
        (slice(0, 1), slice(512, 1024)),
        (slice(0, 1), slice(1024, 1536)),
        (slice(0, 1), slice(1536, 2048)),
    ]

    # When chunk_m <= max_q (400 <= 595), do not split unnecessarily.
    no_split = split_indexer_prefill_chunks(
        torch.tensor([112640], dtype=torch.int32),
        torch.tensor([400], dtype=torch.int32),
        workspace_size=131072,
        max_logits_bytes=128 * 1024 * 1024,
        logits_elem_bytes=2,
        subchunk_q_align=256,
    )
    assert no_split == [(slice(0, 1), slice(0, 400))]
