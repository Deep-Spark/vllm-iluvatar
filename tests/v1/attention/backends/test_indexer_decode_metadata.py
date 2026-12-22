# SPDX-License-Identifier: Apache-2.0
"""Integer bounds and replay validation for fused indexer metadata.

TRITON_INTERPRET=1 runs the numerical cases on CPU without a GPU.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadataBuilder,
)
from vllm_iluvatar.v1.attention.backends.mla.indexer_decode_metadata import (
    build_indexer_decode_metadata,
)

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cpu" if INTERPRET else "cuda"
pytestmark = pytest.mark.skipif(
    not INTERPRET and not torch.cuda.is_available(),
    reason="requires GPU or interpreter",
)


def reference(q, seq, ratio, padded, flat):
    counts = q[1:] - q[:-1]
    compressed = seq // ratio
    prefix = torch.cat((torch.zeros(1, dtype=torch.int32), compressed.cumsum(0).int()))
    ks = torch.zeros(padded, dtype=torch.int32)
    ke = torch.zeros_like(ks)
    for b, count in enumerate(counts.tolist()):
        for j in range(count):
            row = int(q[b] - q[0]) + j
            ks[row] = prefix[b]
            ke[row] = prefix[b] + (int(seq[b]) - count + j + 1) // ratio
    return dict(
        cu_seqlens_q=q - q[0],
        cu_seqlens_kv=prefix,
        per_req_decode_lens=counts,
        compressed_seq_lens=compressed,
        decode_lens=torch.ones(padded, dtype=torch.int32) if flat else counts,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
        valid_lens=ke - ks,
    )


def inputs(counts, padded, origin=0):
    counts = torch.tensor(counts, dtype=torch.int32)
    q = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0).int())) + origin
    seq = 112637 + torch.arange(len(counts), dtype=torch.int32) * 17 + counts
    if len(seq):
        seq[0] = counts[0] + 3
    assert int(counts.sum()) <= padded
    return q, seq


def request_ids(q, padded):
    ids = torch.full((padded,), -1, dtype=torch.int32)
    for b in range(len(q) - 1):
        ids[int(q[b] - q[0]) : int(q[b + 1] - q[0])] = b
    return ids.to(DEVICE)


def assert_outputs(actual, expected):
    for name in expected:
        torch.testing.assert_close(
            actual[name].cpu(),
            expected[name],
            rtol=0,
            atol=0,
            msg=lambda msg, name=name: name + ": " + msg,
        )


@pytest.mark.parametrize(
    "counts,padded,origin",
    [
        ([4, 2, 0], 7, 0),
        ([1, 0, 1, 0], 8, 7),
        ([6] * 16, 96, 0),
        ([0] * 16, 96, 0),
        ([i % 4 for i in range(129)], 512, 0),
        ([200, 200, 200, 0], 640, 11),
        ([], 8, 0),
        ([], 0, 0),
    ],
)
@pytest.mark.parametrize(
    "ratio,flat,with_ids",
    [(1, False, False), (2, True, True), (4, True, False), (4, False, True)],
)
def test_decode_bounds(counts, padded, origin, ratio, flat, with_ids):
    q, seq = inputs(counts, padded, origin)
    expected = reference(q, seq, ratio, padded, flat)
    actual = {
        name: torch.full_like(value, -99, device=DEVICE)
        for name, value in expected.items()
    }
    build_indexer_decode_metadata(
        q.to(DEVICE),
        seq.to(DEVICE),
        compress_ratio=ratio,
        flatten_decode_lens=flat,
        token_to_req_indices=request_ids(q, padded) if with_ids else None,
        **actual,
    )
    assert_outputs(actual, expected)


@pytest.mark.skipif(INTERPRET, reason="CUDA graph requires compiled GPU kernels")
@pytest.mark.parametrize("with_ids", [False, True])
def test_graph_updates_lengths_and_padding(with_ids):
    padded = 96
    q, seq = inputs([6] * 16, padded)
    gpu_q, gpu_seq = q.to(DEVICE), seq.to(DEVICE)
    expected = reference(q, seq, 4, padded, True)
    actual = {
        name: torch.empty_like(value, device=DEVICE) for name, value in expected.items()
    }
    ids = request_ids(q, padded) if with_ids else None

    def run():
        build_indexer_decode_metadata(
            gpu_q,
            gpu_seq,
            compress_ratio=4,
            flatten_decode_lens=True,
            token_to_req_indices=ids,
            **actual,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for counts in ([1, 0, 3, 2] * 4, [0] * 16, [6] * 16):
        q, seq = inputs(counts, padded)
        gpu_q.copy_(q)
        gpu_seq.copy_(seq)
        if with_ids:
            ids.copy_(request_ids(q, padded))
        for value in actual.values():
            value.fill_(-99)
        graph.replay()
        assert_outputs(actual, reference(q, seq, 4, padded, True))


@pytest.mark.parametrize(
    "counts,padded,uniform_width",
    [
        ([6, 6, 6], 18, 6),
        ([3, 0, 1], 8, None),
        ([1, 1, 0], 8, None),
        ([1, 1, 0], 3, 1),
        ([1, 0, 1], 3, None),
        ([3, 3, 3], 9, None),
    ],
)
def test_builder_preserves_request_and_legacy_lengths(counts, padded, uniform_width):
    q, seq = inputs(counts, padded)
    builder = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    builder.num_speculative_tokens = 5
    builder.use_flattening = True
    builder.compress_ratio = 4
    builder.max_decode_context_len = 262144
    b = len(counts)
    builder.uniform_score_offsets = {
        width: torch.arange(b + 1, device=DEVICE, dtype=torch.int32) * width
        for width in (1, builder.num_speculative_tokens + 1)
    }
    flat = max(counts) > 1
    expected = reference(q, seq, 4, padded, flat)
    fields = {
        "cu_seqlens_q": "cu_seqlens_q_buffer",
        "cu_seqlens_kv": "cu_seqlens_kv_buffer",
        "per_req_decode_lens": "per_req_decode_lens_buffer",
        "compressed_seq_lens": "decode_compressed_seq_lens_buffer",
        "decode_lens": "decode_lens_buffer",
        "cu_seqlen_ks": "cu_seqlen_ks_buffer",
        "cu_seqlen_ke": "cu_seqlen_ke_buffer",
        "valid_lens": "valid_lens_buffer",
    }
    for name, field in fields.items():
        setattr(builder, field, torch.empty_like(expected[name], device=DEVICE))
    common = SimpleNamespace(
        query_start_loc=q.to(DEVICE),
        query_start_loc_cpu=q,
        seq_lens=seq.to(DEVICE),
        _token_to_req_indices_cache=None,
        block_table_tensor=torch.zeros(b, 2, device=DEVICE, dtype=torch.int32),
    )
    meta = builder._build_fused_decode_metadata(common, b, padded)
    actual = {
        name: getattr(meta, "seq_lens" if name == "compressed_seq_lens" else name)
        for name in expected
    }
    assert_outputs(actual, expected)
    assert meta.max_q_len == max(counts)
    assert meta.write_max_decode_len == max(counts)
    assert meta.decode_is_uniform == (min(counts) == max(counts))
    nonzero = [n for n in counts if n]
    assert meta.requires_padding == (len(set(nonzero)) > 1)
    assert meta.score_q_is_complete == (sum(counts) == padded)
    if uniform_width is None:
        assert meta.uniform_score_q is None
    else:
        offsets = builder.uniform_score_offsets[uniform_width]
        torch.testing.assert_close(meta.uniform_score_q, offsets)
        assert meta.uniform_score_q.data_ptr() == offsets.data_ptr()


@pytest.mark.skipif(INTERPRET, reason="paged logits requires GPU kernels")
def test_metadata_graph_drives_valid_only_logits_and_topk():
    import ixformer.inference.functions as ops

    torch.manual_seed(29)
    padded, width = 16, 4096
    q_offsets = torch.tensor([0, 6, 9, 9], dtype=torch.int32)
    seq = torch.tensor([2307, 4097, 0], dtype=torch.int32)
    gpu_q, gpu_seq = q_offsets.to(DEVICE), seq.to(DEVICE)
    expected = reference(q_offsets, seq, 4, padded, True)
    metadata = {k: torch.empty_like(v, device=DEVICE) for k, v in expected.items()}
    q = torch.randn(padded, 32, 128, device=DEVICE, dtype=torch.bfloat16) * 0.1
    kv = torch.randn(27, 128, 128, device=DEVICE, dtype=torch.bfloat16) * 0.1
    weights = torch.rand(padded, 32, device=DEVICE, dtype=torch.bfloat16)
    table = torch.arange(27, device=DEVICE, dtype=torch.int32).reshape(3, 9)
    dirty = torch.empty(padded, width, device=DEVICE, dtype=torch.bfloat16)
    clean = torch.empty_like(dirty)
    actual_ids = torch.empty(padded, 512, device=DEVICE, dtype=torch.int32)
    expected_ids = torch.empty_like(actual_ids)

    def select(md, logits, indices, mask):
        ops.dsa_indexer_mqa_logits_with_kvcache(
            q,
            md["cu_seqlens_q"],
            md["cu_seqlens_kv"],
            kv,
            table,
            weights,
            logits=logits,
            max_q_len=6,
            max_kv_len=1024,
            max_context_len=width,
            valid_lens=md["valid_lens"],
            mask_invalid=mask,
        )
        ops.dsa_update_topk_indices(
            logits, md["cu_seqlen_ks"], md["cu_seqlen_ke"], 512, indices
        )

    def run():
        build_indexer_decode_metadata(
            gpu_q, gpu_seq, compress_ratio=4, flatten_decode_lens=True, **metadata
        )
        select(metadata, dirty, actual_ids, False)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for lengths in ([2307, 4097, 0], [7, 13, 0], [2307, 4097, 0]):
        seq = torch.tensor(lengths, dtype=torch.int32)
        gpu_seq.copy_(seq)
        expected = reference(q_offsets, seq, 4, padded, True)
        reference_gpu = {k: v.to(DEVICE) for k, v in expected.items()}
        dirty.fill_(float("nan"))
        graph.replay()
        select(reference_gpu, clean, expected_ids, True)
        assert_outputs(metadata, expected)
        torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)


def _mla_mapping_builder(capacity):
    from vllm_iluvatar.v1.attention.backends.mla.ilu_flashmla_sparse import (
        IluFlashMLASparseMetadataBuilder,
    )

    builder = object.__new__(IluFlashMLASparseMetadataBuilder)
    builder.req_id_per_token_buffer = torch.full(
        (capacity,), -99, dtype=torch.int32, device=DEVICE
    )
    return builder


def _mla_mapping_metadata(query_start_loc_cpu, query_start_loc, padded):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    num_reqs = query_start_loc.shape[0] - 1
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE),
        num_reqs=num_reqs,
        num_actual_tokens=padded,
        max_query_len=padded,
        max_seq_len=padded,
        block_table_tensor=torch.zeros((num_reqs, 1), dtype=torch.int32, device=DEVICE),
        slot_mapping=torch.zeros(padded, dtype=torch.int64, device=DEVICE),
    )


@pytest.mark.parametrize(
    "cpu_starts,device_starts,padded,expected",
    [
        ([0, 1, 3, 4, 4], [0, 2, 2, 3, 4], 8, [0, 0, 2, 3, 0, 0, 0, 0]),
        ([0, 6, 12, 12], [0, 6, 12, 12], 18, [0] * 6 + [1] * 6 + [0] * 6),
        ([0, 0, 0], [0, 0, 0], 4, [0] * 4),
        ([0], [0], 0, []),
    ],
)
def test_mla_request_mapping_uses_device_boundaries(
    cpu_starts, device_starts, padded, expected
):
    """Device boundaries can differ from the CPU shape used for dispatch."""
    builder = _mla_mapping_builder(max(padded, 1))
    common = _mla_mapping_metadata(
        torch.tensor(cpu_starts, dtype=torch.int32),
        torch.tensor(device_starts, dtype=torch.int32, device=DEVICE),
        padded,
    )
    result = builder._build_req_id_per_token(common)
    assert result.shape == (padded,)
    if padded:
        assert result.data_ptr() == builder.req_id_per_token_buffer.data_ptr()
    torch.testing.assert_close(
        result.cpu(), torch.tensor(expected, dtype=torch.int32), rtol=0, atol=0
    )


def test_mla_request_mapping_keeps_capture_buffer_with_shared_cache():
    builder = _mla_mapping_builder(8)
    query = torch.tensor([0, 2, 3, 3], dtype=torch.int32)
    common = _mla_mapping_metadata(query, query.to(DEVICE), 4)
    cached = torch.tensor([0, 0, 1, 0], dtype=torch.int32, device=DEVICE)
    common._token_to_req_indices_cache = cached
    result = builder._build_req_id_per_token(common)
    assert result.data_ptr() == builder.req_id_per_token_buffer.data_ptr()
    assert result.data_ptr() != cached.data_ptr()
    cached.fill_(7)
    torch.testing.assert_close(
        result.cpu(), torch.tensor([0, 0, 1, 0], dtype=torch.int32), rtol=0, atol=0
    )


@pytest.mark.skipif(INTERPRET, reason="CUDA graph requires compiled GPU kernels")
def test_mla_request_mapping_queued_mtp_graph_batches():
    """Queue four draft updates per proposal across 4 -> 3 padded requests."""
    batches = [
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 3],
        [0, 1, 2, 2, 2],
        [0, 0, 0, 0, 0],
        [0, 1, 2, 3, 4],
    ]
    cpu_queries = [torch.tensor(q, dtype=torch.int32) for q in batches]
    device_queries = [q.to(DEVICE) for q in cpu_queries]
    query = device_queries[0].clone()
    builder = _mla_mapping_builder(4)
    common = _mla_mapping_metadata(cpu_queries[0], query, 4)
    mapping = builder._build_req_id_per_token(common)
    output = torch.empty_like(mapping)
    output.copy_(mapping)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output.copy_(mapping)

    snapshots = []
    expected = []
    for cpu_query, device_query in zip(cpu_queries, device_queries):
        query.copy_(device_query)
        common.query_start_loc_cpu = cpu_query
        for _ in range(4):
            common._token_to_req_indices_cache = None
            current = builder._build_req_id_per_token(common)
            assert current.data_ptr() == mapping.data_ptr()
            graph.replay()
            snapshots.append(output.clone())
            counts = (cpu_query[1:] - cpu_query[:-1]).tolist()
            ids = [req for req, count in enumerate(counts) for _ in range(count)]
            expected.append(ids + [0] * (4 - len(ids)))
    # No synchronization between proposal builds or graph replays above.
    actual = torch.stack(snapshots).cpu()
    torch.testing.assert_close(
        actual, torch.tensor(expected, dtype=torch.int32), rtol=0, atol=0
    )


@pytest.mark.parametrize("compress_ratio", [1, 4])
def test_update_draft_decode_metadata_keeps_padded_rows_zero(compress_ratio):
    """Padded tail rows incremented by _update_draft_inputs_kernel must remain zero."""
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepSeekV32IndexerDecodeMetadata,
        IluDeepseekV32IndexerMetadata,
    )

    b_cap = 8
    builder = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    builder._fused_glm5next_decode_metadata = False
    builder.compress_ratio = compress_ratio
    builder.cu_seqlens_kv_buffer = torch.zeros(
        b_cap + 1, dtype=torch.int32, device=DEVICE
    )

    # Simulate _prepare_decode_inputs_kernel (B_live=2) followed by
    # _update_draft_inputs_kernel incrementing all B_cap rows (padded tail -> 4).
    qsl = torch.tensor([0, 1, 2, 2, 2, 2, 2, 2, 2], dtype=torch.int32, device=DEVICE)
    seq_lens = torch.tensor(
        [12, 25, 4, 4, 4, 4, 4, 4], dtype=torch.int32, device=DEVICE
    )
    seq_lens_snapshot = seq_lens.clone()
    decode_seq_lens = torch.full((b_cap,), -1, dtype=torch.int32, device=DEVICE)
    decode = IluDeepSeekV32IndexerDecodeMetadata(
        block_table=torch.zeros((b_cap, 1), dtype=torch.int32, device=DEVICE),
        seq_lens=decode_seq_lens,
        decode_lens=torch.ones(b_cap, dtype=torch.int32, device=DEVICE),
        requires_padding=False,
        cu_seqlen_ks=torch.full((b_cap,), -1, dtype=torch.int32, device=DEVICE),
        cu_seqlen_ke=torch.full((b_cap,), -1, dtype=torch.int32, device=DEVICE),
        valid_lens=torch.full((b_cap,), -1, dtype=torch.int32, device=DEVICE),
        cu_seqlens_kv=builder.cu_seqlens_kv_buffer,
        cu_seqlens_q=qsl,
        max_context_len=1024,
        max_q_len=1,
        max_kv_len=1024,
        per_req_decode_lens=torch.ones(b_cap, dtype=torch.int32, device=DEVICE),
    )
    metadata = IluDeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        num_reqs=b_cap,
        max_query_len=1,
        max_seq_len=1024,
        num_actual_tokens=b_cap,
        query_start_loc=qsl,
        slot_mapping=torch.zeros(b_cap, dtype=torch.int64, device=DEVICE),
        head_dim=128,
        block_table=None,
        token_to_req_indices=torch.arange(b_cap, dtype=torch.int32, device=DEVICE),
        num_states=1,
        num_decodes=b_cap,
        num_decode_tokens=b_cap,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=decode,
        raw_slot_mapping=None,
    )

    builder.update_draft_decode_metadata(metadata)
    # Shared metadata.seq_lens (input_buffers.seq_lens) must never be mutated in place.
    assert torch.equal(seq_lens, seq_lens_snapshot)
    s0, s1 = 12 // compress_ratio, 25 // compress_ratio
    assert decode.seq_lens.cpu().tolist() == [s0, s1, 0, 0, 0, 0, 0, 0]
    assert builder.cu_seqlens_kv_buffer.cpu().tolist() == [
        0,
        s0,
        s0 + s1,
        s0 + s1,
        s0 + s1,
        s0 + s1,
        s0 + s1,
        s0 + s1,
        s0 + s1,
    ]
    assert decode.cu_seqlen_ks.cpu().tolist() == [0, s0, 0, 0, 0, 0, 0, 0]
    assert decode.cu_seqlen_ke.cpu().tolist() == [s0, s0 + s1, 0, 0, 0, 0, 0, 0]
    assert decode.valid_lens.cpu().tolist() == [s0, s1, 0, 0, 0, 0, 0, 0]

    if not INTERPRET:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            builder.update_draft_decode_metadata(metadata)
        # Replay with 3 active requests and dirty padded tail seq_lens.
        qsl.copy_(torch.tensor([0, 1, 2, 3, 3, 3, 3, 3, 3], dtype=torch.int32))
        replay_seq = torch.tensor(
            [16, 20, 28, 5, 5, 5, 5, 5], dtype=torch.int32, device=DEVICE
        )
        seq_lens.copy_(replay_seq)
        graph.replay()
        assert torch.equal(seq_lens, replay_seq)
        r0, r1, r2 = 16 // compress_ratio, 20 // compress_ratio, 28 // compress_ratio
        assert decode.seq_lens.cpu().tolist() == [r0, r1, r2, 0, 0, 0, 0, 0]
        assert decode.cu_seqlen_ks.cpu().tolist() == [0, r0, r0 + r1, 0, 0, 0, 0, 0]
        assert decode.cu_seqlen_ke.cpu().tolist() == [
            r0,
            r0 + r1,
            r0 + r1 + r2,
            0,
            0,
            0,
            0,
            0,
        ]
        assert decode.valid_lens.cpu().tolist() == [r0, r1, r2, 0, 0, 0, 0, 0]


def test_update_draft_decode_metadata_rejects_aliased_seq_lens_and_non_unit_tokens():
    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepSeekV32IndexerDecodeMetadata,
        IluDeepseekV32IndexerMetadata,
    )

    b_cap = 4
    builder = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    builder._fused_glm5next_decode_metadata = False
    builder.compress_ratio = 1
    builder.cu_seqlens_kv_buffer = torch.zeros(
        b_cap + 1, dtype=torch.int32, device=DEVICE
    )
    qsl = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=DEVICE)
    seq_lens = torch.tensor([10, 20, 4, 4], dtype=torch.int32, device=DEVICE)
    decode = IluDeepSeekV32IndexerDecodeMetadata(
        block_table=torch.zeros((b_cap, 1), dtype=torch.int32, device=DEVICE),
        seq_lens=seq_lens,
        decode_lens=torch.ones(b_cap, dtype=torch.int32, device=DEVICE),
        requires_padding=False,
        cu_seqlen_ks=torch.zeros(b_cap, dtype=torch.int32, device=DEVICE),
        cu_seqlen_ke=torch.zeros(b_cap, dtype=torch.int32, device=DEVICE),
        valid_lens=torch.zeros(b_cap, dtype=torch.int32, device=DEVICE),
        cu_seqlens_kv=builder.cu_seqlens_kv_buffer,
        cu_seqlens_q=qsl,
        max_context_len=1024,
        max_q_len=1,
        max_kv_len=1024,
        per_req_decode_lens=torch.ones(b_cap, dtype=torch.int32, device=DEVICE),
    )
    metadata = IluDeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        num_reqs=b_cap,
        max_query_len=1,
        max_seq_len=1024,
        num_actual_tokens=b_cap,
        query_start_loc=qsl,
        slot_mapping=torch.zeros(b_cap, dtype=torch.int64, device=DEVICE),
        head_dim=128,
        block_table=None,
        token_to_req_indices=torch.arange(b_cap, dtype=torch.int32, device=DEVICE),
        num_states=1,
        num_decodes=b_cap,
        num_decode_tokens=b_cap,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=decode,
        raw_slot_mapping=None,
    )

    with pytest.raises(ValueError, match="aliasing shared metadata.seq_lens"):
        builder.update_draft_decode_metadata(metadata)
    # Shared seq_lens must stay untouched on error.
    assert seq_lens.cpu().tolist() == [10, 20, 4, 4]

    # Non-unit decode tokens must raise rather than silently skipping ks/ke/valid_lens.
    decode.seq_lens = torch.zeros_like(seq_lens)
    metadata.num_decode_tokens = b_cap * 2
    with pytest.raises(ValueError, match="requires 1 token per decode request"):
        builder.update_draft_decode_metadata(metadata)


def test_update_draft_decode_metadata_refreshes_compressed_slot_mapping():
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_compressed_slot_mapping,
    )

    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepSeekV32IndexerDecodeMetadata,
        IluDeepseekV32IndexerMetadata,
    )

    b_cap = 4
    compress_ratio = 4
    num_states = 16
    builder = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    builder._fused_glm5next_decode_metadata = False
    builder.compress_ratio = compress_ratio
    builder.kv_cache_spec = SimpleNamespace(num_states=num_states)
    builder.cu_seqlens_kv_buffer = torch.zeros(
        b_cap + 1, dtype=torch.int32, device=DEVICE
    )
    builder.compressed_slot_mapping_buffer = torch.full(
        (b_cap,), -1, dtype=torch.int64, device=DEVICE
    )

    qsl = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=DEVICE)
    seq_lens = torch.tensor([8, 12, 4, 4], dtype=torch.int32, device=DEVICE)
    block_table = torch.tensor(
        [[2, 5], [3, 7], [-1, -1], [-1, -1]], dtype=torch.int32, device=DEVICE
    )
    raw_slot_mapping = torch.tensor([10, 20, -1, -1], dtype=torch.int64, device=DEVICE)
    decode = IluDeepSeekV32IndexerDecodeMetadata(
        block_table=block_table,
        seq_lens=torch.full((b_cap,), -1, dtype=torch.int32, device=DEVICE),
        decode_lens=torch.ones(b_cap, dtype=torch.int32, device=DEVICE),
        requires_padding=False,
        cu_seqlen_ks=torch.full((b_cap,), -1, dtype=torch.int32, device=DEVICE),
        cu_seqlen_ke=torch.full((b_cap,), -1, dtype=torch.int32, device=DEVICE),
        valid_lens=torch.full((b_cap,), -1, dtype=torch.int32, device=DEVICE),
        cu_seqlens_kv=builder.cu_seqlens_kv_buffer,
        cu_seqlens_q=qsl,
        max_context_len=1024,
        max_q_len=1,
        max_kv_len=1024,
        per_req_decode_lens=torch.ones(b_cap, dtype=torch.int32, device=DEVICE),
    )
    metadata = IluDeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        num_reqs=b_cap,
        max_query_len=1,
        max_seq_len=1024,
        num_actual_tokens=2,
        query_start_loc=qsl,
        slot_mapping=builder.compressed_slot_mapping_buffer,
        head_dim=128,
        block_table=block_table,
        token_to_req_indices=torch.arange(b_cap, dtype=torch.int32, device=DEVICE),
        num_states=num_states,
        num_decodes=b_cap,
        num_decode_tokens=b_cap,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=decode,
        raw_slot_mapping=raw_slot_mapping,
    )

    builder.update_draft_decode_metadata(metadata)
    expected = torch.full((b_cap,), -1, dtype=torch.int64, device=DEVICE)
    get_compressed_slot_mapping(
        metadata.num_actual_tokens,
        raw_slot_mapping,
        qsl,
        seq_lens,
        block_table.clamp(min=0),
        num_states,
        compress_ratio,
        out=expected,
    )
    assert torch.equal(builder.compressed_slot_mapping_buffer, expected)

    if not INTERPRET:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            builder.update_draft_decode_metadata(metadata)
        seq_lens.copy_(torch.tensor([16, 20, 5, 5], dtype=torch.int32, device=DEVICE))
        raw_slot_mapping.copy_(
            torch.tensor([11, 21, -1, -1], dtype=torch.int64, device=DEVICE)
        )
        graph.replay()
        expected_replay = torch.full((b_cap,), -1, dtype=torch.int64, device=DEVICE)
        get_compressed_slot_mapping(
            metadata.num_actual_tokens,
            raw_slot_mapping,
            qsl,
            seq_lens,
            block_table.clamp(min=0),
            num_states,
            compress_ratio,
            out=expected_replay,
        )
        assert torch.equal(builder.compressed_slot_mapping_buffer, expected_replay)


def test_kpool_tail_update_draft_decode_metadata():
    from vllm.v1.attention.backends.mla.indexer import compute_kpool_tail_slot_mapping

    from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
        IluDeepseekV32IndexerMetadata,
        IluKpoolTailMetadataBuilder,
    )

    b_cap = 4
    block_size = 4
    builder = object.__new__(IluKpoolTailMetadataBuilder)
    builder.kv_cache_spec = SimpleNamespace(block_size=block_size)
    slot_mapping = torch.full((b_cap,), -1, dtype=torch.int64, device=DEVICE)
    raw_slot_mapping = torch.tensor([10, 20, -1, -1], dtype=torch.int64, device=DEVICE)
    block_table = torch.tensor([[2], [5], [0], [0]], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=DEVICE)
    positions = torch.tensor([9, 15, 0, 0], dtype=torch.int64, device=DEVICE)

    metadata = IluDeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([10, 16, 0, 0], dtype=torch.int32, device=DEVICE),
        max_seq_len=1024,
        slot_mapping=slot_mapping,
        num_decodes=b_cap,
        num_decode_tokens=b_cap,
        num_prefills=0,
        num_prefill_tokens=0,
        num_reqs=b_cap,
        num_actual_tokens=2,
        positions=positions,
        query_start_loc=qsl,
        block_table=block_table,
        raw_slot_mapping=raw_slot_mapping,
    )

    builder.update_draft_decode_metadata(metadata)
    expected = compute_kpool_tail_slot_mapping(
        raw_slot_mapping, block_table, qsl, positions, 2, b_cap, block_size
    )
    assert torch.equal(slot_mapping, expected)

    if not INTERPRET:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            builder.update_draft_decode_metadata(metadata)
        positions.copy_(torch.tensor([10, 16, 0, 0], dtype=torch.int64, device=DEVICE))
        graph.replay()
        expected_replay = compute_kpool_tail_slot_mapping(
            raw_slot_mapping, block_table, qsl, positions, 2, b_cap, block_size
        )
        assert torch.equal(slot_mapping, expected_replay)


@pytest.mark.parametrize(
    ("arch", "expected_glm5_non_fused"),
    [("ivcore11", True), ("ivcore30", False)],
)
def test_non_fused_draft_decode_metadata_update_requires_builder_opt_in(
    monkeypatch, arch, expected_glm5_non_fused
):
    """Base builder stays False for non-GLM5Next models; GLM5Next subclass opts in."""
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_iluvatar.models.glm5next.attention import (
        IluGlm5NextIndexerBackend,
        IluGlm5NextIndexerMetadataBuilder,
    )
    from vllm_iluvatar.models.glm5next.hisparse import (
        IluHiSparsePooledIndexerBackend,
    )
    from vllm_iluvatar.v1.attention.backends.mla import ilu_indexer as idx_mod

    assert (
        IluGlm5NextIndexerBackend.get_builder_cls() is IluGlm5NextIndexerMetadataBuilder
    )
    assert (
        IluHiSparsePooledIndexerBackend.get_builder_cls()
        is IluGlm5NextIndexerMetadataBuilder
    )

    monkeypatch.setattr(torch, "corex_arch", arch, raising=False)
    monkeypatch.setattr(idx_mod, "has_deep_gemm", lambda: False)
    monkeypatch.setattr(idx_mod, "num_compute_units", lambda _dev: 32)
    monkeypatch.setattr(idx_mod, "get_max_decode_context_len", lambda _cfg, _r: 1024)
    monkeypatch.setattr(
        idx_mod.AttentionMetadataBuilder,
        "__init__",
        lambda self, spec, layer_names, vllm_config, device: (
            setattr(self, "kv_cache_spec", spec),
            setattr(self, "layer_names", layer_names),
            setattr(self, "vllm_config", vllm_config),
            setattr(self, "device", device),
            setattr(self, "dcp_world_size", 1),
            setattr(self, "dcp_rank", 0),
            setattr(self, "pcp_world_size", 1),
            setattr(self, "pcp_rank", 0),
            setattr(self, "cp_kv_cache_interleave_size", 1),
        )[-1]
        and None,
    )

    spec = SimpleNamespace(
        block_size=64,
        tokens_per_state=4,
        num_states=16,
    )
    monkeypatch.setattr(
        idx_mod,
        "isinstance",
        lambda obj, cls: (
            True if (obj is spec and cls is MLAAttentionSpec) else isinstance(obj, cls)
        ),
        raising=False,
    )

    def make_vllm_cfg(model_type: str):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=1024,
                hf_config=SimpleNamespace(model_type=model_type),
                hf_text_config=SimpleNamespace(model_type=model_type),
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=8),
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            cache_config=SimpleNamespace(block_size=64),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
                cp_kv_cache_interleave_size=1,
            ),
        )

    non_target = IluDeepseekV32IndexerMetadataBuilder(
        spec, ["layer0"], make_vllm_cfg("deepseek_v32"), torch.device(DEVICE)
    )
    assert non_target._fused_glm5next_decode_metadata is False
    assert non_target.supports_draft_decode_metadata_update is False

    glm5next_builder = IluGlm5NextIndexerMetadataBuilder(
        spec, ["layer0"], make_vllm_cfg("glm5_next"), torch.device(DEVICE)
    )
    expect_fused = (torch.device(DEVICE).type == "cuda") and (
        not expected_glm5_non_fused
    )
    assert glm5next_builder._fused_glm5next_decode_metadata is expect_fused
    assert glm5next_builder.supports_draft_decode_metadata_update is (not expect_fused)


@pytest.mark.parametrize("supports_draft_update", [False, True])
def test_decode_seq_lens_only_copies_when_draft_update_enabled(supports_draft_update):
    """For compress_ratio==1 and DCP==1, copy seq_lens only if draft updates mutate it."""
    builder = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    builder.device = torch.device(DEVICE)
    builder.dcp_world_size = 1
    builder.dcp_rank = 0
    builder.cp_kv_cache_interleave_size = 1
    builder.compress_ratio = 1
    builder.use_flattening = False
    builder.num_speculative_tokens = 0
    builder.supports_draft_decode_metadata_update = supports_draft_update
    builder._fused_glm5next_decode_metadata = False
    builder.max_decode_context_len = 64
    builder.uniform_score_offsets = {}
    builder.decode_lens_buffer = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    builder.per_req_decode_lens_buffer = torch.zeros(
        8, dtype=torch.int32, device=DEVICE
    )
    builder.cu_seqlen_ks_buffer = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    builder.cu_seqlen_ke_buffer = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    builder.valid_lens_buffer = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    builder.decode_compressed_seq_lens_buffer = torch.zeros(
        8, dtype=torch.int32, device=DEVICE
    )
    builder.cu_seqlens_kv_buffer = torch.zeros(9, dtype=torch.int32, device=DEVICE)
    builder.cu_seqlens_q_buffer = torch.zeros(9, dtype=torch.int32, device=DEVICE)
    builder.token_to_req_buffer = torch.zeros(8, dtype=torch.int32, device=DEVICE)

    num_decodes = 3
    seq_lens = torch.tensor([12, 20, 8], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=DEVICE)
    decode_lens = torch.ones(num_decodes, dtype=torch.int32, device=DEVICE)
    common = SimpleNamespace(
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.cpu(),
        seq_lens_cpu_upper_bound=seq_lens.cpu(),
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.cpu(),
        block_table_tensor=torch.zeros(
            (num_decodes, 4), dtype=torch.int32, device=DEVICE
        ),
        num_actual_tokens=num_decodes,
        max_seq_len=64,
    )

    dec = builder.build_decode_metadata(common, num_decodes, decode_lens, num_decodes)
    assert torch.equal(dec.seq_lens, seq_lens)
    if supports_draft_update:
        assert (
            dec.seq_lens.data_ptr()
            == builder.decode_compressed_seq_lens_buffer.data_ptr()
        )
        assert dec.seq_lens.data_ptr() != seq_lens.data_ptr()
    else:
        assert dec.seq_lens.data_ptr() == seq_lens.data_ptr()
