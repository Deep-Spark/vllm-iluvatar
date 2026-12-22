# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""CPU regression coverage for QSA prefix buffers shared across steps."""

from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_iluvatar.models.qwen4_exp import qsa_cache


class _NoScalarStores(TorchFunctionMode):
    """Catch indexed Python scalar writes even when the offsets are correct."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.__setitem__ and isinstance(args[2], int):
            raise AssertionError("QSA offsets must not stage a Python integer")
        return func(*args, **(kwargs or {}))


@pytest.fixture
def builder(monkeypatch):
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=32),
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=1, parallel_drafting=False
        ),
    )
    spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )

    # Supply only the native operator's token metadata. The builder owns the
    # actual prefix buffers, decode/prefill split and capture padding.
    def token_metadata(md, *args, **kwargs):
        ids, positions = [], []
        for row, (length, width) in enumerate(
            zip(md.seq_lens.tolist(), md.query_start_loc.diff().tolist())
        ):
            ids.extend([row] * width)
            positions.extend(range(length - width, length))
        return torch.tensor(ids), torch.tensor(positions), md.slot_mapping

    monkeypatch.setattr(qsa_cache, "build_qsa_metadata", token_metadata)
    return qsa_cache.QSAMetadataBuilder(spec, ["qsa"], config, torch.device("cpu"))


def _batch(lengths, starts):
    seq = torch.tensor(lengths, dtype=torch.int32)
    offsets = torch.tensor(starts, dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=offsets,
        query_start_loc_cpu=offsets,
        seq_lens=seq,
        seq_lens_cpu_upper_bound=seq,
        num_reqs=len(lengths),
        num_actual_tokens=starts[-1],
        max_query_len=int(offsets.diff().max()),
        max_seq_len=max(lengths),
        block_table_tensor=torch.zeros(len(lengths), 1, dtype=torch.int32),
        slot_mapping=torch.arange(starts[-1]),
    )


def test_decode_prefix_reuse_and_capture_padding(builder):
    with _NoScalarStores():
        first = builder.build(0, _batch([3, 4, 9], [0, 1, 2, 3])).decode
        assert first.cu_seqlens_kv.tolist() == [0, 0, 1, 3]
        ptr = first.cu_seqlens_kv.data_ptr()
        del first

        # Two verification positions straddle a compression boundary.
        padded = builder.build_for_cudagraph_capture(_batch([8], [0, 2])).decode
        assert padded.cu_seqlens_kv.data_ptr() == ptr
        assert padded.cu_seqlens_q.tolist() == [0, 2, 2, 2, 2]
        assert padded.cu_seqlens_kv.tolist() == [0, 2, 2, 2, 2]
        assert padded.valid_lens.tolist() == [1, 2]
        del padded

        live = builder.build(0, _batch([12, 3], [0, 2, 4])).decode
        assert live.cu_seqlens_kv.data_ptr() == ptr
        assert live.cu_seqlens_kv.tolist() == [0, 3, 3]


def test_prefill_prefixes_across_chunks_and_mixed_batches(builder, monkeypatch):
    # Force a five-token query into two chunks, then reuse the first pair
    # of buffers for a full prefill behind a decode row.
    chunks = [(slice(0, 1), slice(0, 3)), (slice(0, 1), slice(3, 5))]
    monkeypatch.setattr(
        qsa_cache, "split_indexer_prefill_chunks", lambda *a, **kw: chunks
    )
    with _NoScalarStores():
        first = builder.build(0, _batch([9], [0, 5]))
        assert first.decode is None
        a, b = first.prefill.chunks
        assert a.cu_seqlens_q.tolist() == [0, 3]
        assert b.cu_seqlens_q.tolist() == [0, 2]
        assert a.cu_seq_lens.tolist() == b.cu_seq_lens.tolist() == [0, 2]
        ptr = a.cu_seq_lens.data_ptr()
        assert ptr != b.cu_seq_lens.data_ptr()
        del first, a, b

        chunks[:] = [(slice(1, 3), slice(0, 9))]
        mixed = builder.build(0, _batch([4, 7, 12], [0, 1, 5, 10]))
        assert mixed.decode.cu_seqlens_kv.tolist() == [0, 1]
        (chunk,) = mixed.prefill.chunks
        assert chunk.cu_seq_lens.data_ptr() == ptr
        assert chunk.cu_seqlens_q.tolist() == [0, 4, 9]
        assert chunk.cu_seq_lens.tolist() == [0, 1, 4]
