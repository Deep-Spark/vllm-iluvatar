# SPDX-License-Identifier: Apache-2.0
"""Unit tests for pinned ring-buffer indexer prefill metadata and step cache."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_indexer_metadata import (
    DP8IndexerMetadataBuilder,
    split_indexer_prefill_chunks,
)
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.attn_step_cache import (
    attn_metadata_step_scope,
    get_attn_step_cache,
)
from vllm_iluvatar.v1.attention.backends.mla.ilu_indexer import (
    IluDeepseekV32IndexerMetadataBuilder,
)


@pytest.fixture(autouse=True)
def enable_model_perf(monkeypatch):
    from vllm_iluvatar.ilu_util import arch

    # CI unit tests run on the ivcore11 image. The TG300 subswitches stay off
    # unless the process reports ivcore30.
    monkeypatch.setattr(arch, "is_ivcore30", lambda: True)
    monkeypatch.setattr(arch, "is_ivcore11", lambda: False)
    monkeypatch.setenv("VLLM_ILU_DSV41_PERF", "1")


def _make_stub_builder(
    compress_ratio: int,
    max_prefill_buffer_size: int = 262144,
    device: torch.device | None = None,
) -> IluDeepseekV32IndexerMetadataBuilder:
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    builder = object.__new__(DP8IndexerMetadataBuilder)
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


def test_indexer_ring_growth_and_empty_chunks():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    builder = _make_stub_builder(compress_ratio=1, device=device)

    # Empty chunk_specs returns immediately without allocating the ring.
    empty_qsl = torch.tensor([0], dtype=torch.int32)
    empty_sl = torch.tensor([], dtype=torch.int32)
    empty_bt = torch.empty((0, 4), dtype=torch.int32, device=device)
    assert builder._build_prefill_chunks_fast([], empty_qsl, empty_sl, empty_bt) == []
    assert builder._prefill_pin_ring is None

    # First call allocates default 16384-int ring; second call exceeds it and
    # triggers per-slot capacity growth.
    qsl_small = torch.tensor([0, 64], dtype=torch.int32)
    sl_small = torch.tensor([1024], dtype=torch.int32)
    bt = torch.arange(64, dtype=torch.int32, device=device).view(1, 64)
    specs_small = [(slice(0, 1), slice(0, 64))]
    builder._build_prefill_chunks_fast(specs_small, qsl_small, sl_small, bt)
    assert builder._prefill_pin_ring is not None
    initial_cap = builder._prefill_pin_ring[0][0].numel()
    assert initial_cap == 16384

    # 12000 query tokens -> ~24000 ints (> 16384) forces growth on the next slot.
    qsl_big = torch.tensor([0, 12000], dtype=torch.int32)
    sl_big = torch.tensor([32768], dtype=torch.int32)
    specs_big = [(slice(0, 1), slice(0, 12000))]
    ref_big = [
        builder.build_one_prefill_chunk(
            slice(0, 1), slice(0, 12000), qsl_big, sl_big, bt, skip_kv_gather=False
        )
    ]
    fast_big = builder._build_prefill_chunks_fast(specs_big, qsl_big, sl_big, bt)
    _assert_chunks_equal(fast_big, ref_big)
    assert builder._prefill_pin_ring[1][0].numel() > initial_cap


def test_indexer_build_reuses_step_cache_across_groups(monkeypatch):
    from types import SimpleNamespace

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
        dp8_indexer_metadata as mod,
    )

    device = torch.device("cpu")
    b0 = object.__new__(mod.DP8IndexerMetadataBuilder)
    b1 = object.__new__(mod.DP8IndexerMetadataBuilder)
    for b in (b0, b1):
        b.pcp_world_size = 1
        b.compress_ratio = 1
        b.use_flattening = False
        b.max_prefill_buffer_size = 262144
        b.device = device
        b.req_id_per_token_buffer = torch.empty(128, dtype=torch.int32)
        b.kv_cache_spec = SimpleNamespace(num_states=64)

    monkeypatch.setattr(mod.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 64)
    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_FAST_META", "1")

    qsl = torch.tensor([0, 32, 64], dtype=torch.int32)
    sl = torch.tensor([1024, 2048], dtype=torch.int32)
    bt0 = torch.full((2, 32), 3, dtype=torch.int32)
    bt1 = torch.full((2, 32), 9, dtype=torch.int32)

    def _cm(bt):
        cm = SimpleNamespace(
            num_reqs=2,
            num_actual_tokens=64,
            max_query_len=32,
            max_seq_len=2048,
            query_start_loc_cpu=qsl,
            query_start_loc=qsl,
            seq_lens_cpu_upper_bound=sl,
            seq_lens=sl,
            slot_mapping=torch.arange(64, dtype=torch.int64),
            block_table_tensor=bt,
            is_prefilling=torch.tensor([True, True]),
        )
        cm.token_to_req_indices = lambda buf: torch.cat(
            [torch.zeros(32, dtype=torch.int32), torch.ones(32, dtype=torch.int32)]
        )
        return cm

    with attn_metadata_step_scope():
        m0 = b0.build(0, _cm(bt0))
        m1 = b1.build(0, _cm(bt1))

    assert m0.prefill is not None and m1.prefill is not None
    assert (
        m0.prefill.chunks[0].cu_seqlen_ks.data_ptr()
        == m1.prefill.chunks[0].cu_seqlen_ks.data_ptr()
    )
    assert torch.all(m0.prefill.chunks[0].block_table == 3)
    assert torch.all(m1.prefill.chunks[0].block_table == 9)

    shared = object.__new__(IluDeepseekV32IndexerMetadataBuilder)
    assert getattr(shared, "_use_v41_indexer_fast_meta", False) is False
    assert not hasattr(shared, "_build_prefill_chunks_fast")
    assert b0._use_v41_indexer_fast_meta is True


def test_patch_dsv41_attn_step_cache_rebinds_from_imports(monkeypatch):
    """CPU-only propagation test for p.rebind_module_func (Plugin Design §13.3)."""
    import sys
    from types import ModuleType

    from vllm.v1.worker.gpu import attn_utils

    from vllm_iluvatar.ilu_patch import general_patch as p
    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_dsv41_attn_step_cache,
    )

    monkeypatch.setenv("VLLM_ILU_V41_INDEXER_FAST_META", "1")
    monkeypatch.setattr(ilu_envs, "VLLM_ILU_V41_INDEXER_FAST_META", True)
    original = attn_utils.build_attn_metadata
    fake_mod_name = "vllm._test_dsv41_attn_step_cache_consumer"
    fake_mod = ModuleType(fake_mod_name)
    fake_mod.build_attn_metadata = original
    sys.modules[fake_mod_name] = fake_mod
    try:
        p._APPLIED.discard(patch_dsv41_attn_step_cache.__name__)
        patch_dsv41_attn_step_cache.register()
        assert attn_utils.build_attn_metadata is not original
        assert fake_mod.build_attn_metadata is attn_utils.build_attn_metadata
    finally:
        p.rebind_module_func(attn_utils, "build_attn_metadata", original)
        p._APPLIED.discard(patch_dsv41_attn_step_cache.__name__)
        sys.modules.pop(fake_mod_name, None)


def test_overlapping_step_contexts_keep_their_own_metadata():
    from contextlib import ExitStack
    from contextvars import Context

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.attn_step_cache import (
        attn_metadata_step_scope,
        get_attn_step_cache,
        get_replay_start_cpu,
        replay_start_cpu_scope,
    )

    contexts = [Context(), Context()]
    stacks = [ExitStack(), ExitStack()]
    for i, (ctx, stack) in enumerate(zip(contexts, stacks)):
        ctx.run(stack.enter_context, attn_metadata_step_scope())["group"] = i
        ctx.run(stack.enter_context, replay_start_cpu_scope(torch.tensor([i])))
    for i, (ctx, stack) in enumerate(zip(contexts, stacks)):
        assert ctx.run(get_attn_step_cache) == {"group": i}
        assert ctx.run(get_replay_start_cpu).item() == i
        ctx.run(stack.close)
        assert ctx.run(get_attn_step_cache) is None
        assert ctx.run(get_replay_start_cpu) is None
