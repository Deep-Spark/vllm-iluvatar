# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for GLM-5.3-Flash compressed KV cache paths and integrations."""

from __future__ import annotations

import contextlib
import sys
from collections import defaultdict
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
    I4G32,
    I8G64,
)
from vllm.v1.kv_cache_interface import (
    KpoolTailSpec,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
    plan_group_store_regions,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
    RegistrationMixin,
)
from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
    CacheBudget,
    plan_compact_scale_layout,
    reserve_compact_scale_memory,
)
from vllm_iluvatar.models.glm5next import compressed_kv as ckv
from vllm_iluvatar.v1.worker.prefill_state.configuration import PrefixGeometry


def test_mask_active_block_table_folds_stale_tail_and_clamps():
    block_table = torch.tensor(
        [
            [2, 99, 50, -3],
            [5, 6, 7, 88],
            [-1, 9, 10, 11],
        ],
        dtype=torch.int32,
    )
    seq_lens = torch.tensor([10, 70, 0], dtype=torch.int32)
    masked = ckv._mask_active_block_table(
        block_table, seq_lens, block_size=32, max_logical_block=12
    )
    # Row 0: 1 active block -> cols 1..3 fold to col 0 (2).
    # Row 1: ceil(70/32)=3 active blocks -> col 3 folds to col 0 (5).
    # Row 2: clamped min 1 active block, -1 clamped to 0 -> all cols become 0.
    assert masked.tolist() == [
        [2, 2, 2, 2],
        [5, 6, 7, 5],
        [0, 0, 0, 0],
    ]
    assert int(torch.unique(masked).numel()) == 5


def test_try_active_block_prefill_shared_prefix_unique_called_once(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    unique_calls = 0
    orig_unique = torch.unique

    def counting_unique(*args, **kwargs):
        nonlocal unique_calls
        unique_calls += 1
        return orig_unique(*args, **kwargs)

    monkeypatch.setattr(torch, "unique", counting_unique)

    deq_calls: list[int] = []
    mla_calls: list[tuple[int, int]] = []

    def fake_dequant(cache, scales, slots, dst, *, format):
        deq_calls.append(int(slots.numel()))
        dst.fill_(0.25)

    def fake_global_pool_indices(
        pool_ids, req_ids, block_table, seq_lens, query_starts, block_size, *, expand
    ):
        assert expand is False
        n = pool_ids.shape[0]
        return (
            torch.zeros((n, pool_ids.shape[1]), dtype=torch.int32),
            torch.full((n,), pool_ids.shape[1] * 4, dtype=torch.int32),
        )

    def fake_flash_mla_sparse_fwd(
        *, q, kv, indices, sm_scale, topk_length, output, kpool
    ):
        assert kpool == 4
        mla_calls.append((q.shape[0], kv.shape[0]))
        output.fill_(2.0)

    fake_deq_mod = ModuleType(
        "ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_cache"
    )
    fake_deq_mod.dequantize_paged_kv = fake_dequant
    fake_glm5_mod = ModuleType("ixformer.inference.functions.models.glm5next")
    fake_glm5_mod.global_pool_indices = fake_global_pool_indices
    monkeypatch.setitem(sys.modules, fake_deq_mod.__name__, fake_deq_mod)
    monkeypatch.setitem(sys.modules, fake_glm5_mod.__name__, fake_glm5_mod)
    monkeypatch.setattr(
        ckv.ixfops, "flash_mla_sparse_fwd", fake_flash_mla_sparse_fwd, raising=False
    )

    # block_size=256, per_block_bytes=256*(1024+8)=264192.
    # Choose ws so max_arena_blocks=4, num_reqs=3, max_active_blocks=2:
    # num_reqs * max_active_blocks = 6 > 4 (triggers else branch),
    # while all 3 reqs share blocks [1, 2] -> unique=2 <= 4 (single group!).
    block_size = 256
    per_block_bytes = block_size * (512 * 2 + 8)
    ws = torch.empty(per_block_bytes * 4 + 1024, dtype=torch.uint8)

    num_tokens = 96
    impl = SimpleNamespace(
        num_heads=32,
        kv_lora_rank=512,
        softmax_scale=512**-0.5,
        _compressed_mla_scratch={},
    )
    attn_metadata = SimpleNamespace(
        num_prefills=3,
        num_reqs=3,
        block_size=block_size,
        max_seq_len=512,
        seq_lens=torch.tensor([512, 512, 512], dtype=torch.int32),
        block_table=torch.tensor([[1, 2], [1, 2], [1, 2]], dtype=torch.int32),
        req_id_per_token=torch.repeat_interleave(
            torch.arange(3, dtype=torch.int32), 32
        ),
        query_start_loc=torch.tensor([0, 32, 64, 96], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 32, 64, 96], dtype=torch.int32),
    )
    q = torch.zeros((num_tokens, 32, 512), dtype=torch.bfloat16)
    pool_ids = torch.zeros((num_tokens, 16), dtype=torch.int32)
    cache_view = torch.zeros((8, 256, 256), dtype=torch.uint8)
    scales_view = torch.zeros((8, 256, 16), dtype=torch.float16)
    out = torch.zeros_like(q)

    ok = ckv._try_active_block_prefill_mqa(
        impl, q, pool_ids, cache_view, scales_view, attn_metadata, I4G32, ws, out
    )
    assert ok is True
    assert unique_calls == 1
    assert deq_calls == [2 * block_size]
    assert mla_calls == [(num_tokens, 2 * block_size)]
    assert torch.all(out == 2.0)


def test_try_active_block_prefill_overflow_splits_groups_and_rebases(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    groups_seen: list[tuple[list[int], list[int], int]] = []

    def fake_dequant(cache, scales, slots, dst, *, format):
        dst.zero_()

    def fake_global_pool_indices(
        pool_ids, req_ids, block_table, seq_lens, query_starts, block_size, *, expand
    ):
        assert expand is False
        groups_seen.append(
            (req_ids.tolist(), query_starts.tolist(), int(block_table.shape[0]))
        )
        n = pool_ids.shape[0]
        return (
            torch.zeros((n, pool_ids.shape[1]), dtype=torch.int32),
            torch.full((n,), pool_ids.shape[1] * 4, dtype=torch.int32),
        )

    def fake_flash_mla_sparse_fwd(
        *, q, kv, indices, sm_scale, topk_length, output, kpool
    ):
        output.fill_(float(len(groups_seen)))

    fake_deq_mod = ModuleType(
        "ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_cache"
    )
    fake_deq_mod.dequantize_paged_kv = fake_dequant
    fake_glm5_mod = ModuleType("ixformer.inference.functions.models.glm5next")
    fake_glm5_mod.global_pool_indices = fake_global_pool_indices
    monkeypatch.setitem(sys.modules, fake_deq_mod.__name__, fake_deq_mod)
    monkeypatch.setitem(sys.modules, fake_glm5_mod.__name__, fake_glm5_mod)
    monkeypatch.setattr(
        ckv.ixfops, "flash_mla_sparse_fwd", fake_flash_mla_sparse_fwd, raising=False
    )

    # max_arena_blocks=3; 3 requests need [2, 2, 1] disjoint blocks -> groups [0] and [1, 2].
    block_size = 256
    per_block_bytes = block_size * (512 * 2 + 8)
    ws = torch.empty(per_block_bytes * 3 + 1024, dtype=torch.uint8)

    impl = SimpleNamespace(
        num_heads=16,
        kv_lora_rank=512,
        softmax_scale=512**-0.5,
        _compressed_mla_scratch={},
    )
    # 3 requests with [32, 32, 16] tokens = 80 total tokens.
    attn_metadata = SimpleNamespace(
        num_prefills=3,
        num_reqs=3,
        block_size=block_size,
        max_seq_len=512,
        seq_lens=torch.tensor([512, 512, 256], dtype=torch.int32),
        block_table=torch.tensor([[1, 2], [3, 4], [5, 99]], dtype=torch.int32),
        req_id_per_token=torch.tensor(
            [0] * 32 + [1] * 32 + [2] * 16, dtype=torch.int32
        ),
        query_start_loc=torch.tensor([0, 32, 64, 80], dtype=torch.int32),
        # Deliberately omit query_start_loc_cpu to test defensive getattr fallback.
    )
    q = torch.zeros((80, 16, 512), dtype=torch.bfloat16)
    pool_ids = torch.zeros((80, 16), dtype=torch.int32)
    cache_view = torch.zeros((10, 256, 256), dtype=torch.uint8)
    scales_view = torch.zeros((10, 256, 16), dtype=torch.float16)
    out = torch.zeros_like(q)

    ok = ckv._try_active_block_prefill_mqa(
        impl, q, pool_ids, cache_view, scales_view, attn_metadata, I4G32, ws, out
    )
    assert ok is True
    assert len(groups_seen) == 2
    assert groups_seen[0] == ([0] * 32, [0, 32], 1)
    assert groups_seen[1] == ([0] * 32 + [1] * 16, [0, 32, 48], 2)
    assert torch.all(out[:32] == 1.0)
    assert torch.all(out[32:] == 2.0)

    # Negative controls: disabled env or unsupported heads fall back cleanly.
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT", "0")
    assert (
        ckv._try_active_block_prefill_mqa(
            impl, q, pool_ids, cache_view, scales_view, attn_metadata, I4G32, ws, out
        )
        is False
    )
    monkeypatch.setenv("VLLM_ILU_GLM5_COMPRESSED_PREFILL_DEQUANT", "1")
    impl.num_heads = 8
    assert (
        ckv._try_active_block_prefill_mqa(
            impl, q, pool_ids, cache_view, scales_view, attn_metadata, I4G32, ws, out
        )
        is False
    )


def test_compressed_mla_forward_full_null_block_guard_and_noncontiguous_fail_fast(
    monkeypatch,
):
    recorded_slots: list[list[int]] = []

    def fake_quantize(rows, slots, cache, scales, *, format):
        recorded_slots.append(slots.tolist())

    fake_qkv_mod = ModuleType(
        "ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_cache"
    )
    fake_qkv_mod.quantize_paged_kv = fake_quantize
    monkeypatch.setitem(sys.modules, fake_qkv_mod.__name__, fake_qkv_mod)

    impl = SimpleNamespace(
        num_heads=16,
        kv_lora_rank=512,
        v_head_dim=128,
        _k_up_proj=lambda q, out: out.zero_(),
        _v_up_proj=lambda a, out: out.zero_(),
        forward_mqa=lambda q, kv, md, layer, **kw: torch.zeros_like(q),
    )
    layer = SimpleNamespace(
        compressed_kv_format=I4G32,
        kv_cache_scales=torch.zeros((4, 256, 16), dtype=torch.float16),
        _compressed_cache_config=SimpleNamespace(block_size=512),
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=4,
        slot_mapping=torch.tensor([0, 256, 511, 512], dtype=torch.int64),
    )
    q = torch.zeros((4, 16, 256), dtype=torch.bfloat16)
    k_c = torch.zeros((4, 512), dtype=torch.bfloat16)
    output = torch.ones((4, 16 * 128), dtype=torch.bfloat16)
    kv_cache = torch.zeros((4, 256, 256), dtype=torch.uint8)

    ckv._compressed_mla_forward_full(
        impl, layer, q, k_c, k_c, kv_cache, attn_metadata, output
    )
    # Slots 0, 256, 511 all belong to logical null block 0 (block_size=512) -> masked to -1.
    assert recorded_slots == [[-1, -1, -1, 512]]

    # Non-contiguous logical-block kv_cache with an inter-block stride gap must
    # fail fast (.view) rather than silently copying and discarding writes.
    strided_kv = torch.zeros((2, 1024, 256), dtype=torch.uint8)[:, :512, :]
    assert not strided_kv.is_contiguous()
    with pytest.raises(RuntimeError):
        ckv._compressed_mla_forward_full(
            impl, layer, q, k_c, k_c, strided_kv, attn_metadata, output
        )

    # Non-contiguous scales with an inter-block stride gap must fail fast on read path.
    class FakeWsPool:
        @contextlib.contextmanager
        def read_scope(self):
            yield torch.empty(1024, dtype=torch.uint8)

    layer_bad_scale = SimpleNamespace(
        compressed_kv_format=I4G32,
        kv_cache_scales=torch.zeros((2, 1024, 16), dtype=torch.float16)[:, :512, :],
        compressed_kv_workspace=FakeWsPool(),
    )
    impl_read = SimpleNamespace(
        num_heads=16,
        kv_lora_rank=512,
        softmax_scale=512**-0.5,
        topk_indices_buffer=torch.zeros((4, 16), dtype=torch.int32),
        _compressed_mla_scratch={
            "attn_out": torch.zeros((4, 16, 512), dtype=torch.bfloat16),
        },
    )
    with pytest.raises(RuntimeError):
        ckv._compressed_mla_forward_mqa(
            impl_read,
            torch.zeros((4, 16, 512), dtype=torch.bfloat16),
            kv_cache,
            SimpleNamespace(topk_tokens=64),
            layer_bad_scale,
        )


def test_compact_scale_layout_budget_and_two_pass_reservation():
    block_size = 512  # 2 * 256 rows for i4g32
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.uint8,
        state_content_bytes=256,
        cache_dtype_str="i4g32",
        storage_block_size=256,
    )
    mamba_spec = MambaSpec(
        shapes=((384, 3), (4, 32, 32)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=block_size,
        page_size_padded=mla_spec.page_size_bytes,
    )
    groups = [
        KVCacheGroupSpec(["layer.3.mla", "layer.7.mla"], mla_spec),
        KVCacheGroupSpec(["layer.0.kda"], mamba_spec),
    ]

    def make_config(num_blocks: int):
        # Two physical MLA tensors (dense 2*64KiB per block each) + one Mamba tensor.
        tensors = [
            SimpleNamespace(
                size=num_blocks * mla_spec.page_size_bytes,
                layers=["layer.3.mla"],
                offset=0,
                layer_stride=0,
                block_stride=0,
            ),
            SimpleNamespace(
                size=num_blocks * mla_spec.page_size_bytes,
                layers=["layer.7.mla"],
                offset=0,
                layer_stride=0,
                block_stride=0,
            ),
            SimpleNamespace(
                size=num_blocks * mamba_spec.page_size_bytes,
                layers=["layer.0.kda"],
                offset=0,
                layer_stride=0,
                block_stride=0,
            ),
        ]
        return SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=groups,
            kv_cache_tensors=tensors,
        )

    cfg = make_config(10)
    layout = plan_compact_scale_layout(cfg, I4G32)
    assert set(layout.placements) == {"layer.3.mla", "layer.7.mla"}
    assert layout.payload_bytes == 10 * 3 * mla_spec.page_size_bytes
    # 2 MLA layers * 10 logical blocks * 2 kernel pages * 8192 B/scale page.
    expected_scale_bytes = 2 * 10 * 2 * I4G32.scale_page_bytes(512)
    assert layout.scale_bytes == expected_scale_bytes

    # CacheBudget.create_compact deducts workspace and validates exact total.
    ws_bytes = 128 * 1024 * 1024
    budget = CacheBudget.create_compact(
        ws_bytes + layout.payload_bytes + layout.scale_bytes,
        I4G32,
        workspace_bytes=ws_bytes,
    )
    budget.validate(layout.payload_bytes, layout.scale_bytes)
    with pytest.raises(ValueError, match="exceeds its profiled budget"):
        budget.validate(layout.payload_bytes, layout.scale_bytes + 1)

    # Two-pass reservation shrinks num_blocks so payload + compact scales <= budget.
    payload_per_blk = 3 * mla_spec.page_size_bytes
    scales_per_blk = expected_scale_bytes // 10
    available = [10 * payload_per_blk]

    def fake_planner(_vllm_cfg, _specs, avail):
        return [make_config(max(b // payload_per_blk, 0)) for b in avail]

    planned = reserve_compact_scale_memory(
        fake_planner,
        SimpleNamespace(),
        [{"layer.3.mla": mla_spec, "layer.7.mla": mla_spec, "layer.0.kda": mamba_spec}],
        available,
    )
    expected_blocks = available[0] // (payload_per_blk + scales_per_blk)
    assert planned[0].num_blocks == expected_blocks
    assert planned[0].num_blocks * (payload_per_blk + scales_per_blk) <= available[0]


def test_hybrid_sizing_and_platform_mamba_all_mode_alignment(monkeypatch):
    from vllm.platforms.interface import Platform

    from vllm_iluvatar.platforms.ilu_platform import _make_iluvatar_platform

    monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", "i4g32")
    monkeypatch.delenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", raising=False)

    hf_text = SimpleNamespace(
        model_type="glm5_next",
        num_hidden_layers=45,
        full_attention_interval=4,
        qk_rope_head_dim=0,
        kv_lora_rank=512,
        index_kpool=4,
        index_topk=2048,
        linear_num_key_heads=64,
        linear_key_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Glm5NextForCausalLM"],
            architecture=None,
            dtype=torch.bfloat16,
            is_hybrid=True,
            hf_text_config=hf_text,
            hf_config=SimpleNamespace(text_config=hf_text),
            get_mamba_chunk_size=lambda: 64,
        ),
        cache_config=SimpleNamespace(
            cache_dtype="bfloat16",
            block_size=2048,
            mamba_block_size=1280,
            mamba_cache_mode="all",
            user_specified_mamba_block_size=False,
            mamba_ssm_cache_dtype="float32",
            mamba_cache_dtype="auto",
            mamba_page_size_padded=2048 * 1024,
            prefix_match_unit=1,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
    )

    sizing = ckv.compute_glm5next_compressed_hybrid_sizing(
        vllm_config, I4G32, indexer_align=256
    )
    assert sizing is not None
    assert sizing.align_unit == 256
    assert sizing.fits_mamba_page(sizing.min_block_size)
    assert not sizing.fits_mamba_page(sizing.min_block_size - sizing.align_unit)

    monkeypatch.setattr(
        Platform, "update_block_size_for_backend", classmethod(lambda cls, cfg: None)
    )
    ilu_platform_cls = _make_iluvatar_platform()
    monkeypatch.setattr(
        ilu_platform_cls,
        "_get_indexer_block_alignment",
        classmethod(lambda cls, cfg: 256),
    )

    ilu_platform_cls.update_block_size_for_backend(vllm_config)
    assert vllm_config.cache_config.block_size == sizing.min_block_size
    assert vllm_config.cache_config.mamba_block_size == sizing.min_block_size
    assert (
        vllm_config.cache_config.mamba_page_size_padded
        == sizing.min_block_size * I4G32.payload_bytes(512)
    )

    # Also verify kv_lora_rank=None does not raise TypeError in ilu_platform.
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        **{**vars(hf_text), "kv_lora_rank": None}
    )
    monkeypatch.setattr(
        ckv,
        "glm5next_compressed_mla_enabled_for_config",
        lambda cfg, strict=False: True,
    )
    ilu_platform_cls.update_block_size_for_backend(vllm_config)
    assert vllm_config.cache_config.block_size == sizing.min_block_size


def test_nixl_filter_kpool_tail_and_hybrid_scale_registration_controls():
    mla_spec = MLAAttentionSpec(
        block_size=512,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.uint8,
        state_content_bytes=256,
        cache_dtype_str="i4g32",
        storage_block_size=256,
    )
    idx_spec = MLAAttentionSpec(
        block_size=512,
        tokens_per_state=4,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        storage_block_size=256,
    )
    tail_spec = KpoolTailSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        head_size_v=0,
        dtype=torch.bfloat16,
        sliding_window=16,
    )
    attn_uniform = UniformTypeKVCacheSpecs.from_specs(
        {
            "model.layers.3.self_attn.mla_attn": mla_spec,
            "model.layers.7.self_attn.mla_attn": mla_spec,
            "model.layers.3.self_attn.indexer.k_cache": idx_spec,
        }
    )
    tail_uniform = UniformTypeKVCacheSpecs.from_specs(
        {
            "model.layers.3.self_attn.indexer.tail_cache": tail_spec,
            "model.layers.9.self_attn.indexer.tail_cache": tail_spec,
        }
    )
    kv_cfg = SimpleNamespace(
        num_blocks=2,
        kv_cache_groups=[
            KVCacheGroupSpec(
                [
                    "model.layers.3.self_attn.mla_attn",
                    "model.layers.7.self_attn.mla_attn",
                    "model.layers.3.self_attn.indexer.k_cache",
                ],
                attn_uniform,
            ),
            KVCacheGroupSpec(
                [
                    "model.layers.3.self_attn.indexer.tail_cache",
                    "model.layers.9.self_attn.indexer.tail_cache",
                ],
                tail_uniform,
            ),
        ],
    )

    class DummyReg(RegistrationMixin):
        pass

    reg = DummyReg()
    reg.kv_cache_config = kv_cfg

    # Covered tail shares storage & data_ptr with dense indexer owner; uncovered tail is separate.
    idx_buf = torch.zeros((4, 64, 132), dtype=torch.uint8)
    covered_tail = idx_buf.view(-1)[: 2 * 16 * 132].view(2, 16, 132)
    separate_tail = torch.zeros((2, 16, 132), dtype=torch.uint8)
    mla_buf = torch.zeros((4, 256, 256), dtype=torch.uint8)
    active = {
        "model.layers.3.self_attn.mla_attn": mla_buf,
        "model.layers.7.self_attn.mla_attn": mla_buf,
        "model.layers.3.self_attn.indexer.k_cache": idx_buf,
        "model.layers.3.self_attn.indexer.tail_cache": covered_tail,
        "model.layers.9.self_attn.indexer.tail_cache": separate_tail,
    }
    filtered = reg._filter_covered_kpool_tail_caches(active)
    assert "model.layers.3.self_attn.indexer.tail_cache" not in filtered
    assert "model.layers.9.self_attn.indexer.tail_cache" in filtered

    # Test _append_hybrid_compressed_scale_regions: aliased scales update region_members,
    # and mixed-memory (DRAM scale vs VRAM payload) fails closed.
    reg.vllm_config = SimpleNamespace(compilation_config=None)
    reg.use_host_buffer = False
    reg.engine_id = "eng-0"
    reg.tp_rank = 0
    reg._logical_num_blocks = 2
    reg._physical_blocks_per_logical_kv_block = 2
    reg.num_blocks = 4
    reg.block_size = 256
    reg.nixl_memory_type = "DRAM"
    reg.nixl_backends = ["UCX"]
    reg.nixl_wrapper = MagicMock()
    reg.nixl_wrapper.get_reg_descs.side_effect = lambda entries, mem: (mem, entries)
    reg._registered_descs = []
    reg.kv_caches_base_addr = defaultdict(lambda: defaultdict(list))
    reg.kv_caches_base_addr["eng-0"][0] = [1000, 2000]
    reg.block_len_per_layer = [65536, 65536]
    reg.block_stride_per_layer = [65536, 65536]
    reg.region_num_blocks = [4, 4]
    reg.region_group_ids = [0, 0]
    reg.region_names = ["mla3", "mla7"]
    reg.region_mem_types = ["DRAM", "DRAM"]
    reg._region_is_mla = [True, True]
    reg.region_members = [["mla3"], ["mla7"]]
    reg.layer_region_ids = {
        "model.layers.3.self_attn.mla_attn": [0],
        "model.layers.7.self_attn.mla_attn": [1],
    }
    reg.src_xfer_handles_by_block_size = {}
    reg.register_local_xfer_handler = lambda bs: ("handle", [])

    shared_scale = torch.zeros((4, 256, 16), dtype=torch.float16)
    reg._append_hybrid_compressed_scale_regions(
        {
            "model.layers.3.self_attn.mla_attn": mla_buf,
            "model.layers.7.self_attn.mla_attn": mla_buf,
        },
        kv_cache_scales={
            "model.layers.3.self_attn.mla_attn": shared_scale,
            "model.layers.7.self_attn.mla_attn": shared_scale,
        },
    )
    assert reg.num_regions == 3
    assert reg.layer_region_ids[
        "model.layers.3.self_attn.mla_attn.kv_cache_scales"
    ] == [2]
    assert reg.layer_region_ids[
        "model.layers.7.self_attn.mla_attn.kv_cache_scales"
    ] == [2]
    assert reg.region_members[2] == [
        "model.layers.3.self_attn.mla_attn.kv_cache_scales",
        "model.layers.7.self_attn.mla_attn.kv_cache_scales",
    ]

    # Negative control: payload advertised as VRAM while scale tensor lives on CPU (DRAM).
    reg.nixl_memory_type = "VRAM"
    with pytest.raises(NotImplementedError, match="mixed-memory"):
        reg._append_hybrid_compressed_scale_regions(
            {"model.layers.3.self_attn.mla_attn": mla_buf},
            kv_cache_scales={"model.layers.3.self_attn.mla_attn": shared_scale},
        )


def test_mooncake_hybrid_compressed_kv_and_prefill_state_generic_env(monkeypatch):
    block_size = 256
    mla_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.uint8,
        state_content_bytes=256,
        cache_dtype_str="i4g32",
        storage_block_size=256,
    )
    mamba_spec = MambaSpec(
        shapes=((384, 3), (4, 32, 32)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=block_size,
        page_size_padded=mla_spec.page_size_bytes,
    )
    num_blocks = 3
    groups = [
        KVCacheGroupSpec(["layer.3.mla"], mla_spec),
        KVCacheGroupSpec(["layer.0.kda"], mamba_spec),
    ]
    kv_cfg = SimpleNamespace(
        num_blocks=num_blocks,
        hisparse_host_num_blocks=None,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            SimpleNamespace(
                size=num_blocks * mla_spec.page_size_bytes,
                layers=["layer.3.mla"],
                offset=0,
                layer_stride=0,
                block_stride=0,
            ),
            SimpleNamespace(
                size=num_blocks * mamba_spec.page_size_bytes,
                layers=["layer.0.kda"],
                offset=0,
                layer_stride=0,
                block_stride=0,
            ),
        ],
    )
    mla_payload = torch.zeros((num_blocks, 256, 256), dtype=torch.uint8)
    mla_scale = torch.zeros((num_blocks, 256, 16), dtype=torch.float16)
    kda_conv = torch.zeros((num_blocks, 384, 3), dtype=torch.bfloat16)
    kda_ssm = torch.zeros((num_blocks, 4, 32, 32), dtype=torch.float32)

    per_group, regs = plan_group_store_regions(
        kv_cfg,
        [0, 1],
        {"layer.3.mla": mla_payload, "layer.0.kda": (kda_conv, kda_ssm)},
        kv_cache_scales={"layer.3.mla": mla_scale},
        coalesce=False,
    )
    assert [r.plane for r in per_group[0]] == ["payload", "main_scale"]
    assert per_group[0][1].page_bytes == I4G32.scale_page_bytes(512)
    assert [r.plane for r in per_group[1]] == ["payload", "payload"]
    assert len(regs) >= 4

    # PrefixGeometry.from_config must honor VLLM_ILU_COMPRESSED_KV_FORMAT.
    monkeypatch.delenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", I8G64.name)
    dsv41_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                kv_source_layer_ids=[0, 2],
                sliding_window=128,
                head_dim=512,
                hidden_size=4096,
                hc_mult=4,
                index_topk=2048,
                candidate_topk_blocks=64,
                compress_ratios=[1, 1, 2],
                index_head_dim=128,
            )
        )
    )
    geom = PrefixGeometry.from_config(dsv41_cfg)
    assert geom.main_kv_format == "i8g64"


def test_cross_model_compressed_kv_env_isolation(monkeypatch):
    """Legacy DS41 env must not enable GLM5Next while preserving DS41 compat."""
    from vllm.platforms.interface import Platform
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
        compute_store_topology_namespace,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
        resolve_main_kv_format_name,
        validate_wire_format_tags,
    )
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        format_factors,
        main_kv_format,
        main_kv_format_for_config,
        raw_main_kv_format_name,
    )
    from vllm_iluvatar.models.glm5next.attention import IluGlm5NextIndexerBackend
    from vllm_iluvatar.models.glm5next.compressed_kv import (
        Glm5NextCompressedMLABackend,
        glm5next_compressed_mla_enabled_for_config,
        glm5next_main_kv_format,
    )
    from vllm_iluvatar.platforms.ilu_platform import _make_iluvatar_platform
    from vllm_iluvatar.v1.worker.prefill_state.configuration import PrefixGeometry

    glm5_hf = SimpleNamespace(
        model_type="glm5_next",
        num_hidden_layers=45,
        full_attention_interval=4,
        qk_rope_head_dim=0,
        kv_lora_rank=512,
        index_kpool=4,
        index_topk=2048,
    )
    parallel_cfg = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    glm5_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Glm5NextForCausalLM"],
            architecture="Glm5NextForCausalLM",
            dtype=torch.bfloat16,
            hf_text_config=glm5_hf,
            hf_config=SimpleNamespace(text_config=glm5_hf),
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=parallel_cfg,
    )
    glm5_fp8_cfg = SimpleNamespace(
        model_config=glm5_cfg.model_config,
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=parallel_cfg,
    )
    dsv41_hf = SimpleNamespace(
        model_type="deepseek_v41",
        kv_source_layer_ids=[0, 2],
        sliding_window=128,
        head_dim=512,
        hidden_size=4096,
        hc_mult=4,
        index_topk=2048,
        candidate_topk_blocks=64,
        compress_ratios=[1, 1, 2],
        index_head_dim=128,
    )
    dsv41_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["DeepseekV41ForCausalLM"],
            architecture="DeepseekV41ForCausalLM",
            dtype=torch.bfloat16,
            hf_text_config=dsv41_hf,
            hf_config=dsv41_hf,
        ),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=parallel_cfg,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.3.attn"],
                MLAAttentionSpec(
                    block_size=64,
                    num_kv_heads=1,
                    head_size=512,
                    dtype=torch.bfloat16,
                ),
            )
        ],
    )
    kv_cfg.kv_cache_layout = "LBHNC"

    # 1. Default (both env vars unset): disabled for both GLM5Next and DS4.1.
    monkeypatch.delenv("VLLM_ILU_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.delenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", raising=False)
    assert raw_main_kv_format_name(glm5_cfg) == "none"
    assert raw_main_kv_format_name(dsv41_cfg) == "none"
    assert glm5next_main_kv_format() is None
    assert main_kv_format_for_config(glm5_cfg) is None
    assert main_kv_format_for_config(dsv41_cfg) is None
    assert glm5next_compressed_mla_enabled_for_config(glm5_cfg) is False
    glm5_baseline_ns = compute_store_topology_namespace(
        glm5_cfg, kv_cfg, hash_block_size=64
    )
    dsv41_baseline_ns = compute_store_topology_namespace(
        dsv41_cfg, kv_cfg, hash_block_size=64
    )

    # 2. Only legacy VLLM_ILU_DS41_COMPRESSED_KV_FORMAT=i4g32 set:
    #    DS4.1 keeps full legacy compatibility; GLM5Next stays completely off.
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
    assert raw_main_kv_format_name(glm5_cfg) == "none"
    assert glm5next_main_kv_format() is None
    assert main_kv_format_for_config(glm5_cfg) is None
    assert glm5next_compressed_mla_enabled_for_config(glm5_cfg) is False
    assert (
        glm5next_compressed_mla_enabled_for_config(glm5_fp8_cfg, strict=True) is False
    )
    assert IluGlm5NextIndexerBackend.get_supported_kernel_block_sizes() == [64]
    assert Glm5NextCompressedMLABackend.get_supported_kernel_block_sizes() == [64]
    assert "compressed_kv_format" not in format_factors(glm5_cfg)
    assert resolve_main_kv_format_name(glm5_cfg) == "none"
    assert (
        validate_wire_format_tags(
            None,
            remote_engine_id="decode-0",
            remote_main_kv_format="none",
            vllm_config=glm5_cfg,
        )
        is False
    )
    assert (
        compute_store_topology_namespace(glm5_cfg, kv_cfg, hash_block_size=64)
        == glm5_baseline_ns
    )
    # Platform sizing must leave GLM5Next block_size untouched and not reject
    # fp8 cache_dtype when only legacy DS41 env is set.
    monkeypatch.setattr(
        Platform, "update_block_size_for_backend", classmethod(lambda cls, cfg: None)
    )
    ilu_platform_cls = _make_iluvatar_platform()
    monkeypatch.setattr(
        ilu_platform_cls,
        "_get_indexer_block_alignment",
        classmethod(lambda cls, cfg: 64),
    )
    glm5_fp8_cfg.cache_config.block_size = 256
    glm5_fp8_cfg.cache_config.mamba_block_size = 256
    glm5_fp8_cfg.cache_config.mamba_cache_mode = "align"
    glm5_fp8_cfg.cache_config.prefix_match_unit = 1
    ilu_platform_cls.update_block_size_for_backend(glm5_fp8_cfg)
    assert glm5_fp8_cfg.cache_config.block_size == 256

    assert raw_main_kv_format_name(dsv41_cfg) == "i4g32"
    assert main_kv_format().name == "i4g32"
    assert main_kv_format_for_config(dsv41_cfg).name == "i4g32"
    assert format_factors(dsv41_cfg)["compressed_kv_format"] == "i4g32"
    assert resolve_main_kv_format_name(dsv41_cfg) == "i4g32"
    assert PrefixGeometry.from_config(dsv41_cfg).main_kv_format == "i4g32"
    assert (
        compute_store_topology_namespace(dsv41_cfg, kv_cfg, hash_block_size=64)
        != dsv41_baseline_ns
    )

    # 3. Explicit generic VLLM_ILU_COMPRESSED_KV_FORMAT=i4g32 overrides legacy
    #    and enables GLM5Next cleanly (including strict incompatibility check).
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i8g64")
    monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", "i4g32")
    assert raw_main_kv_format_name(glm5_cfg) == "i4g32"
    assert raw_main_kv_format_name(dsv41_cfg) == "i4g32"
    assert glm5next_main_kv_format().name == "i4g32"
    assert main_kv_format_for_config(glm5_cfg).name == "i4g32"
    assert main_kv_format_for_config(dsv41_cfg).name == "i4g32"
    assert glm5next_compressed_mla_enabled_for_config(glm5_cfg) is True
    assert IluGlm5NextIndexerBackend.get_supported_kernel_block_sizes() == [
        64,
        128,
        256,
    ]
    assert Glm5NextCompressedMLABackend.get_supported_kernel_block_sizes() == [256]
    assert format_factors(glm5_cfg)["compressed_kv_format"] == "i4g32"
    assert resolve_main_kv_format_name(glm5_cfg) == "i4g32"
    assert (
        compute_store_topology_namespace(glm5_cfg, kv_cfg, hash_block_size=64)
        != glm5_baseline_ns
    )
    with pytest.raises(ValueError, match="requires --kv-cache-dtype auto/bfloat16"):
        glm5next_compressed_mla_enabled_for_config(glm5_fp8_cfg, strict=True)

    # 4. Explicit generic "none" overrides legacy DS41 env for both models.
    monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", "none")
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
    assert raw_main_kv_format_name(glm5_cfg) == "none"
    assert raw_main_kv_format_name(dsv41_cfg) == "none"
    assert glm5next_main_kv_format() is None
    assert main_kv_format_for_config(glm5_cfg) is None
    assert main_kv_format_for_config(dsv41_cfg) is None
    assert glm5next_compressed_mla_enabled_for_config(glm5_cfg) is False


@pytest.mark.parametrize("fmt_name,phys_ratio", [("i4g32", 19), ("i8g64", 9)])
@pytest.mark.parametrize("packed", [True, False])
def test_pull_registration_rejects_multi_page_glm5_compressed_kv(
    monkeypatch, fmt_name, phys_ratio, packed
):
    """Verify #106968: non-packed Pull registration fails fast instead of dropping scales."""
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl import (
        registration_mixin as pull_reg,
    )

    monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", fmt_name)
    monkeypatch.delenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", raising=False)

    fmt = I4G32 if fmt_name == "i4g32" else I8G64
    rows_per_page = fmt.rows_per_page(512)
    mla_spec = MLAAttentionSpec(
        block_size=rows_per_page * phys_ratio,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        cache_dtype_str=fmt_name,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["model.layers.3.attn"], mla_spec)],
    )
    glm5_hf = SimpleNamespace(model_type="glm5_next")
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Glm5NextForCausalLM"],
            hf_text_config=glm5_hf,
            hf_config=SimpleNamespace(text_config=glm5_hf),
        )
    )

    super_called: list[bool] = []

    class DummyBase:
        def register_kv_caches(self, kv_caches):
            super_called.append(True)

    class DummyPullWorker(pull_reg.IluNixlRegistrationMixin, DummyBase):
        pass

    worker = object.__new__(DummyPullWorker)
    worker.vllm_config = vllm_cfg
    worker.kv_cache_config = kv_cfg
    worker.fp8_wire_staging_enabled = False
    worker.dsv41_layout = None
    worker._physical_blocks_per_logical_kv_block = phys_ratio
    worker._is_packed_layout = lambda _cfg, _caches: packed
    worker._uses_kv_first_fa_layout = lambda _caches: False
    monkeypatch.setattr(pull_reg, "get_skip_layers", set)

    payload = torch.zeros(
        (2 * phys_ratio, rows_per_page, fmt.payload_bytes(512)), dtype=torch.uint8
    )
    scales = torch.zeros((2 * phys_ratio, rows_per_page, 16), dtype=torch.float16)

    with pytest.raises(NotImplementedError, match="IluNixlPushConnector"):
        worker.register_kv_caches(
            {"model.layers.3.attn": payload},
            kv_cache_scales={"model.layers.3.attn": scales},
        )
    assert super_called == []


def test_push_registration_helpers_tolerate_missing_kv_cache_config():
    """Verify CI #1234 fix: helpers no-op cleanly on stub workers without kv_cache_config."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.registration import (
        RegistrationMixin,
    )

    worker = object.__new__(RegistrationMixin)
    caches = {"attention": object()}
    assert worker._filter_covered_kpool_tail_caches(caches) is caches
    worker._append_hybrid_compressed_scale_regions(caches, kv_cache_scales=None)


def test_compressed_kv_policy_registry_decouples_models_and_worker(monkeypatch):
    """Verify #107570 (P2 / R1): models declare policies; worker & planner consume them."""
    import vllm.envs as vllm_envs

    from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
        patch_kv_cache_utils,
    )
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        main_kv_format_for_config,
        raw_main_kv_format_name,
        retained_mapper_bytes_for_config,
        uses_compact_compressed_kv,
    )
    from vllm_iluvatar.v1.worker.gpu.compressed_kv_policy import (
        CompressedKVPolicy,
        raw_generic_compressed_kv_format_name,
        register_compressed_kv_policy,
        resolve_compressed_kv_policy,
        unregister_compressed_kv_policy,
    )
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    monkeypatch.setitem(vars(vllm_envs), "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "")
    monkeypatch.setitem(vars(vllm_envs), "VLLM_ILU_MLA_ATTN_QUANT_TYPE", "")

    llama_cfg = SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(
            architectures=["LlamaForCausalLM"],
            hf_text_config=SimpleNamespace(model_type="llama"),
            hf_config=SimpleNamespace(model_type="llama"),
        ),
        cache_config=SimpleNamespace(cache_dtype="bfloat16"),
        attention_config=SimpleNamespace(hisparse_config=None),
    )

    # Unsupported model ignores DS41 legacy env and fails fast on generic env in worker.
    monkeypatch.delenv("VLLM_ILU_COMPRESSED_KV_FORMAT", raising=False)
    monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
    assert resolve_compressed_kv_policy(llama_cfg) is None
    assert raw_main_kv_format_name(llama_cfg) == "none"
    assert main_kv_format_for_config(llama_cfg) is None
    assert uses_compact_compressed_kv(llama_cfg) is False

    monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", "i4g32")
    assert main_kv_format_for_config(llama_cfg).name == "i4g32"
    worker = IluWorker.__new__(IluWorker)
    worker.vllm_config = llama_cfg
    worker.cache_config = llama_cfg.cache_config
    with pytest.raises(ValueError, match="no compressed-KV model policy"):
        worker._validate_compressed_kv_runner()

    # A third model registering its own compact policy works through worker & planner
    # without modifying deepseek_v41 or gpu_worker.
    validated_cfgs: list[object] = []
    custom_cfg = SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(
            architectures=["CustomCompactForCausalLM"],
            hf_text_config=SimpleNamespace(model_type="custom_compact"),
            hf_config=SimpleNamespace(model_type="custom_compact"),
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    policy = CompressedKVPolicy(
        name="custom_compact_test",
        matches=lambda cfg: getattr(
            getattr(getattr(cfg, "model_config", None), "hf_text_config", None),
            "model_type",
            None,
        )
        == "custom_compact",
        raw_format_name=lambda _cfg: raw_generic_compressed_kv_format_name(),
        compact_scales=True,
        validate_worker=lambda cfg: validated_cfgs.append(cfg),
        retained_mapper_bytes=lambda _cfg: 0,
    )
    register_compressed_kv_policy(policy)
    try:
        monkeypatch.delenv("VLLM_ILU_COMPRESSED_KV_FORMAT", raising=False)
        monkeypatch.setenv("VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "i4g32")
        assert resolve_compressed_kv_policy(custom_cfg) is policy
        assert raw_main_kv_format_name(custom_cfg) == "none"
        assert main_kv_format_for_config(custom_cfg) is None

        monkeypatch.setenv("VLLM_ILU_COMPRESSED_KV_FORMAT", "i4g32")
        assert main_kv_format_for_config(custom_cfg).name == "i4g32"
        assert uses_compact_compressed_kv(custom_cfg) is True
        assert retained_mapper_bytes_for_config(custom_cfg) == 0

        worker.vllm_config = custom_cfg
        worker.cache_config = custom_cfg.cache_config
        resolved = worker._validate_compressed_kv_runner()
        assert resolved is policy
        assert validated_cfgs == [custom_cfg]

        # Planner budget hook routes through compact policy without hardcoding model type.
        called_compact: list[bool] = []
        monkeypatch.setattr(
            "vllm_iluvatar.models.deepseek_v41.compressed_kv.reserve_compact_scale_memory",
            lambda orig, cfg, specs, avail: (
                called_compact.append(True) or orig(cfg, specs, avail)
            ),
        )
        q_spec = SimpleNamespace(cache_dtype_str="i4g32")
        res = patch_kv_cache_utils._reserve(
            lambda _cfg, _specs, avail: avail,
            custom_cfg,
            [{"layer.0.mla": q_spec}],
            [1024],
        )
        assert called_compact == [True]
        assert res == [1024]
    finally:
        unregister_compressed_kv_policy("custom_compact_test")
