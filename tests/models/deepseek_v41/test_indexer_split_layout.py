"""Allocation, paired-transfer and E25 boundary invariants for split keys."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MLAAttentionSpec,
)

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.memory_registration import (
    MemoryRegistrationPlanner,
)
from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
    SPLIT_INDEXER_FORMAT,
    IndexerScaleState,
    plan_indexer_scales,
    reserve_indexer_scale_memory,
)
from vllm_iluvatar.v1.worker.prefill_state.cache_rows import (
    copy_indexer_row_to_host,
    restore_indexer_row,
)


def planned(count=3):
    spec = MLAAttentionSpec(
        block_size=512,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        cache_dtype_str=SPLIT_INDEXER_FORMAT,
    )
    page = spec.page_size_bytes
    names = ["key0", "key1", "alias0"]
    config = KVCacheConfig(
        num_blocks=count,
        kv_cache_groups=[KVCacheGroupSpec(names, spec)],
        kv_cache_tensors=[
            KVCacheTensor(
                size=count * page * 2,
                layers=names[:2],
                offset=0,
                layer_stride=count * page,
                block_stride=page,
            ),
            KVCacheTensor(
                size=count * page * 2,
                layers=names[2:],
                offset=0,
                layer_stride=count * page,
                block_stride=page,
            ),
        ],
    )
    return config, spec


def test_aliases_reserve_only_real_indexer_scales_and_bind_kernel_pages():
    config, _ = planned()
    layout = plan_indexer_scales(config)
    assert layout.nbytes == 2 * 3 * 512 * 4
    context = {
        name: SimpleNamespace(kv_cache_scales=None) for name in layout.placements
    }
    state = IndexerScaleState(layout, "cpu", context)
    try:
        cache = torch.empty(3 * 8, 64, 128, dtype=torch.uint8)
        state.bind("key0", cache)
        assert context["key0"].kv_cache_scales.shape == (24, 64)
        assert state.scales["key0"].data_ptr() == state.scales["alias0"].data_ptr()
        state.scales["alias0"][0, 7] = 3
        assert state.scales["key0"][0, 7] == 3
    finally:
        state.release()
    assert all(layer.kv_cache_scales is None for layer in context.values())


def test_partial_aliases_are_rejected_before_sideplane_allocation():
    config, _ = planned()
    shifted = replace(config.kv_cache_tensors[-1], offset=128)
    config.kv_cache_tensors[-1] = shifted
    with pytest.raises(ValueError, match="partial aliases"):
        plan_indexer_scales(config)


def test_scale_bytes_are_deducted_before_final_block_count():
    calls = []

    def allocate(_cfg, _specs, budgets):
        calls.append(budgets)
        return [planned(budgets[0] // (2 * 65536))[0]]

    config, spec = planned()
    budget = 12 * 2 * 65536
    result = reserve_indexer_scale_memory(allocate, None, [{"key": spec}], [budget])[0]
    layout = plan_indexer_scales(result)
    assert len(calls) == 2 and result.num_blocks == 11
    assert result.kv_cache_tensors[0].size + layout.nbytes <= budget


@pytest.mark.parametrize("pp", [False, True])
def test_real_1m_allocator_budgets_only_owning_and_forwarded_index_keys(
    pp, monkeypatch
):
    """Use production grouping and the requested PP8 cut, without GPU allocation."""
    import inspect

    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
        I4G32,
    )
    from vllm.v1.core import kv_cache_utils

    from tests.models.deepseek_v41.test_compressed_kv_v2_planning import (
        INDEX_SOURCES,
        RATIOS,
        SOURCES,
        config,
        specs_for_rank,
    )
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
        CacheBudget,
        plan_scale_layout,
    )
    from vllm_iluvatar.models.deepseek_v41.pp_plan import build_rank_plan

    cfg = config()
    if pp:
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "3,3,3,3,3,2,2,21")
        plans = [
            build_rank_plan(40, SOURCES, INDEX_SOURCES, RATIOS, rank, 8, last_layer=20)
            for rank in range(8)
        ]
        ranks = [
            specs_for_rank(
                cfg, I4G32, plan.start_layer, plan.end_layer, plan.forwarder
            )[0]
            for plan in plans
        ]
    else:
        ranks = [specs_for_rank(cfg, I4G32, 0, 40)[0]]
    for specs in ranks:
        for name, spec in list(specs.items()):
            if name.endswith(".indexer.k_cache"):
                specs[name] = replace(
                    spec, head_size=128, cache_dtype_str=SPLIT_INDEXER_FORMAT
                )
    budget = CacheBudget.create(8 * 1024**3, I4G32)
    original = inspect.unwrap(kv_cache_utils.get_kv_cache_configs)
    configs = reserve_indexer_scale_memory(
        original, cfg, ranks, [budget.payload_bytes] * len(ranks)
    )
    assert len({item.num_blocks for item in configs}) == 1
    for local in configs:
        main = plan_scale_layout(local, I4G32)
        index = plan_indexer_scales(local)
        budget.validate(main.payload_bytes, main.scale_bytes + index.nbytes)
        assert all(name.endswith(".indexer.k_cache") for name in index.placements)


def test_nixl_scale_registration_covers_exactly_the_paired_manager_blocks():
    config, spec = planned()
    layout = plan_indexer_scales(config)
    context = {
        name: SimpleNamespace(kv_cache_scales=None) for name in layout.placements
    }
    state = IndexerScaleState(layout, "cpu", context)
    raw = torch.empty(config.kv_cache_tensors[0].size, dtype=torch.uint8)
    payload = raw[: 3 * 65536].view(24, 64, 128)
    state.bind("key0", payload)
    planner = MemoryRegistrationPlanner(config)
    region = planner.describe(
        layer_name="key0", tensor=payload, spec=spec, num_blocks=3
    )
    paired = planner.describe_indexer_scale_plane(
        layer_name="key0", scales=state.scales["key0"], payload=region
    )
    assert paired.kernel_blocks == region.kernel_blocks == 8
    assert paired.block_stride == 512 * 4
    assert paired.payload_segments == ((0, 512 * 4),)
    assert paired.registration_nbytes == layout.nbytes
    state.bind("key1", payload)
    with pytest.raises(ValueError, match="payload ownership"):
        planner.describe_indexer_scale_plane(
            layer_name="key0", scales=state.scales["key1"], payload=region
        )
    state.release()


@pytest.mark.parametrize("row", [0, 63])
def test_e25_split_boundary_roundtrip_is_byte_exact_and_leaves_neighbors(row):
    values = torch.randint(0, 256, (4, 64, 128), dtype=torch.uint8)
    scales = torch.randn(4, 64, dtype=torch.float32)
    original = values.clone(), scales.clone()
    host = torch.empty(132, dtype=torch.uint8)
    copy_indexer_row_to_host(host, values, 2, row, scales)
    values[2, row].zero_()
    scales[2, row].zero_()
    restore_indexer_row(values, 2, row, host, scales)
    assert torch.equal(values, original[0])
    assert torch.equal(scales.view(torch.uint8), original[1].view(torch.uint8))


def test_split_replanning_publishes_pp_owners_once(monkeypatch):
    from vllm_iluvatar import envs
    from vllm_iluvatar.v1.core import kv_cache_utils as planning

    monkeypatch.setitem(envs.__dict__, "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", False)
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2, tensor_parallel_size=1, world_size=2
        ),
        model_config=SimpleNamespace(architectures=["IluDeepseekV41ForCausalLM"]),
        kv_transfer_config=None,
    )
    _, spec = planned()
    calls = []
    publish = planning._attach_group_pp_owners

    def allocate(config, specs, budgets):
        calls.append("plan")
        return [planned(b // (2 * 65536))[0] for b in budgets]

    def record(config, configs):
        calls.append("owners")
        publish(config, configs)

    monkeypatch.setattr(planning, "_attach_group_pp_owners", record)
    planner = planning.make_get_kv_cache_configs(
        allocate, plan=reserve_indexer_scale_memory
    )
    configs = planner(cfg, [{"key": spec}] * 2, [12 * 2 * 65536] * 2)
    assert calls == ["plan", "plan", "owners"]
    for config in configs:
        assert config.num_blocks == 11
        assert getattr(config, planning.KV_CACHE_GROUP_PP_OWNERS_ATTR)[0] == (0, 1)


def test_equal_stride_interleaved_disjoint_layers_are_accepted():
    _, spec = planned(count=3)
    page = spec.page_size_bytes
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_groups=[KVCacheGroupSpec(["key0", "key1"], spec)],
        kv_cache_tensors=[
            KVCacheTensor(
                size=3 * 2 * page,
                layers=["key0", "key1"],
                offset=0,
                layer_stride=page,
                block_stride=2 * page,
            )
        ],
    )
    layout = plan_indexer_scales(config)
    assert layout.nbytes == 2 * 3 * 512 * 4


def test_sequences_overlap_matches_brute_force():
    from vllm_iluvatar.models.deepseek_v41.indexer_kv import _sequences_overlap

    def brute_force(o1, s1, p1, o2, s2, p2, n):
        r1 = [(o1 + a * s1, o1 + a * s1 + p1) for a in range(n)]
        r2 = [(o2 + b * s2, o2 + b * s2 + p2) for b in range(n)]
        return any(a0 < b1 and b0 < a1 for a0, a1 in r1 for b0, b1 in r2)

    for n in (1, 2, 4):
        for o2 in (0, 1, 3, 5, 8, 15):
            for s1, p1 in ((4, 2), (6, 2), (6, 3)):
                for s2, p2 in ((4, 2), (6, 2), (9, 3), (5, 2)):
                    assert _sequences_overlap(0, s1, p1, o2, s2, p2, n) is brute_force(
                        0, s1, p1, o2, s2, p2, n
                    ), (0, s1, p1, o2, s2, p2, n)
                    assert _sequences_overlap(o2, s2, p2, 0, s1, p1, n) is brute_force(
                        o2, s2, p2, 0, s1, p1, n
                    ), (o2, s2, p2, 0, s1, p1, n)
