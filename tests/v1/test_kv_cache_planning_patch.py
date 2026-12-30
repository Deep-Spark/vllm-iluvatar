# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for Ilu FP8 wire-cache planning wrappers."""

from unittest.mock import MagicMock

import pytest
import torch
import vllm.v1.core.kv_cache_utils as community
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_iluvatar.v1.core.kv_cache_utils as ilu_planning
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.fp8_layout import (
    FP8_WIRE_SCRATCH_BUFFER_COUNT,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl.fp8_staging import (
    FP8DSMLAWireStaging,
)


def _config(connector: str = "IluNixlConnector"):
    config = MagicMock()
    config.attention_config.hisparse_config = None
    config.cache_config.num_gpu_blocks_override = None
    config.cache_config.prefix_cache_retention_interval = None
    config.cache_config.get_resolved_kv_cache_layout.return_value = KVCacheLayout.BLHNC
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.speculative_config = None
    transfer_config = config.kv_transfer_config = MagicMock()
    transfer_config.kv_role = "kv_producer"
    transfer_config.kv_connector = connector
    transfer_config.kv_connector_extra_config = {
        "enable_fp8_ds_mla_wire_staging": "True"
    }
    transfer_config.get_from_extra_config.side_effect = lambda key, default: (
        transfer_config.kv_connector_extra_config.get(key, default)
    )
    return config


def _single_uniform_group():
    spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        cache_dtype_str="bfloat16",
        alignment=512,
    )
    specs = {"layers.0.main": spec}
    uniform = UniformTypeKVCacheSpecs(
        block_size=spec.block_size,
        kv_cache_specs=specs,
    )
    return specs, [KVCacheGroupSpec(list(specs), uniform)]


def test_planning_activation_reserves_memory_and_scheduler_strips_wire_config():
    config = _config()
    specs, groups = _single_uniform_group()
    available_memory = 64 * 1024**2
    patched = ilu_planning.make_get_kv_cache_config_from_groups(
        community.get_kv_cache_config_from_groups
    )

    baseline = community.get_kv_cache_config_from_groups(
        config, groups, available_memory
    )
    planned = patched(config, groups, available_memory, specs)

    wire = planned.wire_kv_cache_config
    assert wire is not None
    wire_bytes_per_block = wire.kv_cache_tensors[0].block_stride
    scratch_bytes = FP8_WIRE_SCRATCH_BUFFER_COUNT * 4 * wire_bytes_per_block
    expected = community.get_kv_cache_config_from_groups(
        config,
        groups,
        available_memory - scratch_bytes,
    )
    assert wire.num_blocks == planned.num_blocks
    assert planned.num_blocks == expected.num_blocks
    assert planned.num_blocks < baseline.num_blocks
    assert (
        sum(tensor.size for tensor in planned.kv_cache_tensors)
        <= available_memory - scratch_bytes
    )

    scheduler_planner = ilu_planning.make_generate_scheduler_kv_cache_config(
        community.generate_scheduler_kv_cache_config
    )
    scheduler_config = scheduler_planner([planned])
    assert getattr(scheduler_config, "wire_kv_cache_config", None) is None
    assert planned.wire_kv_cache_config is wire


def test_planning_preserves_zero_memory_profiling_and_connector_gate():
    specs, groups = _single_uniform_group()
    patched = ilu_planning.make_get_kv_cache_config_from_groups(
        community.get_kv_cache_config_from_groups
    )

    profiling = patched(_config(), groups, available_memory=0)
    assert profiling.num_blocks == 0
    assert profiling.wire_kv_cache_config is None

    upstream_connector = patched(
        _config(connector="NixlConnector"),
        groups,
        64 * 1024**2,
        specs,
    )
    assert not hasattr(upstream_connector, "wire_kv_cache_config")


def test_staging_reads_dynamic_wire_config_from_baseline_dataclass():
    baseline_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[],
    )

    with pytest.raises(ValueError, match="was not planned"):
        FP8DSMLAWireStaging(
            _config(),
            baseline_config,
            compute_caches={},
        )


def test_multiworker_wrapper_supplies_order_and_resizes_wire_config():
    config = _config()
    specs, groups = _single_uniform_group()
    one_worker_planner = ilu_planning.make_get_kv_cache_config_from_groups(
        community.get_kv_cache_config_from_groups
    )

    def baseline_multiworker(_config, worker_specs, memories):
        configs = [one_worker_planner(_config, groups, memory) for memory in memories]
        min_blocks = min(item.num_blocks for item in configs)
        for item in configs:
            old_blocks = item.num_blocks
            item.num_blocks = min_blocks
            for tensor in item.kv_cache_tensors:
                assert tensor.size % old_blocks == 0
                tensor.size = tensor.size // old_blocks * min_blocks
        return configs

    patched_multiworker = ilu_planning.make_get_kv_cache_configs(baseline_multiworker)
    configs = patched_multiworker(
        config,
        [specs, dict(specs)],
        [96 * 1024**2, 64 * 1024**2],
    )

    assert configs[0].num_blocks == configs[1].num_blocks
    for item in configs:
        wire = item.wire_kv_cache_config
        assert wire.num_blocks == item.num_blocks
        assert all(
            tensor.size == tensor.block_stride * item.num_blocks
            for tensor in wire.kv_cache_tensors
        )


def _uniform_groups(specs: dict):
    spec = next(iter(specs.values()))
    return [
        KVCacheGroupSpec(
            list(specs),
            UniformTypeKVCacheSpecs(
                block_size=spec.block_size,
                kv_cache_specs=specs,
            ),
        )
    ]


def test_community_shrink_replans_keep_aligned_num_blocks():
    """Community shrink re-calls from_groups; scratch must not be deducted twice."""
    config = _config()
    spec_small = {"layers.0.main": _single_uniform_group()[0]["layers.0.main"]}
    spec_large = {"layers.1.main": spec_small["layers.0.main"]}
    groups_by_layers = {
        frozenset(spec_small): _uniform_groups(spec_small),
        frozenset(spec_large): _uniform_groups(spec_large),
    }
    one_worker_planner = ilu_planning.make_get_kv_cache_config_from_groups(
        community.get_kv_cache_config_from_groups
    )

    def community_shrink(_config, worker_specs, memories):
        configs = [
            one_worker_planner(_config, groups_by_layers[frozenset(spec)], memory)
            for spec, memory in zip(worker_specs, memories)
        ]
        min_blocks = min(item.num_blocks for item in configs)
        for index, item in enumerate(configs):
            if item.num_blocks == min_blocks:
                continue
            groups = item.kv_cache_groups
            configs[index] = one_worker_planner(
                _config,
                groups,
                min_blocks * community._pool_bytes_per_block(groups),
            )
        return configs

    patched_multiworker = ilu_planning.make_get_kv_cache_configs(community_shrink)
    configs = patched_multiworker(
        config,
        [spec_small, spec_large],
        [96 * 1024**2, 64 * 1024**2],
    )

    assert configs[0].num_blocks == configs[1].num_blocks
    scheduler_planner = ilu_planning.make_generate_scheduler_kv_cache_config(
        community.generate_scheduler_kv_cache_config
    )
    scheduler_config = scheduler_planner(configs)
    assert scheduler_config.num_blocks == configs[0].num_blocks
    for item in configs:
        assert item.wire_kv_cache_config.num_blocks == item.num_blocks


def test_community_shrink_with_transient_group_lists_and_tp_replicas():
    """Fresh group lists (e.g. PP narrowing) and shared TP specs must align."""
    config = _config()
    base_spec = _single_uniform_group()[0]["layers.0.main"]
    spec_pp0 = {"layers.0.main": base_spec}
    spec_pp1_tp0 = {"layers.1.main": base_spec}
    spec_pp1_tp1 = {"layers.1.main": base_spec}
    inner_planner = ilu_planning.make_get_kv_cache_config_from_groups(
        community.get_kv_cache_config_from_groups
    )

    def transient_wrapper(_config, kv_cache_groups, available_memory):
        narrowed = [group for group in kv_cache_groups]
        cfg = inner_planner(_config, narrowed, available_memory)
        cfg.kv_cache_groups = kv_cache_groups
        return cfg

    def community_shrink(_config, worker_specs, memories):
        configs = [
            transient_wrapper(_config, _uniform_groups(spec), memory)
            for spec, memory in zip(worker_specs, memories)
        ]
        min_blocks = min(item.num_blocks for item in configs)
        for index, item in enumerate(configs):
            if item.num_blocks == min_blocks:
                continue
            groups = item.kv_cache_groups
            configs[index] = transient_wrapper(
                _config,
                groups,
                min_blocks * community._pool_bytes_per_block(groups),
            )
        return configs

    patched_multiworker = ilu_planning.make_get_kv_cache_configs(community_shrink)
    configs = patched_multiworker(
        config,
        [spec_pp0, spec_pp1_tp0, spec_pp1_tp1],
        [64 * 1024**2, 96 * 1024**2, 80 * 1024**2],
    )

    assert len({item.num_blocks for item in configs}) == 1
    for item in configs:
        assert item.wire_kv_cache_config.num_blocks == item.num_blocks


def test_planning_wrapper_preserves_current_packed_layout():
    config = _config(connector="NixlConnector")
    config.kv_transfer_config.kv_connector_extra_config[
        "enable_cross_layers_blocks"
    ] = "True"
    specs, groups = _single_uniform_group()
    spec = next(iter(specs.values()))
    second_specs = {"layers.1.main": spec}
    groups.append(
        KVCacheGroupSpec(
            list(second_specs),
            UniformTypeKVCacheSpecs(
                block_size=spec.block_size,
                kv_cache_specs=second_specs,
            ),
        )
    )
    baseline = community.get_kv_cache_config_from_groups(
        config, groups, available_memory=8 * 1024**2
    )
    patched = ilu_planning.make_get_kv_cache_config_from_groups(
        community.get_kv_cache_config_from_groups
    )
    packed_config = patched(config, groups, available_memory=8 * 1024**2)

    assert packed_config.num_blocks == baseline.num_blocks
    assert packed_config.kv_cache_tensors == baseline.kv_cache_tensors
    assert all(tensor.block_stride > 0 for tensor in packed_config.kv_cache_tensors)


def test_planning_activates_for_multiconnector_ilu_child():
    config = _config("MultiConnector")
    extra = {
        "connectors": [
            {
                "kv_connector": "IluNixlPullConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {"enable_fp8_ds_mla_wire_staging": "True"},
            },
            {
                "kv_connector": "OffloadingConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {"cpu_bytes_to_use": 1},
            },
        ]
    }
    config.kv_transfer_config.kv_connector_extra_config = extra
    config.kv_transfer_config.get_from_extra_config.side_effect = (
        lambda key, default: extra.get(key, default)
    )
    specs, groups = _single_uniform_group()
    patched = ilu_planning.make_get_kv_cache_config_from_groups(
        community.get_kv_cache_config_from_groups
    )
    planned = patched(config, groups, 64 * 1024**2, specs)
    assert planned.wire_kv_cache_config is not None
    assert planned.num_blocks > 0


@pytest.mark.parametrize("owned", [[], ["left"], ["left", "right"]])
def test_pp_projected_groups_allocate_local_layers_and_keep_global_specs(owned):
    config = _config(connector="OtherConnector")
    specs, _ = _single_uniform_group()
    layer_spec = next(iter(specs.values()))
    uniform = UniformTypeKVCacheSpecs(
        block_size=layer_spec.block_size,
        kv_cache_specs={"left": layer_spec, "right": layer_spec},
    )
    groups = [KVCacheGroupSpec(owned, uniform)]
    seen = []

    def allocate(cfg, projected, memory):
        seen.append(list(projected[0].kv_cache_spec.kv_cache_specs))
        return KVCacheConfig(
            num_blocks=1, kv_cache_groups=projected, kv_cache_tensors=[]
        )

    planner = ilu_planning.make_get_kv_cache_config_from_groups(allocate)
    result = planner(config, groups, 4096)
    assert seen == [owned]
    assert result.kv_cache_groups is groups
    assert list(groups[0].kv_cache_spec.kv_cache_specs) == ["left", "right"]


def _make_qwen4_like_specs_and_groups():
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    mamba = MambaSpec(
        shapes=((4, 1024), (16, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=1280,
        mamba_type="gdn",
        mamba_cache_mode="align",
    )
    mla = MLAAttentionSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
        cache_dtype_str="bfloat16",
        page_size_padded=1310720,
    )
    full = FullAttentionSpec(
        block_size=1280,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
        page_size_padded=1310720,
    )
    kv_cache_spec = {
        "model.layers.0.linear_attn": mamba,
        "model.layers.3.self_attn.indexer.compressed_key_cache": mla,
        "model.layers.3.self_attn.attn": full,
        "mtp.layers.40.self_attn.indexer.compressed_key_cache": mla,
        "mtp.layers.40.self_attn.attn": full,
    }
    groups = [
        KVCacheGroupSpec(["model.layers.0.linear_attn"], mamba),
        KVCacheGroupSpec(
            [
                "model.layers.3.self_attn.indexer.compressed_key_cache",
                "mtp.layers.40.self_attn.indexer.compressed_key_cache",
            ],
            mla,
        ),
        KVCacheGroupSpec(
            ["model.layers.3.self_attn.attn", "mtp.layers.40.self_attn.attn"],
            full,
        ),
    ]
    return kv_cache_spec, groups


def _eagle_vllm_config(*, drop: bool = True):
    cfg = MagicMock()
    cfg.speculative_config = MagicMock()
    cfg.speculative_config.use_eagle_block_drop.return_value = drop
    return cfg


def test_annotate_eagle_groups_flags_all_trailing_mtp_groups_and_unblocks_apc():
    from types import SimpleNamespace

    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

    init_none_hash(sha256)
    kv_cache_spec, baseline_groups = _make_qwen4_like_specs_and_groups()
    cfg = _eagle_vllm_config(drop=True)

    # Confirm upstream alone misses the QSA compressed-K MLA group (group 1).
    community._annotate_eagle_groups(
        cfg, kv_cache_spec, baseline_groups, use_trailing_layer_fallback=True
    )
    assert [g.is_eagle_group for g in baseline_groups] == [False, False, True]

    # Wrapped annotator flags BOTH trailing MTP groups (MLA + Full) and leaves
    # Mamba untouched.
    kv_cache_spec2, patched_groups = _make_qwen4_like_specs_and_groups()
    wrapped = ilu_planning.make_annotate_eagle_groups(community._annotate_eagle_groups)
    wrapped(cfg, kv_cache_spec2, patched_groups, use_trailing_layer_fallback=True)
    assert [g.is_eagle_group for g in patched_groups] == [False, True, True]

    # Behavioral regression: drive real KVCacheManager + Scheduler._mamba_block_aligned_split
    # with mamba_cache_mode="align" and retention_interval=0.
    # req1 and req2 share 22 blocks (28,160 tokens) of a 26-block prompt.
    # - Baseline: unflagged MLA reports junction=22*1280, so req2 checkpoints Mamba
    #   at block 21 (22*1280), past Full's eagle-dropped lookup cap (21*1280) -> req3 hits 0.
    # - Patched: MLA & Full both drop 1 eagle block -> junction=21*1280, req2 checkpoints
    #   Mamba at block 20 (21*1280) -> req3 hits 21 blocks (26,880 tokens).
    block_size = 1280
    hasher = get_request_block_hasher(block_size, sha256)
    shared_prefix = list(range(1, 22 * block_size + 1))

    def _make_req(req_id: str, suffix_start: int) -> Request:
        tokens = shared_prefix + list(
            range(suffix_start, suffix_start + 4 * block_size)
        )
        sp = SamplingParams(max_tokens=16)
        return Request(
            request_id=req_id,
            prompt_token_ids=tokens,
            sampling_params=sp,
            pooling_params=None,
            block_hasher=hasher,
        )

    def _prefill_and_free(mgr: KVCacheManager, stub: SimpleNamespace, req: Request):
        blocks, local_hit, junction = mgr.get_computed_blocks(req)
        req.shared_prefix_boundary = junction
        first = True
        while req.num_computed_tokens < req.num_tokens:
            new_local = local_hit if first else 0
            start = req.num_computed_tokens + new_local
            if start >= req.num_tokens:
                break
            num_new = Scheduler._mamba_block_aligned_split(
                stub, req, req.num_tokens - start, new_local, 0
            )
            assert num_new > 0
            assert (
                mgr.allocate_slots(
                    req,
                    num_new,
                    num_new_computed_tokens=new_local,
                    new_computed_blocks=blocks if first else None,
                    has_scheduled_reqs=False,
                )
                is not None
            )
            req.num_computed_tokens = start + num_new
            _, retained = mgr.take_kv_cache_block_copies()
            if retained:
                mgr.block_pool.free_blocks(retained)
            mgr.new_step_starts()
            first = False
        mgr.free(req)
        return local_hit, junction

    def _shared_prefix_hit_tokens(groups):
        kv_cfg = KVCacheConfig(
            num_blocks=200,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
            prefix_cache_retention_interval=0,
        )
        mgr = KVCacheManager(
            kv_cache_config=kv_cfg,
            max_model_len=131072,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            max_in_flight_tokens=16384,
            enable_caching=True,
            use_eagle=True,
        )
        stub = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=block_size),
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
            max_num_scheduled_tokens=1 << 20,
            use_eagle=True,
            use_eagle_block_drop=True,
            hash_block_size=block_size,
            mamba_has_prefill_checkpoint_blocks=False,
            mamba_partial_cache_hit=False,
            mamba_shared_prefix_checkpoint=False,
        )

        _prefill_and_free(mgr, stub, _make_req("req1", 100_000))
        hit2, junction2 = _prefill_and_free(mgr, stub, _make_req("req2", 200_000))
        _, hit3, _ = mgr.get_computed_blocks(_make_req("req3", 300_000))
        return hit2, junction2, hit3

    _, baseline_junction2, baseline_hit3 = _shared_prefix_hit_tokens(baseline_groups)
    _, patched_junction2, patched_hit3 = _shared_prefix_hit_tokens(patched_groups)
    assert baseline_junction2 == 22 * block_size
    assert baseline_hit3 == 0
    assert patched_junction2 == 21 * block_size
    assert patched_hit3 == 21 * block_size


def test_annotate_eagle_groups_unprefixed_and_looped_and_guards():
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    full = FullAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    mla = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    wrapped = ilu_planning.make_annotate_eagle_groups(community._annotate_eagle_groups)
    cfg = _eagle_vllm_config(drop=True)

    # 1. Unprefixed trailing drafter layer sharing index 61 across two caches.
    unprefixed_spec = {
        "model.layers.60.self_attn.attn": full,
        "model.layers.61.self_attn.indexer": mla,
        "model.layers.61.self_attn.attn": full,
    }
    unprefixed_groups = [
        KVCacheGroupSpec(["model.layers.60.self_attn.attn"], full),
        KVCacheGroupSpec(["model.layers.61.self_attn.indexer"], mla),
        KVCacheGroupSpec(["model.layers.61.self_attn.attn"], full),
    ]
    wrapped(cfg, unprefixed_spec, unprefixed_groups, use_trailing_layer_fallback=True)
    assert [g.is_eagle_group for g in unprefixed_groups] == [False, True, True]

    # 2. Looped model where target layer 78 collides with MTP physical index 78:
    # explicit .mtp_block. marker prevents flagging the target group.
    looped_spec = {
        "model.layers.78.self_attn.indexer": mla,
        "model.layers.78.self_attn.attn": full,
        "model.mtp_block.78.self_attn.attn": full,
    }
    looped_groups = [
        KVCacheGroupSpec(["model.layers.78.self_attn.indexer"], mla),
        KVCacheGroupSpec(["model.layers.78.self_attn.attn"], full),
        KVCacheGroupSpec(["model.mtp_block.78.self_attn.attn"], full),
    ]
    wrapped(cfg, looped_spec, looped_groups, use_trailing_layer_fallback=True)
    assert [g.is_eagle_group for g in looped_groups] == [False, False, True]

    # 3. Guards: fallback=False or use_eagle_block_drop=False must leave groups untouched.
    _, g_no_fb = _make_qwen4_like_specs_and_groups()
    spec_no_fb, _ = _make_qwen4_like_specs_and_groups()
    wrapped(cfg, spec_no_fb, g_no_fb, use_trailing_layer_fallback=False)
    assert [g.is_eagle_group for g in g_no_fb] == [False, False, False]

    spec_no_drop, g_no_drop = _make_qwen4_like_specs_and_groups()
    wrapped(
        _eagle_vllm_config(drop=False),
        spec_no_drop,
        g_no_drop,
        use_trailing_layer_fallback=True,
    )
    assert [g.is_eagle_group for g in g_no_drop] == [False, False, False]


def test_generate_scheduler_kv_cache_config_merges_pp_eagle_flags():
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    # PP rank 0 owns no layers in group 1 so projection cleared is_eagle_group.
    rank0 = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.0.attn"], spec, is_eagle_group=False),
            KVCacheGroupSpec([], spec, is_eagle_group=False),
        ],
    )
    rank1 = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["model.layers.1.attn"], spec, is_eagle_group=False),
            KVCacheGroupSpec(["mtp.layers.2.attn"], spec, is_eagle_group=True),
        ],
    )
    scheduler_fn = ilu_planning.make_generate_scheduler_kv_cache_config(
        community.generate_scheduler_kv_cache_config
    )
    sched_cfg = scheduler_fn([rank0, rank1])
    assert [g.is_eagle_group for g in sched_cfg.kv_cache_groups] == [False, True]
