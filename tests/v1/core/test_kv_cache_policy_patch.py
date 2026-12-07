# SPDX-License-Identifier: Apache-2.0
"""Real native constructors and planning with plugin-owned policy hooks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.v1.core.kv_cache_utils as planning
from vllm.config import CacheConfig, SchedulerConfig
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched import scheduler as native
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

from vllm_iluvatar.ilu_patch.general_patches import (
    patch_indexer_kv_layout,
    patch_indexer_prefix_cache,
    patch_kv_cache_policy,
    patch_kv_cache_utils,
)


@pytest.fixture(scope="module", autouse=True)
def plugin_cache_policies():
    # All entry points must arrange policy registration before they
    # capture/wrap the community constructors and planner.
    patch_indexer_kv_layout.register()
    patch_indexer_prefix_cache.register()
    patch_kv_cache_utils.register()


def scheduler_config():
    cache = CacheConfig(block_size=16, enable_prefix_caching=True)
    cache.num_gpu_blocks = 128
    return SimpleNamespace(
        scheduler_config=SchedulerConfig(max_model_len=1024, is_encoder_decoder=False),
        cache_config=cache,
        model_config=SimpleNamespace(
            uses_mrope=False,
            is_encoder_decoder=False,
            is_diffusion=False,
            supports_multimodal_inputs=False,
            max_model_len=1024,
            return_sampling_mask=False,
            hf_config=SimpleNamespace(model_type="other"),
        ),
        parallel_config=SimpleNamespace(
            data_parallel_index=0,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        observability_config=SimpleNamespace(
            per_request_spec_decode_metrics="none", kv_cache_metrics=False
        ),
        lora_config=None,
        kv_events_config=None,
        kv_transfer_config=SimpleNamespace(
            kv_load_failure_policy="recompute", is_kv_consumer=True
        ),
        ec_transfer_config=None,
        ec_manager_config=SimpleNamespace(get_encoder_cache_manager_obj=lambda: None),
        speculative_config=None,
        is_mm_encoder_only=False,
        num_speculative_tokens=0,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        max_in_flight_tokens=512,
        max_concurrent_batches=1,
        use_v2_model_runner=True,
        aux_output_config=SimpleNamespace(enabled=False),
    )


def test_instance_policy_builds_one_pool_and_binds_the_final_manager(monkeypatch):
    pools, coordinators = [], []
    original = BlockPool.__init__

    def track_pool(self, *args, **kwargs):
        pools.append(self)
        original(self, *args, **kwargs)

    def coordinator_factory(**kwargs):
        coordinator = native.KVCacheManager.coordinator_factory(**kwargs)
        coordinators.append(coordinator)
        return coordinator

    class PolicyManager(KVCacheManager):
        pass

    PolicyManager.coordinator_factory = staticmethod(coordinator_factory)

    class PolicyScheduler(native.Scheduler):
        kv_cache_manager_cls = PolicyManager

    monkeypatch.setattr(BlockPool, "__init__", track_pool)
    connector = Mock(requires_kv_delivery=False)
    monkeypatch.setattr(
        native.KVConnectorFactory, "create_connector", Mock(return_value=connector)
    )
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    cache = KVCacheConfig(128, [], [KVCacheGroupSpec(["layer"], spec)])
    ordinary = native.Scheduler(scheduler_config(), cache, None, 16)
    selected = PolicyScheduler(scheduler_config(), cache, None, 16)
    assert type(ordinary.kv_cache_manager) is KVCacheManager
    assert type(selected.kv_cache_manager) is PolicyManager
    assert len(coordinators) == 1
    assert selected.kv_cache_manager.coordinator is coordinators[0]
    for index, scheduler in enumerate((ordinary, selected)):
        manager = scheduler.kv_cache_manager
        assert manager.block_pool is manager.coordinator.block_pool is pools[index]
        assert connector.bind_kv_cache_manager.call_args_list[index].args == (manager,)
    assert len(pools) == 2 and pools[0] is not pools[1]


@pytest.mark.parametrize("requested,expected", [(0, 2), (3120, 3120)])
def test_prefill_lookahead_preserves_model_swa_retention(requested, expected):
    config = SimpleNamespace(
        num_prefill_lookahead_tokens=3,
        max_in_flight_tokens=1024,
        model_config=SimpleNamespace(max_model_len=8192, original_max_model_len=8192),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=CacheConfig(
            block_size=16,
            num_gpu_blocks_override=512,
            prefix_cache_retention_interval=None,
        ),
        device_config=SimpleNamespace(device_type="cpu"),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    spec = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=512,
        extra_retained_tokens=requested,
    )
    configs = planning.get_kv_cache_configs(config, [{"layer": spec}], [2**30])
    assert configs[0].kv_cache_groups[0].kv_cache_spec.extra_retained_tokens == expected
    assert spec.extra_retained_tokens == requested


def test_repeated_registration_preserves_composed_wrappers():
    constructor = native.Scheduler.__init__
    planner = planning.get_kv_cache_configs
    patch_kv_cache_policy.register()
    patch_indexer_kv_layout.register()
    patch_indexer_prefix_cache.register()
    patch_kv_cache_utils.register()
    assert native.Scheduler.__init__ is constructor
    assert planning.get_kv_cache_configs is planner
    assert getattr(constructor, "_ilu_indexer_prefix_hits", False)


@pytest.mark.parametrize("anchor", ["not in the body", "return"])
def test_source_drift_is_rejected_before_publishing_a_replacement(anchor):
    def changed(value):
        if value:
            return 1
        return 2

    with pytest.raises(RuntimeError, match="expression changed"):
        patch_kv_cache_policy._specialize(changed, anchor, "invalid")
