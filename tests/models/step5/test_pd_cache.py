# SPDX-License-Identifier: Apache-2.0
"""Native CPU block-pool tests for replay admission, publication and release."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import vllm.v1.core.kv_cache_utils as planning
from vllm.config import CacheConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVQuantMode,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request, RequestStatus

from vllm_iluvatar.ilu_patch.general_patches import patch_kv_cache_policy
from vllm_iluvatar.models.step5.ilu_pd.cache import (
    IluReplayPhase,
    IluStep5ConsumerCacheManager,
    IluStep5ProducerCacheManager,
)
from vllm_iluvatar.models.step5.ilu_pd.configuration import initialize_config
from vllm_iluvatar.models.step5.ilu_pd.connector import IluStep5ConsumerNixlScheduler
from vllm_iluvatar.models.step5.ilu_pd.geometry import (
    normalize_specs,
    plan_cache_configs,
)
from vllm_iluvatar.models.step5.ilu_pd.policy import (
    ALIGNMENT,
    EXTRA_RETAINED,
    PRODUCER_REPLAY,
    PRODUCER_RETAINED,
    WINDOW,
    replay_plan,
)
from vllm_iluvatar.models.step5.ilu_pd.scheduler import IluStep5ConsumerScheduler
from vllm_iluvatar.v1.core.kv_cache_utils import make_get_kv_cache_configs


@pytest.fixture(scope="module", autouse=True)
def plugin_cache_policies():
    patch_kv_cache_policy.register()


def specs(heads=1):
    return {
        "full": FullAttentionSpec(
            block_size=16,
            num_kv_heads=heads,
            head_size=192,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        ),
        "swa": SlidingWindowSpec(
            block_size=16,
            num_kv_heads=heads,
            head_size=192,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            sliding_window=512,
        ),
        "ring": CircularBufferSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=512,
            head_size_v=0,
            dtype=torch.bfloat16,
        ),
        "summary": MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.uint8,
            tokens_per_state=8,
            alignment=512,
        ),
    }


def make_request(rid="request", tokens=10000, offset=0):
    init_none_hash(sha256)
    return Request(
        request_id=rid,
        prompt_token_ids=list(range(offset, offset + tokens)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def make_manager(retention=0):
    normalized = normalize_specs(specs())
    groups = [KVCacheGroupSpec([name], spec) for name, spec in normalized.items()]
    groups.append(KVCacheGroupSpec(["draft"], normalized["swa"], is_eagle_group=True))
    config = KVCacheConfig(
        num_blocks=4096,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention,
    )
    return IluStep5ConsumerCacheManager(
        config,
        max_model_len=16384,
        scheduler_block_size=ALIGNMENT,
        hash_block_size=16,
        max_in_flight_tokens=2048,
        use_eagle=True,
        num_prefill_lookahead=3,
    )


def begin_receive(manager, request):
    assert (
        manager.allocate_slots(
            request,
            num_new_tokens=0,
            num_external_computed_tokens=request.num_prompt_tokens,
            delay_cache_blocks=True,
        )
        is not None
    )
    manager.coordinator.begin_receive(
        request.request_id, replay_plan(request.num_prompt_tokens, 0)
    )
    request.num_computed_tokens = request.num_prompt_tokens


def scheduler_shell(manager, request):
    scheduler = IluStep5ConsumerScheduler.__new__(IluStep5ConsumerScheduler)
    scheduler.kv_cache_manager = manager
    scheduler.requests = {request.request_id: request}
    scheduler.defer_block_free = False
    scheduler._consuming_output = True
    scheduler.finished_recving_kv_req_ids = {request.request_id}
    scheduler.failed_recving_kv_req_ids = set()
    return scheduler


def complete_replay(manager, request):
    coordinator = manager.coordinator
    coordinator.receive_completed(request)
    assert (
        manager.allocate_slots(
            request,
            num_new_tokens=request.num_prompt_tokens - request.num_computed_tokens,
        )
        is not None
    )
    request.num_computed_tokens = request.num_prompt_tokens
    request.num_in_flight_tokens = 0


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_wire_geometry_preserves_payload_and_source_history(heads):
    normalized = normalize_specs(specs(heads))
    assert [s.block_size for s in normalized.values()] == [16, 16, 24, 768]
    assert all(s.page_size_bytes == 24576 for s in normalized.values())
    assert normalized["swa"].extra_retained_tokens == EXTRA_RETAINED
    assert specs(heads)["swa"].extra_retained_tokens == 0


def test_native_planning_keeps_common_wire_pages_and_swa_history_across_pp_workers():
    engine = config("kv_producer")
    engine.speculative_config = None
    engine.num_prefill_lookahead_tokens = 0
    engine.max_in_flight_tokens = 2048
    engine.model_config.hf_config = engine.model_config.hf_text_config
    engine.model_config.max_model_len = 16384
    engine.model_config.original_max_model_len = 16384
    engine.parallel_config.tensor_parallel_size = 1
    engine.parallel_config.pipeline_parallel_size = 2
    engine.cache_config = CacheConfig(
        block_size=16,
        cache_dtype="fp8",
        prefix_cache_retention_interval=None,
        num_gpu_blocks_override=4096,
    )
    engine.cache_config.kv_cache_layout = "LBHNC"
    engine.device_config = SimpleNamespace(device_type="cpu")
    engine.attention_config = SimpleNamespace(hisparse_config=None)
    workers = [
        {"stage0." + name: spec for name, spec in specs(4).items()},
        {"stage1." + name: spec for name, spec in specs(4).items()},
    ]
    configs = make_get_kv_cache_configs(planning.get_kv_cache_configs)(
        engine, workers, [2**30, 2**31]
    )
    assert len(configs) == 2
    assert configs[0].num_blocks == configs[1].num_blocks
    for cache in configs:
        assert all(
            group.kv_cache_spec.page_size_bytes == 24576
            for group in cache.kv_cache_groups
        )
        swa = [
            g.kv_cache_spec
            for g in cache.kv_cache_groups
            if isinstance(g.kv_cache_spec, SlidingWindowSpec)
        ]
        assert swa and all(s.extra_retained_tokens == PRODUCER_RETAINED for s in swa)


def test_planning_rejects_a_dependency_that_drops_required_history():
    def incompatible_planner(config, workers, memory):
        swa = replace(workers[0]["swa"], extra_retained_tokens=0)
        return [KVCacheConfig(10, [], [KVCacheGroupSpec(["swa"], swa)])]

    with pytest.raises(RuntimeError, match="retention"):
        plan_cache_configs(None, [specs()], [2**30], incompatible_planner)


def test_unqualified_mla_swa_subclass_is_not_treated_as_a_summary():
    spec = SlidingWindowMLASpec(
        block_size=16,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.uint8,
        tokens_per_state=8,
        sliding_window=512,
    )
    with pytest.raises(ValueError, match="unsupported Step5 cache spec"):
        normalize_specs({"unknown": spec})


def test_receive_and_inflight_replay_are_invisible_to_prefix_lookup():
    manager, request = make_manager(), make_request()
    begin_receive(manager, request)
    coordinator = manager.coordinator
    manager.cache_blocks(request, request.num_tokens)
    assert manager.get_computed_blocks(make_request("probe"))[1] == 0
    assert not coordinator.can_publish(request)
    with pytest.raises(RuntimeError, match="unfinished"):
        coordinator.publish_replay(request)
    complete_replay(manager, request)
    request.num_in_flight_tokens = 16
    assert not coordinator.can_publish(request)
    request.num_in_flight_tokens = 0
    coordinator.publish_replay(request)
    assert not coordinator.pending_replays
    manager.free(request)
    assert manager.get_computed_blocks(make_request("probe"))[1] > 0


def test_publication_excludes_an_inflight_suffix(monkeypatch):
    from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator

    manager, request = make_manager(), make_request()
    begin_receive(manager, request)
    complete_replay(manager, request)
    completed = request.num_computed_tokens
    request.append_output_token_ids([1] * 16)
    request.num_computed_tokens += 16
    request.num_in_flight_tokens = 16
    published = []
    monkeypatch.setattr(
        HybridKVCacheCoordinator,
        "cache_blocks",
        lambda self, req, count: published.append(count),
    )
    manager.coordinator.publish_replay(request)
    assert published == [completed]


@pytest.mark.parametrize(
    "status,published",
    [
        (RequestStatus.FINISHED_LENGTH_CAPPED, True),
        (RequestStatus.FINISHED_STOPPED, True),
        (RequestStatus.FINISHED_ABORTED, False),
        (RequestStatus.FINISHED_ERROR, False),
    ],
)
def test_one_token_finish_publishes_before_free_but_abort_does_not(status, published):
    manager, request = make_manager(), make_request()
    begin_receive(manager, request)
    complete_replay(manager, request)
    scheduler = scheduler_shell(manager, request)
    request.status = status
    scheduler._free_blocks(request)
    assert not scheduler.requests
    assert not manager.coordinator.pending_replays
    hit = manager.get_computed_blocks(make_request("probe"))[1]
    assert (hit > 0) == published


def test_failed_terminal_receive_discards_uncertified_groups_and_replays_locally():
    manager, request = make_manager(), make_request()
    free_before = manager.block_pool.get_num_free_blocks()
    begin_receive(manager, request)
    scheduler = scheduler_shell(manager, request)
    scheduler.failed_recving_kv_req_ids.add(request.request_id)
    scheduler._update_waiting_for_remote_kv(request)
    assert request.num_computed_tokens == 0
    assert not manager.coordinator.pending_replays
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert manager.get_computed_blocks(make_request("probe"))[1] == 0
    assert manager.allocate_slots(request, num_new_tokens=1024) is not None


def test_successful_receive_rewinds_once_without_publishing():
    manager, request = make_manager(), make_request()
    begin_receive(manager, request)
    scheduler = scheduler_shell(manager, request)
    scheduler._update_waiting_for_remote_kv(request)
    pending = manager.coordinator.pending_replays[request.request_id]
    assert pending.phase == IluReplayPhase.REPLAYING
    assert request.num_computed_tokens == pending.plan.resume
    assert not scheduler.finished_recving_kv_req_ids
    assert manager.get_computed_blocks(make_request("probe"))[1] == 0
    with pytest.raises(RuntimeError, match="already consumed"):
        manager.coordinator.receive_completed(request)


def test_zero_offset_replay_keeps_its_blocks_when_another_request_publishes():
    manager = make_manager()
    first = make_request("first", tokens=2048)
    second = make_request("second", tokens=2048)
    begin_receive(manager, first)
    begin_receive(manager, second)
    complete_replay(manager, first)
    manager.coordinator.publish_replay(first)
    manager.free(first)
    manager.coordinator.receive_completed(second)
    assert second.num_computed_tokens == 0
    probe = make_request("probe", tokens=2048)
    assert manager.get_computed_blocks(probe)[1] >= ALIGNMENT
    blocks, hit, _, _ = manager.get_computed_blocks_for_connector(second)
    assert hit == 0
    assert (
        manager.allocate_slots(
            second, num_new_tokens=second.num_prompt_tokens, new_computed_blocks=blocks
        )
        is not None
    )
    manager.free(second)
    assert (
        manager.get_computed_blocks(second)[1] == manager.get_computed_blocks(probe)[1]
    )


def test_connector_only_outputs_preserve_receive_phase_and_replay_plan(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    # Native async allocation promises all target prompt tokens before any
    # draft replay. Consuming a KV-only output must not certify that promise.
    manager, request = make_manager(), make_request()
    begin_receive(manager, request)
    scheduler = scheduler_shell(manager, request)
    monkeypatch.setattr(Scheduler, "update_from_output", lambda *args: None)
    coordinator = manager.coordinator
    plan = coordinator.pending_replays[request.request_id].plan
    for _ in range(3):
        scheduler.update_from_output(SimpleNamespace(num_scheduled_tokens={}), None)
        pending = coordinator.pending_replays[request.request_id]
        assert pending.phase == IluReplayPhase.RECEIVING and pending.plan == plan
        assert manager.get_computed_blocks(make_request("probe"))[1] == 0
    scheduler._update_waiting_for_remote_kv(request)
    assert request.num_computed_tokens == plan.resume
    assert (
        coordinator.pending_replays[request.request_id].phase
        == IluReplayPhase.REPLAYING
    )


def test_terminal_status_without_receive_never_publishes_draft_prefix():
    manager, request = make_manager(), make_request()
    begin_receive(manager, request)
    scheduler = scheduler_shell(manager, request)
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    scheduler._free_blocks(request)
    assert not manager.coordinator.pending_replays
    assert manager.get_computed_blocks(make_request("probe"))[1] == 0


def test_preemption_drops_barrier_and_deferred_free_retains_blocks_until_fence():
    manager, request = make_manager(), make_request()
    free_before = manager.block_pool.get_num_free_blocks()
    begin_receive(manager, request)
    blocks = manager.pop_blocks_for_free(request)
    assert not manager.coordinator.pending_replays
    assert manager.block_pool.get_num_free_blocks() < free_before
    assert all(block.ref_cnt > 0 for block in blocks if not block.is_null)
    manager.block_pool.free_blocks(reversed(blocks))
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert manager.get_computed_blocks(make_request("probe"))[1] == 0


def test_producer_lookup_keeps_source_replay_tail():
    manager = IluStep5ProducerCacheManager.__new__(IluStep5ProducerCacheManager)
    request = make_request()
    assert manager.get_max_cache_hit_length(request) == request.num_tokens - 1
    request.kv_transfer_params = {"do_remote_decode": True}
    assert (
        manager.get_max_cache_hit_length(request)
        == request.num_tokens - 1 - PRODUCER_REPLAY
    )


@pytest.mark.parametrize("extended_tokens", [11000, 16000])
def test_partial_hit_replay_reads_only_retained_swa_and_extends_certified_prefix(
    extended_tokens,
):
    manager, original = make_manager(), make_request()
    begin_receive(manager, original)
    complete_replay(manager, original)
    manager.coordinator.publish_replay(original)
    manager.free(original)

    request = make_request("extended", tokens=extended_tokens)
    blocks, hit, _ = manager.get_computed_blocks(request)
    assert hit > 0
    external = request.num_prompt_tokens - hit
    assert (
        manager.allocate_slots(
            request,
            num_new_tokens=0,
            new_computed_blocks=blocks,
            num_new_computed_tokens=hit,
            num_external_computed_tokens=external,
            delay_cache_blocks=True,
        )
        is not None
    )
    plan = replay_plan(request.num_prompt_tokens, hit)
    if external > EXTRA_RETAINED:
        assert plan.resume > hit
    else:
        assert plan.resume == hit
    manager.coordinator.begin_receive(request.request_id, plan)
    request.num_computed_tokens = request.num_prompt_tokens
    for single in manager.coordinator.single_type_managers:
        if isinstance(single.kv_cache_spec, SlidingWindowSpec):
            first = max(0, plan.resume - WINDOW) // single.block_size
            last = (plan.resume + single.block_size - 1) // single.block_size
            assert all(
                not block.is_null
                for block in single.req_to_blocks[request.request_id][first:last]
            )
    complete_replay(manager, request)
    manager.coordinator.publish_replay(request)
    manager.free(request)
    assert (
        manager.get_computed_blocks(make_request("probe", tokens=extended_tokens))[1]
        > hit
    )


def config(role="kv_consumer", *, use_v2_model_runner=True):
    return SimpleNamespace(
        use_v2_model_runner=use_v2_model_runner,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="step5",
                sliding_window=512,
                num_nextn_predict_layers=3,
            )
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OptNixlConnector",
            kv_role=role,
            kv_buffer_device="cuda",
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=False,
            disable_hybrid_kv_cache_manager=False,
            scheduler_cls=None,
        ),
        cache_config=SimpleNamespace(
            block_size=16,
            cache_dtype="fp8",
            enable_prefix_caching=True,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3, method="mtp"),
    )


def test_normal_configuration_selects_local_scheduler_without_feature_flags(
    monkeypatch,
):
    for key in list(__import__("os").environ):
        if key.startswith("VLLM_ILU_STEP5_PD_"):
            monkeypatch.delenv(key)
    consumer = config(use_v2_model_runner=True)
    initialize_config(consumer)
    assert consumer.scheduler_config.scheduler_cls.endswith("IluStep5ConsumerScheduler")
    producer = config("kv_producer", use_v2_model_runner=False)
    producer.speculative_config = None
    initialize_config(producer)
    assert producer.scheduler_config.scheduler_cls.endswith("IluStep5ProducerScheduler")


def test_consumer_rejects_v1_before_selecting_scheduler():
    consumer = config(use_v2_model_runner=False)
    with pytest.raises(ValueError, match="Step5 PD consumer requires Model Runner V2"):
        initialize_config(consumer)
    assert consumer.scheduler_config.scheduler_cls is None


def test_step5_planner_preserves_empty_pp_group_slots_and_ownership():
    from vllm_iluvatar.v1.core.kv_cache_utils import KV_CACHE_GROUP_PP_OWNERS_ATTR

    cfg = config("kv_producer")
    cfg.parallel_config.pipeline_parallel_size = 2
    cfg.parallel_config.tensor_parallel_size = 1

    def planner(_, normalized, memory):
        local_spec = normalized[1]["full"]
        return [
            SimpleNamespace(
                kv_cache_groups=[
                    KVCacheGroupSpec(layer_names=names, kv_cache_spec=local_spec)
                ]
            )
            for names in ([], ["full"])
        ]

    caches = make_get_kv_cache_configs(planner)(
        cfg, [{}, {"full": specs()["full"]}], [100, 100]
    )
    assert not caches[0].kv_cache_groups[0].layer_names
    assert all(
        getattr(cache, KV_CACHE_GROUP_PP_OWNERS_ATTR) == ((1,),) for cache in caches
    )


def test_independent_push_connector_keeps_its_native_scheduler():
    cfg = config(use_v2_model_runner=False)
    cfg.kv_transfer_config.kv_connector = "IluNixlPushConnector"
    initialize_config(cfg)
    assert cfg.scheduler_config.scheduler_cls is None


@pytest.mark.parametrize("child", ["IluNixlPushConnector", "OptNixlConnector"])
def test_multi_connector_only_rejects_nested_step5_opt_nixl(child):
    cfg = config()
    cfg.kv_transfer_config.kv_connector = "MultiConnector"
    cfg.kv_transfer_config.kv_connector_extra_config = {
        "connectors": [{"kv_connector": child, "kv_role": "kv_consumer"}]
    }
    if child == "OptNixlConnector":
        with pytest.raises(ValueError, match="direct NIXL"):
            initialize_config(cfg)
    else:
        initialize_config(cfg)
        assert cfg.scheduler_config.scheduler_cls is None


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("scheduler_config", "async_scheduling", True),
        ("scheduler_config", "scheduler_cls", "another.Scheduler"),
        ("cache_config", "cache_dtype", "auto"),
        ("cache_config", "enable_prefix_caching", False),
        ("speculative_config", "num_speculative_tokens", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
    ],
)
def test_unsupported_configuration_fails_before_worker_initialization(
    section, field, value
):
    engine = config()
    setattr(getattr(engine, section), field, value)
    with pytest.raises(ValueError):
        initialize_config(engine)


def test_other_models_and_non_pd_keep_the_native_scheduler():
    engine = config(use_v2_model_runner=False)
    engine.model_config.hf_text_config.model_type = "other"
    initialize_config(engine)
    assert engine.scheduler_config.scheduler_cls is None
    engine.model_config.hf_text_config.model_type = "step5"
    engine.kv_transfer_config = None
    initialize_config(engine)
    assert engine.scheduler_config.scheduler_cls is None


@pytest.mark.parametrize(
    "prompt,hit,expected",
    [
        (10080, 9984, (0, False)),
        (10000, 9216, (784, True)),
        (10080, 0, (10080, True)),
    ],
)
def test_local_tail_dispatch_uses_the_native_no_transfer_path(prompt, hit, expected):
    engine = IluStep5ConsumerNixlScheduler.__new__(IluStep5ConsumerNixlScheduler)
    engine.is_consumer = True
    engine._has_mamba = False
    engine.replay_coordinator = SimpleNamespace(
        has_pending_matching_prefix=lambda *args: False
    )
    request = SimpleNamespace(
        request_id="r",
        prompt_token_ids=list(range(prompt)),
        num_prompt_tokens=prompt,
        kv_transfer_params={"do_remote_prefill": True, "transfer_id": "transfer"},
    )
    assert engine.get_num_new_matched_tokens(request, hit) == expected


def consumer_connector(manager):
    engine = IluStep5ConsumerNixlScheduler.__new__(IluStep5ConsumerNixlScheduler)
    engine.is_consumer = True
    engine._has_mamba = False
    engine.bind_kv_cache_manager(manager)
    return engine


def test_same_prefix_waits_for_certified_replay_without_allocating_a_duplicate():
    manager, first = make_manager(), make_request("first")
    begin_receive(manager, first)
    coordinator = manager.coordinator
    plan = coordinator.pending_replays[first.request_id].plan
    coordinator.pending_replays[
        first.request_id
    ].prefix_key = coordinator.replay_prefix_key(first, plan)
    other = make_request("other")
    other.kv_transfer_params = {"do_remote_prefill": True, "transfer_id": "other"}
    engine = consumer_connector(manager)
    free = manager.block_pool.get_num_free_blocks()
    assert engine.get_num_new_matched_tokens(other, 0) == (None, False)
    assert manager.block_pool.get_num_free_blocks() == free
    complete_replay(manager, first)
    assert engine.get_num_new_matched_tokens(other, 0) == (None, False)
    coordinator.publish_replay(first)
    assert engine.get_num_new_matched_tokens(other, 0) == (
        other.num_prompt_tokens,
        True,
    )


def test_unrelated_prefixes_and_aborted_replays_do_not_hold_admission():
    manager, first = make_manager(), make_request("first")
    begin_receive(manager, first)
    coordinator = manager.coordinator
    plan = coordinator.pending_replays[first.request_id].plan
    coordinator.pending_replays[
        first.request_id
    ].prefix_key = coordinator.replay_prefix_key(first, plan)
    other = make_request("unrelated", offset=1)
    other.kv_transfer_params = {"do_remote_prefill": True, "transfer_id": "unrelated"}
    engine = consumer_connector(manager)
    assert engine.get_num_new_matched_tokens(other, 0) == (
        other.num_prompt_tokens,
        True,
    )
    manager.free(first)
    same = make_request("same")
    same.kv_transfer_params = {"do_remote_prefill": True, "transfer_id": "same"}
    assert engine.get_num_new_matched_tokens(same, 0) == (same.num_prompt_tokens, True)


@pytest.mark.parametrize("generated", [4096, 8192])
@pytest.mark.parametrize("retention", [0, None])
def test_long_decode_keeps_prompt_checkpoint_and_bounds_live_swa_pages(
    generated, retention
):
    manager, request = make_manager(retention), make_request(tokens=4096)
    begin_receive(manager, request)
    complete_replay(manager, request)
    coordinator = manager.coordinator
    coordinator.publish_replay(request)
    coordinator.requests = {request.request_id: request}
    request.status = RequestStatus.RUNNING
    peaks = []
    for _ in range(generated // 64):
        request.append_output_token_ids([1] * 64)
        assert (
            manager.allocate_slots(request, num_new_tokens=64, num_lookahead_tokens=3)
            is not None
        )
        request.num_computed_tokens += 64
        manager.cache_blocks(request, request.num_computed_tokens)
        for single in coordinator.single_type_managers:
            if isinstance(single.kv_cache_spec, SlidingWindowSpec):
                peaks.append(
                    sum(
                        not block.is_null
                        for block in single.req_to_blocks[request.request_id]
                    )
                )
    assert max(peaks) <= 80, (
        "Only one prompt checkpoint and the active rollback window should remain"
    )
    hit = manager.get_computed_blocks(make_request("reuse", tokens=4096))[1]
    assert hit > 0, "An 8K response must not discard the replayable prompt checkpoint"
    manager.free(request)
    assert (
        manager.block_pool.get_num_free_blocks()
        == manager.kv_cache_config.num_blocks - 1
    )


def test_real_seven_group_layout_keeps_checkpoint_after_chunked_replay_and_finish():
    normalized = normalize_specs(specs(heads=4))
    groups = [
        KVCacheGroupSpec(["swa" + str(i)], normalized["swa"], is_eagle_group=i == 3)
        for i in range(4)
    ]
    groups += [
        KVCacheGroupSpec([name], normalized[name])
        for name in ("full", "ring", "summary")
    ]
    cfg = KVCacheConfig(
        num_blocks=38762,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=CacheConfig().prefix_cache_retention_interval,
    )
    assert cfg.prefix_cache_retention_interval == 0, (
        "Exercise the real CLI default, not the dense dataclass default"
    )
    manager = IluStep5ConsumerCacheManager(
        cfg,
        max_model_len=270400,
        scheduler_block_size=ALIGNMENT,
        hash_block_size=16,
        max_in_flight_tokens=512,
        use_eagle=True,
        num_prefill_lookahead=3,
    )
    request = make_request(tokens=53277)
    begin_receive(manager, request)
    coordinator = manager.coordinator
    coordinator.requests = {request.request_id: request}
    request.status = RequestStatus.RUNNING
    coordinator.receive_completed(request)
    while request.num_computed_tokens < request.num_prompt_tokens:
        chunk = min(512, request.num_prompt_tokens - request.num_computed_tokens)
        assert (
            manager.allocate_slots(
                request, num_new_tokens=chunk, num_lookahead_tokens=3
            )
            is not None
        )
        request.num_computed_tokens += chunk
        request.num_in_flight_tokens = 0
    coordinator.publish_replay(request)
    for _ in range(1024):
        request.append_output_token_ids([1] * 4)
        assert (
            manager.allocate_slots(request, num_new_tokens=4, num_lookahead_tokens=3)
            is not None
        )
        request.num_computed_tokens += 4
        manager.cache_blocks(request, request.num_computed_tokens)
    _, hits = coordinator.find_longest_cache_hit_per_group(
        request.block_hashes, request.num_prompt_tokens - 1
    )
    assert all(hits[i] > 0 for i in range(5)), hits
    manager.free(request)
    assert manager.get_computed_blocks(make_request("reuse", tokens=53277))[1] > 0


def test_synchronized_warm_c64_cohort_fits_native_decode_pool():
    """Both D ranks may have32 sequences near the output limit at once."""
    normalized = normalize_specs(specs(heads=4))
    groups = [
        KVCacheGroupSpec(["swa" + str(i)], normalized["swa"], is_eagle_group=i == 3)
        for i in range(4)
    ]
    groups += [
        KVCacheGroupSpec([name], normalized[name])
        for name in ("full", "ring", "summary")
    ]
    cfg = KVCacheConfig(
        num_blocks=38762,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=CacheConfig().prefix_cache_retention_interval,
    )
    manager = IluStep5ConsumerCacheManager(
        cfg,
        max_model_len=270400,
        scheduler_block_size=ALIGNMENT,
        hash_block_size=16,
        max_in_flight_tokens=512,
        use_eagle=True,
        num_prefill_lookahead=3,
    )
    coordinator = manager.coordinator
    warm = make_request("warm", tokens=262155)
    coordinator.requests = {warm.request_id: warm}
    warm.status = RequestStatus.RUNNING
    begin_receive(manager, warm)
    coordinator.receive_completed(warm)
    while warm.num_computed_tokens < warm.num_prompt_tokens:
        chunk = min(512, warm.num_prompt_tokens - warm.num_computed_tokens)
        assert (
            manager.allocate_slots(warm, num_new_tokens=chunk, num_lookahead_tokens=3)
            is not None
        )
        warm.num_computed_tokens += chunk
    coordinator.publish_replay(warm)
    manager.free(warm)
    requests = []
    for index in range(32):
        request = make_request("warm-" + str(index), tokens=262155)
        request.sampling_params.max_tokens = 8192
        request.status = RequestStatus.RUNNING
        coordinator.requests[request.request_id] = request
        blocks, hit, _ = manager.get_computed_blocks(request)
        assert hit == 261888
        assert (
            manager.allocate_slots(
                request,
                num_new_tokens=request.num_prompt_tokens - hit,
                new_computed_blocks=blocks,
                num_new_computed_tokens=hit,
                num_lookahead_tokens=3,
            )
            is not None
        )
        request.num_computed_tokens = request.num_prompt_tokens
        manager.cache_blocks(request, request.num_computed_tokens)
        requests.append(request)
    minimum_free = manager.block_pool.get_num_free_blocks()
    for _ in range(2048):
        for request in requests:
            request.append_output_token_ids([1] * 4)
            assert (
                manager.allocate_slots(
                    request, num_new_tokens=4, num_lookahead_tokens=3
                )
                is not None
            )
            request.num_computed_tokens += 4
            manager.cache_blocks(request, request.num_computed_tokens)
        minimum_free = min(minimum_free, manager.block_pool.get_num_free_blocks())
    assert minimum_free >= 100
    for request in requests:
        manager.free(request)
    assert manager.block_pool.get_num_free_blocks() == cfg.num_blocks - 1
