# SPDX-License-Identifier: Apache-2.0
"""Native CPU offload with GLM successor hashes and legacy V1 draft skips."""

from types import SimpleNamespace

import pytest
import vllm.envs as envs
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.kv_cache_interface import SlidingWindowSpec
from vllm.v1.kv_offload.base import OffloadingKVEventsConfig
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.outputs import KVConnectorOutput

from tests.ilu_patch.general_patches.test_glm_mtp_draft_kv import (
    make_worker,
    worker_packet,
)
from tests.ilu_patch.general_patches.test_glm_mtp_streaming import (
    add,
    complete,
    make_engine,
    params,
    raw,
)


def cpu_offload(core):
    sched = core.scheduler
    manager = CPUOffloadingManager(num_chunks=1024)
    group = SimpleNamespace(group_id=0, tokens_per_block=64)
    spec = SimpleNamespace(
        config=SimpleNamespace(groups=(group,)),
        tokens_per_block=(64,),
        tokens_per_hash=64,
        blocks_per_chunk=1,
        offload_prompt_only=True,
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False, self_describing_kv_events=False
        ),
        get_manager=lambda: manager,
    )
    connector = object.__new__(OffloadingConnector)
    connector.connector_scheduler = OffloadingConnectorScheduler(
        spec, core.vllm_config, sched.kv_cache_config
    )
    connector.connector_worker = None
    connector._bounding_group_ids = ()
    sched.connector = connector
    connector.bind_kv_cache_manager(sched.kv_cache_manager)
    if core.request_block_hasher is None:
        # EngineCore builds a hasher for a connector even without local caching.
        core.request_block_hasher = get_request_block_hasher(
            sched.hash_block_size, get_hash_fn_by_name("sha256")
        )
    return connector


def finished_transfers(step):
    worker = OffloadingWorkerMetadata()
    for job_id in step.kv_connector_metadata.store_jobs:
        worker.mark_completed(job_id)
    return KVConnectorOutput(kv_connector_worker_meta=worker)


@pytest.mark.parametrize("runner_v2", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("local_cache", [False, True])
def test_offload_cold_page_boundaries(
    monkeypatch, runner_v2, asynchronous, local_cache
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    core = make_engine(asynchronous, local_cache)
    sched = core.scheduler
    cpu_offload(core)
    for length in (1, 63, 64, 65, 127, 128, 129, 255, 256, 257):
        name = str(length)
        ids = [length] * length
        req = add(core, ids, params(1), name, resumable=False)
        pages = (length - 1) // 64
        assert len(req.block_hashes) == pages
        step = sched.schedule()
        assert step.num_scheduled_tokens == {name: length}
        stored = sum(
            len(job.src_spec.block_ids)
            for job in step.kv_connector_metadata.store_jobs.values()
            if job.req_id == name
        )
        # Native V2 writes known prompt pages on this step. V1 needs its
        # per-batch write confirmation before these pages can be offloaded.
        assert stored == (pages if runner_v2 else 0)
        complete(
            sched,
            step,
            [[600]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=finished_transfers(step),
        )
        cleanup = sched.schedule()
        complete(sched, cleanup, [], kv_connector_output=finished_transfers(cleanup))


@pytest.mark.parametrize("runner_v2", [False, True])
@pytest.mark.parametrize("tagged", [False, True])
def test_offload_warm_page_boundaries(monkeypatch, runner_v2, tagged):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    core = make_engine(False)
    sched = core.scheduler
    sched.kv_cache_config.kv_cache_groups[0].is_eagle_group = tagged
    connector = cpu_offload(core)
    ids = list(range(321))
    add(core, ids, params(2), "writer", resumable=False)
    for sampled in (550, 551):
        step = sched.schedule()
        complete(
            sched,
            step,
            [[sampled]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=finished_transfers(step),
        )

    for length in (63, 64, 65, 127, 128, 129, 255, 256, 257):
        req, _ = core.preprocess_add_request(raw(str(length), ids[:length], params(1)))
        connector.on_new_request(req)
        expected = max(0, (length - 1) // 64 - int(tagged)) * 64
        assert connector.get_num_new_matched_tokens(req, 0)[0] == expected
        bounded = connector.connector_scheduler.get_num_new_matched_tokens(req, 0, 64)
        assert bounded[0] == min(64, expected)
        if length > 64:
            assert connector.get_num_new_matched_tokens(req, 64)[0] == max(
                0, expected - 64
            )
        assert req.num_tokens == req.num_prompt_tokens == length
        assert len(req.block_hashes) == (length - 1) // 64


def test_aligned_external_lookup_keeps_native_sliding_window_boundary(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    core = make_engine(False)
    group = core.scheduler.kv_cache_config.kv_cache_groups[0]
    group.kv_cache_spec = SlidingWindowSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=group.kv_cache_spec.dtype,
        sliding_window=64,
    )
    connector = cpu_offload(core)
    native = connector.connector_scheduler
    ids = list(range(257))
    seed, _ = core.preprocess_add_request(raw("seed", ids, params(1)))
    connector.on_new_request(seed)
    state = native._req_status["seed"]
    state.update_offload_keys()
    stored = native.manager.prepare_store(
        state.group_states[0].offload_keys, state.req_context
    )
    native.manager.complete_store(stored.keys_to_store, state.req_context)

    def hit(length, cap=None):
        req, _ = core.preprocess_add_request(raw(str(length), ids[:length], params(1)))
        connector.on_new_request(req)
        return native.get_num_new_matched_tokens(req, 0, cap)[0]

    assert hit(256) == hit(255) == 192
    assert hit(256, 128) == hit(255, 128)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("tagged", [False, True])
def test_native_cpu_offload_only_stores_verified_draft_rows(
    monkeypatch, asynchronous, tagged
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    core = make_engine(asynchronous)
    sched = core.scheduler
    sched.kv_cache_config.kv_cache_groups[0].is_eagle_group = tagged
    connector = cpu_offload(core)
    runner = make_worker()
    long = add(core, [500] * 8189, params(2), "long", False)
    while long.num_computed_tokens < 8189:
        step = sched.schedule()
        complete(
            sched,
            step,
            [[501]] if long.num_computed_tokens >= 8189 else [[]],
            kv_connector_output=finished_transfers(step),
        )

    ids = list(range(257))
    short = add(core, ids.copy(), params(5), "writer", False)

    def external_hit(name, length=None):
        peer, _ = core.preprocess_add_request(raw(name, ids[:length], params(1)))
        connector.on_new_request(peer)
        return connector.get_num_new_matched_tokens(peer, 0)[0]

    def store_jobs(step):
        return [
            job
            for job in step.kv_connector_metadata.store_jobs.values()
            if job.req_id == "writer"
        ]

    step = sched.schedule()
    assert not store_jobs(step)
    packet = worker_packet(
        step,
        [[550] for _ in step.num_scheduled_tokens],
        long.num_computed_tokens,
        runner=runner,
    )
    assert not packet._ilu_draft_kv_written
    packet.kv_connector_output = finished_transfers(step)
    sched.update_from_output(step, packet)
    assert external_hit("after-skip") == 0

    replay = sched.schedule()
    assert short.num_computed_tokens - replay.num_scheduled_tokens["writer"] == 0
    assert not store_jobs(replay)
    packet = worker_packet(replay, [[551]], short.num_computed_tokens, runner=runner)
    assert packet._ilu_draft_kv_written
    packet.kv_connector_output = finished_transfers(replay)
    sched.update_from_output(replay, packet)
    step = sched.schedule()
    assert sum(len(job.src_spec.block_ids) for job in store_jobs(step)) == 4
    complete(sched, step, [[552]], kv_connector_output=finished_transfers(step))
    assert external_hit("after-verified-store") == (192 if tagged else 256)
    assert external_hit("exact-block", 64) == 0
    assert (
        external_hit("aligned-prefix", 256)
        == external_hit("unaligned-prefix", 255)
        == (128 if tagged else 192)
    )


def test_offload_uses_readmitted_streams_current_blocks(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    core = make_engine(False)
    sched = core.scheduler
    cpu_offload(core)
    add(core, list(range(130)), params(1), "writer")
    first = sched.schedule()
    previous_blocks = sched.kv_cache_manager.get_block_ids("writer")[0]
    complete(sched, first, [[550]], kv_connector_output=finished_transfers(first))
    add(
        core, list(range(300, 432)), params(4, skip_reading_prefix_cache=True), "writer"
    )
    replay = sched.schedule()
    current_blocks = sched.kv_cache_manager.get_block_ids("writer")[0]
    assert previous_blocks[0] != current_blocks[0]
    complete(sched, replay, [[551]], kv_connector_output=finished_transfers(replay))
    step = sched.schedule()
    jobs = step.kv_connector_metadata.store_jobs
    assert [
        list(j.src_spec.block_ids) for j in jobs.values() if j.req_id == "writer"
    ] == [list(current_blocks[:4])]


@pytest.mark.parametrize("runner_v2", [False, True])
@pytest.mark.parametrize("partial_tail", [False, True])
def test_offload_boundary_handoffs_use_valid_keys(monkeypatch, runner_v2, partial_tail):
    from dataclasses import replace
    from unittest.mock import Mock

    from vllm.v1.core.sched.output import KVConnectorBlockState

    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    core = make_engine(False)
    connector = cpu_offload(core).connector_scheduler
    # Observe precisely what the native aligned and partial-tail planner sees.
    connector.config = connector.config._replace(supports_partial_tail=partial_tail)
    connector._cow_source_groups = {0}
    planner = Mock(return_value={})
    connector._build_partial_tail_store_jobs = planner
    req = add(core, list(range(256 if runner_v2 else 513)), params(4), "writer", False)
    sched = core.scheduler
    step = sched.schedule()
    if runner_v2:
        assert len(req.block_hashes) == 3
    else:
        complete(sched, step, [[550]], kv_connector_output=finished_transfers(step))
        req._ilu_draft_kv_gap = (req.num_preemptions, 192)
    blocks = sched.kv_cache_manager.get_block_ids("writer")[0]
    handoffs = {
        "writer": [
            (0, blocks[0], 64),
            (0, blocks[2], 192),
            (0, blocks[3], 256),
            (0, blocks[4], 288),
        ]
    }
    state = KVConnectorBlockState(
        {"writer"}, sched.kv_cache_manager.get_block_ids, handoffs
    )
    view = replace(step, kv_connector_block_state=state)
    connector._build_partial_tail_store_jobs(view)
    assert planner.call_args.args[
        0
    ].kv_connector_block_state.boundary_state_offloads == {
        "writer": handoffs["writer"][:2]
    }
    assert view.kv_connector_block_state.boundary_state_offloads == handoffs


@pytest.mark.parametrize("asynchronous", [False, True])
def test_offload_does_not_store_other_inflight_chunks(monkeypatch, asynchronous):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", False)
    core = make_engine(asynchronous)
    sched = core.scheduler
    sched.max_num_scheduled_tokens = 128
    connector = cpu_offload(core)
    ids = list(range(513))
    req = add(core, ids, params(4), "writer", False)
    first, second = sched.schedule(), sched.schedule()
    assert req.num_in_flight_tokens == 256
    assert (
        not first.kv_connector_metadata.store_jobs
        and not second.kv_connector_metadata.store_jobs
    )
    complete(sched, first, [[]], kv_connector_output=finished_transfers(first))
    third = sched.schedule()
    jobs = list(third.kv_connector_metadata.store_jobs.values())
    assert len(jobs) == 1 and list(jobs[0].src_spec.block_ids) == list(
        sched.kv_cache_manager.get_block_ids("writer")[0][:2]
    )
    for st in (second, third):
        complete(
            sched,
            st,
            [[]],
            draft_kv_written=False,
            kv_connector_output=finished_transfers(st),
        )
    peer, _ = core.preprocess_add_request(raw("peer", ids.copy(), params(1)))
    connector.on_new_request(peer)
    assert connector.get_num_new_matched_tokens(peer, 0)[0] == 128


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("runner_v2", [False, True])
def test_readmitted_stream_fences_pending_store_before_source_reuse(
    monkeypatch, asynchronous, runner_v2
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    core = make_engine(asynchronous, num_gpu_blocks=8)
    sched = core.scheduler
    cpu_offload(core)
    add(core, list(range(130)), params(2), "writer")
    first = sched.schedule()
    complete(sched, first, [[550]], kv_connector_output=KVConnectorOutput())
    second = sched.schedule()
    jobs = {
        k: set(j.src_spec.block_ids)
        for step in (first, second)
        for k, j in step.kv_connector_metadata.store_jobs.items()
        if j.req_id == "writer"
    }
    assert jobs
    # This worker has accepted the store but has not finished copying.
    complete(sched, second, [[551]], kv_connector_output=KVConnectorOutput())
    add(core, [666], params(4, skip_reading_prefix_cache=True), "writer")
    add(core, [8123] * 193, params(2), "other", False)
    step = sched.schedule()
    reused = set(sched.kv_cache_manager.get_block_ids("other")[0])
    conflicting = {job for job, source in jobs.items() if source & reused}
    assert conflicting and conflicting <= step.kv_connector_metadata.jobs_to_flush


@pytest.mark.parametrize("runner_v2", [False, True])
def test_stream_offload_rekeys_replaced_page_successor(monkeypatch, runner_v2):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    core = make_engine(False)
    sched = core.scheduler
    connector = cpu_offload(core)
    ids = list(range(64))
    req = add(core, ids.copy(), params(1), "writer")
    step = sched.schedule()
    complete(sched, step, [[550]], kv_connector_output=finished_transfers(step))
    state = connector.connector_scheduler._req_status["writer"]
    state.update_offload_keys()
    (old_key,) = state.group_states[0].offload_keys
    add(core, [666], params(2), "writer")
    step = sched.schedule()
    (new_key,) = state.group_states[0].offload_keys
    assert old_key != new_key
    peer, _ = core.preprocess_add_request(raw("peer", ids + [666], params(1)))
    connector.on_new_request(peer)
    peer_state = connector.connector_scheduler._req_status["peer"]
    peer_state.update_offload_keys()
    assert peer_state.group_states[0].offload_keys == [new_key]
    assert req.block_hashes == peer.block_hashes
