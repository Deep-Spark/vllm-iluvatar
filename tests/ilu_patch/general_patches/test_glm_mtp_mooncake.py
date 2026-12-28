# SPDX-License-Identifier: Apache-2.0
"""IluMooncakeStoreConnector with GLM-5.3 MTP successor hashes and streaming readmission."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import vllm.envs as envs
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
    MultiKVConnectorWorkerMetadata,
)
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.kv_cache_interface import SlidingWindowSpec
from vllm.v1.outputs import KVConnectorOutput

from tests.distributed.kv_transfer.kv_connector.v1.test_mooncake_store_connector import (
    SharedDRAMCluster,
    _install_fake_mooncake,
)
from tests.ilu_patch.general_patches.test_glm_mtp_streaming import (
    add,
    complete,
    make_engine,
    params,
    raw,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake import (
    IluMooncakeStoreConnector,
)


def _attach_mooncake(
    core,
    monkeypatch: pytest.MonkeyPatch,
    cluster: SharedDRAMCluster,
    tmp_path,
    *,
    engine_id: str,
    save_decode_cache: bool = False,
    load_async: bool = False,
    multi_connector: bool = False,
):
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    sched = core.scheduler
    cfg = core.vllm_config
    cfg.model_config.model = "GLM-5.3-MTP-Test"
    cfg.model_config.dtype = torch.bfloat16
    cfg.model_config.use_mla = True
    cfg.parallel_config.world_size = 1
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.parallel_config.data_parallel_size = 1
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.cache_config.kv_cache_layout = "LBHNC"
    cfg.kv_events_config = None
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="IluMooncakeStoreConnector",
        kv_role="kv_both",
        engine_id=engine_id,
        kv_connector_extra_config={
            "protocol": "tcp",
            "mode": "standalone-store",
            "master_server_address": "127.0.0.1:50051",
            "metadata_server": "http://127.0.0.1:8080/metadata",
            "local_hostname": "127.0.0.1",
            "global_segment_size": 0,
            "local_buffer_size": 0,
            "load_async": load_async,
            "lookup_async": False,
            "save_decode_cache": save_decode_cache,
        },
    )

    kv_cfg = sched.kv_cache_config
    num_blocks = kv_cfg.num_blocks
    block_size = kv_cfg.kv_cache_groups[0].kv_cache_spec.block_size
    kv_caches = {
        "layer": torch.zeros((num_blocks, block_size, 128), dtype=torch.bfloat16)
    }

    worker = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    worker.register_kv_caches(kv_caches)
    mc_sched = IluMooncakeStoreConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)

    if multi_connector:
        sibling = MagicMock(spec=KVConnectorBase_V1)
        sibling.get_num_new_matched_tokens.return_value = (0, False)
        sibling.build_connector_meta.return_value = SimpleNamespace()
        sibling.request_finished.return_value = (False, None)
        sibling.has_pending_push_work.return_value = False
        connector = object.__new__(MultiConnector)
        connector._connectors = [sibling, mc_sched]
        connector._vllm_config = cfg
        connector._kv_cache_config = kv_cfg
        connector._all_support_hma = True
        connector._requests_to_connector = {}
        connector._extra_async_saves = {}
    else:
        connector = mc_sched

    sched.connector = connector
    connector.bind_kv_cache_manager(sched.kv_cache_manager)
    if core.request_block_hasher is None:
        core.request_block_hasher = get_request_block_hasher(
            sched.hash_block_size, get_hash_fn_by_name("sha256")
        )
    return connector, mc_sched, worker, kv_caches


def _extract_mc_meta(step):
    meta = step.kv_connector_metadata
    if isinstance(meta, MultiKVConnectorMetadata):
        return meta.metadata[-1]
    return meta


def _run_worker_step(
    worker: IluMooncakeStoreConnector, step, *, join_save: bool = True
):
    mc_meta = _extract_mc_meta(step)
    worker.bind_connector_metadata(mc_meta)
    worker.handle_preemptions(mc_meta)
    worker.start_load_kv(None)  # type: ignore[arg-type]
    worker.wait_for_save()
    if join_save and worker.connector_worker and worker.connector_worker.kv_send_thread:
        worker.connector_worker.kv_send_thread.request_queue.join()
    worker_meta = worker.build_connector_worker_meta()
    worker.get_finished(set(step.finished_req_ids))
    worker.clear_connector_metadata()
    if worker_meta is None:
        return KVConnectorOutput()
    if isinstance(step.kv_connector_metadata, MultiKVConnectorMetadata):
        worker_meta = MultiKVConnectorWorkerMetadata(metadata=[None, worker_meta])
    return KVConnectorOutput(kv_connector_worker_meta=worker_meta)


@pytest.mark.parametrize("runner_v2", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("local_cache", [False, True])
def test_mooncake_glm_mtp_cold_page_boundaries(
    monkeypatch, tmp_path, runner_v2, asynchronous, local_cache
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    cluster = SharedDRAMCluster()
    core = make_engine(asynchronous, local_cache)
    sched = core.scheduler
    _, mc_sched, worker, kv_caches = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id=f"cold-{runner_v2}-{asynchronous}-{local_cache}",
    )
    try:
        for length in (1, 63, 64, 65, 127, 128, 129, 255, 256, 257):
            name = f"len-{length}"
            ids = [length] * length
            req = add(core, ids, params(1), name, resumable=False)
            pages = (length - 1) // 64
            assert len(req.block_hashes) == pages

            step = sched.schedule()
            assert step.num_scheduled_tokens == {name: length}
            for bid in sched.kv_cache_manager.get_block_ids(name)[0]:
                kv_caches["layer"][bid].fill_(float(length))

            before_keys = len(cluster.objects)
            conn_out = _run_worker_step(worker, step)
            assert len(cluster.objects) - before_keys == pages

            complete(
                sched,
                step,
                [[600]],
                draft_kv_written=None if runner_v2 else True,
                kv_connector_output=conn_out,
            )
            cleanup = sched.schedule()
            cleanup_out = _run_worker_step(worker, cleanup)
            complete(sched, cleanup, [], kv_connector_output=cleanup_out)
            assert not mc_sched.has_pending_push_work()
    finally:
        mc_sched.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("runner_v2", [False, True])
@pytest.mark.parametrize("eagle_drop", [False, True])
def test_mooncake_glm_mtp_aligned_prompt_saves_tail_after_first_decode(
    monkeypatch, tmp_path, runner_v2, eagle_drop
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    cluster = SharedDRAMCluster()
    core = make_engine(False)
    core.vllm_config.speculative_config.use_eagle_block_drop.return_value = eagle_drop
    sched = core.scheduler
    _, mc_sched, worker, _ = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id=f"aligned-tail-{runner_v2}-{eagle_drop}",
        save_decode_cache=False,
    )
    try:
        ids = list(range(128))
        req = add(core, ids.copy(), params(2), "aligned", resumable=False)
        assert len(req.block_hashes) == 1

        # Step 1 (prefill 128): only block 0 [0, 64) has a successor key.
        step1 = sched.schedule()
        out1 = _run_worker_step(worker, step1)
        assert len(cluster.objects) == 1
        assert (
            mc_sched.connector_scheduler._request_trackers["aligned"].num_saved_tokens
            == 64
        )
        complete(
            sched,
            step1,
            [[550]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=out1,
        )
        assert len(req.block_hashes) == 2

        # Step 2 (decode 1, save_decode_cache=False): block 1 [64, 128) is now keyed by 550.
        step2 = sched.schedule()
        out2 = _run_worker_step(worker, step2)
        assert len(cluster.objects) == 2
        assert (
            mc_sched.connector_scheduler._request_trackers["aligned"].num_saved_tokens
            == 128
        )
        complete(
            sched,
            step2,
            [[551]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=out2,
        )

        # Peer with matching successor 550 hits both pages; peer with 999 hits only page 0.
        peer_same, _ = core.preprocess_add_request(
            raw("peer-same", ids + [550], params(1))
        )
        peer_diff, _ = core.preprocess_add_request(
            raw("peer-diff", ids + [999], params(1))
        )
        drop = 64 if eagle_drop else 0
        assert mc_sched.get_num_new_matched_tokens(peer_same, 0) == (128 - drop, False)
        assert mc_sched.get_num_new_matched_tokens(peer_diff, 0) == (64 - drop, False)
    finally:
        mc_sched.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("runner_v2", [False, True])
@pytest.mark.parametrize("eagle_drop", [False, True])
def test_mooncake_glm_mtp_warm_page_boundaries(
    monkeypatch, tmp_path, runner_v2, eagle_drop
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    cluster = SharedDRAMCluster()
    core = make_engine(False)
    core.vllm_config.speculative_config.use_eagle_block_drop.return_value = eagle_drop
    sched = core.scheduler
    sched.kv_cache_config.kv_cache_groups[0].is_eagle_group = eagle_drop
    _, mc_sched, worker, _ = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id=f"warm-{runner_v2}-{eagle_drop}",
    )
    try:
        ids = list(range(321))
        add(core, ids, params(2), "writer", resumable=False)
        for sampled in (550, 551):
            step = sched.schedule()
            conn_out = _run_worker_step(worker, step)
            complete(
                sched,
                step,
                [[sampled]],
                draft_kv_written=None if runner_v2 else True,
                kv_connector_output=conn_out,
            )
        assert len(cluster.objects) == 5

        for length in (63, 64, 65, 127, 128, 129, 255, 256, 257):
            req, _ = core.preprocess_add_request(
                raw(f"peer-{length}", ids[:length], params(1))
            )
            expected = max(0, (length - 1) // 64 - int(eagle_drop)) * 64
            assert mc_sched.get_num_new_matched_tokens(req, 0) == (expected, False)
            if not eagle_drop:
                assert mc_sched.connector_scheduler.get_num_new_matched_tokens(
                    req, 0, max_num_new_tokens=64
                ) == (min(64, expected), False)
            if length > 64:
                assert mc_sched.get_num_new_matched_tokens(req, 64) == (
                    max(0, expected - 64),
                    False,
                )
            assert req.num_tokens == req.num_prompt_tokens == length
            assert len(req.block_hashes) == (length - 1) // 64
    finally:
        mc_sched.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("eagle_drop", [False, True])
def test_mooncake_glm_mtp_aligned_lookup_sliding_window(
    monkeypatch, tmp_path, eagle_drop
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    cluster = SharedDRAMCluster()
    core = make_engine(False)
    core.vllm_config.speculative_config.use_eagle_block_drop.return_value = eagle_drop
    group = core.scheduler.kv_cache_config.kv_cache_groups[0]
    group.kv_cache_spec = SlidingWindowSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=group.kv_cache_spec.dtype,
        sliding_window=64,
    )
    _, mc_sched, worker, _ = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id=f"swa-aligned-{eagle_drop}",
    )
    try:
        ids = list(range(257))
        add(core, ids, params(1), "seed", resumable=False)
        step = core.scheduler.schedule()
        conn_out = _run_worker_step(worker, step)
        complete(core.scheduler, step, [[550]], kv_connector_output=conn_out)
        assert len(cluster.objects) == 4

        def hit(length: int) -> int:
            req, _ = core.preprocess_add_request(
                raw(f"swa-{length}", ids[:length], params(1))
            )
            matched, _ = mc_sched.get_num_new_matched_tokens(req, 0)
            assert matched is not None
            return matched

        expected = 128 if eagle_drop else 192
        assert hit(256) == hit(255) == expected
        assert hit(64) == 0
    finally:
        mc_sched.shutdown()
        worker.shutdown()


def test_mooncake_glm_mtp_boundary_handoffs_filtered_by_keyed_frontier(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    cluster = SharedDRAMCluster()
    core = make_engine(False)
    sched = core.scheduler
    _, mc_sched, worker, _ = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id="boundary-filter",
    )
    try:
        req = add(core, list(range(256)), params(4), "writer", resumable=False)
        assert len(req.block_hashes) == 3  # 192 keyed tokens
        step = sched.schedule()
        mc = mc_sched.connector_scheduler
        assert mc is not None
        mc._boundary_state_group_ids = frozenset({0})

        blocks = sched.kv_cache_manager.get_block_ids("writer")[0]
        # Registering a partial tail beyond keyed frontier (256 > 192) is rejected.
        assert not mc.register_finished_partial_tail(
            req, (blocks,), [(0, blocks[3], 256)]
        )
        assert "writer" not in mc._finished_partial_tail_metas

        # Boundary state offloads filter out entries past keyed frontier (192).
        meta = _extract_mc_meta(step)
        meta.requests.clear()
        mc._handle_boundary_state_offloads(
            {
                "writer": [
                    (0, blocks[0], 64),
                    (0, blocks[2], 192),
                    (0, blocks[3], 256),
                ]
            },
            meta,
        )
        assert len(meta.requests) == 1
        assert meta.requests[0].boundary_state_offloads == [
            (0, blocks[0], 64),
            (0, blocks[2], 192),
        ]
    finally:
        mc_sched.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("runner_v2", [False, True])
@pytest.mark.parametrize("multi_connector", [False, True])
def test_mooncake_glm_mtp_streaming_rekeys_replaced_successor(
    monkeypatch, tmp_path, runner_v2, multi_connector
):
    """Streaming Turn 2 replaces the right neighbour of page 0 and re-saves under the new key."""
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    cluster = SharedDRAMCluster()
    core = make_engine(False)
    core.vllm_config.speculative_config.use_eagle_block_drop.return_value = False
    sched = core.scheduler
    _, mc_sched, worker, _ = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id=f"stream-rekey-{runner_v2}-{multi_connector}",
        multi_connector=multi_connector,
    )
    try:
        # Turn 1: aligned 64-token prompt samples uncomputed token 550 -> block 0
        # gets successor key h0(550).
        ids = list(range(64))
        req = add(core, ids.copy(), params(1), "writer")
        assert len(req.block_hashes) == 0
        step1 = sched.schedule()
        out1 = _run_worker_step(worker, step1)
        complete(
            sched,
            step1,
            [[550]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=out1,
        )
        assert len(req.block_hashes) == 1
        old_hash = req.block_hashes[0]

        # Turn 2 appends [666], replacing uncomputed 550 -> 666 at position 64.
        add(core, [666], params(2), "writer")
        assert len(req.block_hashes) == 1
        assert req.block_hashes[0] != old_hash
        step2 = sched.schedule()
        mc_meta2 = _extract_mc_meta(step2)
        assert "writer" in mc_meta2.preempted_req_ids
        out2 = _run_worker_step(worker, step2)
        complete(
            sched,
            step2,
            [[777]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=out2,
        )
        assert len(cluster.objects) == 1

        peer_new, _ = core.preprocess_add_request(
            raw("peer-new", ids + [666], params(1))
        )
        peer_old, _ = core.preprocess_add_request(
            raw("peer-old", ids + [550], params(1))
        )
        assert mc_sched.get_num_new_matched_tokens(peer_new, 0) == (64, False)
        assert mc_sched.get_num_new_matched_tokens(peer_old, 0) == (0, False)
    finally:
        mc_sched.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("runner_v2", [False, True])
@pytest.mark.parametrize("multi_connector", [False, True])
def test_mooncake_glm_mtp_streaming_resets_saved_offset_and_uses_current_blocks(
    monkeypatch, tmp_path, runner_v2, multi_connector
):
    """Turn 2 readmission resets both scheduler num_saved_tokens and worker _saved_offset."""
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    cluster = SharedDRAMCluster()
    core = make_engine(False)
    core.vllm_config.speculative_config.use_eagle_block_drop.return_value = False
    sched = core.scheduler
    _, mc_sched, worker, kv_caches = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id=f"stream-reset-{runner_v2}-{multi_connector}",
        multi_connector=multi_connector,
    )
    try:
        # Turn 1: saves [0, 128) so scheduler num_saved_tokens == 128 and
        # worker _saved_offset["writer"] == 128.
        add(core, list(range(130)), params(1), "writer")
        step1 = sched.schedule()
        turn1_blocks = list(sched.kv_cache_manager.get_block_ids("writer")[0])
        for b in turn1_blocks:
            kv_caches["layer"][b].fill_(1.0)
        out1 = _run_worker_step(worker, step1)
        complete(
            sched,
            step1,
            [[550]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=out1,
        )
        assert len(cluster.objects) == 2
        send_thread = worker.connector_worker.kv_send_thread
        assert send_thread is not None
        assert send_thread._saved_offset.get("writer") == 128

        # Clear DRAM store so Turn 2 must save all 4 blocks [0, 256) again from
        # scratch; any stale num_saved_tokens or worker _saved_offset would skip [0, 128).
        cluster.objects.clear()

        add(
            core,
            list(range(300, 432)),
            params(2, skip_reading_prefix_cache=True),
            "writer",
        )
        step2 = sched.schedule()
        mc_meta2 = _extract_mc_meta(step2)
        assert "writer" in mc_meta2.preempted_req_ids
        turn2_blocks = list(sched.kv_cache_manager.get_block_ids("writer")[0])
        for b in turn2_blocks:
            kv_caches["layer"][b].fill_(2.0)
        out2 = _run_worker_step(worker, step2)
        complete(
            sched,
            step2,
            [[551]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=out2,
        )
        assert len(cluster.objects) == 4
        assert send_thread._saved_offset.get("writer") == 256
        # Verify stored bytes came from Turn 2's blocks (filled with 2.0, not 1.0).
        expected_blob = (
            torch.full((64, 128), 2.0, dtype=torch.bfloat16)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
        assert all(blob == expected_blob for blob in cluster.objects.values())
    finally:
        mc_sched.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("runner_v2", [False, True])
def test_mooncake_glm_mtp_streaming_pins_inflight_blocks_across_readmission(
    monkeypatch, tmp_path, asynchronous, runner_v2
):
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", runner_v2)
    cluster = SharedDRAMCluster()
    core = make_engine(asynchronous, num_gpu_blocks=10)
    sched = core.scheduler
    _, mc_sched, worker, _ = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id=f"stream-pin-{asynchronous}-{runner_v2}",
    )
    try:
        pool = sched.kv_cache_manager.block_pool
        assert mc_sched.connector_scheduler._gpu_block_pool is pool

        add(core, list(range(130)), params(2), "writer")
        first = sched.schedule()
        turn1_blocks = set(sched.kv_cache_manager.get_block_ids("writer")[0])
        assert mc_sched.has_pending_push_work()
        # Worker has NOT reported completion yet: source blocks stay pinned.
        complete(
            sched,
            first,
            [[550]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=KVConnectorOutput(),
        )
        second = sched.schedule()
        complete(
            sched,
            second,
            [[551]],
            draft_kv_written=None if runner_v2 else True,
            kv_connector_output=KVConnectorOutput(),
        )

        # Readmit Turn 2 and admit another request while Turn 1 save is in flight.
        add(core, [666], params(4, skip_reading_prefix_cache=True), "writer")
        add(core, [8123] * 193, params(2), "other", resumable=False)
        third = sched.schedule()

        # Turn 1 pinned blocks must NOT be reused by "other" or Turn 2 yet.
        assert all(pool.blocks[b].ref_cnt >= 1 for b in turn1_blocks)
        if "other" in third.num_scheduled_tokens:
            other_blocks = set(sched.kv_cache_manager.get_block_ids("other")[0])
            assert turn1_blocks.isdisjoint(other_blocks)
        if "writer" in third.num_scheduled_tokens:
            turn2_blocks = set(sched.kv_cache_manager.get_block_ids("writer")[0])
            assert turn1_blocks.isdisjoint(turn2_blocks)
        assert "writer" in _extract_mc_meta(third).preempted_req_ids

        # Now run worker for Turn 1 + Turn 2 steps and verify pins release cleanly.
        out1 = _run_worker_step(worker, first)
        out2 = _run_worker_step(worker, second)
        out3 = _run_worker_step(worker, third)
        mc_sched.update_connector_output(out1)
        mc_sched.update_connector_output(out2)
        mc_sched.update_connector_output(out3)
        assert not mc_sched.has_pending_push_work()
        assert all(pool.blocks[b].ref_cnt == 0 for b in turn1_blocks)
    finally:
        mc_sched.shutdown()
        worker.shutdown()


def test_mooncake_consumer_skips_decode_tracker_growth_when_not_putting(
    monkeypatch, tmp_path
):
    """kv_consumer with consumer_is_to_put=False and save_decode_cache=False skips decode updates."""
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    cluster = SharedDRAMCluster()
    core = make_engine(False)
    sched = core.scheduler
    _, mc_sched, worker, _ = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id="consumer-no-put",
        save_decode_cache=False,
    )
    try:
        mc = mc_sched.connector_scheduler
        assert mc is not None
        mc.kv_role = "kv_consumer"
        mc.consumer_is_to_put = False

        add(core, list(range(128)), params(4), "req-consumer", resumable=False)
        step1 = sched.schedule()
        complete(sched, step1, [[550]])
        tracker = mc._request_trackers["req-consumer"]
        assert tracker.num_saved_tokens == 0
        initial_len = tracker.token_len
        initial_blocks = [list(g) for g in tracker.allocated_block_ids]

        step2 = sched.schedule()
        assert not _extract_mc_meta(step2).requests
        assert tracker.token_len == initial_len
        assert [list(g) for g in tracker.allocated_block_ids] == initial_blocks
        complete(sched, step2, [[551]])
    finally:
        mc_sched.shutdown()
        worker.shutdown()


def test_mooncake_glm_mtp_streaming_overlapping_async_saves_release_pins_and_store_turn2(
    monkeypatch, tmp_path
):
    """Turn 2 readmission while Turn 1 save is still queued releases Turn 1 pins and saves Turn 2."""
    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    cluster = SharedDRAMCluster()
    core = make_engine(False, num_gpu_blocks=16)
    sched = core.scheduler
    _, mc_sched, worker, kv_caches = _attach_mooncake(
        core,
        monkeypatch,
        cluster,
        tmp_path,
        engine_id="stream-overlap-async",
    )
    try:
        pool = sched.kv_cache_manager.block_pool
        add(core, list(range(130)), params(1), "writer")
        step1 = sched.schedule()
        turn1_blocks = list(sched.kv_cache_manager.get_block_ids("writer")[0])
        for b in turn1_blocks:
            kv_caches["layer"][b].fill_(1.0)
        # Enqueue Turn 1 save WITHOUT joining the background send thread first.
        _run_worker_step(worker, step1, join_save=False)
        complete(sched, step1, [[550]], kv_connector_output=KVConnectorOutput())

        # Readmit Turn 2 immediately before Turn 1 completions return to scheduler.
        add(
            core,
            list(range(300, 432)),
            params(2, skip_reading_prefix_cache=True),
            "writer",
        )
        step2 = sched.schedule()
        turn2_blocks = list(sched.kv_cache_manager.get_block_ids("writer")[0])
        for b in turn2_blocks:
            kv_caches["layer"][b].fill_(2.0)

        out2 = _run_worker_step(worker, step2, join_save=True)
        complete(sched, step2, [[551]], kv_connector_output=out2)

        assert not mc_sched.has_pending_push_work()
        assert all(pool.blocks[b].ref_cnt == 0 for b in turn1_blocks)
        send_thread = worker.connector_worker.kv_send_thread
        assert send_thread is not None
        assert send_thread._saved_offset.get("writer") == 256
    finally:
        mc_sched.shutdown()
        worker.shutdown()


@pytest.mark.parametrize("retention_interval", [0, 256])
def test_mooncake_glm_mtp_hybrid_swa_end_to_end_resend_extension_and_junction(
    monkeypatch, tmp_path, retention_interval
):
    """End-to-end hybrid Full(EAGLE)+SWA(non-EAGLE) with GLM MTP successor hashes."""
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroupSpec,
        MLAAttentionSpec,
        SlidingWindowMLASpec,
    )

    monkeypatch.setattr(envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    cluster = SharedDRAMCluster()
    core = make_engine(False, num_gpu_blocks=64)
    core.vllm_config.speculative_config.use_eagle_block_drop.return_value = True
    core.vllm_config.cache_config.prefix_cache_retention_interval = retention_interval
    core.vllm_config.scheduler_config.max_num_batched_tokens = 256

    mla_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=128,
    )
    hybrid_kv_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full_layer"], mla_spec, is_eagle_group=True),
            KVCacheGroupSpec(["swa_layer"], swa_spec, is_eagle_group=False),
        ],
        prefix_cache_retention_interval=retention_interval,
    )
    # Rebuild scheduler with hybrid Full(EAGLE)+SWA(non-EAGLE) KV cache config.
    from vllm.v1.core.sched.scheduler import Scheduler

    core.scheduler = Scheduler(
        vllm_config=core.vllm_config,
        kv_cache_config=hybrid_kv_cfg,
        structured_output_manager=core.scheduler.structured_output_manager,
        block_size=64,
    )
    sched = core.scheduler
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    cfg = core.vllm_config
    cfg.model_config.model = "GLM-5.4-SWA-MTP-Test"
    cfg.model_config.dtype = torch.bfloat16
    cfg.model_config.use_mla = True
    cfg.parallel_config.world_size = 1
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.parallel_config.data_parallel_size = 1
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.cache_config.kv_cache_layout = "LBHNC"
    cfg.kv_events_config = None
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="IluMooncakeStoreConnector",
        kv_role="kv_both",
        engine_id=f"glm54-hybrid-swa-{retention_interval}",
        kv_connector_extra_config={
            "protocol": "tcp",
            "mode": "standalone-store",
            "master_server_address": "127.0.0.1:50051",
            "metadata_server": "http://127.0.0.1:8080/metadata",
            "local_hostname": "127.0.0.1",
            "global_segment_size": 0,
            "local_buffer_size": 0,
            "load_async": True,
            "lookup_async": False,
            "save_decode_cache": False,
        },
    )
    kv_caches = {
        "full_layer": torch.zeros((64, 64, 128), dtype=torch.bfloat16),
        "swa_layer": torch.zeros((64, 64, 128), dtype=torch.bfloat16),
    }
    worker = IluMooncakeStoreConnector(cfg, KVConnectorRole.WORKER, hybrid_kv_cfg)
    worker.register_kv_caches(kv_caches)
    mc_sched = IluMooncakeStoreConnector(cfg, KVConnectorRole.SCHEDULER, hybrid_kv_cfg)
    sched.connector = mc_sched
    mc_sched.bind_kv_cache_manager(sched.kv_cache_manager)
    if core.request_block_hasher is None:
        core.request_block_hasher = get_request_block_hasher(
            sched.hash_block_size, get_hash_fn_by_name("sha256")
        )

    def _run_hybrid_worker_step(step):
        mc_meta = _extract_mc_meta(step)
        worker.bind_connector_metadata(mc_meta)
        worker.handle_preemptions(mc_meta)
        worker.start_load_kv(None)  # type: ignore[arg-type]
        if worker.connector_worker is not None:
            worker.connector_worker.recv_request_queue.join()
        worker.wait_for_save()
        if worker.connector_worker and worker.connector_worker.kv_send_thread:
            worker.connector_worker.kv_send_thread.request_queue.join()
        worker_meta = worker.build_connector_worker_meta()
        done_sending, done_recving = worker.get_finished(set(step.finished_req_ids))
        worker.clear_connector_metadata()
        return KVConnectorOutput(
            finished_sending=done_sending or None,
            finished_recving=done_recving or None,
            kv_connector_worker_meta=worker_meta,
        )

    def _run_prefill_to_done(req_name: str, token_ids: list[int], fill_val: float):
        add(core, token_ids, params(1), req_name, resumable=False)
        finished = False
        while not finished:
            step = sched.schedule()
            if req_name not in step.num_scheduled_tokens:
                # Async Mooncake KV load step (WAITING_FOR_REMOTE_KVS).
                out = _run_hybrid_worker_step(step)
                complete(sched, step, [], kv_connector_output=out)
                continue
            full_bids, swa_bids = sched.kv_cache_manager.get_block_ids(req_name)
            for idx, bid in enumerate(full_bids):
                if bid != 0 and kv_caches["full_layer"][bid].abs().sum() == 0:
                    kv_caches["full_layer"][bid].fill_(fill_val + idx)
            for idx, bid in enumerate(swa_bids):
                if bid != 0 and kv_caches["swa_layer"][bid].abs().sum() == 0:
                    kv_caches["swa_layer"][bid].fill_(fill_val + 1000.0 + idx)
            out = _run_hybrid_worker_step(step)
            req_obj = sched.requests[req_name]
            is_last = req_obj.num_computed_tokens >= req_obj.num_tokens
            complete(
                sched,
                step,
                [[550]] if is_last else [[]],
                kv_connector_output=out,
            )
            if is_last:
                finished = True
        cleanup = sched.schedule()
        cleanup_out = _run_hybrid_worker_step(cleanup)
        complete(sched, cleanup, [], kv_connector_output=cleanup_out)

    try:
        # 1. Request A: 643-token chunked prefill (chunk=256 -> 3 chunks: 256, 256, 131).
        toks_a = list(range(643))
        _run_prefill_to_done("req-a", toks_a, fill_val=10.0)

        # Evict entire GPU prefix cache so subsequent requests MUST hit Mooncake DRAM!
        assert sched.reset_prefix_cache()
        kv_caches["full_layer"].zero_()
        kv_caches["swa_layer"].zero_()

        # 2. Exact resend (643 tokens) hits 576 tokens (9 blocks) from Mooncake DRAM
        # via async load and restores bit-exact KV for both Full [0..8] and SWA [7, 8]!
        req_resend, _ = core.preprocess_add_request(
            raw("req-resend", toks_a, params(1))
        )
        matched_resend, is_async = mc_sched.get_num_new_matched_tokens(req_resend, 0)
        assert (matched_resend, is_async) == (576, True)

        add(core, toks_a, params(1), "req-resend-exec", resumable=False)
        step_load = sched.schedule()
        assert step_load.num_scheduled_tokens == {}
        out_load = _run_hybrid_worker_step(step_load)
        assert out_load.finished_recving == {"req-resend-exec"}
        complete(sched, step_load, [], kv_connector_output=out_load)

        step_r = sched.schedule()
        assert step_r.num_scheduled_tokens == {"req-resend-exec": 643 - 576}
        out_r = _run_hybrid_worker_step(step_r)
        full_r, swa_r = sched.kv_cache_manager.get_block_ids("req-resend-exec")
        assert torch.allclose(
            kv_caches["full_layer"][full_r[0]],
            torch.full((64, 128), 10.0, dtype=torch.bfloat16),
        )
        assert torch.allclose(
            kv_caches["swa_layer"][swa_r[7]],
            torch.full((64, 128), 1017.0, dtype=torch.bfloat16),
        )
        assert torch.allclose(
            kv_caches["swa_layer"][swa_r[8]],
            torch.full((64, 128), 1018.0, dtype=torch.bfloat16),
        )
        complete(sched, step_r, [[551]], kv_connector_output=out_r)
        cleanup_r = sched.schedule()
        complete(
            sched,
            cleanup_r,
            [],
            kv_connector_output=_run_hybrid_worker_step(cleanup_r),
        )

        # 3. Multi-turn extension (771 tokens sharing first 643) hits 576 tokens!
        toks_ext = toks_a + list(range(2000, 2128))
        req_ext, _ = core.preprocess_add_request(raw("req-ext", toks_ext, params(1)))
        assert mc_sched.get_num_new_matched_tokens(req_ext, 0) == (576, True)

        # 4. Shared-prefix sibling B (385 shared tokens so block 5's GLM MTP
        # successor token at index 384 also matches -> Full hits 384 - 64 = 320)
        # after GPU eviction:
        assert sched.reset_prefix_cache()
        toks_b = toks_a[:385] + list(range(6000, 6258))
        req_b_probe, _ = core.preprocess_add_request(
            raw("req-b-probe", toks_b, params(1))
        )
        matched_b, _ = mc_sched.get_num_new_matched_tokens(req_b_probe, 0)
        if retention_interval == 256:
            # Periodic checkpoints give immediate first-sibling hit at 256 + junction 320!
            assert matched_b == 256
            assert req_b_probe.shared_prefix_boundary == 320
        else:
            # Sparse retention_interval=0 discovers junction 320 from Mooncake DRAM!
            assert matched_b == 0
            assert req_b_probe.shared_prefix_boundary == 320

        # Execute Request B -> async load + compute pins SWA checkpoint at junction 320!
        _run_prefill_to_done("req-b-exec", toks_b, fill_val=20.0)
        assert sched.reset_prefix_cache()

        # Request C sharing the same 385-token prefix now hits 320 in BOTH modes!
        toks_c = toks_a[:385] + list(range(9000, 9258))
        req_c_probe, _ = core.preprocess_add_request(
            raw("req-c-probe", toks_c, params(1))
        )
        assert mc_sched.get_num_new_matched_tokens(req_c_probe, 0) == (320, True)
    finally:
        mc_sched.shutdown()
        worker.shutdown()
