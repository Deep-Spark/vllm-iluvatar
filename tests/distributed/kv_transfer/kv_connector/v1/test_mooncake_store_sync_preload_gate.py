# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the sync Store hit preload gate (PD4P2D-096).

The tests drive the real vLLM Scheduler, real Request objects, real
MultiConnector + Mooncake Store scheduler/worker, real KVOutputAggregator and
real NIXL push scheduler. Only the Mooncake Store backend is faked.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorMetadata,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from tests.distributed.kv_transfer.kv_connector.v1.test_mooncake_store_kv_load_recovery import (
    BLOCK_SIZE,
    HIT_TOKENS,
    LOAD_KEYS_PER_RANK,
    PROMPT_TOKENS,
    _batch_get_lengths_since,
    _count_lookup_calls,
    _empty_mr_output,
    _FailPlan,
    _install_fake_mooncake,
    _make_kv_cache_config,
    _make_request,
    _mr_output_with_kv,
    _prefill_decode_params,
    _PrefillHarness,
    _seed_store,
    _SharedDRAMCluster,
)
from vllm_iluvatar.distributed.kv_transfer import apply_kv_transfer_registrations
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
    MooncakeStoreConnectorMetadata,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.protocol import (
    MooncakeLookupResult,
)
from vllm_iluvatar.ilu_patch import apply_general_patches


@pytest.fixture(scope="module", autouse=True)
def _plugin_entry_points() -> None:
    apply_general_patches()
    apply_kv_transfer_registrations()


@pytest.fixture(autouse=True)
def _cpu_runner_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")


_RECOVERY_LOGGER = "vllm_iluvatar.v1.core.sched.kv_load_recovery"
_PATCH_LOGGER = (
    "vllm_iluvatar.ilu_patch.general_patches.kv_transfer.patch_kv_load_failure_recovery"
)
_SCHEDULER_LOGGER = (
    "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.scheduler"
)


def _records_for(caplog: Any, name: str) -> list[str]:
    return [rec.getMessage() for rec in caplog.records if rec.name == name]


def test_sync_preload_gate_startup_and_gated_thread_logs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    caplog: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    scheduler_logger = (
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.scheduler"
    )
    worker_logger = (
        "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.worker"
    )
    caplog.clear()
    with (
        caplog.at_level(logging.INFO, logger=scheduler_logger),
        caplog.at_level(logging.INFO, logger=worker_logger),
    ):
        harness = _PrefillHarness(
            engine_id="p-startup-log",
            cluster=cluster,
            kv_cfg=kv_cfg,
            load_async=False,
            enable_preoutput_recovery=True,
            kv_load_failure_policy="recompute",
        )
    try:
        scheduler_msgs = [
            rec.getMessage() for rec in caplog.records if rec.name == scheduler_logger
        ]
        startup_msg = next(
            (
                msg
                for msg in scheduler_msgs
                if "IluMooncakeStoreScheduler startup:" in msg
            ),
            None,
        )
        assert startup_msg is not None, scheduler_msgs
        for field in (
            "version=",
            "path=",
            "kv_role=",
            "load_async=False",
            "lookup_async=",
            "enable_preoutput_recovery=True",
            "connector_kv_load_failure_policy=",
            "num_store_groups=2",
        ):
            assert field in startup_msg, startup_msg

        worker_msgs = [
            rec.getMessage() for rec in caplog.records if rec.name == worker_logger
        ]
        startup_worker_msgs = [
            msg for msg in worker_msgs if "IluMooncakeStoreWorker startup:" in msg
        ]
        assert startup_worker_msgs, worker_msgs
        for msg in startup_worker_msgs:
            for field in (
                "version=",
                "path=",
                "kv_role=kv_both",
                "load_async=False",
                "lookup_async=",
                "preoutput_recovery=True",
                "connector_kv_load_failure_policy=recompute",
                "is_hma_required=True",
                "gated_recv_thread_enabled=True",
            ):
                assert field in msg, msg
        gated_msgs = [
            msg for msg in worker_msgs if "KVCacheStoreRecvingThread-gated" in msg
        ]
        assert any(
            "version=" in msg
            and "path=" in msg
            and "preoutput_recovery=True" in msg
            and "load_async=False" in msg
            and "connector_kv_load_failure_policy=recompute" in msg
            and "is_hma_required=True" in msg
            and "gated_recv_thread_enabled=True" in msg
            for msg in gated_msgs
        ), worker_msgs
    finally:
        harness.shutdown()


def _complete_request_after_prefill(
    harness: _PrefillHarness, step: Any, req_id: str
) -> None:
    save_outputs = [
        _mr_output_with_kv(
            KVConnectorOutput(
                kv_connector_worker_meta=harness.run_rank_save(
                    rank, step.kv_connector_metadata
                )
            )
        )
        for rank in range(harness.pp_size)
    ]
    save_agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
    save_merged = save_agg.aggregate(save_outputs)
    assert save_merged is not None
    assert save_merged.kv_connector_output is not None
    worker_meta = save_merged.kv_connector_output.kv_connector_worker_meta
    assert worker_meta is not None
    harness.scheduler.update_from_output(
        step,
        _mr_output_with_kv(
            KVConnectorOutput(kv_connector_worker_meta=worker_meta),
            req_ids=[req_id],
            sampled_token_ids=[[7]],
        ),
    )
    request = harness.scheduler.requests[req_id]
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    next_step = harness.scheduler.schedule()
    nixl_meta = next_step.kv_connector_metadata.metadata[0]
    assert req_id in nixl_meta.reqs_to_send
    harness.scheduler.update_from_output(
        next_step,
        _mr_output_with_kv(KVConnectorOutput(finished_sending={req_id})),
    )
    assert req_id not in harness.scheduler.requests


def _assert_sync_gate_load_meta(step: Any) -> None:
    meta = step.kv_connector_metadata
    assert isinstance(meta, MultiKVConnectorMetadata)
    mc_meta = meta.metadata[1]
    assert isinstance(mc_meta, MooncakeStoreConnectorMetadata)
    load_metas = [m for m in mc_meta.requests if m.load_spec is not None]
    assert len(load_metas) == 1
    assert load_metas[0].load_spec is not None
    assert load_metas[0].load_spec.can_load is True
    assert load_metas[0].load_spec.preload_gate is True
    assert load_metas[0].can_save is False


@pytest.mark.parametrize("kv_load_failure_policy", ["fail", "recompute"])
def test_sync_preload_gate_single_rank_failure_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    kv_load_failure_policy: str,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-sync-gate",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-sync-gate": tokens},
    )
    batch_get_start = len(cluster.batch_get_calls)
    harness = _PrefillHarness(
        engine_id="p-sync-gate",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_async=False,
        enable_preoutput_recovery=True,
        kv_load_failure_policy=kv_load_failure_policy,
    )
    blocked_hook: list[str] = []
    monkeypatch.setattr(
        harness.nixl_scheduler,
        "on_store_load_recovery_blocked",
        lambda req_id: blocked_hook.append(req_id),
        raising=False,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-sync-gate"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        harness.scheduler.add_request(req)

        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert step0.num_scheduled_tokens == {}
        assert lookup_calls == [PROMPT_TOKENS]
        _assert_sync_gate_load_meta(step0)
        pending = harness.mooncake_scheduler.pending_async_load(req_id)
        assert pending is not None and pending.get("preload_gate") is True
        meta0 = step0.kv_connector_metadata

        # Rank 0 fails its Store read; rank 1 succeeds. Both must complete
        # before the real aggregator releases the failure.
        harness.prepare_rank_load(0, meta0, _FailPlan(112, persistent=True))
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, None)
        out1 = harness.collect_rank_output(1)
        assert _batch_get_lengths_since(cluster, batch_get_start) == [
            LOAD_KEYS_PER_RANK,
            112,
            LOAD_KEYS_PER_RANK,
        ]
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {req_id}
        assert kv_out.failed_recving == {req_id}
        assert not kv_out.invalid_block_ids
        result = harness.scheduler.update_from_output(step0, merged)

        if kv_load_failure_policy == "fail":
            # Explicit fail keeps failure semantics: bad KV never reaches
            # forward and the request is never rewound into the legacy path.
            assert req.status == RequestStatus.FINISHED_ERROR
            assert req_id not in harness.scheduler.requests
            assert req.num_computed_tokens == HIT_TOKENS
            assert req_id not in harness.scheduler.failed_recving_kv_req_ids
            assert req_id not in harness.scheduler.finished_recving_kv_req_ids
            assert req_id not in harness.nixl_scheduler._store_recovered_reqs
            assert blocked_hook == [req_id]
            assert len(lookup_calls) == 1
            assert len(cluster.batch_get_calls) == batch_get_start + 3
            outputs = [
                output for container in result.values() for output in container.outputs
            ]
            assert any(
                output.request_id == req_id and output.new_token_ids == []
                for output in outputs
            )
            step1 = harness.scheduler.schedule()
            assert step1.num_scheduled_tokens == {}
            assert req_id not in harness.scheduler.requests
            assert not harness.mooncake_scheduler._pinned_saves
            assert not harness.nixl_scheduler.has_pending_push_work()
            block_pool = harness.scheduler.kv_cache_manager.block_pool
            assert all(block.ref_cnt == 0 for block in block_pool.blocks)
            return

        # Effective recompute policy rewinds the same logical request locally.
        assert req_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert req_id in harness.scheduler.failed_recving_kv_req_ids
        assert req_id in harness.scheduler.finished_recving_kv_req_ids
        assert blocked_hook == []
        assert len(lookup_calls) == 1
        assert len(cluster.batch_get_calls) == batch_get_start + 3

        lookup_before = len(lookup_calls)
        get_before = len(cluster.batch_get_calls)
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        assert req.status == RequestStatus.RUNNING
        assert len(lookup_calls) == lookup_before
        assert len(cluster.batch_get_calls) == get_before
        assert req_id not in harness.mooncake_scheduler.load_specs

        meta1 = step1.kv_connector_metadata
        assert isinstance(meta1, MultiKVConnectorMetadata)
        nixl_meta = meta1.metadata[0]
        mc_meta = meta1.metadata[1]
        assert req_id in nixl_meta.reqs_to_send_chunked
        chunk = nixl_meta.reqs_to_send_chunked[req_id]
        current_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        assert tuple(tuple(group) for group in chunk.local_block_ids) == tuple(
            tuple(group) for group in current_blocks
        )
        save_metas = [m for m in mc_meta.requests if m.req_id == req_id and m.can_save]
        assert len(save_metas) == 1
        assert save_metas[0].token_ids_start == 0
        assert save_metas[0].token_len_chunk == PROMPT_TOKENS

        _complete_request_after_prefill(harness, step1, req_id)
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not harness.mooncake_scheduler._pinned_saves
        assert not harness.nixl_scheduler.has_pending_push_work()
        assert len(lookup_calls) == 1
    finally:
        harness.shutdown()


def test_sync_preload_gate_pending_blocks_recompute_until_drained(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    caplog: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-sync-pending",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-sync-pending": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-sync-pending",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_async=False,
        enable_preoutput_recovery=True,
        kv_load_failure_policy="recompute",
    )
    gate_state = {"value": "pending"}
    monkeypatch.setattr(
        harness.nixl_scheduler,
        "store_load_recovery_gate",
        lambda _req_id: gate_state["value"],
        raising=False,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-sync-pending"
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=_SCHEDULER_LOGGER):
            req = _make_request(
                req_id, tokens, kv_transfer_params=_prefill_decode_params()
            )
            harness.scheduler.add_request(req)
            step0 = harness.scheduler.schedule()
        debug_msgs = [
            rec.getMessage() for rec in caplog.records if rec.name == _SCHEDULER_LOGGER
        ]
        assert any(
            f"req={req_id}" in msg
            and "preload_gate=True" in msg
            and "preoutput_recovery=True" in msg
            for msg in debug_msgs
        ), debug_msgs
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        plan = _FailPlan(112, persistent=True)
        harness.prepare_rank_load(0, meta0, plan)
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, plan)
        out1 = harness.collect_rank_output(1)
        merged = KVOutputAggregator(expected_finished_count=harness.pp_size).aggregate(
            [out0, out1]
        )
        assert merged is not None
        caplog.clear()
        with (
            caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER),
            caplog.at_level(logging.INFO, logger=_PATCH_LOGGER),
        ):
            harness.scheduler.update_from_output(step0, merged)
        assert any(
            f"req_id={req_id}" in msg
            and "state=pending" in msg
            and "decision=hold" in msg
            for msg in _records_for(caplog, _RECOVERY_LOGGER)
        )
        assert any(
            f"req_id={req_id}" in msg
            and "gate_state=pending" in msg
            and "decision=hold" in msg
            for msg in _records_for(caplog, _PATCH_LOGGER)
        )

        # Gate pending: keep the request waiting with blocks held, no forward.
        assert req_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert req_id not in harness.scheduler.failed_recving_kv_req_ids
        assert req_id not in harness.scheduler.finished_recving_kv_req_ids
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        assert all(held_blocks)
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(
            block_pool.blocks[bid].ref_cnt > 0 for group in held_blocks for bid in group
        )
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {}
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        caplog.clear()
        with (
            caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER),
            caplog.at_level(logging.INFO, logger=_PATCH_LOGGER),
        ):
            harness.scheduler.update_from_output(step1, _mr_output_with_kv(None))
            harness.scheduler.update_from_output(step1, _mr_output_with_kv(None))
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert _records_for(caplog, _RECOVERY_LOGGER) == []
        assert _records_for(caplog, _PATCH_LOGGER) == []

        # Gate drains: the same request rewinds and recomputes locally.
        gate_state["value"] = "drained"
        caplog.clear()
        with (
            caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER),
            caplog.at_level(logging.INFO, logger=_SCHEDULER_LOGGER),
        ):
            harness.scheduler.update_from_output(step1, _mr_output_with_kv(None))
        recovery_msgs = _records_for(caplog, _RECOVERY_LOGGER)
        assert any(
            f"req_id={req_id}" in msg
            and "action=rewind_recompute" in msg
            and f"prev_computed_tokens={HIT_TOKENS}" in msg
            and "gate_state=drained" in msg
            for msg in recovery_msgs
        ), recovery_msgs
        assert any(
            f"req_id={req_id}" in msg
            and "state=drained" in msg
            and "decision=rewind_recompute" in msg
            for msg in recovery_msgs
        ), recovery_msgs
        scheduler_msgs = _records_for(caplog, _SCHEDULER_LOGGER)
        assert any(
            f"req_id={req_id}" in msg and "action=suppress_relookup" in msg
            for msg in scheduler_msgs
        ), scheduler_msgs
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert req_id in harness.scheduler.failed_recving_kv_req_ids
        assert req_id in harness.scheduler.finished_recving_kv_req_ids

        lookup_before = len(lookup_calls)
        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        assert req.status == RequestStatus.RUNNING
        assert len(lookup_calls) == lookup_before
        assert req_id in harness.nixl_scheduler._store_recovered_reqs
    finally:
        harness.shutdown()


def test_sync_preload_gate_healthy_hit_and_miss_continue_while_failure_recovers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    tokens_a = list(range(PROMPT_TOKENS))
    tokens_c = [50_000 + i for i in range(PROMPT_TOKENS)]
    tokens_b = [100_000 + i for i in range(PROMPT_TOKENS)]
    _seed_store(
        engine_id="seed-sync-batch",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-a": tokens_a, "seed-c": tokens_c},
    )
    batch_get_start = len(cluster.batch_get_calls)
    harness = _PrefillHarness(
        engine_id="p-sync-batch",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_async=False,
        enable_preoutput_recovery=True,
        kv_load_failure_policy="recompute",
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_a = _make_request(
            "req-a", tokens_a, kv_transfer_params=_prefill_decode_params()
        )
        req_b = _make_request(
            "req-b",
            tokens_b,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        req_c = _make_request(
            "req-c", tokens_c, kv_transfer_params=_prefill_decode_params()
        )
        for request in (req_a, req_b, req_c):
            harness.scheduler.add_request(request)

        step0 = harness.scheduler.schedule()
        assert req_a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_c.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        # Miss path is scheduled immediately in the same step; no batch gate.
        assert req_b.status == RequestStatus.RUNNING
        assert step0.num_scheduled_tokens == {"req-b": PROMPT_TOKENS}
        assert len(lookup_calls) == 3
        meta0 = step0.kv_connector_metadata

        a_hashes = {bytes(h).hex() for h in req_a.block_hashes[:256]}
        plan0 = _FailPlan(112, persistent=True, hash_filter=a_hashes)
        plan1 = _FailPlan(112, persistent=True, hash_filter=a_hashes)
        harness.prepare_rank_load(0, meta0, plan0)
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, plan1)
        out1 = harness.collect_rank_output(1)
        assert _batch_get_lengths_since(cluster, batch_get_start) == [
            LOAD_KEYS_PER_RANK,
            112,
            LOAD_KEYS_PER_RANK,
            LOAD_KEYS_PER_RANK,
            112,
            LOAD_KEYS_PER_RANK,
        ]
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged = agg.aggregate([out0, out1])
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {"req-a", "req-c"}
        assert kv_out.failed_recving == {"req-a"}
        harness.scheduler.update_from_output(
            step0,
            _mr_output_with_kv(kv_out, req_ids=["req-b"], sampled_token_ids=[[7]]),
        )

        assert req_a.request_id in harness.scheduler.requests
        assert req_a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_a.num_computed_tokens == 0
        assert req_c.request_id in harness.scheduler.requests
        assert req_c.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_c.num_computed_tokens == HIT_TOKENS
        assert req_b.status == RequestStatus.RUNNING

        lookup_before = len(lookup_calls)
        get_before = len(cluster.batch_get_calls)
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {
            "req-a": PROMPT_TOKENS,
            "req-c": PROMPT_TOKENS - HIT_TOKENS,
            "req-b": 1,
        }
        assert len(lookup_calls) == lookup_before
        assert len(cluster.batch_get_calls) == get_before
        nixl_meta = step1.kv_connector_metadata.metadata[0]
        assert "req-a" in nixl_meta.reqs_to_send_chunked
        assert "req-c" in nixl_meta.reqs_to_send_chunked
    finally:
        harness.shutdown()


@pytest.mark.parametrize("late_rank_fails", [False, True])
def test_sync_preload_gate_late_completion_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    late_rank_fails: bool,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-sync-cancel",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-sync-cancel": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-sync-cancel",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_async=False,
        enable_preoutput_recovery=True,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-sync-cancel"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        # Rank 0 finishes; rank 1 is still late. No release yet.
        harness.prepare_rank_load(0, meta0, None)
        out0 = harness.collect_rank_output(0)
        agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        merged1 = agg.aggregate([out0, _empty_mr_output()])
        assert merged1 is not None
        kv1 = merged1.kv_connector_output
        assert kv1 is not None
        assert not kv1.finished_recving
        assert not kv1.failed_recving
        harness.scheduler.update_from_output(step0, merged1)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS

        # Abort while waiting; late completion must not resurrect it.
        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
        assert req.status == RequestStatus.FINISHED_ABORTED
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not harness.scheduler.failed_recving_kv_req_ids

        harness.prepare_rank_load(
            1, meta0, _FailPlan(112, persistent=True) if late_rank_fails else None
        )
        out1 = harness.collect_rank_output(1)
        merged2 = agg.aggregate([_empty_mr_output(), out1])
        assert merged2 is not None
        kv2 = merged2.kv_connector_output
        assert kv2 is not None
        assert kv2.finished_recving == {req_id}
        assert (kv2.failed_recving or set()) == ({req_id} if late_rank_fails else set())
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {}
        harness.scheduler.update_from_output(step1, merged2)

        assert req_id not in harness.scheduler.requests
        assert req.status == RequestStatus.FINISHED_ABORTED
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert len(lookup_calls) == 1
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        next_step = harness.scheduler.schedule()
        assert next_step.num_scheduled_tokens == {}
    finally:
        harness.shutdown()


def test_sync_preload_gate_chunked_prefill_after_normal_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    seeded = list(range(HIT_TOKENS))
    tokens = seeded + [10_000 + i for i in range(4 * BLOCK_SIZE)]
    _seed_store(
        engine_id="seed-sync-chunk",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-sync-chunk": seeded},
    )
    harness = _PrefillHarness(
        engine_id="p-sync-chunk",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_async=False,
        enable_preoutput_recovery=True,
        max_num_batched_tokens=2 * BLOCK_SIZE,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-sync-chunk"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert step0.num_scheduled_tokens == {}
        meta0 = step0.kv_connector_metadata

        rank_outputs = []
        for rank in range(harness.pp_size):
            harness.prepare_rank_load(rank, meta0, None)
            rank_outputs.append(harness.collect_rank_output(rank))
        merged = KVOutputAggregator(expected_finished_count=harness.pp_size).aggregate(
            rank_outputs
        )
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {req_id}
        assert not kv_out.failed_recving
        harness.scheduler.update_from_output(step0, merged)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        lookup_before = len(lookup_calls)
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: 2 * BLOCK_SIZE}
        assert req.status == RequestStatus.RUNNING
        assert len(lookup_calls) == lookup_before
        save_outputs = [
            _mr_output_with_kv(
                KVConnectorOutput(
                    kv_connector_worker_meta=harness.run_rank_save(
                        rank, step1.kv_connector_metadata
                    )
                )
            )
            for rank in range(harness.pp_size)
        ]
        save_agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        save_merged = save_agg.aggregate(save_outputs)
        assert save_merged is not None
        assert save_merged.kv_connector_output is not None
        worker_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert worker_meta is not None
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(
                KVConnectorOutput(kv_connector_worker_meta=worker_meta),
                req_ids=[req_id],
                sampled_token_ids=[[]],
            ),
        )
        assert req.status == RequestStatus.RUNNING

        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {req_id: 2 * BLOCK_SIZE}
        assert req.status == RequestStatus.RUNNING
        _complete_request_after_prefill(harness, step2, req_id)
        assert len(lookup_calls) == lookup_before
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
    finally:
        harness.shutdown()


def test_sync_preload_gate_slow_store_does_not_block_healthy_batch_forward(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    clients = _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens_hit = list(range(PROMPT_TOKENS))
    tokens_miss = [50_000 + i for i in range(PROMPT_TOKENS)]
    _seed_store(
        engine_id="seed-slow-gate",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-slow-gate": tokens_hit},
    )
    harness = _PrefillHarness(
        engine_id="p-slow-gate",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_async=False,
        enable_preoutput_recovery=True,
    )
    slow_entered = threading.Event()
    release_slow = threading.Event()

    for client in clients:
        original = client.batch_get_into_multi_buffers

        def slow_batch_get(
            keys: list[str],
            all_addrs: list[list[int]],
            all_sizes: list[list[int]],
            prefer_alloc_in_same_node: bool = False,
            _original: Any = original,
        ) -> list[int]:
            slow_entered.set()
            assert release_slow.wait(timeout=10.0)
            return _original(keys, all_addrs, all_sizes, prefer_alloc_in_same_node)

        client.batch_get_into_multi_buffers = slow_batch_get  # type: ignore[method-assign]

    try:
        req_hit = _make_request(
            "req-slow-hit",
            tokens_hit,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        req_miss = _make_request(
            "req-healthy-miss",
            tokens_miss,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req_hit)
        harness.scheduler.add_request(req_miss)
        step0 = harness.scheduler.schedule()
        assert req_hit.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_miss.status == RequestStatus.RUNNING
        assert step0.num_scheduled_tokens == {"req-healthy-miss": PROMPT_TOKENS}
        meta0 = step0.kv_connector_metadata
        nixl_meta0 = meta0.metadata[0]
        assert "req-healthy-miss" in nixl_meta0.reqs_to_send_chunked
        assert "req-slow-hit" not in nixl_meta0.reqs_to_send_chunked

        loaded = threading.Event()

        def _run_production_start_load_kv() -> None:
            for rank in range(harness.pp_size):
                wrapper = harness.workers[rank]
                wrapper.bind_connector_metadata(meta0)
                wrapper.start_load_kv(SimpleNamespace())  # type: ignore[arg-type]
            loaded.set()

        loader = threading.Thread(target=_run_production_start_load_kv, daemon=True)
        loader.start()
        assert loaded.wait(timeout=3.0), (
            "slow gated Store preload must not block the worker start_load_kv "
            "entry before healthy forward"
        )
        assert slow_entered.wait(timeout=2.0)
        assert not release_slow.is_set()

        # The healthy request advances through the scheduler while the gated
        # Store read is still blocked in the background.
        harness.scheduler.update_from_output(
            step0,
            _mr_output_with_kv(
                None, req_ids=["req-healthy-miss"], sampled_token_ids=[[7]]
            ),
        )
        assert req_miss.status == RequestStatus.RUNNING
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {"req-healthy-miss": 1}
        assert req_hit.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        # Release the slow Store read and confirm gated completions still
        # surface through the preserved worker event path.
        release_slow.set()
        loader.join(timeout=2.0)
        assert not loader.is_alive()
        for rank in range(harness.pp_size):
            mc_worker = harness.mooncake_workers[rank].connector_worker
            assert mc_worker is not None
            mc_worker.recv_request_queue.join()
            assert mc_worker.gated_recv_request_queue is not None
            mc_worker.gated_recv_request_queue.join()
        rank_outputs = [
            harness.collect_rank_output(rank) for rank in range(harness.pp_size)
        ]
        merged = KVOutputAggregator(expected_finished_count=harness.pp_size).aggregate(
            rank_outputs
        )
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {"req-slow-hit"}
        assert not kv_out.failed_recving
    finally:
        release_slow.set()
        harness.shutdown()


def test_sync_preload_gate_disabled_preserves_baseline_sync_behavior(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    tokens = list(range(PROMPT_TOKENS))
    harness = _PrefillHarness(
        engine_id="p-sync-off",
        cluster=cluster,
        kv_cfg=kv_cfg,
        load_async=False,
        enable_preoutput_recovery=False,
    )
    try:
        mc_sched = harness.mooncake_scheduler
        monkeypatch.setattr(
            mc_sched.client,
            "lookup",
            lambda *args, **kwargs: MooncakeLookupResult(HIT_TOKENS),
        )
        req = _make_request(
            "req-sync-off", tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.RUNNING
        assert step0.num_scheduled_tokens == {
            "req-sync-off": PROMPT_TOKENS - HIT_TOKENS
        }
        meta0 = step0.kv_connector_metadata
        plan = _FailPlan(10_000, persistent=True)
        harness.prepare_rank_load(0, meta0, plan)
        out0 = harness.collect_rank_output(0)
        harness.prepare_rank_load(1, meta0, plan)
        out1 = harness.collect_rank_output(1)
        merged = KVOutputAggregator(expected_finished_count=harness.pp_size).aggregate(
            [out0, out1]
        )
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert not kv_out.finished_recving
        assert not kv_out.failed_recving
        harness.scheduler.update_from_output(
            step0,
            _mr_output_with_kv(
                kv_out, req_ids=[req.request_id], sampled_token_ids=[[7]]
            ),
        )
        assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    finally:
        harness.shutdown()
