# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for host-staging Store failure recovery (PD4P2D-096).

The injected-gate cases isolate the Prefill state machine (hold/release/fail
decisions). The production-gate cases drive the real NIXL
``store_load_recovery_gate`` through the normal scheduler/worker entry points
with host staging enabled; they require the integrated NIXL overlay and skip
when the gate API is not present in this worktree.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
    MultiKVConnectorWorkerMetadata,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
    _sample_push_reg,
)
from tests.distributed.kv_transfer.kv_connector.v1.test_mooncake_store_kv_load_recovery import (
    BLOCK_SIZE,
    HIT_TOKENS,
    PROMPT_TOKENS,
    _count_lookup_calls,
    _FailPlan,
    _install_fake_mooncake,
    _make_kv_cache_config,
    _make_request,
    _mr_output_with_kv,
    _new_req_data,
    _prefill_decode_params,
    _PrefillHarness,
    _sched_output,
    _seed_store,
    _SharedDRAMCluster,
)
from tests.distributed.kv_transfer.kv_connector.v1.test_mooncake_store_kv_load_recovery import (
    _plugin_entry_points as _plugin_entry_points,
)
from tests.distributed.kv_transfer.kv_connector.v1.test_mooncake_store_kv_load_recovery_boundaries import (
    _LOCAL_PREFIX_TOKENS,
    _REMAINING_TOKENS,
    _make_receipt_age_worker,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero import (
    stager as stager_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.fp8_hetero.stager import (
    HostWireStager,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    encode_push_reg_wire,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.connector import (
    IluNixlPushConnector,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    PUSH_REG_NOTIF_PREFIX,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery_worker_controller import (
    WriteRecoveryWorkerController,
)
from vllm_iluvatar.v1.core.sched.kv_load_recovery import (
    pending_preoutput_recovery_ids,
)

_LOCAL_PREFIX_BLOCKS = _LOCAL_PREFIX_TOKENS // BLOCK_SIZE


@pytest.fixture(autouse=True)
def _cpu_runner_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")


def _warm_local_prefix(
    harness: _PrefillHarness, request: Any
) -> tuple[tuple[int, ...], ...]:
    harness.scheduler.add_request(request)
    step = harness.scheduler.schedule()
    assert request.status == RequestStatus.RUNNING
    warm_blocks = tuple(
        tuple(group)
        for group in harness.scheduler.kv_cache_manager.get_block_ids(
            request.request_id
        )
    )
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
    harness.scheduler.update_from_output(
        step,
        _mr_output_with_kv(
            KVConnectorOutput(kv_connector_worker_meta=worker_meta),
            req_ids=[request.request_id],
            sampled_token_ids=[[7]],
        ),
    )
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert request.request_id not in harness.scheduler.requests
    flush = harness.scheduler.schedule()
    assert flush.num_scheduled_tokens == {}
    return warm_blocks


def _make_host_staging_harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    *,
    engine_id: str,
    kv_load_failure_policy: str,
) -> tuple[_PrefillHarness, list[int], tuple[tuple[int, ...], ...]]:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    shared_prefix = list(range(_LOCAL_PREFIX_TOKENS))
    tokens_b = shared_prefix + [50_000 + i for i in range(_REMAINING_TOKENS)]
    tokens_a = shared_prefix + [70_000 + i for i in range(_REMAINING_TOKENS)]
    harness = _PrefillHarness(
        engine_id=engine_id,
        cluster=cluster,
        kv_cfg=kv_cfg,
        push_buffer_device="cpu",
        enable_preoutput_recovery=True,
        kv_load_failure_policy=kv_load_failure_policy,
    )
    warm = _make_request(f"{engine_id}-warm", tokens_b, max_tokens=1)
    warm_blocks = _warm_local_prefix(harness, warm)
    _seed_store(
        engine_id=f"{engine_id}-seed",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={f"{engine_id}-seed": tokens_a},
    )
    return harness, tokens_a, warm_blocks


def _make_staging_worker(nixl_sched: Any, *, rank: int = 0) -> Any:
    p_worker = _make_receipt_age_worker()
    p_worker._worker_global_rank = rank
    p_worker._host_staging_producer = nixl_sched._host_staging_producer
    p_worker._stage_inbox = queue.Queue()
    p_worker._ordered_local_layers = lambda: ["layer0", "layer1"]
    p_worker._record_chunk_event = lambda: None
    p_worker._write_recovery_enabled = True
    p_worker._wr = WriteRecoveryWorkerController(p_worker, enabled=True)
    p_worker._stage_active = {}
    p_worker._chunk_queued = {}
    p_worker._staging_counts_lock = threading.Lock()
    p_worker._draining_d_cancels = {}
    p_worker._source_retirement_requested = set()
    p_worker._physical_blocks_per_logical_kv_block = 1
    p_worker._remote_agents = {"eng-d0": {0: "agent-d0-r0", 1: "agent-d0-r1"}}
    p_worker._ensure_handshake = lambda *args, **kwargs: None
    p_worker._engine_last_active = {}
    p_worker.local_region_ids_by_group = {"eng-d0": []}
    p_worker.remote_region_ids_by_group = {"eng-d0": []}
    return p_worker


def _make_staging_workers(harness: _PrefillHarness, nixl_sched: Any) -> list[Any]:
    return [
        _make_staging_worker(nixl_sched, rank=rank) for rank in range(harness.pp_size)
    ]


def _trigger_store_failure(harness: _PrefillHarness, step0: Any, req_id: str) -> Any:
    rank_outputs = []
    for rank in range(harness.pp_size):
        harness.prepare_rank_load(
            rank, step0.kv_connector_metadata, _FailPlan(112, persistent=True)
        )
        rank_outputs.append(harness.collect_rank_output(rank))
    merged = KVOutputAggregator(expected_finished_count=harness.pp_size).aggregate(
        rank_outputs
    )
    assert merged is not None
    assert merged.kv_connector_output is not None
    assert merged.kv_connector_output.failed_recving == {req_id}
    assert merged.kv_connector_output.finished_recving == {req_id}
    return merged


def _assert_error_output(result: Any, req_id: str) -> None:
    outputs = [output for container in result.values() for output in container.outputs]
    assert any(
        output.request_id == req_id and output.new_token_ids == [] for output in outputs
    )


def _assert_local_prefix_recovered(
    harness: _PrefillHarness,
    req_id: str,
    step: Any,
    warm_blocks: tuple[tuple[int, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], Any]:
    assert step.num_scheduled_tokens == {req_id: _REMAINING_TOKENS}
    request = harness.scheduler.requests[req_id]
    assert request.status == RequestStatus.RUNNING
    current_blocks = tuple(
        tuple(group)
        for group in harness.scheduler.kv_cache_manager.get_block_ids(req_id)
    )
    assert len(current_blocks) == len(warm_blocks)
    for group_idx, group in enumerate(current_blocks):
        assert (
            group[:_LOCAL_PREFIX_BLOCKS]
            == warm_blocks[group_idx][:_LOCAL_PREFIX_BLOCKS]
        )
        assert len(group) == PROMPT_TOKENS // BLOCK_SIZE
    shared_ids = {bid for group in warm_blocks for bid in group[:_LOCAL_PREFIX_BLOCKS]}
    recomputed_ids = {
        bid for group in current_blocks for bid in group[_LOCAL_PREFIX_BLOCKS:]
    }
    assert shared_ids.isdisjoint(recomputed_ids)
    assert set(getattr(step, "new_block_ids_to_zero", None) or ()) == recomputed_ids
    block_pool = harness.scheduler.kv_cache_manager.block_pool
    assert all(block_pool.blocks[bid].ref_cnt > 0 for bid in shared_ids)
    meta = step.kv_connector_metadata
    assert isinstance(meta, MultiKVConnectorMetadata)
    nixl_meta = meta.metadata[0]
    assert req_id in nixl_meta.reqs_to_send_chunked
    chunk = nixl_meta.reqs_to_send_chunked[req_id]
    assert chunk.prefill_tokens == PROMPT_TOKENS
    assert tuple(tuple(group) for group in chunk.local_block_ids) == current_blocks
    assert tuple(tuple(group) for group in chunk.quant_block_ids) == tuple(
        group[_LOCAL_PREFIX_BLOCKS:] for group in current_blocks
    )
    return current_blocks, chunk


def _assert_blocks_held(
    harness: _PrefillHarness, held_blocks: tuple[list[int], ...]
) -> None:
    block_pool = harness.scheduler.kv_cache_manager.block_pool
    assert all(
        block_pool.blocks[bid].ref_cnt > 0 for group in held_blocks for bid in group
    )


# ---------------------------------------------------------------------------
# Injected gate: Prefill state-machine logic tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_load_failure_policy", ["fail", "recompute"])
@pytest.mark.parametrize("terminal_state", ["safe", "drained", "isolated"])
def test_host_staging_injected_gate_terminal_state_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    kv_load_failure_policy: str,
    terminal_state: str,
) -> None:
    harness, tokens, warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-host-safe",
        kv_load_failure_policy=kv_load_failure_policy,
    )
    p_worker = _make_staging_worker(harness.nixl_scheduler)
    nixl_sched = harness.nixl_scheduler
    gate_calls: list[str] = []
    blocked_hook: list[str] = []
    monkeypatch.setattr(
        nixl_sched,
        "store_load_recovery_gate",
        lambda req_id: gate_calls.append(req_id) or terminal_state,
        raising=False,
    )
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda req_id: blocked_hook.append(req_id),
        raising=False,
    )
    try:
        assert nixl_sched._host_staging_producer is True
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-host-safe"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert step0.num_scheduled_tokens == {}
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(lookup_calls) == 1
        meta0 = step0.kv_connector_metadata
        assert req_id not in meta0.metadata[0].reqs_to_send_chunked
        assert nixl_sched._hit_prefix.get(req_id)
        assert nixl_sched._requantize_pending.get(req_id)

        merged = _trigger_store_failure(harness, step0, req_id)
        result = harness.scheduler.update_from_output(step0, merged)
        assert gate_calls == [req_id]

        if kv_load_failure_policy == "fail":
            # Explicit fail keeps failure semantics; no local recompute and
            # no fall-through to the legacy AILFP-76 recovery fallback.
            assert req.status == RequestStatus.FINISHED_ERROR
            assert req_id not in harness.scheduler.requests
            assert req.num_computed_tokens == HIT_TOKENS
            assert req_id not in harness.scheduler.failed_recving_kv_req_ids
            assert req_id not in harness.scheduler.finished_recving_kv_req_ids
            assert not nixl_sched.is_store_recovered_request(req_id)
            assert blocked_hook == [req_id]
            _assert_error_output(result, req_id)
            assert not harness.mooncake_scheduler._pinned_saves
            assert not nixl_sched.has_pending_push_work()
            block_pool = harness.scheduler.kv_cache_manager.block_pool
            assert all(block.ref_cnt == 0 for block in block_pool.blocks)
            assert p_worker._stage_inbox.empty()
            assert p_worker._chunk_inbox.empty()
            step1 = harness.scheduler.schedule()
            assert step1.num_scheduled_tokens == {}
            assert len(lookup_calls) == 1
            return

        assert req_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert req_id in harness.scheduler.failed_recving_kv_req_ids
        assert req_id in harness.scheduler.finished_recving_kv_req_ids
        assert nixl_sched.is_store_recovered_request(req_id)
        assert blocked_hook == []
        assert req_id not in nixl_sched._hit_prefix
        assert req_id not in nixl_sched._requantize_pending
        assert req_id not in nixl_sched._chunk_blocks
        candidate = nixl_sched._chunk_candidates.get(req_id)
        assert candidate is not None
        assert candidate["next_chunk_index"] == 0
        assert candidate["emitted_tokens"] == 0
        assert p_worker._stage_inbox.empty()
        assert p_worker._chunk_inbox.empty()

        lookup_before = len(lookup_calls)
        get_before = len(harness.cluster.batch_get_calls)
        step1 = harness.scheduler.schedule()
        _current_blocks, chunk = _assert_local_prefix_recovered(
            harness, req_id, step1, warm_blocks
        )
        assert len(lookup_calls) == lookup_before
        assert len(harness.cluster.batch_get_calls) == get_before
        assert req_id not in harness.mooncake_scheduler.load_specs
        assert harness.mooncake_scheduler.is_failed_external_hit(req_id)

        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        p_worker.start_load_kv(nixl_meta1)
        p_worker.finish_chunked_bulk_forward()
        stage = p_worker._stage_inbox.get_nowait()
        assert stage.request_id == req_id
        assert stage.chunk_index == chunk.chunk_index
        assert stage.quant_block_ids == chunk.quant_block_ids
        assert stage.requantize_block_ids == chunk.requantize_block_ids
        assert stage.layer_names == ("layer0", "layer1")
        assert p_worker._stage_inbox.empty()
        assert p_worker._chunk_inbox.empty()
    finally:
        p_worker._recovery.shutdown()
        harness.shutdown()


@pytest.mark.parametrize("kv_load_failure_policy", ["fail", "recompute"])
def test_host_staging_injected_gate_pending_holds_blocks_until_drained(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    kv_load_failure_policy: str,
) -> None:
    harness, tokens, warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-host-pending",
        kv_load_failure_policy=kv_load_failure_policy,
    )
    nixl_sched = harness.nixl_scheduler
    gate_state = {"value": "pending"}
    blocked_hook: list[str] = []
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda req_id: blocked_hook.append(req_id),
        raising=False,
    )
    monkeypatch.setattr(
        nixl_sched,
        "store_load_recovery_gate",
        lambda _req_id: gate_state["value"],
        raising=False,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-host-pending"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)

        # Pending: request stays waiting, blocks held, no failed/finished
        # promotion, no forward or block reuse.
        assert req_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert req_id not in harness.scheduler.failed_recving_kv_req_ids
        assert req_id not in harness.scheduler.finished_recving_kv_req_ids
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        _assert_blocks_held(harness, held_blocks)
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {}
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        harness.scheduler.update_from_output(step1, _mr_output_with_kv(None))
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert blocked_hook == []

        gate_state["value"] = "drained"
        result = harness.scheduler.update_from_output(step1, _mr_output_with_kv(None))
        if kv_load_failure_policy == "fail":
            assert req.status == RequestStatus.FINISHED_ERROR
            assert req_id not in harness.scheduler.requests
            assert req.num_computed_tokens == HIT_TOKENS
            assert req_id not in harness.scheduler.failed_recving_kv_req_ids
            assert req_id not in harness.scheduler.finished_recving_kv_req_ids
            assert not nixl_sched.is_store_recovered_request(req_id)
            assert blocked_hook == [req_id]
            _assert_error_output(result, req_id)
            block_pool = harness.scheduler.kv_cache_manager.block_pool
            assert all(block.ref_cnt == 0 for block in block_pool.blocks)
            step2 = harness.scheduler.schedule()
            assert step2.num_scheduled_tokens == {}
            assert req_id not in harness.scheduler.requests
            return

        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert req_id in harness.scheduler.failed_recving_kv_req_ids
        assert req_id in harness.scheduler.finished_recving_kv_req_ids
        assert nixl_sched.is_store_recovered_request(req_id)
        assert blocked_hook == []

        lookup_before = len(lookup_calls)
        get_before = len(harness.cluster.batch_get_calls)
        step2 = harness.scheduler.schedule()
        _assert_local_prefix_recovered(harness, req_id, step2, warm_blocks)
        assert len(lookup_calls) == lookup_before
        assert len(harness.cluster.batch_get_calls) == get_before
        assert req_id in step2.kv_connector_metadata.metadata[0].reqs_to_send_chunked
    finally:
        harness.shutdown()


def test_host_staging_injected_gate_pending_cancel_releases_only_after_safe_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    harness, tokens, _warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-host-cancel",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = harness.nixl_scheduler
    gate_state = {"value": "pending"}
    blocked_hook: list[str] = []
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda req_id: blocked_hook.append(req_id),
        raising=False,
    )
    monkeypatch.setattr(
        nixl_sched,
        "store_load_recovery_gate",
        lambda _req_id: gate_state["value"],
        raising=False,
    )
    try:
        req_id = "req-host-cancel"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS

        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
        assert req.status == RequestStatus.FINISHED_ABORTED
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        _assert_blocks_held(harness, held_blocks)

        # Still pending: do not free blocks or notify completion.
        harness.scheduler.update_from_output(step0, _mr_output_with_kv(None))
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)
        assert blocked_hook == []

        # Gate becomes terminal: aborted request releases its held blocks.
        gate_state["value"] = "drained"
        harness.scheduler.update_from_output(step0, _mr_output_with_kv(None))
        assert req_id not in harness.scheduler.requests
        assert blocked_hook == [req_id]
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
    finally:
        harness.shutdown()


@pytest.mark.parametrize("late_state", ["safe", "drained", "isolated"])
def test_host_staging_injected_gate_cancel_blocked_unknown_holds_until_late_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    late_state: str,
) -> None:
    harness, tokens, _warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-host-cancel-blocked",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = harness.nixl_scheduler
    gate_state = {"value": "pending"}
    blocked_hook: list[str] = []
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda req_id: blocked_hook.append(req_id),
        raising=False,
    )
    monkeypatch.setattr(
        nixl_sched,
        "store_load_recovery_gate",
        lambda _req_id: gate_state["value"],
        raising=False,
    )
    try:
        req_id = "req-host-cancel-blocked"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
        assert req.status == RequestStatus.FINISHED_ABORTED
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        refs_before = {
            bid: block_pool.blocks[bid].ref_cnt
            for group in held_blocks
            for bid in group
        }
        _assert_blocks_held(harness, held_blocks)

        for state in ("blocked", "unknown-state"):
            gate_state["value"] = state
            harness.scheduler.update_from_output(step0, _mr_output_with_kv(None))
            # Blocked/unknown is not drain proof: keep the request and pages
            # held without notifying release or adding references.
            assert req_id in harness.scheduler.requests
            assert req.status == RequestStatus.FINISHED_ABORTED
            assert blocked_hook == []
            assert not harness.scheduler.failed_recving_kv_req_ids
            assert not harness.scheduler.finished_recving_kv_req_ids
            assert {
                bid: block_pool.blocks[bid].ref_cnt
                for group in held_blocks
                for bid in group
            } == refs_before
            assert {
                bid for bid, block in enumerate(block_pool.blocks) if block.ref_cnt > 0
            } == set(refs_before)
            step_empty = harness.scheduler.schedule()
            assert step_empty.num_scheduled_tokens == {}

        # Late confirmation proves safety/drain/isolation and reclaims pages.
        gate_state["value"] = late_state
        harness.scheduler.update_from_output(step0, _mr_output_with_kv(None))
        assert req_id not in harness.scheduler.requests
        assert blocked_hook == [req_id]
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
    finally:
        harness.shutdown()


def test_host_staging_injected_gate_cancel_blocked_reuses_connector_delayed_release(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    harness, tokens, _warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-host-cancel-delayed",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = harness.nixl_scheduler
    gate_state = {"value": "pending"}
    blocked_hook: list[str] = []
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda req_id: blocked_hook.append(req_id),
        raising=False,
    )
    monkeypatch.setattr(
        nixl_sched,
        "store_load_recovery_gate",
        lambda _req_id: gate_state["value"],
        raising=False,
    )
    try:
        req_id = "req-host-cancel-delayed"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)
        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)

        gate_state["value"] = "blocked"
        harness.scheduler.update_from_output(step0, _mr_output_with_kv(None))
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)
        assert blocked_hook == []

        # The connector's own delayed release (finished_sending) reclaims the
        # blocks through the normal scheduler path; pending recovery state is
        # cleaned up on the same update.
        step1 = harness.scheduler.schedule()
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(KVConnectorOutput(finished_sending={req_id})),
        )
        assert req_id not in harness.scheduler.requests
        assert blocked_hook == [req_id]
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
    finally:
        harness.shutdown()


@pytest.mark.parametrize(
    ("kv_load_failure_policy", "gate_mode"),
    [
        ("recompute", "absent"),
        ("fail", "absent"),
        ("fail", "blocked"),
        ("recompute", "blocked"),
    ],
)
def test_host_staging_injected_gate_blocked_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    kv_load_failure_policy: str,
    gate_mode: str,
) -> None:
    harness, tokens, _warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id=f"p-host-{gate_mode}",
        kv_load_failure_policy=kv_load_failure_policy,
    )
    nixl_sched = harness.nixl_scheduler
    blocked_hook: list[str] = []
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda req_id: blocked_hook.append(req_id),
        raising=False,
    )
    if gate_mode == "blocked":
        monkeypatch.setattr(
            nixl_sched,
            "store_load_recovery_gate",
            lambda _req_id: "blocked",
            raising=False,
        )
    else:
        # Force the legacy bool fallback even when the NIXL overlay provides
        # the new gate API.
        monkeypatch.setattr(nixl_sched, "store_load_recovery_gate", None, raising=False)
    try:
        req_id = "req-host-blocked"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        merged = _trigger_store_failure(harness, step0, req_id)
        result = harness.scheduler.update_from_output(step0, merged)

        assert req.status == RequestStatus.FINISHED_ERROR
        assert req_id not in harness.scheduler.requests
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not nixl_sched.is_store_recovered_request(req_id)
        assert blocked_hook == [req_id]
        _assert_error_output(result, req_id)
        assert not nixl_sched.has_pending_push_work()
        assert not harness.mooncake_scheduler._pinned_saves
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Recovery decision logging: state changes only, no pending poll spam
# ---------------------------------------------------------------------------

_RECOVERY_LOGGER = "vllm_iluvatar.v1.core.sched.kv_load_recovery"
_PATCH_LOGGER = (
    "vllm_iluvatar.ilu_patch.general_patches.kv_transfer.patch_kv_load_failure_recovery"
)
_SCHEDULER_LOGGER = (
    "vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.scheduler"
)


def _records_for(caplog: Any, name: str) -> list[str]:
    return [rec.getMessage() for rec in caplog.records if rec.name == name]


def test_host_staging_recovery_logs_transition_and_no_pending_poll_spam(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    caplog: Any,
) -> None:
    harness, tokens, _warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-host-log-transition",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = harness.nixl_scheduler
    gate_state = {"value": "pending"}
    monkeypatch.setattr(
        nixl_sched,
        "store_load_recovery_gate",
        lambda _req_id: gate_state["value"],
        raising=False,
    )
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda _req_id: None,
        raising=False,
    )
    req_id = "req-host-log-transition"
    try:
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        merged = _trigger_store_failure(harness, step0, req_id)

        caplog.clear()
        with (
            caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER),
            caplog.at_level(logging.INFO, logger=_PATCH_LOGGER),
        ):
            harness.scheduler.update_from_output(step0, merged)
        recovery_msgs = _records_for(caplog, _RECOVERY_LOGGER)
        assert any(
            f"req_id={req_id}" in msg
            and "state=pending" in msg
            and "request_finished=False" in msg
            and "recompute_allowed=True" in msg
            and "decision=hold" in msg
            for msg in recovery_msgs
        ), recovery_msgs
        patch_msgs = _records_for(caplog, _PATCH_LOGGER)
        assert any(
            f"req_id={req_id}" in msg
            and "gate_state=pending" in msg
            and "recompute_allowed=True" in msg
            and "decision=hold" in msg
            for msg in patch_msgs
        ), patch_msgs

        # Repeated pending polls must not emit per-step duplicate logs.
        caplog.clear()
        last_step = None
        with (
            caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER),
            caplog.at_level(logging.INFO, logger=_PATCH_LOGGER),
        ):
            for _ in range(3):
                last_step = harness.scheduler.schedule()
                assert last_step.num_scheduled_tokens == {}
                harness.scheduler.update_from_output(
                    last_step, _mr_output_with_kv(None)
                )
        assert _records_for(caplog, _RECOVERY_LOGGER) == []
        assert _records_for(caplog, _PATCH_LOGGER) == []

        gate_state["value"] = "drained"
        caplog.clear()
        with (
            caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER),
            caplog.at_level(logging.INFO, logger=_SCHEDULER_LOGGER),
        ):
            harness.scheduler.update_from_output(
                last_step or step0, _mr_output_with_kv(None)
            )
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
            and "request_finished=False" in msg
            and "recompute_allowed=True" in msg
            and "decision=rewind_recompute" in msg
            for msg in recovery_msgs
        ), recovery_msgs
        scheduler_msgs = _records_for(caplog, _SCHEDULER_LOGGER)
        assert any(
            f"req_id={req_id}" in msg and "action=suppress_relookup" in msg
            for msg in scheduler_msgs
        ), scheduler_msgs
        assert req.num_computed_tokens == 0
    finally:
        harness.shutdown()


@pytest.mark.parametrize(
    ("kv_load_failure_policy", "gate_value", "expected_reason"),
    [
        ("fail", "drained", "recompute_not_allowed"),
        ("recompute", "blocked", "gate_blocked"),
    ],
)
def test_host_staging_recovery_logs_fail_closed_reason(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    caplog: Any,
    kv_load_failure_policy: str,
    gate_value: str,
    expected_reason: str,
) -> None:
    harness, tokens, _warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id=f"p-host-log-fail-{gate_value}",
        kv_load_failure_policy=kv_load_failure_policy,
    )
    nixl_sched = harness.nixl_scheduler
    monkeypatch.setattr(
        nixl_sched,
        "store_load_recovery_gate",
        lambda _req_id: gate_value,
        raising=False,
    )
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda _req_id: None,
        raising=False,
    )
    req_id = f"req-host-log-fail-{gate_value}"
    try:
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        merged = _trigger_store_failure(harness, step0, req_id)

        caplog.clear()
        with (
            caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER),
            caplog.at_level(logging.INFO, logger=_PATCH_LOGGER),
        ):
            harness.scheduler.update_from_output(step0, merged)
        patch_msgs = _records_for(caplog, _PATCH_LOGGER)
        assert any(
            f"req_id={req_id}" in msg
            and f"gate_state={gate_value}" in msg
            and f"recompute_allowed={kv_load_failure_policy == 'recompute'}" in msg
            and "decision=fail_closed" in msg
            for msg in patch_msgs
        ), patch_msgs
        recovery_msgs = _records_for(caplog, _RECOVERY_LOGGER)
        assert any(
            f"req_id={req_id}" in msg
            and "action=fail_closed" in msg
            and f"reason={expected_reason}" in msg
            for msg in recovery_msgs
        ), recovery_msgs
        assert req.status == RequestStatus.FINISHED_ERROR
        assert req_id not in harness.scheduler.requests
    finally:
        harness.shutdown()


def test_host_staging_recovery_logs_cancel_hold_and_release(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    caplog: Any,
) -> None:
    harness, tokens, _warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-host-log-cancel",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = harness.nixl_scheduler
    gate_state = {"value": "pending"}
    monkeypatch.setattr(
        nixl_sched,
        "store_load_recovery_gate",
        lambda _req_id: gate_state["value"],
        raising=False,
    )
    monkeypatch.setattr(
        nixl_sched,
        "on_store_load_recovery_blocked",
        lambda _req_id: None,
        raising=False,
    )
    req_id = "req-host-log-cancel"
    try:
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)
        assert req_id in harness.scheduler.requests
        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)

        caplog.clear()
        with caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER):
            harness.scheduler.update_from_output(step0, _mr_output_with_kv(None))
            harness.scheduler.update_from_output(step0, _mr_output_with_kv(None))
        recovery_msgs = _records_for(caplog, _RECOVERY_LOGGER)
        hold_msgs = [
            msg
            for msg in recovery_msgs
            if f"req_id={req_id}" in msg
            and "state=pending" in msg
            and "request_finished=True" in msg
            and "decision=hold_after_cancel" in msg
        ]
        assert len(hold_msgs) == 1, recovery_msgs

        gate_state["value"] = "drained"
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=_RECOVERY_LOGGER):
            harness.scheduler.update_from_output(step0, _mr_output_with_kv(None))
        release_records = _records_for(caplog, _RECOVERY_LOGGER)
        release_msgs = [
            msg
            for msg in release_records
            if f"req_id={req_id}" in msg
            and "state=drained" in msg
            and "request_finished=True" in msg
            and "recompute_allowed=True" in msg
            and "decision=release_after_cancel" in msg
        ]
        assert len(release_msgs) == 1, release_records
        assert req_id not in harness.scheduler.requests
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Production gate: real NIXL gate through normal scheduler/worker entry points
# ---------------------------------------------------------------------------


def _require_real_nixl_gate(harness: _PrefillHarness) -> Any:
    nixl_sched = harness.nixl_scheduler
    assert callable(getattr(nixl_sched, "store_load_recovery_gate", None)), (
        "integrated NIXL store_load_recovery_gate must be present"
    )
    return nixl_sched


def _emit_chunk(
    harness: _PrefillHarness,
    req_id: str,
    tokens: list[int],
    *,
    num_computed: int,
    num_scheduled: int,
) -> Any:
    nixl_sched = harness.nixl_scheduler
    kv_cache_manager = harness.scheduler.kv_cache_manager
    request = harness.scheduler.requests[req_id]
    scheduled_end = num_computed + num_scheduled
    block_size = harness.scheduler.block_size
    blocks = kv_cache_manager.get_block_ids(req_id)
    assert list(getattr(nixl_sched, "_chunk_block_sizes", ()) or ()) == [
        block_size
    ] * len(blocks)
    required_blocks = (scheduled_end + block_size - 1) // block_size
    if len(blocks[0]) < required_blocks:
        # Real Scheduler.schedule() allocates slots for the scheduled tokens
        # before build_connector_meta; mirror that allocation so the fixture
        # block table matches the page table the chunk encoder consumes.
        extra_tokens = scheduled_end - request.num_computed_tokens
        assert extra_tokens > 0
        allocated = kv_cache_manager.allocate_slots(
            request, extra_tokens, delay_cache_blocks=True
        )
        assert allocated is not None
        blocks = kv_cache_manager.get_block_ids(req_id)
    assert all(len(group) >= required_blocks for group in blocks)
    new_req = _new_req_data(
        req_id,
        tokens,
        tuple(tuple(group) for group in blocks),
        num_computed=num_computed,
    )
    fake_output = _sched_output(
        new_reqs=[new_req],
        num_scheduled_tokens={req_id: num_scheduled},
    )
    meta = nixl_sched.build_connector_meta(fake_output)
    chunk = getattr(meta, "reqs_to_send_chunked", {}).get(req_id)
    if chunk is not None and chunk.is_last_chunk:
        assert tuple(tuple(group) for group in chunk.local_block_ids) == tuple(
            tuple(group) for group in blocks
        )
    return meta


def _staging_worker_output_meta(
    harness: _PrefillHarness, p_worker: Any, *, rank: int = 0
) -> MultiKVConnectorWorkerMetadata:
    """Assemble one PP rank's worker metadata through the real MultiConnector path."""
    nixl_connector = object.__new__(IluNixlPushConnector)
    nixl_connector.connector_worker = p_worker
    nixl_connector.connector_scheduler = None
    nixl_connector._connector_metadata = None
    wrapper = object.__new__(MultiConnector)
    wrapper._connectors = [nixl_connector, harness.workers[rank]._connectors[1]]
    wrapper._extra_async_saves = {}
    wrapper._connector_metadata = None
    worker_meta = wrapper.build_connector_worker_meta()
    assert isinstance(worker_meta, MultiKVConnectorWorkerMetadata)
    assert len(worker_meta.metadata) == len(harness.scheduler.connector.sub_connectors)
    assert worker_meta.metadata[0] is not None
    return worker_meta


def _drive_probe_round_trip(
    harness: _PrefillHarness,
    p_workers: list[Any],
    req_id: str,
    *,
    deliver_ranks: tuple[int, ...] | None = None,
) -> Any:
    """Run one real PP2 probe step and aggregate both ranks' worker metadata."""
    assert len(p_workers) == harness.pp_size
    ranks = (
        tuple(range(harness.pp_size)) if deliver_ranks is None else tuple(deliver_ranks)
    )
    step = harness.scheduler.schedule()
    assert step.num_scheduled_tokens == {}
    meta = step.kv_connector_metadata
    assert isinstance(meta, MultiKVConnectorMetadata)
    nixl_meta = meta.metadata[0]
    probes = tuple(getattr(nixl_meta, "store_recovery_probes", ()) or ())
    assert req_id in probes
    rank_outputs: list[Any] = []
    for rank in range(harness.pp_size):
        if rank not in ranks:
            rank_outputs.append(_mr_output_with_kv(None))
            continue
        p_worker = p_workers[rank]
        p_worker.start_load_kv(nixl_meta)
        worker_meta = _staging_worker_output_meta(harness, p_worker, rank=rank)
        nixl_worker_meta = worker_meta.metadata[0]
        staging_states = getattr(nixl_worker_meta, "staging_states", None)
        assert isinstance(staging_states, dict)
        assert req_id in staging_states
        staging_state_ranks = getattr(nixl_worker_meta, "staging_state_ranks", None)
        assert isinstance(staging_state_ranks, dict)
        assert staging_state_ranks.get(req_id) == {rank}
        rank_outputs.append(
            _mr_output_with_kv(KVConnectorOutput(kv_connector_worker_meta=worker_meta))
        )
    merged = KVOutputAggregator(expected_finished_count=harness.pp_size).aggregate(
        rank_outputs
    )
    assert merged is not None
    assert merged.kv_connector_output is not None
    merged_meta = merged.kv_connector_output.kv_connector_worker_meta
    assert isinstance(merged_meta, MultiKVConnectorWorkerMetadata)
    merged_nixl_meta = merged_meta.metadata[0]
    merged_ranks = getattr(merged_nixl_meta, "staging_state_ranks", None)
    assert isinstance(merged_ranks, dict)
    assert merged_ranks.get(req_id) == set(ranks)
    merged_states = getattr(merged_nixl_meta, "staging_states", None)
    assert isinstance(merged_states, dict)
    assert req_id in merged_states
    harness.scheduler.update_from_output(step, merged)
    return step


class _ControllableStagePipeline:
    def __init__(self, *, auto_complete: bool) -> None:
        self.plan = SimpleNamespace(layer_to_group={"layer0": 0, "layer1": 1})
        self.auto_complete = auto_complete
        self.started = threading.Event()
        self.submits: list[Any] = []
        self.futures: list[Future] = []
        self.shutdown_called = False

    def submit(
        self,
        layers: Any,
        block_ids: list[int],
        first_page: int,
        num_valid: int,
        ready_event: Any,
    ) -> list[Future]:
        self.started.set()
        self.submits.append(
            (tuple(layers), tuple(block_ids), first_page, num_valid, ready_event)
        )
        future: Future = Future()
        if self.auto_complete:
            future.set_result(None)
        self.futures.append(future)
        return [future]

    def release(self) -> None:
        for future in self.futures:
            if not future.done():
                future.set_result(None)

    def shutdown(self) -> None:
        self.shutdown_called = True


def _start_stager(
    monkeypatch: pytest.MonkeyPatch, p_worker: Any, *, auto_complete: bool
) -> tuple[HostWireStager, _ControllableStagePipeline]:
    monkeypatch.setattr(
        stager_mod,
        "current_platform",
        SimpleNamespace(set_device=lambda _device_id: None),
    )
    pipeline = _ControllableStagePipeline(auto_complete=auto_complete)
    stager = HostWireStager(
        pipeline=pipeline,
        pool=SimpleNamespace(),
        stage_inbox=p_worker._stage_inbox,
        writer_inbox=p_worker._chunk_inbox,
        writer_wake=p_worker._push_writer_wake,
        device_id=0,
    )
    stager.start()
    return stager, pipeline


def _stop_stager(pipeline: _ControllableStagePipeline, stager: HostWireStager) -> None:
    pipeline.release()
    stager.stop()
    stager.join(timeout=2.0)


def _wait_until(predicate: Any, *, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def test_host_staging_production_gate_started_d2h_and_frozen_submission(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    harness, tokens, warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-prod-d2h",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = _require_real_nixl_gate(harness)
    p_workers = _make_staging_workers(harness, nixl_sched)
    p_worker = p_workers[0]
    stager = None
    pipeline = None
    try:
        req_id = "req-prod-d2h"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert step0.num_scheduled_tokens == {}
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        # Old generation handed a first chunk to the host stager.
        old_meta = _emit_chunk(
            harness, req_id, tokens, num_computed=0, num_scheduled=BLOCK_SIZE
        )
        assert req_id in old_meta.reqs_to_send_chunked
        p_worker.start_load_kv(old_meta)
        p_worker.finish_chunked_bulk_forward()
        stager, pipeline = _start_stager(monkeypatch, p_worker, auto_complete=False)
        assert pipeline.started.wait(timeout=2.0)
        assert _wait_until(lambda: len(pipeline.futures) >= 2)
        assert not any(future.done() for future in pipeline.futures)
        assert getattr(p_worker, "_stage_active", {}).get(req_id, 0) >= 1
        assert p_worker.request_staging_safe_state(req_id)["safe"] is False

        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert req_id in harness.scheduler.requests
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        _assert_blocks_held(harness, held_blocks)
        assert nixl_sched._store_recovery_gate.is_fenced(req_id)

        # A frozen request refuses new chunk submission while recovery runs.
        frozen_meta = _emit_chunk(
            harness,
            req_id,
            tokens,
            num_computed=0,
            num_scheduled=2 * BLOCK_SIZE,
        )
        assert req_id not in getattr(frozen_meta, "reqs_to_send_chunked", {})

        # Started D2H keeps the real gate pending; blocks stay held. The
        # second PP rank has no DMA for this request but still answers the
        # probe fence with a safe state that cannot release the gate alone.
        _drive_probe_round_trip(harness, p_workers, req_id)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)
        assert nixl_sched._store_recovery_gate.gate_states.get(req_id) == "pending"
        assert p_worker.request_staging_safe_state(req_id)["safe"] is False
        assert p_workers[1].request_staging_safe_state(req_id)["safe"] is True
        assert req_id in p_workers[1]._wr.fenced_stage_reqs

        # D2H finishes; the fenced writer handoff is dropped and probe drains.
        pipeline.release()
        assert _wait_until(
            lambda: not getattr(p_worker, "_stage_active", {}).get(req_id)
        )
        # Rank 0 alone reports drained, but the missing second rank keeps the
        # gate pending and the pages held.
        _drive_probe_round_trip(harness, p_workers, req_id, deliver_ranks=(0,))
        assert nixl_sched._store_recovery_gate.gate_states.get(req_id) == "pending"
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)
        # Both PP ranks report: rank 0 drained + rank 1 safe -> drained.
        _drive_probe_round_trip(harness, p_workers, req_id)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert req_id in harness.scheduler.failed_recving_kv_req_ids
        assert req_id in harness.scheduler.finished_recving_kv_req_ids
        assert nixl_sched.is_store_recovered_request(req_id)
        assert not nixl_sched._store_recovery_gate.is_fenced(req_id)
        _stop_stager(pipeline, stager)
        stager = None
        pipeline = None

        step1 = harness.scheduler.schedule()
        _assert_local_prefix_recovered(harness, req_id, step1, warm_blocks)
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        p_worker.start_load_kv(nixl_meta1)
        p_worker.finish_chunked_bulk_forward()
        stage = p_worker._stage_inbox.get_nowait()
        chunk = nixl_meta1.reqs_to_send_chunked[req_id]
        assert stage.request_id == req_id
        assert stage.quant_block_ids == chunk.quant_block_ids
        assert stage.requantize_block_ids == chunk.requantize_block_ids
        assert p_worker._stage_inbox.empty()
        assert p_worker._wr.stage_gen(req_id) >= 1
    finally:
        if stager is not None and pipeline is not None:
            _stop_stager(pipeline, stager)
        for worker in p_workers:
            worker._recovery.shutdown()
        harness.shutdown()


def test_host_staging_production_gate_queued_write_and_late_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    harness, tokens, warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-prod-queued",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = _require_real_nixl_gate(harness)
    p_workers = _make_staging_workers(harness, nixl_sched)
    p_worker = p_workers[0]
    stager = None
    pipeline = None
    try:
        req_id = "req-prod-queued"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert step0.num_scheduled_tokens == {}

        old_meta = _emit_chunk(
            harness,
            req_id,
            tokens,
            num_computed=HIT_TOKENS,
            num_scheduled=PROMPT_TOKENS - HIT_TOKENS,
        )
        assert req_id in old_meta.reqs_to_send_chunked
        p_worker.start_load_kv(old_meta)
        p_worker.finish_chunked_bulk_forward()
        stager, pipeline = _start_stager(monkeypatch, p_worker, auto_complete=True)
        assert pipeline.started.wait(timeout=2.0)
        assert _wait_until(
            lambda: getattr(p_worker, "_chunk_queued", {}).get(req_id, 0) >= 1
        )
        assert _wait_until(
            lambda: not getattr(p_worker, "_stage_active", {}).get(req_id)
        )
        old_task = p_worker._chunk_inbox.get_nowait()
        p_worker._chunk_inbox.put(old_task)
        assert p_worker.request_staging_safe_state(req_id)["safe"] is False

        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_id in harness.scheduler.requests
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        _assert_blocks_held(harness, held_blocks)

        # Queued (unsubmitted) WRITE keeps the real gate pending; the second
        # PP rank answers the probe fence without DMA.
        _drive_probe_round_trip(harness, p_workers, req_id)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)
        assert nixl_sched._store_recovery_gate.gate_states.get(req_id) == "pending"
        assert p_worker.request_staging_safe_state(req_id)["safe"] is False
        assert p_workers[1].request_staging_safe_state(req_id)["safe"] is True
        assert req_id in p_workers[1]._wr.fenced_stage_reqs

        # The fenced queued task is dropped and the probe reports drained.
        p_worker._drain_chunk_inbox()
        assert getattr(p_worker, "_chunk_queued", {}).get(req_id, 0) == 0
        _drive_probe_round_trip(harness, p_workers, req_id)
        assert req.num_computed_tokens == 0
        assert nixl_sched.is_store_recovered_request(req_id)
        _stop_stager(pipeline, stager)
        stager = None
        pipeline = None

        step1 = harness.scheduler.schedule()
        _assert_local_prefix_recovered(harness, req_id, step1, warm_blocks)
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        p_worker.start_load_kv(nixl_meta1)
        p_worker.finish_chunked_bulk_forward()
        fresh_stage = p_worker._stage_inbox.get_nowait()
        assert fresh_stage.request_id == req_id
        assert p_worker._wr.stage_gen(req_id) >= 1
        p_worker._stage_inbox.put(fresh_stage)

        # Late completion from the old generation cannot submit or release
        # the new execution.
        p_worker._chunk_inbox.put(old_task)
        p_worker._drain_chunk_inbox()
        assert p_worker._chunk_inbox.empty()
        assert not p_worker._sending_transfers.get(req_id)
        assert p_worker._stage_inbox.get_nowait() is fresh_stage
        assert p_worker._stage_inbox.empty()
        _assert_blocks_held(harness, held_blocks)
    finally:
        if stager is not None and pipeline is not None:
            _stop_stager(pipeline, stager)
        for worker in p_workers:
            worker._recovery.shutdown()
        harness.shutdown()


def test_host_staging_production_gate_inflight_write_holds_until_drained(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    harness, tokens, warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-prod-write",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = _require_real_nixl_gate(harness)
    p_workers = _make_staging_workers(harness, nixl_sched)
    p_worker = p_workers[0]
    submitted: list[tuple[str, Any]] = []

    def _fake_xfer_blocks_for_req(req_id: str, meta: Any) -> None:
        handle = object()
        submitted.append((req_id, handle))
        with p_worker._sending_transfers_lock:
            p_worker._sending_transfers.setdefault(req_id, []).append(handle)
        p_worker._wr.note_submit(req_id, handle)

    p_worker._xfer_blocks_for_req = _fake_xfer_blocks_for_req
    stager = None
    pipeline = None
    try:
        req_id = "req-prod-write"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert step0.num_scheduled_tokens == {}

        reg = dict(
            _sample_push_reg(req_id, decode_engine_id="eng-d0"),
            decode_tp_size=1,
            local_block_ids=(
                tuple(range(1000, 1300)),
                tuple(range(2000, 2300)),
            ),
        )
        p_worker._wr.generation_info[req_id] = {
            "epoch": "",
            "reg_seq": None,
            "engine": "eng-d0",
            "remote_request_id": req_id,
            "generation": 0,
            "submitted": False,
            "submit_ambiguous": False,
            "registration": reg,
        }
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg)
        )
        old_meta = _emit_chunk(
            harness,
            req_id,
            tokens,
            num_computed=HIT_TOKENS,
            num_scheduled=PROMPT_TOKENS - HIT_TOKENS,
        )
        p_worker.start_load_kv(old_meta)
        p_worker.finish_chunked_bulk_forward()
        stager, pipeline = _start_stager(monkeypatch, p_worker, auto_complete=True)
        assert pipeline.started.wait(timeout=2.0)
        assert _wait_until(
            lambda: getattr(p_worker, "_chunk_queued", {}).get(req_id, 0) >= 1
        )
        p_worker._drain_chunk_inbox()
        assert _wait_until(lambda: bool(submitted))
        assert p_worker._sending_transfers.get(req_id)
        assert p_worker.request_staging_safe_state(req_id)["inflight"] is True
        _stop_stager(pipeline, stager)
        stager = None
        pipeline = None

        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_id in harness.scheduler.requests
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        _assert_blocks_held(harness, held_blocks)

        # In-flight WRITE keeps the real gate pending with blocks held; the
        # second PP rank answers the fence without DMA.
        _drive_probe_round_trip(harness, p_workers, req_id)
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)
        assert nixl_sched._store_recovery_gate.gate_states.get(req_id) == "pending"
        assert p_worker.request_staging_safe_state(req_id)["safe"] is False
        assert p_workers[1].request_staging_safe_state(req_id)["safe"] is True
        assert req_id in p_workers[1]._wr.fenced_stage_reqs

        # Native completion drains the WRITE and the probe reports drained.
        handle = p_worker._sending_transfers[req_id][0]
        with p_worker._sending_transfers_lock:
            p_worker._sending_transfers.pop(req_id, None)
        p_worker._wr.note_handle_terminal(handle, True)
        _drive_probe_round_trip(harness, p_workers, req_id)
        assert req.num_computed_tokens == 0
        assert nixl_sched.is_store_recovered_request(req_id)

        step1 = harness.scheduler.schedule()
        _assert_local_prefix_recovered(harness, req_id, step1, warm_blocks)
    finally:
        if stager is not None and pipeline is not None:
            _stop_stager(pipeline, stager)
        for worker in p_workers:
            worker._recovery.shutdown()
        harness.shutdown()


def test_host_staging_production_gate_cancel_pending_holds_until_drained(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    harness, tokens, _warm_blocks = _make_host_staging_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-prod-cancel",
        kv_load_failure_policy="recompute",
    )
    nixl_sched = _require_real_nixl_gate(harness)
    p_workers = _make_staging_workers(harness, nixl_sched)
    p_worker = p_workers[0]
    stager = None
    pipeline = None
    try:
        req_id = "req-prod-cancel"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        old_meta = _emit_chunk(
            harness, req_id, tokens, num_computed=0, num_scheduled=BLOCK_SIZE
        )
        p_worker.start_load_kv(old_meta)
        p_worker.finish_chunked_bulk_forward()
        stager, pipeline = _start_stager(monkeypatch, p_worker, auto_complete=False)
        assert pipeline.started.wait(timeout=2.0)
        assert _wait_until(lambda: len(pipeline.futures) >= 2)
        assert not any(future.done() for future in pipeline.futures)

        merged = _trigger_store_failure(harness, step0, req_id)
        harness.scheduler.update_from_output(step0, merged)
        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
        assert req.status == RequestStatus.FINISHED_ABORTED
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        _assert_blocks_held(harness, held_blocks)

        # Pending cancel holds blocks while D2H is unresolved; the second PP
        # rank answers the probe fence with a safe state.
        assert req_id in pending_preoutput_recovery_ids(harness.scheduler)
        _drive_probe_round_trip(harness, p_workers, req_id)
        assert req_id in pending_preoutput_recovery_ids(harness.scheduler)
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)
        assert nixl_sched._store_recovery_gate.gate_states.get(req_id) == "pending"
        assert p_worker.request_staging_safe_state(req_id)["safe"] is False
        assert p_workers[1].request_staging_safe_state(req_id)["safe"] is True
        assert req_id in p_workers[1]._wr.fenced_stage_reqs

        pipeline.release()
        assert _wait_until(
            lambda: not getattr(p_worker, "_stage_active", {}).get(req_id)
        )
        # Rank 0 alone reports drained, but the missing second rank keeps the
        # gate pending and the aborted request's pages held.
        _drive_probe_round_trip(harness, p_workers, req_id, deliver_ranks=(0,))
        assert nixl_sched._store_recovery_gate.gate_states.get(req_id) == "pending"
        assert req_id in pending_preoutput_recovery_ids(harness.scheduler)
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)
        # Both PP ranks report drained: preoutput recovery clears its pending
        # state and defers _free_blocks to NIXL's delayed-release path so a
        # subsequent worker finished_sending cannot crash with double-free.
        assert nixl_sched.has_delayed_release(req_id)
        _drive_probe_round_trip(harness, p_workers, req_id)
        assert req_id not in pending_preoutput_recovery_ids(harness.scheduler)
        assert req_id in harness.scheduler.requests
        _assert_blocks_held(harness, held_blocks)

        # Workers finish draining aborted chunk send and report finished_sending.
        release_step = harness.scheduler.schedule()
        # After cancel-drain release + populate_meta (inside schedule()), all
        # gate tables must be cleaned up with zero leak.
        gate = nixl_sched._store_recovery_gate
        assert req_id not in gate.cancel_drain_reqs
        assert req_id not in gate.fenced
        assert req_id not in gate.gate_states
        assert req_id not in gate.had_chunks_reqs
        assert req_id not in gate.probe_fences
        assert gate.is_gate_active(req_id) is False
        rank_done = [
            _mr_output_with_kv(KVConnectorOutput(finished_sending={req_id}))
            for _ in range(harness.pp_size)
        ]
        merged_done = KVOutputAggregator(
            expected_finished_count=harness.pp_size
        ).aggregate(rank_done)
        assert merged_done is not None
        harness.scheduler.update_from_output(release_step, merged_done)
        assert req_id not in harness.scheduler.requests
        assert req_id not in getattr(nixl_sched, "_aborted_chunk_send_inflight", set())
        assert req_id not in getattr(nixl_sched, "_reqs_need_send", {})
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
    finally:
        if stager is not None and pipeline is not None:
            _stop_stager(pipeline, stager)
        for worker in p_workers:
            worker._recovery.shutdown()
        harness.shutdown()
