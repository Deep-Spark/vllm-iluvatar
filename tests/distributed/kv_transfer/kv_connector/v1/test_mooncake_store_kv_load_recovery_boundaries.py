# SPDX-License-Identifier: Apache-2.0
"""Supplemental CPU boundary regressions for AILFP-76 Store load recovery.

These cases cover the safety boundaries requested by the REVIEW DESIGN (D10)
and FIX ALIGN designs while keeping the frozen 20-case module untouched:

* D-side cancellation / registration expiry reported through the real NIXL
  worker metadata path must block recovery (fail closed).
* Exhausted recovery time budget must fail closed with no chunk emitted.
* Abort before and after a recovered chunk must follow the existing
  release / chunk-abort paths without resurrecting or leaking blocks.
* Host-staging retains the default failure behavior for persistent Store
  errors; a successful Store retry still queues the normal staging work.
* A shared local prefix owned by another request survives recovery with
  correct refcounts and zeroing.

They reuse the real Scheduler, MultiConnector, Mooncake connector scheduler and
worker, KVOutputAggregator and NIXL push scheduler from the production tree.
Only the Mooncake Store backend and native NIXL transport are faked, exactly as
in ``test_mooncake_store_kv_load_recovery.py``. No GPU/RDMA/weights are used.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorMetadata,
    MultiKVConnectorWorkerMetadata,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
    _make_d_worker,
    _make_p_worker,
    _sample_push_reg,
)
from tests.distributed.kv_transfer.kv_connector.v1.test_mooncake_store_kv_load_recovery import (
    BLOCK_SIZE,
    HIT_TOKENS,
    NUM_BLOCKS,
    PROMPT_TOKENS,
    _batch_get_lengths_since,
    _count_lookup_calls,
    _decode_prefill_params,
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
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    encode_push_reg_wire,
    parse_push_notif,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    base_worker as base_worker_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    chunk_tracker as chunk_tracker_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    push_scheduler as push_scheduler_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    push_worker as push_worker_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    recovery as recovery_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.connector import (
    IluNixlPushConnector,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    ChunkPushReqMeta,
    IluNixlPushConnectorMetadata,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    PUSH_REG_NOTIF_PREFIX,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.recovery import (
    RegistrationRecovery,
)
from vllm_iluvatar.ilu_patch.general_patches.kv_transfer import (
    patch_kv_load_failure_recovery,
    patch_multi_connector_kv_events,
)

_LOCAL_PREFIX_TOKENS = 128 * BLOCK_SIZE  # 2048 tokens shared by two requests
_REMAINING_TOKENS = PROMPT_TOKENS - _LOCAL_PREFIX_TOKENS  # 2064


@pytest.fixture(scope="module", autouse=True)
def _plugin_entry_points() -> None:
    patch_kv_load_failure_recovery.register()
    patch_multi_connector_kv_events.register()
    apply_kv_transfer_registrations()


@pytest.fixture(autouse=True)
def _cpu_runner_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")


def _make_p_worker_with_recovery(
    extra_config: dict[str, Any] | None = None,
) -> Any:
    worker = _make_p_worker()
    worker.kv_transfer_config.kv_connector_extra_config = dict(extra_config or {})
    worker._empty_producer_rank = False
    worker._ensure_handshake = lambda *args, **kwargs: None
    worker._engine_last_active = {}
    worker.nixl_wrapper = SimpleNamespace(send_notif=lambda *args, **kwargs: None)
    worker._worker_global_rank = 0
    worker._recovery = RegistrationRecovery(worker)
    return worker


def _load_fail_both_ranks(
    harness: _PrefillHarness,
    metadata: Any,
    *,
    fail_count: int = 112,
) -> Any:
    harness.prepare_rank_load(0, metadata, _FailPlan(fail_count, persistent=True))
    out0 = harness.collect_rank_output(0)
    harness.prepare_rank_load(1, metadata, _FailPlan(fail_count, persistent=True))
    out1 = harness.collect_rank_output(1)
    agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
    merged = agg.aggregate([out0, out1])
    assert merged is not None
    return merged


def _make_d_recovery_worker(
    req_id: str,
    *,
    epoch: str,
    deadline: float,
) -> tuple[Any, list[tuple[str, bytes]]]:
    """Real D push worker with a legacy RegistrationRecovery receive state."""
    d_worker = _make_d_worker()
    d_worker._push_reg_retried_reqs = set()
    d_worker._recv_deadlines[req_id] = deadline
    d_worker._recving_metadata[req_id] = SimpleNamespace(
        remote=SimpleNamespace(request_id=req_id, engine_id="eng-p0"),
        local_block_ids=(),
    )
    sent: list[tuple[str, bytes]] = []
    d_worker.nixl_wrapper = SimpleNamespace(
        send_notif=lambda agent, notif_msg=None: sent.append((agent, notif_msg)),
        get_new_notifs=lambda: {},
    )
    d_worker._recovery = RegistrationRecovery(d_worker)
    d_worker._recovery.activate(req_id, epoch, deadline)
    reg = dict(
        _sample_push_reg(req_id),
        decode_engine_id=d_worker.engine_id,
        remote_engine_id="eng-p0",
        remote_host="127.0.0.1",
        remote_port=6600,
        remote_tp_size=1,
        remote_pp_size=1,
        remote_pp_split="",
        local_block_ids=((10, 11),),
        allocation_epoch=epoch,
    )
    assert d_worker._recovery.start(reg, {0: "agent-p0-r0"})
    return d_worker, sent


def _finish_warmup_prefill(harness: _PrefillHarness, request: Any) -> Any:
    """Prefill a plain request so its blocks are cached, then finish it."""
    harness.scheduler.add_request(request)
    step = harness.scheduler.schedule()
    assert request.status == RequestStatus.RUNNING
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
    return step


# ---------------------------------------------------------------------------
# D-side cancel / registration expiry provenance
# ---------------------------------------------------------------------------


def test_d_cancel_active_recv_blocks_store_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A D cancel of the active receive must block Store-load recovery."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-dcancel",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-dcancel": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-dcancel",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    p_worker = _make_p_worker_with_recovery()
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-dcancel"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        # D registers its blocks, then cancels the active receive on the P
        # worker. The real worker metadata path carries the cancellation.
        cancel_acks: list[tuple[str, str, int]] = []
        p_worker._emit_cancel_ack_notif = (
            lambda rid, eid, rkey, epoch=None: cancel_acks.append((rid, eid, rkey))
        )
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(_sample_push_reg(req_id))
        )
        assert req_id in p_worker._pending_d_registrations
        cancel_reg = _sample_push_reg(req_id, notify_release_only=True)
        cancel_reg["cancel_active_recv"] = True
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg)
        )
        assert not p_worker._pending_d_registrations
        assert cancel_acks == [(req_id, "eng-d0", 0), (req_id, "eng-d0", 1)]
        assert ("eng-d0", req_id, None) in p_worker._cancelled_d_regs
        safety_meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=p_worker)
        )
        harness.nixl_stubs[0].build_connector_worker_meta = lambda: safety_meta

        merged = _load_fail_both_ranks(harness, meta0, fail_count=112)
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {req_id}
        assert kv_out.failed_recving == {req_id}
        harness.scheduler.update_from_output(step0, merged)

        assert req.status == RequestStatus.FINISHED_ERROR
        assert req_id not in harness.scheduler.requests
        assert len(lookup_calls) == 1
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {}
        nixl_meta = step1.kv_connector_metadata.metadata[0]
        assert req_id not in nixl_meta.reqs_to_send_chunked
        assert req_id in nixl_meta.reqs_not_processed
        assert req_id not in harness.nixl_scheduler._chunk_committed
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not getattr(
            harness.nixl_scheduler, "_store_recovery_blocked_reqs", set()
        )
    finally:
        p_worker._recovery.shutdown()
        harness.shutdown()


def test_d_registration_expiry_blocks_store_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """An expired P-side D receipt must block Store-load recovery."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-dexpire",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-dexpire": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-dexpire",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    p_worker = _make_p_worker_with_recovery({"push_registration_max_retries": 2})
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-dexpire"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        epoch = "a" * 32
        recovery = p_worker._recovery
        recovery.activate(req_id, epoch, 480.0)
        reg_data = dict(
            _sample_push_reg(req_id),
            decode_tp_size=1,
            remote_engine_id="eng-p0",
            remote_host="127.0.0.1",
            remote_port=6600,
            remote_tp_size=1,
            remote_pp_size=1,
            remote_block_starts=[0],
            local_block_ids=[[10, 11]],
            allocation_epoch=epoch,
            reg_epoch=epoch,
            reg_seq=1,
        )
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg_data)
        )
        assert req_id in p_worker._pending_d_registrations
        assert len(recovery.receipts) == 1
        receipt = next(iter(recovery.receipts.values()))
        # Expire the unmatched P-side receipt: the pending D registration is
        # dropped and the expiry is reported through worker metadata.
        recovery._expire_receipts(receipt.expires + 1.0)
        assert not recovery.receipts
        assert req_id not in p_worker._pending_d_registrations
        safety_meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=p_worker)
        )
        harness.nixl_stubs[0].build_connector_worker_meta = lambda: safety_meta

        merged = _load_fail_both_ranks(harness, meta0, fail_count=112)
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {req_id}
        assert kv_out.failed_recving == {req_id}
        harness.scheduler.update_from_output(step0, merged)

        assert req.status == RequestStatus.FINISHED_ERROR
        assert req_id not in harness.scheduler.requests
        assert len(lookup_calls) == 1
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {}
        nixl_meta = step1.kv_connector_metadata.metadata[0]
        assert req_id not in nixl_meta.reqs_to_send_chunked
        assert req_id in nixl_meta.reqs_not_processed
        assert req_id not in harness.nixl_scheduler._chunk_committed
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not getattr(
            harness.nixl_scheduler, "_store_recovery_blocked_reqs", set()
        )
    finally:
        p_worker._recovery.shutdown()
        harness.shutdown()


# ---------------------------------------------------------------------------
# Recovery time budget
# ---------------------------------------------------------------------------


def test_recovery_time_budget_exhausted_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Elapsed time + recovery margin beyond the registration timeout fails closed."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-budget",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-budget": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-budget",
        cluster=cluster,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=30.0,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-budget"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        merged = _load_fail_both_ranks(harness, meta0, fail_count=112)
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {req_id}
        assert kv_out.failed_recving == {req_id}
        harness.scheduler.update_from_output(step0, merged)

        assert req.status == RequestStatus.FINISHED_ERROR
        assert req_id not in harness.scheduler.requests
        assert len(lookup_calls) == 1
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {}
        nixl_meta = step1.kv_connector_metadata.metadata[0]
        assert req_id not in nixl_meta.reqs_to_send_chunked
        assert req_id in nixl_meta.reqs_not_processed
        assert req_id not in harness.nixl_scheduler._chunk_committed
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
    finally:
        harness.shutdown()


def test_recovery_budget_exhausted_before_chunk_emits_abort(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Recovery passes at failure time, then the budget expires before emit.

    P must not emit a chunk or legacy finished blocks, must notify D through
    the existing no-send abort path (``reqs_not_processed`` -> worker :ERR or
    tombstone), and must release its source blocks immediately.
    """
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-budget-emit",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-budget-emit": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-budget-emit",
        cluster=cluster,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=100.0,
    )
    clock = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(
        push_scheduler_mod,
        "time",
        SimpleNamespace(
            perf_counter=lambda: clock.t,
            monotonic=lambda: clock.t,
            sleep=lambda _seconds: None,
        ),
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-budget-emit"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=1,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        # elapsed=30s: 30 + margin(60) < 100 -> recovery is allowed.
        clock.t = 1030.0
        merged = _load_fail_both_ranks(harness, meta0, fail_count=112)
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {req_id}
        assert kv_out.failed_recving == {req_id}
        harness.scheduler.update_from_output(step0, merged)
        assert req_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert len(lookup_calls) == 1

        # elapsed=50s: 50 + margin(60) >= 100 -> first chunk must be refused.
        clock.t = 1050.0
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        assert req.status == RequestStatus.RUNNING
        assert len(lookup_calls) == 1
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        assert req_id not in nixl_meta1.reqs_to_send_chunked
        assert req_id not in harness.nixl_scheduler._chunk_committed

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
        save_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert save_meta is not None
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(
                KVConnectorOutput(kv_connector_worker_meta=save_meta),
                req_ids=[req_id],
                sampled_token_ids=[[7]],
            ),
        )

        # The recomputed request finished without emitting any chunk: P must
        # notify D and release its blocks instead of leaving D waiting.
        assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert req_id not in harness.scheduler.requests
        nixl_sched = harness.nixl_scheduler
        assert not nixl_sched.has_pending_push_work()
        assert req_id not in nixl_sched._finished_request_blocks
        assert req_id not in nixl_sched._reqs_need_send
        assert req_id not in nixl_sched._newly_finished_push_blocks
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)

        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {}
        nixl_meta2 = step2.kv_connector_metadata.metadata[0]
        assert req_id in nixl_meta2.reqs_not_processed
        assert req_id not in nixl_meta2.reqs_to_send_chunked
        assert req_id not in nixl_meta2.reqs_to_send
        assert req_id not in getattr(nixl_meta2, "push_finished_blocks", {})

        # Feed the emitted metadata to the real P worker with a pending D
        # registration: the no-send abort path must send :ERR to both D ranks.
        p_worker = _make_p_worker_with_recovery()
        sent: list[tuple[str, bytes]] = []
        p_worker.nixl_wrapper = SimpleNamespace(
            send_notif=lambda agent, notif_msg: sent.append((agent, notif_msg))
        )
        p_worker.transfer_topo = SimpleNamespace(
            tp_ratio=lambda _n: 1,
            get_engine_info=lambda _eid: SimpleNamespace(remote_tp_size=2),
        )
        p_worker._effective_pp_producers_for_remote = lambda _eid, _rpp: 1
        p_worker._remote_agents = {"decode-0": {0: "agent-d0-r0", 1: "agent-d0-r1"}}
        reg = dict(
            _sample_push_reg(req_id),
            decode_engine_id="decode-0",
            local_block_ids=((10, 11),),
        )
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg)
        )
        assert req_id in p_worker._pending_d_registrations
        p_worker.start_load_kv(nixl_meta2)
        rid, is_chunk = p_worker._abort_err_inbox.get_nowait()
        assert (rid, is_chunk) == (req_id, False)
        p_worker._handle_aborted_send_on_writer(rid, is_chunk_aborted=is_chunk)
        statuses = sorted(
            (agent, parsed.req_id, parsed.status)
            for agent, notif in sent
            for parsed in [parse_push_notif(notif.decode())]
        )
        assert statuses == [
            ("agent-d0-r0", req_id, "ERR"),
            ("agent-d0-r1", req_id, "ERR"),
        ]
        assert not p_worker._pending_d_registrations

        # D-side observability: feed the real P :ERR into a real
        # RegistrationRecovery.consume and observe the terminal notification
        # without waiting for D's registration timeout.
        epoch = "c" * 32
        deadline = time.perf_counter() + 480.0
        d_worker, d_sent = _make_d_recovery_worker(
            req_id, epoch=epoch, deadline=deadline
        )
        try:
            assert d_sent and d_sent[0][0] == "agent-p0-r0"
            assert d_sent[0][1].startswith(PUSH_REG_NOTIF_PREFIX)
            assert d_worker._recovery.consume(sent[0][1], "agent-p0-r0") is True
            d_res = d_worker.get_transfer_results()
            assert d_res.finished_recving == {req_id}
            assert d_res.failed_recving == {req_id}
            rid_s, epoch_s, safe = d_worker._recovery.safety.get_nowait()
            assert (rid_s, epoch_s, safe) == (req_id, epoch, False)
        finally:
            d_worker._recovery.shutdown()

        # Tombstone path: if D has not registered yet, a later PUSH_REG must
        # still receive :ERR immediately instead of waiting for a chunk.
        tomb_worker = _make_p_worker_with_recovery()
        tomb_sent: list[tuple[str, bytes]] = []
        tomb_worker.nixl_wrapper = SimpleNamespace(
            send_notif=lambda agent, notif_msg: tomb_sent.append((agent, notif_msg))
        )
        tomb_worker.transfer_topo = SimpleNamespace(
            tp_ratio=lambda _n: 1,
            get_engine_info=lambda _eid: SimpleNamespace(remote_tp_size=2),
        )
        tomb_worker._effective_pp_producers_for_remote = lambda _eid, _rpp: 1
        tomb_worker._remote_agents = {"decode-0": {0: "agent-d0-r0", 1: "agent-d0-r1"}}
        tomb_worker.start_load_kv(nixl_meta2)
        rid, is_chunk = tomb_worker._abort_err_inbox.get_nowait()
        assert (rid, is_chunk) == (req_id, False)
        tomb_worker._handle_aborted_send_on_writer(rid, is_chunk_aborted=is_chunk)
        assert not tomb_sent
        late_reg = dict(
            _sample_push_reg(req_id),
            decode_engine_id="decode-0",
            local_block_ids=((10, 11),),
        )
        tomb_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(late_reg)
        )
        late_statuses = sorted(
            (agent, parsed.req_id, parsed.status)
            for agent, notif in tomb_sent
            for parsed in [parse_push_notif(notif.decode())]
        )
        assert late_statuses == [
            ("agent-d0-r0", req_id, "ERR"),
            ("agent-d0-r1", req_id, "ERR"),
        ]
        assert not tomb_worker._pending_d_registrations
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Abort timing around recovery
# ---------------------------------------------------------------------------


def test_abort_after_recovery_before_reschedule_releases_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Aborting a recovered request before reschedule must not resurrect it."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-abort-pre",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-abort-pre": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-abort-pre",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-abort-pre"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        merged = _load_fail_both_ranks(harness, meta0, fail_count=112)
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.failed_recving == {req_id}
        harness.scheduler.update_from_output(step0, merged)

        assert req_id in harness.scheduler.requests, (
            "recovered Store failure must keep the request before abort"
        )
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert req_id in harness.scheduler.failed_recving_kv_req_ids
        assert req_id in harness.scheduler.finished_recving_kv_req_ids
        assert harness.scheduler.kv_cache_manager.get_block_ids(req_id)

        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
        assert req.status == RequestStatus.FINISHED_ABORTED
        assert req_id not in harness.scheduler.requests
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not harness.scheduler._inflight_prefills
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)

        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {}
        nixl_meta = step1.kv_connector_metadata.metadata[0]
        assert req_id in nixl_meta.reqs_not_processed
        assert req_id not in nixl_meta.reqs_to_send_chunked
        assert req_id not in harness.mooncake_scheduler.load_specs
        assert req_id not in harness.nixl_scheduler._chunk_candidates
        assert req_id not in harness.nixl_scheduler._chunk_committed

        # The failed-external-hit marker is cleared on finish so the same
        # request id may lookup the Store again.
        lookup_before = len(lookup_calls)
        req2 = _make_request(
            req_id, tokens, kv_transfer_params=_prefill_decode_params()
        )
        matched, is_async = harness.scheduler.connector.get_num_new_matched_tokens(
            req2, 0
        )
        assert (matched, is_async) == (HIT_TOKENS, True)
        assert len(lookup_calls) == lookup_before + 1
    finally:
        harness.shutdown()


def test_abort_after_recovered_chunk_uses_chunk_abort_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Aborting after a recovered chunk holds blocks until finished_sending."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-abort-chunk",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-abort-chunk": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-abort-chunk",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-abort-chunk"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        merged = _load_fail_both_ranks(harness, meta0, fail_count=112)
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.failed_recving == {req_id}
        harness.scheduler.update_from_output(step0, merged)
        assert req_id in harness.scheduler.requests, (
            "recovered Store failure must keep the request before reschedule"
        )
        assert req.num_computed_tokens == 0

        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        assert req.status == RequestStatus.RUNNING
        meta1 = step1.kv_connector_metadata
        assert isinstance(meta1, MultiKVConnectorMetadata)
        nixl_meta1 = meta1.metadata[0]
        assert req_id in nixl_meta1.reqs_to_send_chunked
        assert req_id not in nixl_meta1.reqs_not_processed
        assert not getattr(nixl_meta1, "aborted_chunk_send_reqs", ())
        assert req_id in harness.nixl_scheduler._chunk_committed
        held_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        assert all(held_blocks)

        # Workers save the recomputed blocks; their completion releases the
        # save pin while the request still owns its blocks.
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
        save_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert save_meta is not None

        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
        assert req.status == RequestStatus.FINISHED_ABORTED
        assert req_id in harness.scheduler.requests
        assert harness.scheduler.kv_cache_manager.get_block_ids(req_id) == held_blocks
        nixl_sched = harness.nixl_scheduler
        assert req_id in nixl_sched._aborted_chunk_send_reqs
        assert req_id in nixl_sched._aborted_chunk_send_inflight
        assert req_id in nixl_sched._reqs_need_send
        assert req_id not in nixl_sched._reqs_not_processed
        assert req_id not in nixl_sched._chunk_committed
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids

        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {}
        nixl_meta2 = step2.kv_connector_metadata.metadata[0]
        assert nixl_meta2.aborted_chunk_send_reqs == (req_id,)
        assert req_id in nixl_meta2.reqs_to_send
        assert req_id not in nixl_meta2.reqs_to_send_chunked
        assert req_id not in nixl_meta2.reqs_not_processed

        harness.scheduler.update_from_output(
            step2,
            _mr_output_with_kv(
                KVConnectorOutput(
                    finished_sending={req_id},
                    kv_connector_worker_meta=save_meta,
                )
            ),
        )
        assert req_id not in harness.scheduler.requests
        assert not harness.scheduler.running
        assert not harness.scheduler.waiting
        assert not harness.scheduler.kv_holding_waiting
        assert not harness.scheduler._inflight_prefills
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not harness.mooncake_scheduler._pinned_saves
        assert not nixl_sched.has_pending_push_work()
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        assert len(lookup_calls) == 1
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Host-staging recovery boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("persistent", [True, False], ids=["persistent", "retry-hit"])
def test_host_staging_store_load_failure_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    persistent: bool,
) -> None:
    """A host stager can retain P blocks even before any NIXL WRITE."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    shared_prefix = list(range(_LOCAL_PREFIX_TOKENS))
    tokens_b = shared_prefix + [50_000 + i for i in range(_REMAINING_TOKENS)]
    tokens_a = shared_prefix + [70_000 + i for i in range(_REMAINING_TOKENS)]

    harness = _PrefillHarness(
        engine_id="p-host-staging",
        cluster=cluster,
        kv_cfg=kv_cfg,
        push_buffer_device="cpu",
    )
    p_worker = _make_receipt_age_worker()
    p_worker._host_staging_producer = harness.nixl_scheduler._host_staging_producer
    p_worker._stage_inbox = queue.Queue()
    # Only replace the model layer registration and GPU event; exercise
    # the real worker metadata, chunk arming and host staging enqueue.
    p_worker._ordered_local_layers = lambda: ["layer0", "layer1"]
    ready_event = object()
    p_worker._record_chunk_event = lambda: ready_event
    try:
        assert harness.nixl_scheduler._host_staging_producer is True
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        warm = _make_request("warm-host", tokens_b, max_tokens=1)
        _finish_warmup_prefill(harness, warm)

        _seed_store(
            engine_id="seed-host-staging",
            cluster=cluster,
            kv_cfg=kv_cfg,
            prompts={"seed-host-staging": tokens_a},
        )
        batch_get_start = len(cluster.batch_get_calls)

        req_id = "req-host-staging"
        req = _make_request(
            req_id,
            tokens_a,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert step0.num_scheduled_tokens == {}
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        meta0 = step0.kv_connector_metadata
        nixl_sched = harness.nixl_scheduler
        assert req_id not in meta0.metadata[0].reqs_to_send_chunked
        assert nixl_sched._hit_prefix.get(req_id) == (128, 128)
        assert nixl_sched._requantize_pending.get(req_id)
        assert len(lookup_calls) == 2

        rank_outputs = []
        for rank in range(harness.pp_size):
            harness.prepare_rank_load(
                rank, meta0, _FailPlan(112, persistent=persistent)
            )
            rank_outputs.append(harness.collect_rank_output(rank))
        merged = KVOutputAggregator(expected_finished_count=harness.pp_size).aggregate(
            rank_outputs
        )
        assert merged is not None
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.finished_recving == {req_id}
        assert (kv_out.failed_recving or set()) == ({req_id} if persistent else set())
        harness.scheduler.update_from_output(step0, merged)

        assert _batch_get_lengths_since(cluster, batch_get_start) == [
            256,
            112,
            256,
            112,
        ]
        if persistent:
            # No-WRITE confirmation cannot establish that an asynchronous
            # host stage has stopped using those source/host pages. Keep the
            # original failure behavior before any such work can be armed.
            assert req.status == RequestStatus.FINISHED_ERROR
            assert req_id not in harness.scheduler.requests
            assert req_id not in nixl_sched._hit_prefix
            assert req_id not in nixl_sched._requantize_pending
            assert req_id not in nixl_sched._chunk_candidates
            assert req_id not in nixl_sched._chunk_blocks
            assert req_id not in nixl_sched._chunk_committed
            step1 = harness.scheduler.schedule()
            assert step1.num_scheduled_tokens == {}
            nixl_meta1 = step1.kv_connector_metadata.metadata[0]
            assert req_id in nixl_meta1.reqs_not_processed
            assert req_id not in nixl_meta1.reqs_to_send
            assert req_id not in nixl_meta1.reqs_to_send_chunked
            assert not getattr(nixl_meta1, "store_recovered_reqs", ())
            p_worker.start_load_kv(nixl_meta1)
            p_worker.finish_chunked_bulk_forward()
            assert p_worker._stage_inbox.empty()
            assert p_worker._chunk_inbox.empty()
            assert p_worker._abort_err_inbox.get_nowait() == (req_id, False)
            assert not harness.scheduler.failed_recving_kv_req_ids
            assert not harness.scheduler.finished_recving_kv_req_ids
            assert not harness.mooncake_scheduler._pinned_saves
            assert not nixl_sched.has_pending_push_work()
            block_pool = harness.scheduler.kv_cache_manager.block_pool
            assert all(block.ref_cnt == 0 for block in block_pool.blocks)
            assert len(lookup_calls) == 2
            return

        assert req_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        lookup_before = len(lookup_calls)
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS - HIT_TOKENS}
        assert req.status == RequestStatus.RUNNING
        assert len(lookup_calls) == lookup_before
        meta1 = step1.kv_connector_metadata
        assert isinstance(meta1, MultiKVConnectorMetadata)
        nixl_meta1 = meta1.metadata[0]
        assert req_id in nixl_meta1.reqs_to_send_chunked
        assert req_id not in nixl_meta1.reqs_not_processed
        assert not getattr(nixl_meta1, "store_recovered_reqs", ())
        assert not getattr(nixl_meta1, "aborted_chunk_send_reqs", ())
        chunk = nixl_meta1.reqs_to_send_chunked[req_id]
        assert chunk.chunk_index == 0
        assert chunk.is_last_chunk is True
        assert chunk.prefill_tokens == PROMPT_TOKENS
        current_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        assert tuple(tuple(group) for group in chunk.local_block_ids) == tuple(
            tuple(group) for group in current_blocks
        )
        assert tuple(tuple(group) for group in chunk.quant_block_ids) == tuple(
            tuple(group[128:]) for group in current_blocks
        )
        p_worker.start_load_kv(nixl_meta1)
        p_worker.finish_chunked_bulk_forward()
        stage = p_worker._stage_inbox.get_nowait()
        assert stage.request_id == req_id
        assert stage.chunk_index == chunk.chunk_index
        assert stage.ready_event is ready_event
        assert stage.quant_block_ids == chunk.quant_block_ids
        assert stage.requantize_block_ids == chunk.requantize_block_ids
        assert stage.layer_names == ("layer0", "layer1")
        assert p_worker._stage_inbox.empty()
        assert p_worker._chunk_inbox.empty()

        # Saving the successfully loaded request pins its blocks until workers report;
        # the abort path then holds them until finished_sending.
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
        save_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert save_meta is not None

        harness.scheduler.finish_requests(req_id, RequestStatus.FINISHED_ABORTED)
        assert req.status == RequestStatus.FINISHED_ABORTED
        assert req_id in harness.scheduler.requests
        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {}
        nixl_meta2 = step2.kv_connector_metadata.metadata[0]
        assert nixl_meta2.aborted_chunk_send_reqs == (req_id,)
        assert req_id in nixl_meta2.reqs_to_send
        assert req_id not in nixl_meta2.reqs_to_send_chunked
        assert req_id not in nixl_meta2.reqs_not_processed

        harness.scheduler.update_from_output(
            step2,
            _mr_output_with_kv(
                KVConnectorOutput(
                    finished_sending={req_id},
                    kv_connector_worker_meta=save_meta,
                )
            ),
        )
        assert req_id not in harness.scheduler.requests
        assert not harness.scheduler.running
        assert not harness.scheduler.waiting
        assert not harness.scheduler.kv_holding_waiting
        assert not harness.scheduler._inflight_prefills
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not harness.mooncake_scheduler._pinned_saves
        assert not nixl_sched.has_pending_push_work()
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        assert len(lookup_calls) == 2
    finally:
        p_worker._recovery.shutdown()
        harness.shutdown()


# ---------------------------------------------------------------------------
# Shared local prefix with refcounts and zeroing
# ---------------------------------------------------------------------------


def test_shared_local_prefix_preserved_and_zeroing_on_recovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Recovering one request must not free or zero another's shared prefix."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=True)
    shared_prefix = list(range(_LOCAL_PREFIX_TOKENS))
    tokens_b = shared_prefix + [50_000 + i for i in range(_REMAINING_TOKENS)]
    tokens_a = shared_prefix + [70_000 + i for i in range(_REMAINING_TOKENS)]

    harness = _PrefillHarness(
        engine_id="p-shared-prefix",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        # Keep the owner request RUNNING so its prefix blocks stay referenced.
        req_b = _make_request("req-shared-owner", tokens_b, max_tokens=16)
        harness.scheduler.add_request(req_b)
        step_b0 = harness.scheduler.schedule()
        assert req_b.status == RequestStatus.RUNNING
        assert step_b0.num_scheduled_tokens == {req_b.request_id: PROMPT_TOKENS}
        save_outputs = [
            _mr_output_with_kv(
                KVConnectorOutput(
                    kv_connector_worker_meta=harness.run_rank_save(
                        rank, step_b0.kv_connector_metadata
                    )
                )
            )
            for rank in range(harness.pp_size)
        ]
        save_agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        save_merged = save_agg.aggregate(save_outputs)
        assert save_merged is not None
        assert save_merged.kv_connector_output is not None
        b_worker_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        harness.scheduler.update_from_output(
            step_b0,
            _mr_output_with_kv(
                KVConnectorOutput(kv_connector_worker_meta=b_worker_meta),
                req_ids=[req_b.request_id],
                sampled_token_ids=[[7]],
            ),
        )
        assert req_b.status == RequestStatus.RUNNING
        b_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_b.request_id)
        assert len(b_blocks) == 2
        assert len(b_blocks[0]) == PROMPT_TOKENS // BLOCK_SIZE
        shared_ids = {bid for group in b_blocks for bid in group[:128]}

        _seed_store(
            engine_id="seed-shared-prefix",
            cluster=cluster,
            kv_cfg=kv_cfg,
            prompts={"seed-shared-prefix": tokens_a},
        )
        batch_get_start = len(cluster.batch_get_calls)
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block_pool.blocks[bid].ref_cnt == 1 for bid in shared_ids)

        req_id = "req-shared-recover"
        req = _make_request(
            req_id,
            tokens_a,
            kv_transfer_params=_prefill_decode_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(req)
        step_a0 = harness.scheduler.schedule()
        # The owner runs one decode token while the Store load is admitted.
        assert step_a0.num_scheduled_tokens == {req_b.request_id: 1}
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == HIT_TOKENS
        meta0 = step_a0.kv_connector_metadata
        b_blocks_a0 = harness.scheduler.kv_cache_manager.get_block_ids(req_b.request_id)
        for group in range(2):
            assert b_blocks_a0[group][: len(b_blocks[group])] == b_blocks[group]
        a_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        assert len(a_blocks) == 2
        for group in range(2):
            assert a_blocks[group][:128] == b_blocks[group][:128]
        assert all(block_pool.blocks[bid].ref_cnt == 2 for bid in shared_ids)
        assert len(lookup_calls) == 2

        merged = _load_fail_both_ranks(harness, meta0, fail_count=112)
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.failed_recving == {req_id}
        harness.scheduler.update_from_output(
            step_a0,
            _mr_output_with_kv(
                kv_out,
                req_ids=[req_b.request_id],
                sampled_token_ids=[[7]],
            ),
        )

        assert req_id in harness.scheduler.requests, (
            "Store failure on a shared-prefix request must recover"
        )
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert req_b.status == RequestStatus.RUNNING
        assert req_b.request_id in harness.scheduler.requests
        assert (
            harness.scheduler.kv_cache_manager.get_block_ids(req_b.request_id)
            == b_blocks_a0
        )
        assert _batch_get_lengths_since(cluster, batch_get_start) == [
            256,
            112,
            256,
            112,
        ]

        lookup_before = len(lookup_calls)
        step_a1 = harness.scheduler.schedule()
        assert step_a1.num_scheduled_tokens == {
            req_b.request_id: 1,
            req_id: _REMAINING_TOKENS,
        }
        assert req.status == RequestStatus.RUNNING
        assert len(lookup_calls) == lookup_before
        assert len(cluster.batch_get_calls) == batch_get_start + 4
        a_blocks_after = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        assert len(a_blocks_after) == 2
        for group in range(2):
            assert len(a_blocks_after[group]) == PROMPT_TOKENS // BLOCK_SIZE
            assert a_blocks_after[group][:128] == b_blocks[group][:128]
        pinned_blocks: set[int] = set()
        for _job_id, (
            pinned_ids,
            _remaining,
        ) in harness.mooncake_scheduler._pinned_saves.items():
            pinned_blocks.update(pinned_ids)
        # Saving the recomputed request pins its blocks (including the shared
        # prefix) until the workers report, in addition to the two owners.
        assert shared_ids <= pinned_blocks
        assert all(
            block_pool.blocks[bid].ref_cnt == 2 + (1 if bid in pinned_blocks else 0)
            for bid in shared_ids
        )
        new_zeroed = set(step_a1.new_block_ids_to_zero or ())
        assert new_zeroed == {bid for group in a_blocks_after for bid in group[128:]}
        assert shared_ids.isdisjoint(new_zeroed)
        meta1 = step_a1.kv_connector_metadata
        assert isinstance(meta1, MultiKVConnectorMetadata)
        nixl_meta1 = meta1.metadata[0]
        assert req_id in nixl_meta1.reqs_to_send_chunked
        chunk = nixl_meta1.reqs_to_send_chunked[req_id]
        assert chunk.prefill_tokens == PROMPT_TOKENS
        assert chunk.is_last_chunk is True
        assert tuple(tuple(group) for group in chunk.local_block_ids) == tuple(
            tuple(group) for group in a_blocks_after
        )

        save_outputs = [
            _mr_output_with_kv(
                KVConnectorOutput(
                    kv_connector_worker_meta=harness.run_rank_save(
                        rank, step_a1.kv_connector_metadata
                    )
                )
            )
            for rank in range(harness.pp_size)
        ]
        save_agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
        save_merged = save_agg.aggregate(save_outputs)
        assert save_merged is not None
        assert save_merged.kv_connector_output is not None
        a_save_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert a_save_meta is not None

        harness.scheduler.finish_requests(
            [req_id, req_b.request_id], RequestStatus.FINISHED_ABORTED
        )
        assert req_b.request_id not in harness.scheduler.requests
        assert req.status == RequestStatus.FINISHED_ABORTED
        assert req_id in harness.scheduler.requests
        step_a2 = harness.scheduler.schedule()
        assert step_a2.num_scheduled_tokens == {}
        nixl_meta2 = step_a2.kv_connector_metadata.metadata[0]
        assert nixl_meta2.aborted_chunk_send_reqs == (req_id,)
        assert req_id not in nixl_meta2.reqs_to_send_chunked

        harness.scheduler.update_from_output(
            step_a2,
            _mr_output_with_kv(
                KVConnectorOutput(
                    finished_sending={req_id},
                    kv_connector_worker_meta=a_save_meta,
                )
            ),
        )
        assert not harness.scheduler.requests
        assert not harness.scheduler.running
        assert not harness.scheduler.waiting
        assert not harness.scheduler.kv_holding_waiting
        assert not harness.scheduler._inflight_prefills
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not harness.mooncake_scheduler._pinned_saves
        assert not harness.nixl_scheduler.has_pending_push_work()
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
    finally:
        harness.shutdown()


# ---------------------------------------------------------------------------
# Blocked recovery marker lifecycle
# ---------------------------------------------------------------------------


def test_blocked_recovery_state_cleaned_for_finished_request_and_late_markers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Blocked markers must not leak after finish or block same-id reuse."""
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    _seed_store(
        engine_id="seed-blocked-reuse",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={"seed-blocked-reuse": tokens},
    )
    harness = _PrefillHarness(
        engine_id="p-blocked-reuse",
        cluster=cluster,
        kv_cfg=kv_cfg,
    )
    p_worker = _make_p_worker_with_recovery({"push_registration_max_retries": 2})
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-blocked-reuse"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        harness.scheduler.add_request(req)
        step0 = harness.scheduler.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        meta0 = step0.kv_connector_metadata

        # A real D cancel through the worker metadata path blocks recovery.
        cancel_acks: list[tuple[str, str, int]] = []
        p_worker._emit_cancel_ack_notif = (
            lambda rid, eid, rkey, epoch=None: cancel_acks.append((rid, eid, rkey))
        )
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(_sample_push_reg(req_id))
        )
        cancel_reg = _sample_push_reg(req_id, notify_release_only=True)
        cancel_reg["cancel_active_recv"] = True
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg)
        )
        assert not p_worker._pending_d_registrations
        assert cancel_acks == [(req_id, "eng-d0", 0), (req_id, "eng-d0", 1)]
        safety_meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=p_worker)
        )
        assert safety_meta is not None
        assert req_id in safety_meta.cancelled_producers
        harness.nixl_stubs[0].build_connector_worker_meta = lambda: safety_meta

        merged = _load_fail_both_ranks(harness, meta0, fail_count=112)
        kv_out = merged.kv_connector_output
        assert kv_out is not None
        assert kv_out.failed_recving == {req_id}
        harness.scheduler.update_from_output(step0, merged)
        assert req.status == RequestStatus.FINISHED_ERROR
        assert req_id not in harness.scheduler.requests
        assert len(lookup_calls) == 1
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {}
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        assert req_id in nixl_meta1.reqs_not_processed
        assert not getattr(
            harness.nixl_scheduler, "_store_recovery_blocked_reqs", set()
        )

        # Late/repeated worker markers after the request finished must not be
        # retained as recovery blocks for a later request with the same id.
        epoch = "b" * 32
        recovery = p_worker._recovery
        recovery.activate(req_id, epoch, 480.0)
        late_reg = dict(
            _sample_push_reg(req_id),
            decode_tp_size=1,
            remote_engine_id="eng-p0",
            remote_host="127.0.0.1",
            remote_port=6600,
            remote_tp_size=1,
            remote_pp_size=1,
            remote_block_starts=[0],
            local_block_ids=[[10, 11]],
            allocation_epoch=epoch,
            reg_epoch=epoch,
            reg_seq=1,
        )
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(late_reg)
        )
        receipt = next(iter(recovery.receipts.values()))
        recovery._expire_receipts(receipt.expires + 1.0)
        late_meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=p_worker)
        )
        if late_meta is not None:
            for _ in range(2):
                harness.scheduler.connector.update_connector_output(
                    KVConnectorOutput(
                        kv_connector_worker_meta=MultiKVConnectorWorkerMetadata(
                            metadata=(late_meta, None)
                        )
                    )
                )
        assert req_id not in getattr(
            harness.nixl_scheduler, "_store_recovery_blocked_reqs", set()
        )

        # Same request id reused after the blocked request finished must be
        # able to recover normally from a new Store load failure.
        harness.nixl_stubs[0].build_connector_worker_meta = lambda: None
        req2 = _make_request(
            req_id, tokens, kv_transfer_params=_prefill_decode_params()
        )
        harness.scheduler.add_request(req2)
        step2 = harness.scheduler.schedule()
        assert req2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(lookup_calls) == 2
        meta2 = step2.kv_connector_metadata
        merged2 = _load_fail_both_ranks(harness, meta2, fail_count=112)
        kv_out2 = merged2.kv_connector_output
        assert kv_out2 is not None
        assert kv_out2.failed_recving == {req_id}
        harness.scheduler.update_from_output(step2, merged2)
        assert req_id in harness.scheduler.requests
        assert req2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req2.num_computed_tokens == 0
        step3 = harness.scheduler.schedule()
        assert step3.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        assert req2.status == RequestStatus.RUNNING
        nixl_meta3 = step3.kv_connector_metadata.metadata[0]
        assert req_id in nixl_meta3.reqs_to_send_chunked
        assert req_id in harness.nixl_scheduler._chunk_committed
        assert len(lookup_calls) == 2
    finally:
        p_worker._recovery.shutdown()
        harness.shutdown()


# ---------------------------------------------------------------------------
# P worker receipt-age guard: recovered fast reject vs normal baseline
# ---------------------------------------------------------------------------


def _fake_push_clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    clock = SimpleNamespace(t=0.0)
    fake_time = SimpleNamespace(
        perf_counter=lambda: clock.t,
        monotonic=lambda: clock.t,
        sleep=lambda _seconds: None,
    )
    for module in (
        push_worker_mod,
        chunk_tracker_mod,
        recovery_mod,
        base_worker_mod,
    ):
        monkeypatch.setattr(module, "time", fake_time)
    return clock


def _restore_chunk_arming(w: Any) -> None:
    # ``_make_p_worker`` shadows ``_arm_chunk_requests`` with a no-op; drop the
    # instance override so real scheduler metadata arms chunks.
    w.__dict__.pop("_arm_chunk_requests", None)


def _make_receipt_age_worker() -> Any:
    w = _make_p_worker_with_recovery({"push_registration_max_retries": 2})
    w._push_registration_timeout = 480.0
    w._max_lease_duration = 510.0
    w._kv_lease_duration_cfg = 30
    w.pp_split = "1"
    w.layer_region_ids = {}
    w._remote_agents = {"eng-d0": {0: "agent-d0-r0", 1: "agent-d0-r1"}}
    w._ensure_handshake = lambda *args, **kwargs: None
    w._engine_last_active = {}
    _restore_chunk_arming(w)
    return w


def _receipt_age_chunk_meta() -> ChunkPushReqMeta:
    return ChunkPushReqMeta(
        local_block_ids=((100, 101),),
        decode_engine_id="eng-d0",
        prefill_tokens=128,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=True,
    )


def _make_recovered_harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    *,
    engine_id: str,
    tokens: list[int],
    kv_cfg: Any,
    push_lease_duration: int = 30,
    push_registration_timeout: float = 480.0,
) -> _PrefillHarness:
    cluster = _SharedDRAMCluster()
    _install_fake_mooncake(monkeypatch, cluster, tmp_path)
    _seed_store(
        engine_id=f"seed-{engine_id}",
        cluster=cluster,
        kv_cfg=kv_cfg,
        prompts={f"seed-{engine_id}": tokens},
    )
    return _PrefillHarness(
        engine_id=engine_id,
        cluster=cluster,
        kv_cfg=kv_cfg,
        push_lease_duration=push_lease_duration,
        push_registration_timeout=push_registration_timeout,
    )


def _schedule_recovered_prefill(
    harness: _PrefillHarness,
    req: Any,
    *,
    fail_count: int = 112,
) -> Any:
    """Drive one real Store load failure through the real Scheduler recovery."""
    harness.scheduler.add_request(req)
    step0 = harness.scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    merged = _load_fail_both_ranks(
        harness, step0.kv_connector_metadata, fail_count=fail_count
    )
    kv_out = merged.kv_connector_output
    assert kv_out is not None
    assert kv_out.finished_recving == {req.request_id}
    assert kv_out.failed_recving == {req.request_id}
    harness.scheduler.update_from_output(step0, merged)
    return step0


def _matching_push_reg(req_id: str, chunk_meta: ChunkPushReqMeta) -> dict[str, Any]:
    return dict(
        _sample_push_reg(req_id),
        local_block_ids=tuple(
            tuple(1000 + i for i in range(len(group)))
            for group in chunk_meta.local_block_ids
        ),
    )


def _native_write_boundary() -> tuple[SimpleNamespace, list[Any], list[Any]]:
    writes: list[Any] = []
    notifs: list[Any] = []

    def _make_prepped_xfer(
        op: Any,
        local_handle: Any,
        local_descs: Any,
        remote_handle: Any,
        remote_descs: Any,
        notif_msg: Any = None,
    ) -> dict[str, Any]:
        return {
            "op": op,
            "local_handle": local_handle,
            "local_descs": local_descs,
            "remote_handle": remote_handle,
            "remote_descs": remote_descs,
            "notif_msg": notif_msg,
        }

    wrapper = SimpleNamespace(
        make_prepped_xfer=_make_prepped_xfer,
        transfer=lambda handle: writes.append(handle),
        check_xfer_state=lambda _handle: "DONE",
        get_xfer_telemetry=lambda _handle: SimpleNamespace(
            xferDuration=1, totalBytes=64
        ),
        release_xfer_handle=lambda _handle: None,
        send_notif=lambda *args, **kwargs: notifs.append((args, kwargs)),
        get_new_notifs=lambda: {},
    )
    return wrapper, writes, notifs


def _configure_p_worker_for_native_write(w: Any) -> tuple[list[Any], list[Any]]:
    """Wire the real push worker to a mock native NIXL transport boundary.

    Chunk planning, descriptor computation, the writer state machine and
    completion accounting stay real; only ``nixl_wrapper`` is faked.
    """
    wrapper, writes, notifs = _native_write_boundary()
    w.nixl_wrapper = wrapper
    w._remote_sessions = {}
    w._session_lock = threading.Lock()
    w._explicit_ucx_progress = False
    w._cuda_device_id = 0
    w.local_region_ids_by_group = {}
    w.remote_region_ids_by_group = {}
    w.region_group_ids = []
    w.dst_region_group_ids = {"eng-d0": []}
    w._transfer_layer_group_ids = []
    w._physical_blocks_per_logical_kv_block = 1
    w._logical_to_kernel_block_ids = lambda block_ids, ratio: block_ids
    w.use_mla = False
    w._has_mamba = False
    w._is_csa_linear = False
    w._group_spec_types = ()
    w.num_regions = 1
    w.block_len_per_layer = []
    w.tp_mappings = {
        "eng-d0": SimpleNamespace(
            all_source_ranks=[0],
            source_ranks_per_group=[[0], [0]],
        )
    }
    w.transfer_topo = SimpleNamespace(
        tp_ratio=lambda _n: 1,
        block_size=BLOCK_SIZE,
        block_size_ratio=lambda _remote_bs: 1,
        get_engine_info=lambda _eid: SimpleNamespace(
            remote_tp_size=1,
            remote_block_size=BLOCK_SIZE,
            remote_physical_blocks_per_logical=1,
        ),
    )
    w.src_xfer_handles_by_block_size = {BLOCK_SIZE: 100}
    w.src_xfer_handles_by_tp_ratio = {}
    w.dst_xfer_side_handles = {"eng-d0": {0: 101}}
    w.dst_num_blocks = {"eng-d0": NUM_BLOCKS, "eng-p0": NUM_BLOCKS}
    w.dst_region_num_blocks = {"eng-d0": [NUM_BLOCKS], "eng-p0": [NUM_BLOCKS]}
    w.dst_uses_region_group_mapping = {"eng-d0": False}
    w._uses_region_group_mapping = False
    w._sending_transfers = defaultdict(list)
    w.xfer_stats.record_transfer = lambda *args, **kwargs: None
    w.xfer_stats.record_failed_transfer = lambda *args, **kwargs: None
    w.xfer_stats.record_failed_notification = lambda *args, **kwargs: None
    return writes, notifs


@pytest.mark.parametrize("arm_before_registration", [False, True])
def test_recovered_p_worker_refuses_late_chunk_in_old_receipt_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    arm_before_registration: bool,
) -> None:
    """A genuinely recovered request must not arm/commit after D's deadline.

    The recovered source is produced by the real Scheduler -> real NIXL push
    connector metadata -> real P worker, not by a hand-built recovered flag.
    The P receipt stays valid until timeout + lease (480..510s window), while
    D's authoritative registration deadline is ``push_registration_timeout``.
    Committing in that window would issue a late WRITE; D-side block isolation
    remains the authoritative protection, this is the recovered fast reject.
    """
    clock = _fake_push_clock(monkeypatch)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-recovered-age",
        tokens=tokens,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=480.0,
    )
    w = _make_receipt_age_worker()
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-recovered-age"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
        )
        _schedule_recovered_prefill(harness, req)
        assert req_id in harness.scheduler.requests, (
            "Store load failure must recover the request before the late-chunk guard"
        )
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert len(lookup_calls) == 1

        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        assert req.status == RequestStatus.RUNNING
        nixl_meta = step1.kv_connector_metadata.metadata[0]
        assert req_id in nixl_meta.reqs_to_send_chunked
        assert req_id not in nixl_meta.reqs_not_processed
        chunk_meta = nixl_meta.reqs_to_send_chunked[req_id]
        reg = _matching_push_reg(req_id, chunk_meta)

        if arm_before_registration:
            # t=0: the recovered chunk is armed from the real metadata first.
            clock.t = 0.0
            w.start_load_kv(nixl_meta)
            assert (req_id, 0) in w._chunk_pending
        w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg))
        assert req_id in w._pending_d_registrations

        clock.t = 481.0
        if arm_before_registration:
            w._activate_pending_chunks()
        else:
            w.start_load_kv(nixl_meta)

        assert not w._chunk_plans
        assert not w._sending_transfers.get(req_id)
        assert req_id not in w._pending_d_registrations
        meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=w)
        )
        assert meta is not None
        assert req_id in (meta.expired_registrations | meta.cancelled_producers)
    finally:
        w._recovery.shutdown()
        harness.shutdown()


@pytest.mark.parametrize(
    ("timeout", "arm_age", "expect_commit"),
    [
        (480.0, 419.0, True),
        (480.0, 420.0, False),
        (100.0, 39.0, True),
        (100.0, 40.0, False),
    ],
)
def test_recovered_p_worker_receipt_age_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    timeout: float,
    arm_age: float,
    expect_commit: bool,
) -> None:
    """Recovered requests allow just before the margin and reject at the boundary.

    ``margin = max(60, min(lease, timeout / 2))``: with timeout=480/lease=30
    the boundary is 419/420s; with timeout=100 it is 39/40s. The commit and
    reject decisions come from the real scheduler-produced metadata.
    """
    clock = _fake_push_clock(monkeypatch)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id=f"p-recovered-boundary-{int(timeout)}-{int(arm_age)}",
        tokens=tokens,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=timeout,
    )
    w = _make_receipt_age_worker()
    w._push_registration_timeout = timeout
    try:
        req_id = "req-recovered-boundary"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
        )
        _schedule_recovered_prefill(harness, req)
        assert req_id in harness.scheduler.requests
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        nixl_meta = step1.kv_connector_metadata.metadata[0]
        chunk_meta = nixl_meta.reqs_to_send_chunked[req_id]
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX
            + encode_push_reg_wire(_matching_push_reg(req_id, chunk_meta))
        )
        assert req_id in w._pending_d_registrations

        clock.t = arm_age
        w.start_load_kv(nixl_meta)
        meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=w)
        )
        if expect_commit:
            assert (req_id, 0) in w._chunk_plans
            assert req_id in w._chunk_registrations
            assert req_id not in w._pending_d_registrations
            assert meta is None or req_id not in (
                meta.expired_registrations | meta.cancelled_producers
            )
        else:
            assert not w._chunk_plans
            assert not w._sending_transfers.get(req_id)
            assert req_id not in w._pending_d_registrations
            assert meta is not None
            assert req_id in (meta.expired_registrations | meta.cancelled_producers)
    finally:
        w._recovery.shutdown()
        harness.shutdown()


@pytest.mark.parametrize(
    ("lease", "arm_age"),
    [
        (30, 419.0),
        (30, 420.0),
        (30, 479.0),
        (30, 481.0),
        (480, 239.0),
        (480, 240.0),
        (480, 419.0),
    ],
)
def test_normal_p_worker_chunk_commit_across_old_receipt_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    lease: int,
    arm_age: float,
) -> None:
    """Non-recovered requests keep baseline commit behaviour near old boundaries.

    A healthy request with a recorded receipt must still commit at 419/420s
    (timeout=480, lease=30) and across the 239/240s range when lease=480. This
    is a baseline-passing positive control and a counterexample to applying
    the recovered fast guard globally.
    """
    clock = _fake_push_clock(monkeypatch)
    w = _make_receipt_age_worker()
    w._kv_lease_duration_cfg = lease
    req_id = "req-normal-age"
    w._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(_sample_push_reg(req_id))
    )
    assert req_id in w._pending_d_registrations

    clock.t = arm_age
    w._arm_one_chunk_request(req_id, _receipt_age_chunk_meta())
    assert (req_id, 0) in w._chunk_plans
    assert req_id in w._chunk_registrations
    assert req_id not in w._pending_d_registrations
    meta = IluNixlPushConnector.build_connector_worker_meta(
        SimpleNamespace(connector_worker=w)
    )
    assert meta is None or req_id not in (
        meta.expired_registrations | meta.cancelled_producers
    )


def test_normal_p_worker_multi_chunk_commit_across_receipt_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal multi-chunk request keeps committing chunks past 420s."""
    clock = _fake_push_clock(monkeypatch)
    w = _make_receipt_age_worker()
    req_id = "req-normal-multichunk"
    w._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(_sample_push_reg(req_id))
    )
    assert req_id in w._pending_d_registrations

    first = ChunkPushReqMeta(
        local_block_ids=((100, 101),),
        decode_engine_id="eng-d0",
        prefill_tokens=256,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=False,
    )
    second = ChunkPushReqMeta(
        local_block_ids=((100, 101),),
        decode_engine_id="eng-d0",
        prefill_tokens=256,
        block_offsets=(0,),
        chunk_index=1,
        is_last_chunk=True,
    )
    clock.t = 100.0
    w._arm_one_chunk_request(req_id, first)
    assert (req_id, 0) in w._chunk_plans
    clock.t = 430.0
    w._arm_one_chunk_request(req_id, second)
    assert (req_id, 1) in w._chunk_plans
    assert req_id in w._chunk_registrations
    meta = IluNixlPushConnector.build_connector_worker_meta(
        SimpleNamespace(connector_worker=w)
    )
    assert meta is None or req_id not in (
        meta.expired_registrations | meta.cancelled_producers
    )


def test_p_worker_fresh_age_chunk_commit_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh D registration still arms and commits the chunk normally."""
    clock = _fake_push_clock(monkeypatch)
    w = _make_receipt_age_worker()
    req_id = "req-fresh-age"
    w._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(_sample_push_reg(req_id))
    )
    assert req_id in w._pending_d_registrations
    clock.t = 0.0
    w._arm_one_chunk_request(req_id, _receipt_age_chunk_meta())
    assert (req_id, 0) in w._chunk_plans


def test_recovered_chunk_single_native_write_and_clean_release(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A recovered request with a fresh receipt emits one valid chunk WRITE.

    Real scheduler recovery -> real NIXL push metadata -> real P worker
    (chunk arm/commit, forward fence, drain/submit, completion reaping and
    eviction) -> mock native NIXL WRITE. No early ERR/CANCEL, exactly one
    WRITE, and the scheduler releases all blocks after finished_sending.
    """
    clock = _fake_push_clock(monkeypatch)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-recovered-write",
        tokens=tokens,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=480.0,
    )
    w = _make_receipt_age_worker()
    writes, notifs = _configure_p_worker_for_native_write(w)
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-recovered-write"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
        )
        _schedule_recovered_prefill(harness, req)
        assert req_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert len(lookup_calls) == 1

        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        assert req.status == RequestStatus.RUNNING
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        chunk_meta = nixl_meta1.reqs_to_send_chunked[req_id]
        assert chunk_meta.is_last_chunk is True
        assert chunk_meta.prefill_tokens == PROMPT_TOKENS
        current_blocks = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        assert tuple(tuple(group) for group in chunk_meta.local_block_ids) == tuple(
            tuple(group) for group in current_blocks
        )

        clock.t = 0.0
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX
            + encode_push_reg_wire(_matching_push_reg(req_id, chunk_meta))
        )
        assert req_id in w._pending_d_registrations
        w.start_load_kv(nixl_meta1)
        assert (req_id, 0) in w._chunk_plans
        assert req_id in w._chunk_registrations
        assert req_id not in w._pending_d_registrations
        assert not writes
        assert not notifs

        w.finish_chunked_bulk_forward()
        w._drain_chunk_inbox()
        assert len(writes) == 1
        assert writes[0]["op"] == "WRITE"
        assert not w._chunk_plans
        assert not w._chunk_pending
        assert req_id not in w._chunk_open
        assert len(w._sending_transfers[req_id]) == 1
        assert not notifs

        # Finish the recomputed request in the real scheduler: blocks stay
        # held on the lease path because a chunk was committed.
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
        save_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert save_meta is not None
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(
                KVConnectorOutput(kv_connector_worker_meta=save_meta),
                req_ids=[req_id],
                sampled_token_ids=[[7]],
            ),
        )
        assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert req_id in harness.scheduler.requests
        assert harness.scheduler.kv_cache_manager.get_block_ids(req_id)

        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {}
        nixl_meta2 = step2.kv_connector_metadata.metadata[0]
        assert req_id in nixl_meta2.reqs_to_send
        assert not getattr(nixl_meta2, "aborted_chunk_send_reqs", ())
        assert req_id not in nixl_meta2.reqs_to_send_chunked
        assert req_id not in nixl_meta2.reqs_not_processed

        # Real worker consumes the send lease, then the mock native WRITE
        # completes and is reaped by the real worker methods in writer order.
        w.start_load_kv(nixl_meta2)
        assert req_id in w._reqs_to_send
        assert w._abort_err_inbox.empty()
        done, failed = w._pop_done_transfers(w._sending_transfers)
        assert (done, failed) == ({req_id}, set())
        w._report_source_write(req_id)
        while not w._evict_finished_inbox.empty():
            w._evict_finished_request(w._evict_finished_inbox.get_nowait())
        res = w.get_transfer_results()
        assert res.finished_sending == {req_id}
        assert not res.failed_recving
        assert not w._chunk_plans
        assert not w._chunk_pending
        assert not w._pending_d_registrations
        assert not w._sending_transfers
        assert not notifs

        harness.scheduler.update_from_output(
            step2,
            _mr_output_with_kv(KVConnectorOutput(finished_sending={req_id})),
        )
        assert req_id not in harness.scheduler.requests
        assert not harness.scheduler.running
        assert not harness.scheduler.waiting
        assert not harness.scheduler.kv_holding_waiting
        assert not harness.scheduler._inflight_prefills
        assert not harness.scheduler.failed_recving_kv_req_ids
        assert not harness.scheduler.finished_recving_kv_req_ids
        assert not harness.mooncake_scheduler._pinned_saves
        assert not harness.nixl_scheduler.has_pending_push_work()
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block.ref_cnt == 0 for block in block_pool.blocks)
        assert len(lookup_calls) == 1
    finally:
        w._recovery.shutdown()
        harness.shutdown()


# ---------------------------------------------------------------------------
# Recovered-live marker prescan, no-write confirmation and deferred paths
# ---------------------------------------------------------------------------


def _multi_worker_meta(nixl_meta: Any) -> Any:
    """Wrap one NIXL RegistrationSafety like the real MultiConnector does."""
    return MultiKVConnectorWorkerMetadata(metadata=(nixl_meta, None))


def _aggregate_rank_metas(
    harness: _PrefillHarness,
    rank_metas: list[Any],
    *,
    req_ids: list[str] | None = None,
    sampled_token_ids: list[list[int]] | None = None,
) -> Any:
    """Aggregate per-rank MultiConnector worker metadata through the real aggregator."""
    outputs = []
    for rank in range(harness.pp_size):
        meta = rank_metas[rank] if rank < len(rank_metas) else None
        kv_out = (
            KVConnectorOutput(kv_connector_worker_meta=meta)
            if meta is not None
            else None
        )
        if rank == 0:
            outputs.append(
                _mr_output_with_kv(
                    kv_out,
                    req_ids=req_ids,
                    sampled_token_ids=sampled_token_ids,
                )
            )
        elif kv_out is not None:
            outputs.append(_mr_output_with_kv(kv_out))
        else:
            outputs.append(_empty_mr_output())
    agg = KVOutputAggregator(expected_finished_count=harness.pp_size)
    merged = agg.aggregate(outputs)
    assert merged is not None
    return merged


def _no_write_confirmations(meta: Any) -> set[tuple[str, int]]:
    return set(getattr(meta, "no_write_confirmations", ()) or ())


def _reliable_push_reg(
    req_id: str,
    *,
    epoch: str,
    seq: int = 1,
) -> dict[str, Any]:
    return dict(
        _sample_push_reg(req_id),
        decode_tp_size=1,
        remote_engine_id="eng-p0",
        remote_host="127.0.0.1",
        remote_port=6600,
        remote_tp_size=1,
        remote_pp_size=1,
        remote_block_starts=[0],
        local_block_ids=[[10, 11]],
        allocation_epoch=epoch,
        reg_epoch=epoch,
        reg_seq=seq,
    )


def test_recovered_live_request_d_cancel_marker_blocks_via_real_prescan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A recovered live request consumes a D cancel marker through real prescan.

    After Store recovery clears the pending async load, the still-active
    P-only request receives a D ``cancel_active_recv`` marker produced by a
    real P worker. Aggregated through the real ``KVOutputAggregator`` and the
    real ``Scheduler.update_from_output`` prescan, it must block further
    chunks, stay isolated from unknown/non-target ids, and fast-abort on
    finish without re-querying the Store.
    """
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-recovered-dcancel",
        tokens=tokens,
        kv_cfg=kv_cfg,
    )
    p_worker = _make_p_worker_with_recovery({"push_registration_max_retries": 2})
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-recovered-dcancel"
        req = _make_request(req_id, tokens, kv_transfer_params=_prefill_decode_params())
        # A different active request (decode side) must never be polluted.
        other_id = "other-active-decode"
        other_tokens = [200_000 + i for i in range(PROMPT_TOKENS)]
        other_req = _make_request(
            other_id,
            other_tokens,
            kv_transfer_params=_decode_prefill_params(),
            max_tokens=16,
        )
        harness.scheduler.add_request(other_req)
        step0 = _schedule_recovered_prefill(harness, req)
        assert req_id in harness.scheduler.requests
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 0
        assert other_id in harness.scheduler.requests
        assert other_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        # Recovery cleared the pending Store load and marked the request.
        assert not harness.mooncake_scheduler.is_async_load_pending(req_id)
        assert req_id in getattr(harness.nixl_scheduler, "_store_recovered_reqs", set())
        lookup_before = len(lookup_calls)
        assert lookup_before == 2  # req hit + unrelated decode miss

        # Real D cancel through the real P worker metadata path.
        cancel_acks: list[tuple[str, str, int]] = []
        p_worker._emit_cancel_ack_notif = (
            lambda rid, eid, rkey, epoch=None: cancel_acks.append((rid, eid, rkey))
        )
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(_sample_push_reg(req_id))
        )
        assert req_id in p_worker._pending_d_registrations
        cancel_reg = _sample_push_reg(req_id, notify_release_only=True)
        cancel_reg["cancel_active_recv"] = True
        p_worker._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_reg)
        )
        assert not p_worker._pending_d_registrations
        assert cancel_acks == [(req_id, "eng-d0", 0), (req_id, "eng-d0", 1)]
        safety_meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=p_worker)
        )
        assert safety_meta is not None
        assert req_id in safety_meta.cancelled_producers
        # Unknown and non-target ids in the same frame must not be recorded.
        safety_meta.cancelled_producers.update({other_id, "ghost-req"})

        # Deliver through the real aggregator and an empty scheduler step.
        merged_marker = _aggregate_rank_metas(
            harness, [_multi_worker_meta(safety_meta), None]
        )
        harness.scheduler.update_from_output(step0, merged_marker)
        blocked = getattr(harness.nixl_scheduler, "_store_recovery_blocked_reqs", set())
        assert blocked == {req_id}, "only the active recovered request may be blocked"
        assert other_id in harness.scheduler.requests
        assert other_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        # The recovered request recomputes locally but emits no chunk.
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        assert req.status == RequestStatus.RUNNING
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        assert req_id not in nixl_meta1.reqs_to_send_chunked
        assert req_id not in nixl_meta1.reqs_not_processed
        assert req_id not in harness.nixl_scheduler._chunk_committed
        assert len(lookup_calls) == lookup_before
        req_blocks = {
            bid
            for group in harness.scheduler.kv_cache_manager.get_block_ids(req_id)
            for bid in group
        }
        assert req_blocks

        # Finish: no chunk was ever committed -> recovered fast abort and release.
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
        save_meta = save_merged.kv_connector_output.kv_connector_worker_meta
        assert save_meta is not None
        harness.scheduler.update_from_output(
            step1,
            _mr_output_with_kv(
                KVConnectorOutput(kv_connector_worker_meta=save_meta),
                req_ids=[req_id],
                sampled_token_ids=[[7]],
            ),
        )
        assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert req_id not in harness.scheduler.requests
        assert req_id not in harness.nixl_scheduler._chunk_committed
        assert req_id not in harness.nixl_scheduler._reqs_need_send
        assert req_id not in harness.nixl_scheduler._finished_request_blocks
        assert not harness.nixl_scheduler._aborted_chunk_send_reqs
        assert req_id in harness.nixl_scheduler._reqs_not_processed
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        assert all(block_pool.blocks[bid].ref_cnt == 0 for bid in req_blocks)
        # The unrelated active decode request is untouched.
        assert other_id in harness.scheduler.requests
        assert other_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert not getattr(
            harness.nixl_scheduler, "_store_recovery_blocked_reqs", set()
        )
        assert req_id not in getattr(
            harness.nixl_scheduler, "_store_recovered_reqs", set()
        )

        # Next metadata carries the no-send abort; same-id reuse is clean.
        step2 = harness.scheduler.schedule()
        assert step2.num_scheduled_tokens == {}
        nixl_meta2 = step2.kv_connector_metadata.metadata[0]
        assert req_id in nixl_meta2.reqs_not_processed
        assert req_id not in nixl_meta2.reqs_to_send_chunked
        assert req_id not in nixl_meta2.reqs_to_send
        assert not getattr(nixl_meta2, "aborted_chunk_send_reqs", ())
        assert not getattr(nixl_meta2, "store_recovered_reqs", ())

        # A late marker for the finished request must not be re-recorded.
        harness.scheduler.update_from_output(
            step2,
            _aggregate_rank_metas(harness, [_multi_worker_meta(safety_meta), None]),
        )
        assert not getattr(
            harness.nixl_scheduler, "_store_recovery_blocked_reqs", set()
        )
        assert len(lookup_calls) == lookup_before
    finally:
        p_worker._recovery.shutdown()
        harness.shutdown()


@pytest.mark.parametrize(
    ("confirmed_ranks", "expect_fast_release"),
    [(2, True), (1, False)],
)
def test_recovered_guard_reject_fast_abort_requires_all_rank_no_write_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    confirmed_ranks: int,
    expect_fast_release: bool,
) -> None:
    """Guard-rejected recovered requests fast-release only with all-rank proof.

    Two real P workers (global ranks 0/1) receive the real recovered metadata
    after the receipt-age boundary and reject the chunk without any WRITE.
    Their real worker metadata is aggregated through ``KVOutputAggregator``:
    with both ranks' no-write confirmations the scheduler fast-aborts
    (``reqs_not_processed``, immediate block release) and the real P worker
    emits one ``:ERR``; with only one rank confirmed the request stays on the
    lease path and holds its blocks.
    """
    clock = _fake_push_clock(monkeypatch)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id=f"p-guard-reject-{confirmed_ranks}",
        tokens=tokens,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=480.0,
    )
    w0 = _make_receipt_age_worker()
    w1 = _make_receipt_age_worker()
    w0._worker_global_rank = 0
    w1._worker_global_rank = 1
    try:
        lookup_calls = _count_lookup_calls(harness, monkeypatch)
        req_id = "req-guard-reject"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
            max_tokens=1,
        )
        _schedule_recovered_prefill(harness, req)
        assert req_id in harness.scheduler.requests
        assert len(lookup_calls) == 1
        step1 = harness.scheduler.schedule()
        assert step1.num_scheduled_tokens == {req_id: PROMPT_TOKENS}
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        chunk_meta = nixl_meta1.reqs_to_send_chunked[req_id]
        assert req_id in harness.nixl_scheduler._chunk_committed
        reg = _matching_push_reg(req_id, chunk_meta)

        for w in (w0, w1):
            w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg))
            assert req_id in w._pending_d_registrations
        clock.t = 481.0
        metas = []
        for w in (w0, w1):
            w.start_load_kv(nixl_meta1)
            assert not w._chunk_plans
            assert not w._sending_transfers.get(req_id)
            assert req_id not in w._pending_d_registrations
            meta = IluNixlPushConnector.build_connector_worker_meta(
                SimpleNamespace(connector_worker=w)
            )
            assert meta is not None
            assert req_id in meta.expired_registrations
            assert (req_id, w._worker_global_rank) in _no_write_confirmations(meta)
            assert (
                IluNixlPushConnector.build_connector_worker_meta(
                    SimpleNamespace(connector_worker=w)
                )
                is None
            )
            metas.append(meta)

        # Aggregate real per-rank worker metadata through the real aggregator.
        # Complete the Mooncake async save pin created by step1 prefill on both
        # ranks (save completion is independent of NIXL no-write confirmation).
        save_metas = [
            harness.run_rank_save(rank, step1.kv_connector_metadata)
            for rank in range(harness.pp_size)
        ]
        rank_metas = [
            MultiKVConnectorWorkerMetadata(
                metadata=(metas[0], save_metas[0].metadata[1])
            ),
            MultiKVConnectorWorkerMetadata(
                metadata=(
                    metas[1] if confirmed_ranks >= 2 else None,
                    save_metas[1].metadata[1],
                )
            ),
        ]
        merged = _aggregate_rank_metas(
            harness,
            rank_metas,
            req_ids=[req_id],
            sampled_token_ids=[[7]],
        )
        harness.scheduler.update_from_output(step1, merged)
        assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
        block_pool = harness.scheduler.kv_cache_manager.block_pool
        if expect_fast_release:
            assert req_id in harness.nixl_scheduler._reqs_not_processed
            assert req_id not in harness.scheduler.requests
            assert req_id not in harness.nixl_scheduler._reqs_need_send
            assert req_id not in harness.nixl_scheduler._aborted_chunk_send_reqs
            assert req_id not in harness.nixl_scheduler._chunk_committed
            assert all(block.ref_cnt == 0 for block in block_pool.blocks)
            assert not harness.nixl_scheduler.has_pending_push_work()
            assert not getattr(
                harness.nixl_scheduler, "_store_recovery_blocked_reqs", set()
            )
            step2 = harness.scheduler.schedule()
            assert step2.num_scheduled_tokens == {}
            nixl_meta2 = step2.kv_connector_metadata.metadata[0]
            assert req_id in nixl_meta2.reqs_not_processed
            assert req_id not in nixl_meta2.reqs_to_send_chunked
            assert req_id not in nixl_meta2.reqs_to_send
            assert not getattr(nixl_meta2, "aborted_chunk_send_reqs", ())

            # Real worker :ERR path for the never-submitted request.
            sent: list[tuple[str, Any]] = []
            w0.nixl_wrapper = SimpleNamespace(
                send_notif=lambda agent, notif_msg=None: sent.append(
                    (agent, notif_msg)
                ),
                transfer=lambda handle: sent.append(("WRITE", handle)),
                get_new_notifs=lambda: {},
            )
            w0.transfer_topo = SimpleNamespace(
                tp_ratio=lambda _n: 1,
                get_engine_info=lambda _eid: SimpleNamespace(remote_tp_size=2),
            )
            w0._effective_pp_producers_for_remote = lambda _eid, _rpp: 1
            w0._remote_agents = {"eng-d0": {0: "agent-d0-r0", 1: "agent-d0-r1"}}
            w0.start_load_kv(nixl_meta2)
            rid_i, is_chunk = w0._abort_err_inbox.get_nowait()
            assert (rid_i, is_chunk) == (req_id, False)
            w0._handle_aborted_send_on_writer(rid_i, is_chunk_aborted=is_chunk)
            assert not any(agent == "WRITE" for agent, _ in sent)
            statuses = sorted(
                (agent, parsed.req_id, parsed.status)
                for agent, notif in sent
                for parsed in [parse_push_notif(notif.decode())]
            )
            assert statuses == [
                ("agent-d0-r0", req_id, "ERR"),
                ("agent-d0-r1", req_id, "ERR"),
            ]
            assert not w0._pending_d_registrations
            # Duplicate PUSH_REG after the abort fence is skipped, no second ERR.
            w0._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg))
            assert len(sent) == 2
            assert not w0._pending_d_registrations
            assert w0._push_obs_stats().skipped_redundant_push_regs >= 1
        else:
            # One rank cannot prove no WRITE. Explicitly cancel the chunk
            # and hold P blocks until all writers report safe completion.
            assert req_id in harness.scheduler.requests
            assert req_id in harness.nixl_scheduler._reqs_need_send
            assert req_id not in harness.nixl_scheduler._reqs_not_processed
            assert harness.scheduler.kv_cache_manager.get_block_ids(req_id)
            step2 = harness.scheduler.schedule()
            assert step2.num_scheduled_tokens == {}
            nixl_meta2 = step2.kv_connector_metadata.metadata[0]
            assert req_id in nixl_meta2.reqs_to_send
            assert req_id not in nixl_meta2.reqs_not_processed
            assert req_id not in nixl_meta2.reqs_to_send_chunked
            assert nixl_meta2.aborted_chunk_send_reqs == (req_id,)
            # Cleanup through the existing finished_sending path.
            harness.scheduler.update_from_output(
                step2,
                _mr_output_with_kv(KVConnectorOutput(finished_sending={req_id})),
            )
            assert req_id not in harness.scheduler.requests
            assert all(block.ref_cnt == 0 for block in block_pool.blocks)
    finally:
        for w in (w0, w1):
            w._recovery.shutdown()
        harness.shutdown()


def test_recovered_deferred_handshake_resubmit_rejected_after_deadline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A deferred handshake resubmit must still run the recovered guard.

    The chunk is committed while fresh, the async handshake stays pending,
    and the writer step-2 resubmission happens after the receipt-age
    boundary. The guard must fence the request before any WRITE and record a
    no-write confirmation.
    """
    clock = _fake_push_clock(monkeypatch)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-recovered-deferred",
        tokens=tokens,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=480.0,
    )
    w = _make_receipt_age_worker()
    writes, notifs = _configure_p_worker_for_native_write(w)
    try:
        req_id = "req-recovered-deferred"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
        )
        _schedule_recovered_prefill(harness, req)
        assert req_id in harness.scheduler.requests
        step1 = harness.scheduler.schedule()
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        chunk_meta = nixl_meta1.reqs_to_send_chunked[req_id]

        clock.t = 0.0
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX
            + encode_push_reg_wire(_matching_push_reg(req_id, chunk_meta))
        )
        w.start_load_kv(nixl_meta1)
        assert (req_id, 0) in w._chunk_plans

        handshake_future: Future = Future()
        handshake_calls: list[int] = []

        def _ensure_handshake(*args: Any, **kwargs: Any) -> Any:
            handshake_calls.append(1)
            if len(handshake_calls) == 1:
                return handshake_future
            return None

        w._ensure_handshake = _ensure_handshake
        w.finish_chunked_bulk_forward()
        w._drain_chunk_inbox()
        assert not writes
        assert w._deferred_push_inbox.empty()
        assert len(handshake_calls) == 1

        # Handshake completes after the recovered receipt-age boundary.
        clock.t = 481.0
        handshake_future.set_result(None)
        rid_d, blocks_d, reg_d = w._deferred_push_inbox.get_nowait()
        assert rid_d == req_id
        w._do_start_push_kv(rid_d, blocks_d, reg_d)
        assert not writes
        assert not w._chunk_plans
        assert not w._sending_transfers.get(req_id)
        assert req_id not in w._pending_d_registrations
        meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=w)
        )
        assert meta is not None
        assert req_id in meta.expired_registrations
        assert (req_id, w._worker_global_rank) in _no_write_confirmations(meta)
        assert not notifs
    finally:
        w._recovery.shutdown()
        harness.shutdown()


def test_recovered_chunk_drain_rejects_expired_commit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """The commit point in _drain_chunk_inbox enforces the recovered guard.

    The plan is committed while fresh (t=400) and the forward fence opens at
    t=430, past the 420s boundary; draining must fence the request before any
    WRITE and record the expiry + no-write confirmation.
    """
    clock = _fake_push_clock(monkeypatch)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-recovered-drain",
        tokens=tokens,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=480.0,
    )
    w = _make_receipt_age_worker()
    writes, notifs = _configure_p_worker_for_native_write(w)
    try:
        req_id = "req-recovered-drain"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
        )
        _schedule_recovered_prefill(harness, req)
        assert req_id in harness.scheduler.requests
        step1 = harness.scheduler.schedule()
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        chunk_meta = nixl_meta1.reqs_to_send_chunked[req_id]

        clock.t = 0.0
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX
            + encode_push_reg_wire(_matching_push_reg(req_id, chunk_meta))
        )
        clock.t = 400.0
        w.start_load_kv(nixl_meta1)
        assert (req_id, 0) in w._chunk_plans

        w.finish_chunked_bulk_forward()
        clock.t = 430.0
        w._drain_chunk_inbox()
        assert not writes
        assert not w._chunk_plans
        assert not w._chunk_deferred
        assert not w._sending_transfers.get(req_id)
        assert req_id not in w._pending_d_registrations
        meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=w)
        )
        assert meta is not None
        assert req_id in meta.expired_registrations
        assert (req_id, w._worker_global_rank) in _no_write_confirmations(meta)
        assert not notifs
    finally:
        w._recovery.shutdown()
        harness.shutdown()


def test_recovered_submitted_write_never_emits_no_write_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A recovered request with a submitted WRITE never claims "no write".

    The first chunk WRITE is submitted through the mock native boundary; a
    later guard rejection of the next chunk must report the expiry but must
    not emit a no-write confirmation, so the scheduler can never fast-free a
    possibly in-flight request.
    """
    clock = _fake_push_clock(monkeypatch)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-recovered-submitted",
        tokens=tokens,
        kv_cfg=kv_cfg,
        push_lease_duration=30,
        push_registration_timeout=480.0,
    )
    w = _make_receipt_age_worker()
    writes, notifs = _configure_p_worker_for_native_write(w)
    try:
        req_id = "req-recovered-submitted"
        req = _make_request(
            req_id,
            tokens,
            kv_transfer_params=_prefill_decode_params("eng-d0"),
        )
        _schedule_recovered_prefill(harness, req)
        assert req_id in harness.scheduler.requests
        step1 = harness.scheduler.schedule()
        nixl_meta1 = step1.kv_connector_metadata.metadata[0]
        chunk_meta = nixl_meta1.reqs_to_send_chunked[req_id]

        clock.t = 0.0
        w._handle_push_reg_notif(
            PUSH_REG_NOTIF_PREFIX
            + encode_push_reg_wire(_matching_push_reg(req_id, chunk_meta))
        )
        w.start_load_kv(nixl_meta1)
        w.finish_chunked_bulk_forward()
        w._drain_chunk_inbox()
        assert len(writes) == 1
        assert len(w._sending_transfers[req_id]) == 1

        # A second chunk armed after the receipt-age boundary is fenced, but
        # the earlier submitted WRITE forbids a no-write confirmation.
        clock.t = 481.0
        next_chunk = ChunkPushReqMeta(
            local_block_ids=chunk_meta.local_block_ids,
            decode_engine_id="eng-d0",
            prefill_tokens=chunk_meta.prefill_tokens,
            block_offsets=chunk_meta.block_offsets,
            chunk_index=1,
            is_last_chunk=True,
        )
        w._arm_one_chunk_request(req_id, next_chunk)
        assert len(writes) == 1
        assert not w._chunk_plans
        meta = IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=w)
        )
        assert meta is not None
        assert req_id in meta.expired_registrations
        assert not any(rid == req_id for rid, _rank in _no_write_confirmations(meta))
        assert not notifs

        w._handle_aborted_send_on_writer(req_id, is_chunk_aborted=True)
        assert req_id in w._aborted_inflight_sends
        assert req_id in w._sending_transfers
        assert not notifs
    finally:
        w._recovery.shutdown()
        harness.shutdown()


# ---------------------------------------------------------------------------
# A2-4 receipt cleanup lock, duplicate registration and age reset
# ---------------------------------------------------------------------------


def test_expire_receipts_forgets_received_at_under_chunk_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_expire_receipts clears received_at while holding _chunk_lock."""
    _fake_push_clock(monkeypatch)
    w = _make_receipt_age_worker()
    req_id = "req-receipt-expire"
    epoch = "d" * 32
    recovery = w._recovery
    recovery.activate(req_id, epoch, 480.0)
    reg_data = _reliable_push_reg(req_id, epoch=epoch)
    w._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg_data))
    assert req_id in w._pending_d_registrations
    received = getattr(w, "_pending_d_reg_received_at", None)
    assert isinstance(received, dict) and received.get(req_id) == 0.0
    assert len(recovery.receipts) == 1
    receipt = next(iter(recovery.receipts.values()))

    lock_states: list[bool] = []
    original_forget = w._forget_pending_reg_received_at

    def _spy_forget(*keys: str | None) -> None:
        lock_states.append(w._chunk_lock.locked())
        original_forget(*keys)

    monkeypatch.setattr(w, "_forget_pending_reg_received_at", _spy_forget)
    recovery._expire_receipts(receipt.expires + 1.0)
    assert lock_states == [True], "received_at must be forgotten under _chunk_lock"
    assert req_id not in w._pending_d_registrations
    assert req_id not in getattr(w, "_pending_d_reg_received_at", {})
    assert not recovery.receipts
    meta = IluNixlPushConnector.build_connector_worker_meta(
        SimpleNamespace(connector_worker=w)
    )
    assert meta is not None
    assert req_id in meta.expired_registrations


@pytest.mark.parametrize("reliable", [False, True])
def test_engine_abort_fences_duplicate_push_registration(
    monkeypatch: pytest.MonkeyPatch,
    reliable: bool,
) -> None:
    """A duplicate PUSH_REG after engine abort must not re-stage or refresh age.

    ``_abort_pending_sends_for_engine`` drops the pending registration and
    installs a cancel fence; replaying the same wire must be skipped instead
    of rebuilding the pending entry with a new ``received_at`` age.
    """
    clock = _fake_push_clock(monkeypatch)
    w = _make_receipt_age_worker()
    req_id = "req-engine-abort"
    epoch = "e" * 32
    recovery = w._recovery
    recovery.activate(req_id, epoch, 480.0)
    if reliable:
        reg_data = _reliable_push_reg(req_id, epoch=epoch)
    else:
        reg_data = _sample_push_reg(req_id)
    wire = PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg_data)
    w._handle_push_reg_notif(wire)
    assert req_id in w._pending_d_registrations

    clock.t = 10.0
    w._abort_pending_sends_for_engine("eng-d0")
    assert req_id not in w._pending_d_registrations

    clock.t = 100.0
    w._handle_push_reg_notif(wire)
    assert req_id not in w._pending_d_registrations
    assert w._push_obs_stats().skipped_redundant_push_regs >= 1
    meta = IluNixlPushConnector.build_connector_worker_meta(
        SimpleNamespace(connector_worker=w)
    )
    assert meta is None or req_id not in (
        meta.expired_registrations | meta.cancelled_producers
    )


@pytest.mark.parametrize("reliable", [False, True])
def test_duplicate_push_registration_does_not_refresh_received_at(
    monkeypatch: pytest.MonkeyPatch,
    reliable: bool,
) -> None:
    """A duplicate PUSH_REG while pending must keep the original receipt age.

    The duplicate is delivered at t=100; the recovered guard must still use
    the original received_at (t=0) so t=420 is rejected. If the duplicate had
    refreshed the age to 100, 420 would still be inside the window.
    """
    clock = _fake_push_clock(monkeypatch)
    w = _make_receipt_age_worker()
    req_id = "req-dup-age"
    epoch = "f" * 32
    recovery = w._recovery
    recovery.activate(req_id, epoch, 480.0)
    if reliable:
        reg_data = _reliable_push_reg(req_id, epoch=epoch)
    else:
        reg_data = _sample_push_reg(req_id)
    wire = PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg_data)
    w._handle_push_reg_notif(wire)
    assert req_id in w._pending_d_registrations

    clock.t = 100.0
    w._handle_push_reg_notif(wire)
    assert req_id in w._pending_d_registrations
    assert w._push_obs_stats().skipped_redundant_push_regs >= 1

    # Mark the request recovered via the real metadata snapshot field, then
    # arm at t=420: the guard must reject using the original t=0 receipt age.
    recovered_meta = IluNixlPushConnectorMetadata()
    recovered_meta.store_recovered_reqs = (req_id,)
    w.start_load_kv(recovered_meta)
    clock.t = 420.0
    w._arm_one_chunk_request(req_id, _receipt_age_chunk_meta())
    assert not w._chunk_plans
    assert req_id not in w._pending_d_registrations
    meta = IluNixlPushConnector.build_connector_worker_meta(
        SimpleNamespace(connector_worker=w)
    )
    assert meta is not None
    assert req_id in meta.expired_registrations
    assert (req_id, w._worker_global_rank) in _no_write_confirmations(meta)


@pytest.mark.parametrize("dcp_size", [1, 2])
def test_store_recovery_no_write_proof_covers_real_pcp_and_empty_producer(dcp_size):
    sched = object.__new__(push_scheduler_mod.IluNixlPushConnectorScheduler)
    sched.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=2,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=dcp_size,
        ),
    )
    request_id = "recovered-empty-stage"
    expected = set(range(4 if dcp_size > 1 else 2))
    proof = set()
    for pp_rank in range(2):
        for pcp_rank in range(2 if dcp_size > 1 else 1):
            worker = _make_receipt_age_worker()
            worker._worker_global_rank = pp_rank
            worker._empty_producer_rank = True
            worker._is_predictable_empty_producer = lambda: True
            worker.pcp_size = 2
            worker.pcp_rank = pcp_rank
            worker.pcp_dcp_sharded = dcp_size > 1
            metadata = IluNixlPushConnectorMetadata()
            metadata.store_recovered_reqs = (request_id,)
            worker.start_load_kv(metadata)
            worker._arm_one_chunk_request(request_id, _receipt_age_chunk_meta())
            done = IluNixlPushConnector.build_connector_worker_meta(
                SimpleNamespace(connector_worker=worker),
            )
            assert done is not None
            proof.update(
                rank for rid, rank in _no_write_confirmations(done) if rid == request_id
            )
            worker._recovery.shutdown()

    assert proof == expected
    largest = max(proof)
    sched.note_store_recovery_no_write({request_id: proof - {largest} | {largest + 1}})
    assert not sched._store_recovery_no_write_confirmed(request_id)
    sched.note_store_recovery_no_write({request_id: {largest}})
    assert sched._store_recovery_no_write_confirmed(request_id)


def test_store_recovery_guarded_fence_is_cleaned_after_peer_disconnect(monkeypatch):
    clock = _fake_push_clock(monkeypatch)
    worker = _make_receipt_age_worker()
    req_id = "recovered-guard-then-disconnect"
    metadata = IluNixlPushConnectorMetadata()
    metadata.store_recovered_reqs = (req_id,)
    worker.start_load_kv(metadata)
    reg = _matching_push_reg(req_id, _receipt_age_chunk_meta())
    worker._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg))
    clock.t = 481.0
    worker._arm_one_chunk_request(req_id, _receipt_age_chunk_meta())
    meta = IluNixlPushConnector.build_connector_worker_meta(
        SimpleNamespace(connector_worker=worker),
    )
    assert meta is not None and _no_write_confirmations(meta)
    worker._remote_agents.clear()
    worker._session_accepts_work = lambda engine_id: False
    worker._abort_pending_sends_for_engine("eng-d0")
    assert not worker.get_transfer_results().finished_sending
    assert not worker._send_done_pending
    assert (
        IluNixlPushConnector.build_connector_worker_meta(
            SimpleNamespace(connector_worker=worker),
        )
        is None
    )

    # The Scheduler can still publish an in-flight request's recovery snapshot
    # after the peer stops. That snapshot must not resurrect Worker state.
    worker.start_load_kv(metadata)
    assert req_id in worker._store_recovery_reqs
    abort = IluNixlPushConnectorMetadata()
    abort.aborted_chunk_send_reqs = (req_id,)
    worker.start_load_kv(abort)
    queued_req_id, is_chunk_aborted = worker._abort_err_inbox.get_nowait()
    assert (queued_req_id, is_chunk_aborted) == (req_id, True)
    worker._handle_aborted_send_on_writer(
        queued_req_id,
        is_chunk_aborted=is_chunk_aborted,
    )
    assert worker.get_transfer_results().finished_sending == {req_id}
    assert req_id not in worker._producer_regs
    worker.start_load_kv(metadata)
    assert req_id not in worker._store_recovery_reqs
    worker._recovery.shutdown()


def test_recovery_budget_expires_after_nonfinal_chunk(monkeypatch, tmp_path):
    clock = _fake_push_clock(monkeypatch)
    monkeypatch.setattr(push_scheduler_mod, "time", push_worker_mod.time)
    kv_cfg = _make_kv_cache_config(multi_group=True, mixed_precision=False)
    tokens = list(range(PROMPT_TOKENS))
    harness = _make_recovered_harness(
        monkeypatch,
        tmp_path,
        engine_id="p-budget-between-chunks",
        tokens=tokens,
        kv_cfg=kv_cfg,
        push_registration_timeout=100.0,
    )
    try:
        req_id = "req-budget-between-chunks"
        req = _make_request(
            req_id, tokens, kv_transfer_params=_prefill_decode_params(), max_tokens=1
        )
        _schedule_recovered_prefill(harness, req)
        full_budget = harness.scheduler.max_num_scheduled_tokens
        harness.scheduler.max_num_scheduled_tokens = 2048
        first = harness.scheduler.schedule()
        first_nixl = first.kv_connector_metadata.metadata[0]
        assert first.num_scheduled_tokens == {req_id: 2048}
        assert not first_nixl.reqs_to_send_chunked[req_id].is_last_chunk
        metas = [
            harness.run_rank_save(rank, first.kv_connector_metadata)
            for rank in range(harness.pp_size)
        ]
        harness.scheduler.update_from_output(
            first,
            _aggregate_rank_metas(
                harness, metas, req_ids=[req_id], sampled_token_ids=[[]]
            ),
        )
        assert req.status == RequestStatus.RUNNING

        harness.scheduler.max_num_scheduled_tokens = full_budget
        clock.t = 50.0
        final = harness.scheduler.schedule()
        assert final.num_scheduled_tokens == {req_id: PROMPT_TOKENS - 2048}
        assert (
            req_id not in final.kv_connector_metadata.metadata[0].reqs_to_send_chunked
        )
        final_metas = [
            harness.run_rank_save(rank, final.kv_connector_metadata)
            for rank in range(harness.pp_size)
        ]
        held = harness.scheduler.kv_cache_manager.get_block_ids(req_id)
        harness.scheduler.update_from_output(
            final,
            _aggregate_rank_metas(
                harness,
                final_metas,
                req_ids=[req_id],
                sampled_token_ids=[[7]],
            ),
        )
        assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert harness.scheduler.kv_cache_manager.get_block_ids(req_id) == held
        cancel = harness.scheduler.schedule()
        assert cancel.kv_connector_metadata.metadata[0].aborted_chunk_send_reqs == (
            req_id,
        )
        harness.scheduler.update_from_output(
            cancel,
            _mr_output_with_kv(KVConnectorOutput(finished_sending={req_id})),
        )
        assert req_id not in harness.scheduler.requests
    finally:
        harness.shutdown()
