# SPDX-License-Identifier: Apache-2.0
"""Bounded pre-output WRITE recovery: shared permit, new generation, drain."""

from __future__ import annotations

import gc
import queue
import threading
import time
import urllib.error
from contextlib import contextmanager
from threading import Thread
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import MagicMock, Mock

import msgspec
import pytest

from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_recovery import (
    RID,
    WRITERS,
    Bus,
    stop_reaping,
    wait_for,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
    decode_push_reg_wire,
    encode_push_reg_wire,
    format_push_notif,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    push_scheduler as push_scheduler_mod,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    push_worker,
    recovery,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
    _CHUNK_PROGRESS_PREFIX,
    registration_key,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.connector import (
    IluNixlPushConnector,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
    ChunkPushPlan,
    IluNixlPushConnectorMetadata,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_scheduler import (
    IluNixlPushConnectorScheduler,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.push_worker import (
    PUSH_REG_NOTIF_PREFIX,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
    WRITE_RETRY_STATUS,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery_worker_controller import (
    WriteRecoveryWorkerController,
)


class FakeAuthorizer:
    def __init__(self, callback, report=None):
        self.callback = callback
        self.report = report
        self.calls = []
        self.failures = []

    def authorize(self, scope, failure):
        self.calls.append((scope, failure))
        return self.callback(scope, failure)

    def report_failure(self, scope, failure, *, leg=None, evidence=None):
        self.failures.append((scope, failure, leg, evidence))
        if self.report is not None:
            if leg is None and evidence is None:
                self.report(scope, failure)
            else:
                self.report(scope, failure, leg=leg, evidence=evidence)


class StrictRouterAuthorizer:
    """Mimics the Rust Router: /authorize only returns GRANT_RETRY or DENY."""

    def __init__(self, decision):
        from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
            PermitDecision,
        )

        assert decision in (PermitDecision.GRANT_RETRY, PermitDecision.DENY)
        self.decision = decision
        self.calls = []
        self.failures = []

    def authorize(self, scope, failure):
        self.calls.append((scope, failure))
        return self.decision

    def report_failure(self, scope, failure, *, leg=None, evidence=None):
        self.failures.append((scope, failure, leg, evidence))


def _last_chunk_plan(rid=RID, registration=None):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushPlan,
    )

    return ChunkPushPlan(
        request_id=rid,
        local_block_ids=[],
        decode_engine_id="eng-d0",
        remote_request_id=rid,
        prefill_tokens=0,
        layer_start=0,
        layer_end=0,
        prefill_chunk_index=0,
        is_last_chunk=True,
        registration=dict(registration or {}),
    )


class _FakeBaseScheduler:
    """Minimal stub for NixlPushConnectorScheduler so real IluNixlPushConnectorScheduler.__init__ runs."""

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        self.vllm_config = vllm_config
        self.engine_id = engine_id
        self.kv_cache_config = kv_cache_config
        self.side_channel_host = "127.0.0.1"
        self.side_channel_port = 6600
        self.block_size = 64
        self.transfer_tp_size = 1
        self._TRANSFER_MODE = "push"
        self._ilu_group_clips = ()
        self._has_mamba = False
        self.use_host_buffer = False
        self._kv_lease_duration = 480
        self._reqs_need_recv = {}
        self._remote_block_starts = {}
        self._reqs_need_send = {}
        self._reqs_need_save = {}
        self._reqs_in_batch = set()
        self._reqs_not_processed = set()
        self._heartbeat_by_engine = {}
        self._heartbeat_req_engine = {}
        self._last_heartbeat_time = 0.0
        self._heartbeat_interval = 80
        self._push_registration_deadlines = {}
        self._push_pending_registrations = {}
        self._finished_request_blocks = {}
        self._newly_finished_push_blocks = {}
        self._reg_block_pool = Mock()

    def shutdown(self) -> None:
        pass

    def has_pending_push_work(self) -> bool:
        return False

    def update_connector_output(self, connector_output) -> None:
        pass

    def build_connector_meta(self, scheduler_output):
        return IluNixlPushConnectorMetadata()

    def request_finished(self, request, block_ids):
        return False, None

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int):
        pass

    def get_exchange_clipped_blocks(self, block_ids, clip_ssm: bool = True):
        return block_ids

    def compute_remote_block_starts(self, blocks):
        return [0]


class _RealInitPushScheduler(IluNixlPushConnectorScheduler, _FakeBaseScheduler):
    """Runs real IluNixlPushConnectorScheduler.__init__ without native ZMQ/vLLM engine setup."""

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        # Invoke _FakeBaseScheduler.__init__ directly as the base, then run
        # IluNixlPushConnectorScheduler.__init__ with super() patched via MRO.
        super().__init__(vllm_config, engine_id, kv_cache_config)


class _RealInitSchedulerMRO(
    push_scheduler_mod.ProxyRegistrationMixin,
    _FakeBaseScheduler,
):
    pass


def _make_push_scheduler(
    *, role: str = "kv_consumer", enable_recovery: bool = False
) -> IluNixlPushConnectorScheduler:
    """Lightweight factory exercising real IluNixlPushConnectorScheduler.__init__."""
    extra_cfg = {"enable_preoutput_recovery": enable_recovery}
    kv_cfg = NS(
        kv_role=role,
        kv_connector_extra_config=dict(extra_cfg),
    )
    kv_cfg.get_from_extra_config = (
        lambda k, d=None: kv_cfg.kv_connector_extra_config.get(k, d)
    )
    vllm_cfg = NS(
        parallel_config=NS(
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
            data_parallel_index=0,
        ),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=True),
        model_config=NS(hf_config=NS(num_hidden_layers=1)),
        kv_transfer_config=kv_cfg,
    )
    kv_cache_cfg = NS(kv_cache_groups=())
    engine_id = "eng-d0" if role == "kv_consumer" else "eng-p0"

    orig_base_init = push_scheduler_mod.NixlPushConnectorScheduler.__init__
    orig_init_proxy = IluNixlPushConnectorScheduler._init_proxy_registration
    push_scheduler_mod.NixlPushConnectorScheduler.__init__ = _FakeBaseScheduler.__init__
    try:
        real = IluNixlPushConnectorScheduler(vllm_cfg, engine_id, kv_cache_cfg)
    finally:
        push_scheduler_mod.NixlPushConnectorScheduler.__init__ = orig_base_init
        IluNixlPushConnectorScheduler._init_proxy_registration = orig_init_proxy
    real.get_exchange_clipped_blocks = lambda block_ids, clip_ssm=True: block_ids
    real.compute_remote_block_starts = lambda blocks: [0]
    real._reg_block_pool = Mock()
    return real


class _FakeBaseWorker:
    """Minimal base stub so real IluNixlPushConnectorWorkerMixin.__init__ runs on CPU."""

    def __init__(self, vllm_config, role, kv_cache_config):
        self.vllm_config = vllm_config
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self.kv_cache_config = kv_cache_config
        self.engine_id = "eng-d0" if role == "kv_consumer" else "eng-p0"
        self.world_size = 2 if role == "kv_producer" else 1
        self.tp_rank = 0
        self.pcp_rank = 0
        self.pcp_dcp_sharded = False
        self.use_host_buffer = False
        self._is_hma_required = False
        self._engine_ttl = 3600.0
        self.transfer_topo = NS(tp_ratio=lambda n: 1)
        self.xfer_stats = NS(
            expired_count=0,
            record_kv_expired_req=lambda: setattr(
                self.xfer_stats, "expired_count", self.xfer_stats.expired_count + 1
            ),
            record_failed_transfer=lambda: None,
            record_transfer=lambda *_a, **_kw: None,
            record_failed_notification=lambda: None,
        )
        self._remote_agents = (
            {"eng-d0": {0: "agent-d0-r0", 1: "agent-d0-r1"}}
            if role == "kv_producer"
            else {}
        )
        self._handshake_lock = threading.Lock()
        self._reqs_to_send = {}
        self._reqs_to_process = set()
        self._recving_metadata = {}
        self._recving_transfers = {}
        self._recv_failures = set()
        self._failed_recv_reqs = queue.Queue()
        self._pending_recv_notifs = {}
        self._invalid_block_ids = queue.Queue()
        self.consumer_notification_counts_by_req = {}
        self.expected_consumer_notifications_by_req = {}
        self._sending_transfers = {}
        self._sending_transfers_lock = threading.Lock()
        self._send_failures = set()
        self._reg_send_inbox = queue.Queue()
        self._deferred_push_inbox = queue.Queue()
        self._finished_blocks_inbox = queue.Queue()
        self._evict_finished_inbox = queue.Queue()
        self._pending_completion_notifs = queue.Queue()
        self._push_writer_wake = threading.Event()
        self._push_writer_stop = threading.Event()
        self._push_finished_blocks = {}
        self._pending_d_registrations = {}
        self.nixl_wrapper = Mock()
        self.pre_recvs = set()
        self.side_channel_host = "127.0.0.1"
        self.side_channel_port = 6600
        self._engine_last_active = {}
        self._kv_lease_duration = 480
        self._replaced_remote_engines = {}
        self._pending_remote_engine_cleanups = set()
        self._remote_engine_last_seen = {}
        self._has_mamba = False
        self._is_deepseek_mla = False
        self._use_pcp_dcp = False
        self.pcp_size = 1
        self.dcp_size = 1
        self.dcp_rank = 0
        self._direct_recv_sync_event = None
        self._direct_recv_sync_stream = None
        self.device = "cpu"
        self._kv_role = role


def _make_real_worker(*, role: str, enable_recovery: bool = False):
    """Lightweight factory exercising real IluNixlPushConnectorWorker.__init__."""
    extra_cfg = {
        "enable_preoutput_recovery": enable_recovery,
        "kv_lease_duration": 480,
        "push_registration_timeout": 480.0,
    }
    kv_cfg = NS(
        kv_role=role,
        kv_connector_extra_config=dict(extra_cfg),
    )
    kv_cfg.get_from_extra_config = (
        lambda k, d=None: kv_cfg.kv_connector_extra_config.get(k, d)
    )
    vllm_cfg = NS(
        parallel_config=NS(
            pipeline_parallel_size=1,
            tensor_parallel_size=2 if role == "kv_producer" else 1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_index=0,
        ),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=True),
        model_config=NS(hf_config=NS(num_hidden_layers=1)),
        kv_transfer_config=kv_cfg,
    )
    kv_cache_cfg = NS(kv_cache_groups=(object(),))

    @contextmanager
    def _no_ucx(*_a, **_kw):
        yield False

    orig_base_init = push_worker.NixlPushConnectorWorker.__init__
    orig_ucx = push_worker.ucx_progress
    orig_dsv41 = push_worker.resolve_dsv41_layout
    orig_val_pp = push_worker.validate_decode_pp_split
    orig_pp = push_worker.get_pp_group
    orig_split = push_worker.resolve_pp_split
    push_worker.NixlPushConnectorWorker.__init__ = _FakeBaseWorker.__init__
    push_worker.ucx_progress = _no_ucx
    push_worker.resolve_dsv41_layout = lambda *_a, **_kw: None
    push_worker.validate_decode_pp_split = lambda *_a, **_kw: None
    push_worker.get_pp_group = lambda: NS(rank_in_group=0, world_size=1)
    push_worker.resolve_pp_split = lambda *_a, **_kw: "1"
    try:
        w = push_worker.IluNixlPushConnectorWorker(vllm_cfg, role, kv_cache_cfg)
    finally:
        push_worker.NixlPushConnectorWorker.__init__ = orig_base_init
        push_worker.ucx_progress = orig_ucx
        push_worker.resolve_dsv41_layout = orig_dsv41
        push_worker.validate_decode_pp_split = orig_val_pp
        push_worker.get_pp_group = orig_pp
        push_worker.resolve_pp_split = orig_split
    w.pp_split = ""
    return w


def _make_p_worker(*, enable_recovery: bool = False):
    return _make_real_worker(role="kv_producer", enable_recovery=enable_recovery)


def _make_d_worker(*, enable_recovery: bool = False):
    return _make_real_worker(role="kv_consumer", enable_recovery=enable_recovery)


def _set_recovery_enabled(obj, enabled: bool) -> None:
    obj._write_recovery_enabled = bool(enabled)
    if hasattr(obj, "_write_recovery") and obj._write_recovery is not None:
        obj._write_recovery.enabled = bool(enabled)
    if hasattr(obj, "_wr") and obj._wr is not None:
        obj._wr.enabled = bool(enabled)


def _make_write_recovery_worker(authorizer, *, epoch="a" * 32):
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _sample_push_reg,
    )

    worker = _make_p_worker(enable_recovery=True)
    worker._worker_global_rank = 0
    worker._wr.authorizer = authorizer
    worker._wr.executor = None
    worker._recovery.shutdown()
    worker._recovery = NS(
        peer_supports_write_recovery=lambda engine: True,
        safety=queue.SimpleQueue(),
        retry_requests=queue.SimpleQueue(),
        retry_failures=queue.SimpleQueue(),
        staging_states=queue.SimpleQueue(),
        limit=2,
    )
    worker._wr.scopes = {RID: _scope()}
    reg = dict(
        _sample_push_reg(RID),
        reg_epoch=epoch,
        reg_seq=1,
        decode_engine_id="eng-d0",
        remote_engine_id="eng-p0",
        decode_tp_size=1,
        remote_tp_size=1,
        remote_pp_size=1,
        write_generation=0,
    )
    worker._wr.generation_info[RID] = {
        "epoch": epoch,
        "reg_seq": 1,
        "engine": "eng-d0",
        "remote_request_id": RID,
        "generation": 0,
        "submitted": True,
        "submit_ambiguous": False,
        "registration": reg,
    }
    worker._wr.generation_plans[RID] = [_last_chunk_plan(registration=reg)]
    emitted = []
    worker._emit_registration_error = lambda *args, **kwargs: emitted.append(
        (args, kwargs)
    )
    return worker, emitted, reg


class WriteRecoveryBus(Bus):
    def __init__(self, monkeypatch, *args, **kwargs):
        super().__init__(monkeypatch, *args, **kwargs)
        self.retry_generations = []

    def send(self, rank, notif_msg):
        data = decode_push_reg_wire(notif_msg[len(PUSH_REG_NOTIF_PREFIX) :])
        if not data.get("cancel_active_recv"):
            generation = int(data.get("write_generation", 0) or 0)
            if generation > 0:
                self.retry_generations.append((rank, data))
                self.tx[rank] = notif_msg
            else:
                assert self.tx.setdefault(rank, notif_msg) == notif_msg
            self.sent[rank] += 1
            if rank in self.drop and (self.permanent or self.sent[rank] == 1):
                return
        self.ps[rank]._handle_push_reg_notif(notif_msg)


def _scope() -> dict:
    return {
        "recovery_protocol": "pd-pre-output-recovery/v1",
        "logical_request_id": "logical-1",
        "route_attempt_id": "attempt-1",
        "action_id": "nixl_write_retry",
        "recovery_credential": "secret",
    }


def _enable_recovery(b, authorizer=None):
    if authorizer is None:
        authorizer = FakeAuthorizer(lambda scope, failure: "grant_retry")
    for worker in [b.d, *b.ps]:
        _set_recovery_enabled(worker, True)
        if not hasattr(worker, "_stage_active"):
            worker._stage_active = {}
        if not hasattr(worker, "_chunk_queued"):
            worker._chunk_queued = {}
        if not hasattr(worker, "_staging_counts_lock"):
            worker._staging_counts_lock = threading.Lock()
        if not hasattr(worker, "_draining_d_cancels"):
            worker._draining_d_cancels = {}
        if not hasattr(worker, "_source_retirement_requested"):
            worker._source_retirement_requested = set()
        if not hasattr(worker, "_aborted_stage_inflight_chunk"):
            worker._aborted_stage_inflight_chunk = {}
        worker._wr = WriteRecoveryWorkerController(worker, enabled=True)
        worker._wr.executor = None
        worker._wr.authorizer = authorizer
        worker._wr.remember_scopes({b.producer: _scope()})
        worker._log_failure = Mock()
        worker.xfer_stats.record_failed_transfer = Mock()
        worker.xfer_stats.record_transfer = Mock()
        worker.xfer_stats.record_kv_expired_req = Mock()
        worker.nixl_wrapper.get_new_notifs = lambda: {}
        worker.nixl_wrapper.release_xfer_handle = Mock()
        worker.nixl_wrapper.get_xfer_telemetry = lambda _: None
    b.d._recovery.write_recovery_peers["eng-p0"] = True
    b.d._worker_global_rank = 0
    for rank, worker in enumerate(b.ps):
        worker._recovery.write_recovery_peers["eng-d0"] = True
        worker._worker_global_rank = rank
    return authorizer


def _start_writer(monkeypatch, worker, check_state):
    worker._cuda_device_id = 0
    worker._stock_pop_done_transfers_supports_kind = False
    worker.nixl_wrapper.check_xfer_state = check_state
    monkeypatch.setattr(push_worker, "current_platform", Mock())
    worker._push_writer_thread = Thread(target=worker._push_writer_loop, daemon=True)
    worker._push_writer_thread.start()
    return worker._push_writer_thread


def _scheduler_for_retry(b, old_epoch, deadline):
    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    _set_recovery_enabled(sched, True)
    sched._reg_retries = 2
    sched._reg_seq = 1
    blocks = (object(),)
    sched._reg_allocations = {RID: (old_epoch, blocks)}
    sched._reg_isolated = {}
    sched._reg_block_pool = Mock()
    sched._push_registration_deadlines = {RID: deadline}
    sched._write_recovery.reg_registration_templates = {
        RID: dict(
            b.data,
            allocation_epoch=old_epoch,
            reg_epoch=old_epoch,
            reg_seq=1,
        )
    }
    sched._write_recovery.retry_used = set()
    sched._write_recovery.retry_rejections = []
    sched._write_recovery.failures = {}
    sched._push_pending_registrations = {}
    sched._pending_reg_staged_at = {}
    return sched, blocks


def _tagged_result(epoch, rank, status="OK"):
    body = format_push_notif(RID, 1, len(WRITERS), src_pp=rank, src_tp=0, status=status)
    return recovery.REG_RESULT + msgspec.msgpack.encode((epoch, "eng-p0", body))


def _wait_for_retry_request(b, old_epoch):
    wait_for(
        lambda: bool(
            getattr(b.d._recovery, "retry_requests", None)
            and not b.d._recovery.retry_requests.empty()
        )
    )
    meta = IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=b.d))
    assert meta is not None
    assert (RID, old_epoch, 0) in meta.write_retry_requests
    return meta


def _mint_and_send(b, meta, old_epoch, deadline):
    sched, _ = _scheduler_for_retry(b, old_epoch, deadline)
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta)
    )
    new_reg = sched._push_pending_registrations[RID]
    assert new_reg["write_generation"] == 1
    assert new_reg["reg_epoch"] != old_epoch
    assert new_reg["reg_seq"] == 2
    assert sched._push_registration_deadlines[RID] == deadline
    b.d._recovery.activate(
        RID, new_reg["allocation_epoch"], 480.0, retry_generation=True
    )
    b.d._send_registration_to_p(RID, new_reg)
    return sched, new_reg


def _start_failed_write(b, monkeypatch, fail_rank=1, authorizer=None):
    _enable_recovery(b, authorizer)
    worker = b.ps[fail_rank]
    original = worker.nixl_wrapper.transfer
    calls = {"n": 0}

    def transfer(handle):
        calls["n"] += 1
        if calls["n"] == 1:
            b.writes[fail_rank] += 1
            return None
        return original(handle)

    worker.nixl_wrapper.transfer = transfer
    b.start()
    b.blocks()
    assert b.writes[fail_rank] == 1
    for rank, p in enumerate(b.ps):
        check = (lambda h: "ERR") if rank == fail_rank else (lambda h: "DONE")
        _start_writer(monkeypatch, p, check)
    return calls


def _stop_writers(b):
    for worker in b.ps:
        if getattr(worker, "_push_writer_thread", None) is not None:
            stop_reaping(worker)


def test_healthy_path_does_not_call_permit_or_add_generation(monkeypatch):
    def forbidden(scope, failure):
        raise AssertionError((scope, failure))

    b = WriteRecoveryBus(monkeypatch)
    authorizer = _enable_recovery(b, FakeAuthorizer(forbidden))
    b.start()
    b.blocks()
    assert b.writes == {
        1: 1,
        3: 1,
        5: 1,
        7: 1,
    }
    assert b.retry_generations == []
    assert b.d._recovery.pending[RID].completed == set(WRITERS)
    b.d._get_new_notifs()
    assert RID in b.d._recving_transfers
    b.d.get_transfer_results()
    assert authorizer.calls == []
    assert b.d._recovery.retry_requests.empty()


def test_registration_retransmit_stays_in_original_generation(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    authorizer = _enable_recovery(b)
    b.drop = {1}
    b.start()
    b.blocks()
    b.tick(1)
    b.tick(2)
    assert b.writes == {1: 1, 3: 1, 5: 1, 7: 1}
    assert b.sent[1] == 2
    assert b.retry_generations == []
    assert authorizer.calls == []
    assert b.d._recovery.pending[RID].completed == set(WRITERS)


def test_committed_write_failure_mints_one_bounded_generation(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    authorizer = FakeAuthorizer(lambda scope, failure: "grant_retry")
    old_epoch = b.data["allocation_epoch"]
    deadline = time.perf_counter() + 480.0
    try:
        calls = _start_failed_write(b, monkeypatch, authorizer=authorizer)
        meta = _wait_for_retry_request(b, old_epoch)
        assert len(authorizer.calls) == 1
        assert authorizer.calls[0][1].reason.value == "write_failed"
        assert authorizer.calls[0][0].logical_request_id == "logical-1"
        sched, new_reg = _mint_and_send(b, meta, old_epoch, deadline)
        wait_for(lambda: b.d._recovery.pending[RID].settled)
        b.d._get_new_notifs()
        assert b.d._recving_transfers.pop(RID) == []
        assert b.writes == {1: 2, 3: 2, 5: 2, 7: 2}
        state = b.d._recovery.pending[RID]
        assert state.epoch == new_reg["allocation_epoch"]
        assert state.write_generation == 1
        assert state.completed == set(WRITERS)
        assert (RID, old_epoch) in b.d._recovery.draining
        b.d._recovery.finished(RID, False)
        assert RID not in b.d._recovery.pending
        # Old drained context is bounded and expires after the lease window.
        b.tick(960.0)
        assert (RID, old_epoch) not in b.d._recovery.draining
        assert sched._write_recovery.retry_used == {RID}
        # No second retry for the same request.
        meta2 = IluNixlPushConnector.build_connector_worker_meta(
            NS(connector_worker=b.d)
        )
        assert meta2 is None
        assert b.retry_generations and all(
            reg["write_generation"] == 1 for _, reg in b.retry_generations
        )
        assert calls["n"] == 2
    finally:
        _stop_writers(b)


def test_partial_completion_waits_for_all_writer_ranks(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    _enable_recovery(b)
    b.start()
    b.blocks()
    b.d._get_new_notifs()
    old_epoch = b.data["allocation_epoch"]
    old_state = b.d._recovery.pending[RID]
    old_state.settled = True
    old_state.retry_requested = True
    old_state.retry_dispatched = True
    b.d.nixl_wrapper.send_notif = Mock()
    # Fresh retry generation state for the same request.
    b.d._recovery.activate(RID, "b" * 32, 480.0, retry_generation=True)
    new_data = dict(
        b.data,
        allocation_epoch="b" * 32,
        reg_epoch="b" * 32,
        reg_seq=2,
        write_generation=1,
    )
    assert b.d._recovery.start(new_data, old_state.targets) is True
    state = b.d._recovery.pending[RID]
    assert state.epoch == "b" * 32 and state.write_generation == 1
    for rank in (1, 3, 5):
        assert b.d._recovery.consume(_tagged_result("b" * 32, rank), rank)
    assert state.completed == {1, 3, 5}
    assert not state.settled
    assert b.d._recovery.terminals.empty()
    assert b.d._recovery.consume(_tagged_result("b" * 32, 7), 7)
    assert state.completed == set(WRITERS)
    assert state.settled
    b.d._get_new_notifs()
    assert RID in b.d._recving_transfers
    assert old_epoch != "b" * 32


def test_old_completion_does_not_pollute_new_generation(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    _enable_recovery(b)
    b.start()
    b.blocks()
    b.d._get_new_notifs()
    old_epoch = b.data["allocation_epoch"]
    old_state = b.d._recovery.pending[RID]
    old_state.settled = True
    old_state.retry_requested = True
    old_state.retry_dispatched = True
    b.d.nixl_wrapper.send_notif = Mock()
    b.d._recovery.activate(RID, "b" * 32, 480.0, retry_generation=True)
    new_data = dict(
        b.data,
        allocation_epoch="b" * 32,
        reg_epoch="b" * 32,
        reg_seq=2,
        write_generation=1,
    )
    assert b.d._recovery.start(new_data, old_state.targets) is True
    state = b.d._recovery.pending[RID]
    assert state.epoch == "b" * 32
    # Late completion tagged with the drained old epoch is ignored for the new
    # generation and does not release Decode early.
    for rank in WRITERS:
        assert b.d._recovery.consume(_tagged_result(old_epoch, rank), rank)
    assert state.completed == set()
    assert not state.settled
    assert b.d._recovery.terminals.empty()


def test_late_and_duplicate_cancel_ack_does_not_pollute_new_generation(
    monkeypatch,
):
    b = WriteRecoveryBus(monkeypatch)
    _enable_recovery(b)
    b.start()
    b.blocks()
    b.d._get_new_notifs()
    old_epoch = b.data["allocation_epoch"]
    old_state = b.d._recovery.pending[RID]
    old_state.settled = True
    old_state.retry_requested = True
    old_state.retry_dispatched = True
    old_state.cancelling = True
    b.d.nixl_wrapper.send_notif = Mock()
    b.d._recovery.activate(RID, "b" * 32, 480.0, retry_generation=True)
    new_data = dict(
        b.data,
        allocation_epoch="b" * 32,
        reg_epoch="b" * 32,
        reg_seq=2,
        write_generation=1,
    )
    assert b.d._recovery.start(new_data, old_state.targets) is True
    state = b.d._recovery.pending[RID]
    for rank in WRITERS:
        assert b.d._recovery.consume(_tagged_result(old_epoch, rank, "CANCEL"), rank)
        assert b.d._recovery.consume(_tagged_result(old_epoch, rank, "CANCEL"), rank)
    assert state.cancelled == set()
    assert state.completed == set()
    assert not state.settled
    for rank in (1, 3):
        assert b.d._recovery.consume(_tagged_result("b" * 32, rank), rank)
        assert b.d._recovery.consume(_tagged_result("b" * 32, rank), rank)
    assert state.completed == {1, 3}
    assert not state.settled


def test_unproven_drain_blocks_retry_and_keeps_isolation(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    authorizer = FakeAuthorizer(lambda scope, failure: "grant_retry")
    _enable_recovery(b, authorizer)
    p = b.ps[1]
    # A released/failed handle without a native terminal state is unproven.
    b.start()
    p._wr.generation_info[RID] = {
        "epoch": b.data["allocation_epoch"],
        "engine": "eng-d0",
        "remote_request_id": RID,
        "generation": 0,
        "submitted": True,
        "submit_ambiguous": True,
        "registration": dict(b.data),
    }
    p._wr.generation_plans[RID] = [_last_chunk_plan()]
    p._wr.unproven.add((RID, b.data["allocation_epoch"]))
    handled = p._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))
    assert handled
    # DRAIN_UNPROVEN is locally non-retryable: it must not burn the Router's
    # shared reroute budget by calling /authorize.
    assert authorizer.calls == []
    assert p._wr.failed_epochs[RID]["reason"] == "drain_unproven"
    assert RID in p._wr.blocked_reqs
    assert not p._wr.active
    assert b.retry_generations == []


def test_drain_deadline_without_all_writer_acks_never_mints_retry(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    _enable_recovery(b)
    b.start()
    old_epoch = b.data["allocation_epoch"]
    state = b.d._recovery.pending[RID]
    for rank in (1, 7):
        b.ps[rank]._wr.unproven.add((RID, old_epoch))
    b.d._recovery.consume(_tagged_result(old_epoch, 1, "RETRY"), 1)
    assert state.retry_requested and state.cancelling
    assert state.cancelled == {3, 5}
    assert not state.settled
    b.t = state.drain_deadline + 1.0
    b.tick(b.t)
    assert state.unproven_logged
    assert b.d._recovery.retry_requests.empty()
    failures = []
    while not b.d._recovery.retry_failures.empty():
        failures.append(b.d._recovery.retry_failures.get_nowait())
    assert failures == [(RID, old_epoch, "drain_unproven")]
    result = b.d.get_transfer_results()
    assert result.failed_recving == {RID}
    epoch = b.data["allocation_epoch"]
    sched = _make_push_scheduler()
    pool = sched._reg_block_pool = Mock()
    blocks = (object(),)
    sched._reg_allocations = {RID: (epoch, blocks)}
    sched._reg_isolated = {}
    assert getattr(b.d, "_worker_global_rank", 0) == 0
    meta = IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=b.d))
    sched._apply_registration_safety(
        NS(finished_recving=result.finished_recving, kv_connector_worker_meta=meta)
    )
    assert sched._reg_isolated
    pool.free_blocks.assert_not_called()


def test_cancel_before_retry_registration_enqueue_fences_new_epoch(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    _enable_recovery(b)
    b.start()
    b.blocks()
    old_epoch = b.data["allocation_epoch"]
    p = b.ps[1]
    new_epoch = "b" * 32
    cancel_data = dict(
        b.data,
        allocation_epoch=new_epoch,
        reg_epoch=new_epoch,
        reg_seq=2,
        cancel_active_recv=True,
        notify_release_only=True,
        local_block_ids=(),
    )
    p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel_data))
    writes_after_cancel = dict(b.writes)
    # The late new-generation PUSH_REG is rejected by the cancellation fence.
    p._handle_push_reg_notif(
        PUSH_REG_NOTIF_PREFIX
        + encode_push_reg_wire(
            dict(
                b.data,
                allocation_epoch=new_epoch,
                reg_epoch=new_epoch,
                reg_seq=2,
                write_generation=1,
            )
        )
    )
    assert b.writes == writes_after_cancel
    assert RID not in p._wr.replay
    assert old_epoch != new_epoch


def test_scheduler_rejects_retry_after_request_finished(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    _enable_recovery(b)
    old_epoch = b.data["allocation_epoch"]
    deadline = time.perf_counter() + 480.0
    sched, _ = _scheduler_for_retry(b, old_epoch, deadline)
    sched._write_recovery.reg_registration_templates.clear()
    meta = recovery_safety_meta = NS(
        write_retry_requests={(RID, old_epoch, 0)},
        write_failure_reasons={},
    )
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta)
    )
    assert sched._push_pending_registrations == {}
    assert sched._write_recovery.retry_rejections
    rid, epoch, reason = sched._write_recovery.retry_rejections[0]
    assert (rid, epoch, reason) == (
        RID,
        old_epoch,
        "reliable_unsupported",
    )
    assert recovery_safety_meta is meta


@pytest.mark.parametrize("retries", [0, 2])
def test_old_topology_uses_existing_failure_path(monkeypatch, retries):
    b = WriteRecoveryBus(monkeypatch, retries)
    authorizer = _enable_recovery(b)
    if retries:
        b.d._recovery.write_recovery_peers.pop("eng-p0", None)
        for p in b.ps:
            p._recovery.write_recovery_peers.pop("eng-d0", None)
    b.start()
    b.blocks()
    state = b.d._recovery.pending[RID]
    assert not state.write_recovery_enabled
    p = b.ps[1]
    info = p._wr.generation_info.get(RID)
    if info is not None:
        assert not p._wr.capable(RID, info["registration"])
        assert not p._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))
    assert authorizer.calls == []
    assert b.retry_generations == []
    assert b.d._recovery.retry_requests.empty()


def test_permit_denied_fails_original_path_and_second_failure_is_bounded(
    monkeypatch,
):
    b = WriteRecoveryBus(monkeypatch)
    authorizer = FakeAuthorizer(lambda scope, failure: "deny")
    try:
        _start_failed_write(b, monkeypatch, authorizer=authorizer)
        wait_for(lambda: len(authorizer.calls) == 1)
        wait_for(lambda: not b.d._recovery.terminals.empty())
        assert not b.d._recovery.pending[RID].retry_requested
        result = b.d.get_transfer_results()
        assert result.failed_recving == {RID}
        assert b.retry_generations == []
        assert b.writes == {1: 1, 3: 1, 5: 1, 7: 1}
        assert len(authorizer.calls) == 1
    finally:
        _stop_writers(b)

    # A failure in the retry generation must not ask for a second permit.
    b2 = WriteRecoveryBus(monkeypatch)
    calls = []
    authorizer2 = FakeAuthorizer(
        lambda scope, failure: (calls.append(failure), "grant_retry")[1]
    )
    _enable_recovery(b2, authorizer2)
    b2.start()
    b2.blocks()
    old_epoch = b2.data["allocation_epoch"]
    p = b2.ps[1]
    info = dict(p._wr.generation_info[RID])
    info.update(
        epoch="b" * 32,
        generation=1,
        registration=dict(info["registration"], reg_epoch="b" * 32),
    )
    p._wr.generation_info[RID] = info
    p._wr.retry_used.add(RID)
    assert p._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))
    assert len(authorizer2.calls) == 0
    # Worker records the failure for scheduler convergence; it does not issue
    # a second permit or a single-rank HTTP failure report on its own.
    assert authorizer2.failures == []
    assert p._wr.failed_epochs[RID]["reason"] == "write_failed"
    assert p._wr.failed_epochs[RID]["epoch"] == "b" * 32
    assert old_epoch != "b" * 32


def test_source_kv_unavailable_signals_failure_without_authorize(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    authorizer = FakeAuthorizer(lambda scope, failure: "deny")
    _enable_recovery(b, authorizer)
    b.start()
    b.blocks()
    p = b.ps[1]
    p._wr.generation_plans.pop(RID, None)
    assert p._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))
    # Source unavailability is locally non-retryable and must leave the
    # Router's shared reroute budget untouched.
    assert authorizer.calls == []
    assert authorizer.failures == []
    assert p._wr.failed_epochs[RID]["reason"] == "source_kv_unavailable"
    assert p._wr.failed_epochs[RID]["epoch"] == b.data["allocation_epoch"]
    assert RID in p._wr.blocked_reqs
    assert b.retry_generations == []
    assert not p._wr.active
    # Source unavailable on a retry registration is also reported typed.
    p._wr.remember_scopes({RID: _scope()})
    p._wr.generation_info[RID] = {
        "epoch": b.data["allocation_epoch"],
        "engine": "eng-d0",
        "remote_request_id": RID,
        "generation": 0,
        "submitted": True,
        "submit_ambiguous": False,
        "registration": dict(b.data),
    }
    p._wr.retry_drained.add((RID, b.data["allocation_epoch"]))
    new_epoch = "b" * 32
    assert p._wr.handle_new_generation(
        RID,
        dict(
            b.data,
            allocation_epoch=new_epoch,
            reg_epoch=new_epoch,
            reg_seq=2,
            write_generation=1,
        ),
        p._recovery,
    )
    assert authorizer.calls == []
    assert authorizer.failures == []
    assert p._wr.failed_epochs[RID]["epoch"] == new_epoch
    assert p._wr.failed_epochs[RID]["reason"] == "source_kv_unavailable"


def test_scope_and_switch_contract():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RecoveryScope,
        parse_recovery_scope,
        write_recovery_enabled,
    )

    cfg = NS(get_from_extra_config={"enable_preoutput_recovery": True}.get)
    assert write_recovery_enabled(cfg)
    assert not write_recovery_enabled(NS(get_from_extra_config={}.get))
    scope = RecoveryScope("logical-1", "attempt-1")
    assert scope.action_id == "nixl_write_retry"
    assert "credential" not in repr(
        RecoveryScope("logical-1", "attempt-1", credential="secret")
    )
    parsed = parse_recovery_scope(
        {
            "recovery_protocol": "pd-pre-output-recovery/v1",
            "logical_request_id": "logical-1",
            "route_attempt_id": "attempt-1",
            "action_id": "other_action",
            "recovery_credential": "secret",
            "authorizer_url": "http://client-supplied.invalid",
        },
        router_url="http://127.0.0.1:9000",
    )
    assert parsed is not None and parsed.credential == "secret"
    assert parsed.action_id == "nixl_write_retry"
    assert parsed.authorizer_url == "http://127.0.0.1:9000"
    assert parsed.to_wire()["recovery_credential"] == "secret"
    assert "authorizer_url" not in parsed.to_wire()
    assert (
        parse_recovery_scope(
            {
                "logical_request_id": "logical-1",
                "route_attempt_id": "attempt-1",
            }
        )
        is None
    )
    with pytest.raises(ValueError):
        RecoveryScope("", "attempt-1")


def test_staging_safe_state_query_tracks_stage_and_writes():
    worker = _make_p_worker()
    assert worker.request_staging_safe_state(RID)["safe"]
    worker._stage_active[RID] = 1
    assert not worker.request_staging_safe_state(RID)["safe"]
    worker._stage_active.pop(RID)
    worker._sending_transfers[RID] = [object()]
    state = worker.request_staging_safe_state(RID)
    assert not state["safe"] and state["inflight"]
    worker._sending_transfers.clear()
    worker._wr.generation_info[RID] = {
        "epoch": "a" * 32,
        "generation": 0,
    }
    worker._wr.unproven.add((RID, "a" * 32))
    state = worker.request_staging_safe_state(RID)
    assert not state["safe"] and state["unproven"]


def test_store_load_recovery_gate_contract_with_worker_probe():
    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    _set_recovery_enabled(sched, True)
    sched._store_recovery_gate.fenced = set()
    sched._store_recovery_gate.gate_states = {}
    sched._store_recovery_gate.probe_reqs = set()
    sched._store_recovery_gate.blocked_workers = set()
    sched._store_recovery_gate.reset_reqs = []
    sched._store_recovery_gate.generation = {}
    sched._chunk_committed = set()
    sched._chunk_candidates = {}
    sched._chunk_blocks = {}
    sched._store_recovery_gate.blocked_reqs = set()
    sched._store_recovery_gate.no_write_ranks = {}
    rid = "req-gate"
    # No chunk was ever handed to workers: safe without any worker round trip.
    assert sched.store_load_recovery_gate(rid) == "safe"
    assert rid in sched._store_recovery_gate.fenced
    assert not sched._store_recovery_gate.probe_reqs

    sched._chunk_committed = {rid}
    assert sched.store_load_recovery_gate(rid) == "pending"
    assert rid in sched._store_recovery_gate.probe_reqs
    fence = sched._store_recovery_gate.probe_fences[rid]
    meta = sched.build_connector_meta(NS())
    assert meta.store_recovery_probes == (rid,)
    assert meta.store_recovery_probe_fences == {rid: fence}

    worker = _make_p_worker()
    worker._recovery = recovery.RegistrationRecovery(worker)
    _set_recovery_enabled(worker, True)
    worker._wr.started_reqs.add(rid)
    worker._stage_active[rid] = 1
    worker._wr.probe_store_recovery(rid, fence)
    meta = IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=worker))
    assert meta.staging_states == {rid: "pending"}
    assert meta.staging_state_entries == {(rid, 0, fence, "pending")}
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta)
    )
    assert sched.store_load_recovery_gate(rid) == "pending"

    worker._stage_active.pop(rid)
    worker._wr.probe_store_recovery(rid, fence)
    meta = IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=worker))
    assert meta.staging_states == {rid: "drained"}
    assert meta.staging_state_entries == {(rid, 0, fence, "drained")}
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta)
    )
    assert sched.store_load_recovery_gate(rid) == "drained"

    sched.on_store_load_recovered(rid)
    assert rid not in sched._store_recovery_gate.fenced
    assert rid in sched._store_recovery_gate.reset_reqs
    assert sched._store_recovery_gate.generation[rid] == 1
    assert rid not in sched._store_recovery_gate.probe_fences

    sched.on_store_load_recovery_blocked(rid)
    assert sched.store_load_recovery_gate(rid) == "blocked"
    assert rid in sched._store_recovery_gate.blocked_workers
    assert rid not in sched._store_recovery_gate.probe_fences


def test_status_tokens_roundtrip_and_old_status_compat():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.types import (
        parse_push_notif,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        WRITE_RETRY_STATUS,
        WriteFailureReason,
        split_typed_status,
        typed_error_status,
    )

    for status in (
        "RETRY",
        "ERR_WRITE_FAILED",
        "ERR_SOURCE_UNAVAILABLE",
        "ERR_DRAIN_UNPROVEN",
        "ERR_BUDGET_DENIED",
        "ERR_RETRY_EXHAUSTED",
        "ERR",
        "OK",
        "CANCEL",
    ):
        msg = format_push_notif("req:1", 1, 2, src_pp=1, src_tp=0, status=status)
        parsed = parse_push_notif(msg.decode())
        assert parsed.req_id == "req:1"
        assert parsed.status == status
    assert split_typed_status("RETRY") == ("ERR", "write_retry")
    assert split_typed_status("ERR_SOURCE_UNAVAILABLE") == (
        "ERR",
        "source_kv_unavailable",
    )
    assert typed_error_status(WriteFailureReason.SOURCE_KV_UNAVAILABLE) == (
        "ERR_SOURCE_UNAVAILABLE"
    )
    assert typed_error_status(WRITE_RETRY_STATUS) == "RETRY"
    assert ":" not in typed_error_status(WriteFailureReason.DRAIN_UNPROVEN)


def test_unhashable_handle_is_tracked_by_identity():
    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    old_epoch = "a" * 32
    worker._wr.generation_info[RID] = {
        "epoch": old_epoch,
        "reg_seq": 1,
        "engine": "eng-d0",
        "remote_request_id": RID,
        "generation": 0,
        "submitted": False,
        "submit_ambiguous": False,
        "registration": {},
    }
    handle = [1, 2]
    worker._wr.note_submit(RID, handle)
    assert not worker._wr.handle_drain_proven(RID, old_epoch)
    worker._wr.note_handle_terminal(handle, True)
    assert worker._wr.handle_drain_proven(RID, old_epoch)
    worker._wr.unproven.add((RID, old_epoch))
    assert not worker._wr.handle_drain_proven(RID, old_epoch)


def test_new_generation_bind_rejection_does_not_deadlock():
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _sample_push_reg,
    )

    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    worker._worker_global_rank = 1
    old_epoch = "a" * 32
    new_epoch = "b" * 32
    reg = dict(
        _sample_push_reg(RID),
        reg_epoch=old_epoch,
        reg_seq=1,
        decode_engine_id="eng-d0",
        remote_engine_id="eng-p0",
        decode_tp_size=1,
        remote_tp_size=1,
        remote_pp_size=1,
    )
    worker._wr.generation_info[RID] = {
        "epoch": old_epoch,
        "reg_seq": 1,
        "engine": "eng-d0",
        "remote_request_id": RID,
        "generation": 0,
        "submitted": True,
        "submit_ambiguous": False,
        "registration": reg,
    }
    worker._wr.generation_plans[RID] = [_last_chunk_plan(registration=reg)]
    worker._wr.retry_drained.add((RID, old_epoch))
    worker._wr.scopes = {RID: _scope()}
    worker._bind_producer_locked = lambda *a, **k: False
    new_reg = dict(
        reg,
        allocation_epoch=new_epoch,
        reg_epoch=new_epoch,
        reg_seq=2,
        write_generation=1,
    )
    result = {}

    def call():
        result["value"] = worker._wr.handle_new_generation(RID, new_reg, None)

    thread = Thread(target=call, daemon=True)
    thread.start()
    thread.join(2)
    assert not thread.is_alive()
    assert result.get("value") is True
    assert RID in worker._wr.blocked_reqs


def test_retry_mint_waits_for_all_d_ranks(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    _enable_recovery(b)
    old_epoch = b.data["allocation_epoch"]
    deadline = time.perf_counter() + 480.0
    sched, _ = _scheduler_for_retry(b, old_epoch, deadline)
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    sched._write_recovery.retry_pending = {}
    meta0 = NS(
        write_retry_requests={(RID, old_epoch, 0)},
        write_failure_reasons={},
    )
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta0)
    )
    assert sched._push_pending_registrations == {}
    assert not sched._write_recovery.retry_rejections
    meta1 = NS(
        write_retry_requests={(RID, old_epoch, 1)},
        write_failure_reasons={},
    )
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta1)
    )
    assert sched._push_pending_registrations[RID]["write_generation"] == 1

    # One D rank alone past the deadline cannot mint a global successor.
    expired = time.perf_counter() - 1.0
    sched2, _ = _scheduler_for_retry(b, old_epoch, expired)
    sched2.vllm_config.parallel_config.tensor_parallel_size = 2
    sched2._write_recovery.retry_pending = {}
    sched2._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta0)
    )
    assert sched2._push_pending_registrations == {}
    assert sched2._write_recovery.retry_rejections


def test_finished_sending_merges_two_generations_via_kv_output_aggregator():
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )

    workers = []
    for rank in (0, 1):
        worker = _make_p_worker()
        _set_recovery_enabled(worker, True)
        worker._worker_global_rank = rank
        worker._wr.latest_reg[RID] = ("a" * 32, 1)
        worker._wr.generation_info[RID] = {
            "epoch": "a" * 32,
            "reg_seq": 1,
            "engine": "eng-d0",
            "remote_request_id": RID,
            "generation": 0,
            "submitted": True,
            "submit_ambiguous": False,
            "registration": {},
        }
        workers.append(worker)
    sched = _make_push_scheduler()
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    _set_recovery_enabled(sched, True)
    sched._write_recovery.generation_results = {}
    sched._write_recovery.generation_released = {}
    sched._write_recovery.release_pending = []
    # Old generation: only writer 0 reports success; writer 1 is failed/retrying.
    workers[0]._report_source_write(RID, False)
    meta0 = IluNixlPushConnector.build_connector_worker_meta(
        NS(connector_worker=workers[0])
    )
    meta1 = IluNixlPushConnector.build_connector_worker_meta(
        NS(connector_worker=workers[1])
    )
    out0 = NS(kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=meta0))
    out1 = NS(kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=meta1))
    merged = KVOutputAggregator(expected_finished_count=2).aggregate([out0, out1])
    sched._apply_registration_safety(merged.kv_connector_output)
    assert not merged.kv_connector_output.finished_sending
    assert RID not in sched._write_recovery.generation_released

    # New generation: both writer ranks report success for the same final epoch.
    for worker in workers:
        worker._wr.generation_info[RID].update(epoch="b" * 32, reg_seq=2)
        worker._report_source_write(RID, False)
    metas = [
        IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=w))
        for w in workers
    ]
    outputs = [
        NS(kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=meta))
        for meta in metas
    ]
    merged2 = KVOutputAggregator(expected_finished_count=2).aggregate(outputs)
    sched._apply_registration_safety(merged2.kv_connector_output)
    assert not merged2.kv_connector_output.finished_sending
    assert sched._write_recovery.generation_released[RID] == ("b" * 32, 2)
    assert sched._write_recovery.release_pending == [RID]
    assert RID not in sched._write_recovery.generation_results

    # Workers complete release through their normal get_transfer_results path.
    rel_meta = IluNixlPushConnectorMetadata()
    rel_meta.write_recovery_release_reqs = tuple(sched._write_recovery.release_pending)
    sched._write_recovery.release_pending.clear()
    for worker in workers:
        worker._reqs_to_send[RID] = time.perf_counter() + 30.0
        worker.start_load_kv(rel_meta)
    done_outs = [
        NS(
            kv_connector_output=KVConnectorOutput(
                finished_sending=w.get_transfer_results().finished_sending
            )
        )
        for w in workers
    ]
    merged_done = KVOutputAggregator(expected_finished_count=2).aggregate(done_outs)
    assert merged_done.kv_connector_output.finished_sending == {RID}

    # Late old completion after release cannot release or re-populate results.
    late = NS(
        finished_recving=set(),
        finished_sending=set(),
        kv_connector_worker_meta=RegistrationSafety(
            write_generation_results={(RID, "a" * 32, 1, 0, True)}
        ),
    )
    sched._apply_registration_safety(late)
    assert not late.finished_sending
    assert not sched._write_recovery.release_pending
    assert RID not in sched._write_recovery.generation_results
    assert sched._write_recovery.generation_released[RID] == ("b" * 32, 2)


def test_retry_drain_native_poll_exception_never_acks_or_mints(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    _enable_recovery(b)
    b.start()
    p = b.ps[1]
    old_epoch = b.data["allocation_epoch"]
    cancel_reg = dict(
        b.data,
        allocation_epoch=old_epoch,
        reg_epoch=old_epoch,
        reg_seq=1,
        cancel_active_recv=True,
        notify_release_only=True,
        local_block_ids=(),
        write_retry_drain=True,
    )
    record = push_worker.DecodeCancellation(
        cancel_reg, 0.0, retry_generation=True, producer=RID
    )
    p._draining_d_cancels = {RID: record}
    p._wr.retry_drain = {RID: record}
    p._cancel_ack_inflight_sends = {RID}
    handle = (0, 1, b"write")
    p._sending_transfers[RID] = [handle]
    p._inflight_send_targets[RID] = ("eng-d0", RID, [0])
    p._wr.handle_owner[id(handle)] = (handle, RID, old_epoch)
    p.nixl_wrapper.check_xfer_state = Mock(side_effect=RuntimeError("native poll"))
    p.nixl_wrapper.release_xfer_handle = Mock()
    p._cuda_device_id = 0
    p._stock_pop_done_transfers_supports_kind = False
    monkeypatch.setattr(push_worker, "current_platform", Mock())
    p._push_writer_thread = Thread(target=p._push_writer_loop, daemon=True)
    p._push_writer_thread.start()
    try:
        wait_for(lambda: RID not in p._sending_transfers)
        wait_for(lambda: bool(p._wr.unproven))
        assert p.nixl_wrapper.release_xfer_handle.called
        assert (RID, old_epoch) not in p._wr.retry_drained
        assert b.results[1, "CANCEL"] == 0
        assert b.retry_generations == []
        # Unproven drain must pop _draining_d_cancels (no leak) while retaining
        # the TTL-bounded _cancelled_d_regs fence.
        assert RID not in p._draining_d_cancels
        assert registration_key(cancel_reg) in p._cancelled_d_regs
    finally:
        stop_reaping(p)


def _init_gate_scheduler(sched):
    _set_recovery_enabled(sched, True)
    sched._kv_lease_duration = 30
    return sched


def test_gate_probe_and_fence_survive_aborted_request_finished():
    from vllm.v1.request import RequestStatus

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    rid = "req-gate-abort"
    sched._chunk_committed.add(rid)
    sched._producer_admitted_at[rid] = time.perf_counter()
    assert sched.store_load_recovery_gate(rid) == "pending"
    assert rid in sched._store_recovery_gate.probe_reqs
    assert rid in sched._store_recovery_gate.fenced
    fence = sched._store_recovery_gate.probe_fences[rid]

    req = NS(
        request_id=rid,
        status=RequestStatus.FINISHED_ABORTED,
        num_computed_tokens=64,
        kv_transfer_params={"do_remote_decode": True},
    )
    sched.request_finished(req, ((1, 2),))
    assert rid in sched._store_recovery_gate.probe_reqs
    assert rid in sched._store_recovery_gate.fenced
    assert rid in sched._store_recovery_gate.finished_reqs
    assert sched.store_load_recovery_gate(rid) == "pending"

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )

    meta = RegistrationSafety(
        staging_states={rid: "drained"},
        staging_state_ranks={rid: {0}},
        staging_state_entries={(rid, 0, fence, "drained")},
    )
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta)
    )
    assert sched.store_load_recovery_gate(rid) == "drained"

    sched.on_store_load_recovery_blocked(rid)
    assert sched.store_load_recovery_gate(rid) == "blocked"
    assert rid in sched._store_recovery_gate.pending_cleanup


def test_started_host_staging_probe_is_pending_without_prior_wr_init():
    import queue

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )

    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    worker._host_staging_producer = True
    worker._stage_inbox = queue.Queue()
    worker._record_chunk_event = lambda: None
    worker._chunk_current.add((RID, 0))
    worker._chunk_expected_layers[(RID, 0)] = ("layer0",)
    worker._chunk_meta[(RID, 0)] = ChunkPushReqMeta(
        local_block_ids=((100, 101),),
        decode_engine_id="eng-d0",
        prefill_tokens=128,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=True,
    )
    assert not hasattr(worker, "_wr_started_reqs")
    worker.finish_chunked_bulk_forward()
    assert RID in worker._wr.started_reqs
    assert worker._stage_active[RID] == 1

    worker._stage_active[RID] = 1
    worker._wr.started_reqs.discard(RID)
    assert worker._wr.store_recovery_gate_state(RID) == "pending"


def test_write_recovery_topology_and_expected_ranks():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        write_recovery_topology_supported,
    )

    assert write_recovery_topology_supported(
        NS(parallel_config=NS(prefill_context_parallel_size=1))
    )
    assert not write_recovery_topology_supported(
        NS(parallel_config=NS(prefill_context_parallel_size=2))
    )
    assert not write_recovery_topology_supported(
        NS(parallel_config=NS(decode_context_parallel_size=2))
    )
    sched = _make_push_scheduler()
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    sched.vllm_config.parallel_config.pipeline_parallel_size = 2
    assert sched._write_recovery.expected_ranks() == 4
    sched.vllm_config.parallel_config.prefill_context_parallel_size = 2
    assert sched._write_recovery.expected_ranks() == 0


def test_finished_sending_waits_for_all_p_ranks_including_empty_pp():
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    workers = []
    for rank in range(3):
        worker = _make_p_worker()
        _set_recovery_enabled(worker, True)
        worker._worker_global_rank = rank
        worker._wr.latest_reg[RID] = ("a" * 32, 1)
        if rank < 2:
            worker._wr.generation_info[RID] = {
                "epoch": "a" * 32,
                "reg_seq": 1,
                "engine": "eng-d0",
                "remote_request_id": RID,
                "generation": 0,
                "submitted": True,
                "submit_ambiguous": False,
                "registration": {},
            }
        workers.append(worker)
    sched = _init_gate_scheduler(_make_push_scheduler())
    sched.vllm_config.parallel_config.tensor_parallel_size = 1
    sched.vllm_config.parallel_config.pipeline_parallel_size = 3
    for worker in workers[:2]:
        worker._report_source_write(RID, False)
    metas = [
        IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=w))
        for w in workers[:2]
    ]
    merged = KVOutputAggregator(expected_finished_count=3).aggregate(
        [
            NS(kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=m))
            for m in metas
        ]
    )
    sched._apply_registration_safety(merged.kv_connector_output)
    assert not merged.kv_connector_output.finished_sending

    workers[2]._report_source_write(RID, False)
    meta2 = IluNixlPushConnector.build_connector_worker_meta(
        NS(connector_worker=workers[2])
    )
    merged2 = KVOutputAggregator(expected_finished_count=3).aggregate(
        [NS(kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=meta2))]
    )
    sched._apply_registration_safety(merged2.kv_connector_output)
    assert not merged2.kv_connector_output.finished_sending
    assert sched._write_recovery.generation_released[RID] == ("a" * 32, 1)
    assert sched._write_recovery.release_pending == [RID]
    rel_meta = IluNixlPushConnectorMetadata()
    rel_meta.write_recovery_release_reqs = tuple(sched._write_recovery.release_pending)
    sched._write_recovery.release_pending.clear()
    for worker in workers:
        worker._reqs_to_send[RID] = time.perf_counter() + 30.0
        worker.start_load_kv(rel_meta)
    done_outs = [
        NS(
            kv_connector_output=KVConnectorOutput(
                finished_sending=w.get_transfer_results().finished_sending
            )
        )
        for w in workers
    ]
    merged_done = KVOutputAggregator(expected_finished_count=3).aggregate(done_outs)
    assert merged_done.kv_connector_output.finished_sending == {RID}


def test_legacy_registration_keeps_no_write_rank_on_old_path():
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _sample_push_reg,
    )

    for blocks_first in (False, True):
        worker = _make_p_worker()
        _set_recovery_enabled(worker, True)
        worker._empty_producer_rank = True
        worker._is_predictable_empty_producer = lambda: True
        worker._recovery = NS(limit=2)
        reg = _sample_push_reg(RID)
        if blocks_first:
            worker._report_source_write(RID, False)
            assert worker._writer_done_sending.empty()
            worker._handle_push_reg_notif(
                PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg)
            )
        else:
            worker._handle_push_reg_notif(
                PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg)
            )
            worker._report_source_write(RID, False)
        assert not worker._writer_done_sending.empty()
        assert worker._writer_done_sending.get_nowait() == (RID, False)


def test_staging_probe_requires_current_fence_and_all_p_ranks():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )

    def rank_meta(rank, state, token):
        return RegistrationSafety(
            staging_states={RID: state},
            staging_state_ranks={RID: {rank}},
            staging_state_entries={(RID, rank, token, state)},
        )

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    sched._chunk_committed.add(RID)
    sched._producer_admitted_at[RID] = time.perf_counter()
    assert sched.store_load_recovery_gate(RID) == "pending"
    fence = sched._store_recovery_gate.probe_fences[RID]
    assert fence > 0
    # With no healthy requests the engine still has to step the scheduler so
    # the probe reaches workers; the probe carries the active fence token.
    assert sched.has_pending_push_work() is True
    meta = sched.build_connector_meta(NS())
    assert meta.store_recovery_probes == (RID,)
    assert meta.store_recovery_probe_fences == {RID: fence}

    drained = rank_meta(0, "drained", fence)
    pending = rank_meta(1, "pending", fence)
    merged = drained.aggregate(pending)
    assert merged.staging_states[RID] == "pending"
    assert merged.staging_state_ranks[RID] == {0, 1}
    assert merged.staging_state_entries == {
        (RID, 0, fence, "drained"),
        (RID, 1, fence, "pending"),
    }
    assert pending.aggregate(drained).staging_states[RID] == "pending"

    # Out-of-order two-rank aggregation and a missing rank stay pending until
    # every expected writer rank reports the active fence in the same step.
    sched._apply_registration_safety(
        NS(
            finished_recving=set(),
            kv_connector_worker_meta=rank_meta(1, "drained", fence),
        )
    )
    assert sched.store_load_recovery_gate(RID) == "pending"
    assert RID in sched._store_recovery_gate.probe_reqs
    sched._apply_registration_safety(
        NS(
            finished_recving=set(),
            kv_connector_worker_meta=rank_meta(0, "pending", fence).aggregate(
                rank_meta(1, "drained", fence)
            ),
        )
    )
    assert sched.store_load_recovery_gate(RID) == "pending"
    sched._apply_registration_safety(
        NS(
            finished_recving=set(),
            kv_connector_worker_meta=rank_meta(1, "drained", fence).aggregate(drained),
        )
    )
    assert sched.store_load_recovery_gate(RID) == "drained"
    assert RID not in sched._store_recovery_gate.probe_reqs
    assert sched.has_pending_push_work() is False

    # A new generation gets a fresh fence; stale reports from the old fence
    # cannot converge it even when they cover all ranks.
    sched.on_store_load_recovered(RID)
    sched._chunk_committed.add(RID)
    sched._producer_admitted_at[RID] = time.perf_counter()
    assert sched.store_load_recovery_gate(RID) == "pending"
    new_fence = sched._store_recovery_gate.probe_fences[RID]
    assert new_fence != fence
    stale = RegistrationSafety(
        staging_states={RID: "drained"},
        staging_state_ranks={RID: {0, 1}},
        staging_state_entries={
            (RID, 0, fence, "drained"),
            (RID, 1, fence, "drained"),
        },
    )
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=stale)
    )
    assert sched.store_load_recovery_gate(RID) == "pending"
    sched._apply_registration_safety(
        NS(
            finished_recving=set(),
            kv_connector_worker_meta=rank_meta(1, "drained", new_fence),
        )
    )
    assert sched.store_load_recovery_gate(RID) == "pending"
    sched._apply_registration_safety(
        NS(
            finished_recving=set(),
            kv_connector_worker_meta=rank_meta(0, "drained", new_fence).aggregate(
                rank_meta(1, "drained", new_fence)
            ),
        )
    )
    assert sched.store_load_recovery_gate(RID) == "drained"


def test_worker_probe_rejects_stale_fence():
    worker = _make_p_worker()
    worker._recovery = recovery.RegistrationRecovery(worker)
    _set_recovery_enabled(worker, True)
    worker._wr.started_reqs.add(RID)
    worker._stage_active[RID] = 1
    worker._wr.probe_store_recovery(RID, 5)
    worker._wr.probe_store_recovery(RID, 3)
    assert worker._wr.probe_fence[RID] == 5
    queue_obj = worker._recovery.staging_states
    assert queue_obj.get_nowait() == (RID, "pending", 5)
    assert queue_obj.empty()


def test_write_recovery_expected_ranks_modelzoo_topologies():
    sched = _make_push_scheduler()
    parallel = sched.vllm_config.parallel_config
    # P: PP8/TP1 -> 8 participating writer ranks.
    parallel.pipeline_parallel_size = 8
    parallel.tensor_parallel_size = 1
    assert sched._write_recovery.expected_ranks() == 8
    # D: DP16/TP1 -> one replica's ranks only; a request belongs to one replica.
    parallel.pipeline_parallel_size = 1
    parallel.tensor_parallel_size = 1
    parallel.data_parallel_size = 16
    parallel.data_parallel_rank = 7
    assert sched._write_recovery.expected_ranks() == 1
    # Unsupported PCP/DCP topologies never advertise rank counts.
    parallel.prefill_context_parallel_size = 2
    assert sched._write_recovery.expected_ranks() == 0


def test_prefill_leg_evidence_requires_all_rank_drain_proof():
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RecoveryLeg,
        RecoveryLegState,
        WriteFailureReason,
    )

    epoch = "a" * 32
    workers = []
    for rank in (0, 1):
        worker = _make_p_worker()
        _set_recovery_enabled(worker, True)
        worker._worker_global_rank = rank
        worker._wr.generation_info[RID] = {
            "epoch": epoch,
            "reg_seq": 1,
            "engine": "eng-d0",
            "remote_request_id": RID,
            "generation": 0,
            "submitted": True,
            "submit_ambiguous": False,
            "registration": {},
        }
        workers.append(worker)
    workers[0]._wr.note_failed_epoch(RID, epoch, "source_kv_unavailable")
    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    _set_recovery_enabled(sched, True)
    reporter = FakeAuthorizer(lambda _scope, _failure: "deny")
    sched._write_recovery.authorizer = reporter
    sched._write_recovery.executor = None
    sched._write_recovery.report_scopes[RID] = _scope()

    def deliver():
        metas = [
            IluNixlPushConnector.build_connector_worker_meta(
                NS(connector_worker=worker)
            )
            for worker in workers
        ]
        outputs = [
            NS(kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=meta))
            for meta in metas
        ]
        merged = KVOutputAggregator(expected_finished_count=2).aggregate(outputs)
        sched._apply_registration_safety(merged.kv_connector_output)

    # Only the failing rank reported the failure; the scheduler asks every
    # participating rank for its local drain proof through normal metadata.
    deliver()
    assert len(reporter.failures) == 1
    scope, failure, leg, evidence = reporter.failures[0]
    assert leg is RecoveryLeg.PREFILL
    assert evidence.state is RecoveryLegState.UNPROVEN
    assert evidence.ranks_total == 2
    assert evidence.ranks_confirmed == ("0",)
    assert failure.reason is WriteFailureReason.SOURCE_KV_UNAVAILABLE
    assert failure.epoch == epoch
    assert scope.route_attempt_id == "attempt-1"
    assert scope.route_attempt_id != failure.epoch
    probe_meta = sched.build_connector_meta(NS())
    assert (RID, epoch) in probe_meta.write_recovery_evidence_probes
    workers[1]._wr.probe_failed_epoch(RID, epoch)

    # A released handle without native drain proof keeps the leg unproven; a
    # single rank's proof cannot satisfy a two-rank leg.
    workers[1]._wr.unproven.add((RID, epoch))
    deliver()
    assert len(reporter.failures) == 1

    # All participating writer ranks report native drain -> terminated proof.
    workers[1]._wr.unproven.discard((RID, epoch))
    deliver()
    assert len(reporter.failures) == 2
    _scope2, failure2, leg2, evidence2 = reporter.failures[1]
    assert leg2 is RecoveryLeg.PREFILL
    assert evidence2.state is RecoveryLegState.TERMINATED
    assert evidence2.ranks_total == 2
    assert evidence2.ranks_confirmed == ("0", "1")
    assert failure2.epoch == epoch
    # Identical repeated evidence is reported once, and the probe stops.
    deliver()
    assert len(reporter.failures) == 2
    assert sched.build_connector_meta(NS()).write_recovery_evidence_probes == ()


def test_decode_leg_evidence_from_real_drain_lifecycle(monkeypatch):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RecoveryLeg,
        RecoveryLegState,
    )

    b = WriteRecoveryBus(monkeypatch)
    authorizer = FakeAuthorizer(lambda _scope, _failure: "deny")
    _enable_recovery(b, authorizer)
    try:
        _start_failed_write(b, monkeypatch, authorizer=authorizer)
        old_epoch = b.data["allocation_epoch"]
        wait_for(lambda: not b.d._recovery.retry_failures.empty())
        wait_for(
            lambda: b.d._recovery.write_drain_state(RID, old_epoch) == "terminated"
        )
        meta = IluNixlPushConnector.build_connector_worker_meta(
            NS(connector_worker=b.d)
        )
        assert meta.write_failure_reasons[RID] == "budget_denied"
        assert meta.write_failure_epochs[RID] == old_epoch
        assert (RID, old_epoch, 0, "terminated") in meta.write_drain_evidence
    finally:
        _stop_writers(b)

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_consumer"))
    _set_recovery_enabled(sched, True)
    reporter = FakeAuthorizer(lambda _scope, _failure: "deny")
    sched._write_recovery.authorizer = reporter
    sched._write_recovery.executor = None
    sched._write_recovery.report_scopes[RID] = _scope()
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta)
    )
    assert len(reporter.failures) == 1
    scope, failure, leg, evidence = reporter.failures[0]
    assert leg is RecoveryLeg.DECODE
    assert evidence.state is RecoveryLegState.TERMINATED
    assert evidence.ranks_total == 1
    assert evidence.ranks_confirmed == ("0",)
    assert failure.epoch == old_epoch
    assert failure.reason.value == "budget_denied"
    assert scope.route_attempt_id != failure.epoch


def test_decode_leg_isolation_requires_scheduler_held_blocks_and_all_ranks():
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RecoveryLeg,
        RecoveryLegState,
    )

    epoch = "c" * 32
    workers = []
    for rank in (0, 1):
        worker = _make_d_worker()
        _set_recovery_enabled(worker, True)
        worker._worker_global_rank = rank
        worker._recovery = recovery.RegistrationRecovery(worker)
        worker._recovery._isolated_epochs[(RID, epoch)] = time.perf_counter() + 100
        worker._wr.note_failed_epoch(RID, epoch, "drain_unproven")
        workers.append(worker)
    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_consumer"))
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    _set_recovery_enabled(sched, True)
    reporter = FakeAuthorizer(lambda _scope, _failure: "deny")
    sched._write_recovery.authorizer = reporter
    sched._write_recovery.executor = None
    sched._write_recovery.report_scopes[RID] = _scope()

    def deliver(ranks=(0, 1)):
        metas = [
            IluNixlPushConnector.build_connector_worker_meta(
                NS(connector_worker=workers[rank])
            )
            for rank in ranks
        ]
        outputs = [
            NS(kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=meta))
            for meta in metas
        ]
        merged = KVOutputAggregator(expected_finished_count=len(ranks)).aggregate(
            outputs
        )
        sched._apply_registration_safety(merged.kv_connector_output)

    # Worker isolation claims are unproven until the scheduler actually holds
    # the old target blocks isolated for every rank.
    deliver(ranks=(0,))
    assert len(reporter.failures) == 1
    _scope1, _failure1, leg1, evidence1 = reporter.failures[0]
    assert leg1 is RecoveryLeg.DECODE
    assert evidence1.state is RecoveryLegState.UNPROVEN
    assert evidence1.ranks_total == 2
    assert evidence1.ranks_confirmed == ()

    sched._reg_isolated[(RID, epoch)] = (object(), {0, 1})
    deliver(ranks=(0,))
    assert len(reporter.failures) == 2
    _scope2, _failure2, _leg2, evidence2 = reporter.failures[1]
    assert evidence2.state is RecoveryLegState.UNPROVEN
    assert evidence2.ranks_confirmed == ("0",)

    deliver()
    assert len(reporter.failures) == 3
    _scope3, _failure3, leg3, evidence3 = reporter.failures[2]
    assert leg3 is RecoveryLeg.DECODE
    assert evidence3.state is RecoveryLegState.ISOLATED
    assert evidence3.ranks_total == 2
    assert evidence3.ranks_confirmed == ("0", "1")


def test_failed_epoch_probe_fences_unsent_downstream_pp_rank():
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _sample_push_reg,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )

    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    worker._worker_global_rank = 2
    worker.pp_rank = 2
    epoch = "a" * 32
    reg = dict(
        _sample_push_reg(RID),
        reg_epoch=epoch,
        reg_seq=1,
        decode_engine_id="eng-d0",
        remote_engine_id="eng-p0",
        decode_tp_size=1,
        remote_tp_size=1,
        remote_pp_size=3,
    )
    worker._pending_d_registrations[RID] = reg
    worker._pending_reg_index.add(RID)
    worker._chunk_expected_layers[(RID, 0)] = ("layer0",)
    worker._chunk_pending[(RID, 0)] = ChunkPushReqMeta(
        local_block_ids=((10, 11),),
        decode_engine_id="eng-d0",
        prefill_tokens=128,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=True,
    )
    worker._chunk_inc_pending_locked(RID)
    assert worker._wr.failed_epoch_state(RID, epoch) == "unproven"
    assert not worker.request_staging_safe_state(RID)["safe"]

    worker._wr.probe_failed_epoch(RID, epoch)
    assert RID in worker._stopped_producers
    assert RID in worker._wr.blocked_reqs
    assert RID not in worker._pending_d_registrations
    assert (RID, 0) not in worker._chunk_pending
    assert worker._wr.failed_epoch_state(RID, epoch) == "terminated"

    # Later arming/submission for this downstream rank stays fenced.
    worker._ordered_local_layers = lambda: ("layer0",)
    worker._arm_one_chunk_request(
        RID,
        ChunkPushReqMeta(
            local_block_ids=((12, 13),),
            decode_engine_id="eng-d0",
            prefill_tokens=128,
            block_offsets=(0,),
            chunk_index=1,
            is_last_chunk=True,
        ),
    )
    assert not any(key[0] == RID for key in worker._chunk_pending)
    assert not any(key[0] == RID for key in worker._chunk_plans)
    worker.nixl_wrapper = NS(make_prepped_xfer=Mock(), transfer=Mock())
    assert worker._do_start_push_kv(RID, ((12, 13),), reg) is None
    worker.nixl_wrapper.make_prepped_xfer.assert_not_called()
    worker.nixl_wrapper.transfer.assert_not_called()
    assert RID not in worker._wr.started_reqs


def test_unproven_epoch_probe_stays_unproven_after_eviction_and_finalize():
    epoch = "a" * 32
    for finalize in (False, True):
        worker = _make_p_worker()
        _set_recovery_enabled(worker, True)
        worker._worker_global_rank = 0
        worker._wr.generation_info[RID] = {
            "epoch": epoch,
            "reg_seq": 1,
            "engine": "eng-d0",
            "remote_request_id": RID,
            "generation": 0,
            "submitted": True,
            "submit_ambiguous": False,
            "registration": {},
        }
        handle = (0, 1, b"write")
        worker._wr.note_submit(RID, handle)
        # check_xfer_state exception path marks the handle/epoch unproven.
        worker._wr.note_handle_terminal(handle, False)
        assert (RID, epoch) in worker._wr.unproven
        if finalize:
            worker._wr.finalize_local_failure(RID)
        else:
            worker._evict_finished_request(RID)
        worker._wr.probe_failed_epoch(RID, epoch)
        assert worker._wr.failed_epoch_state(RID, epoch) == "unproven"


def test_local_nonretryable_failures_skip_authorize_and_report_p_leg():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        PermitDecision,
        RecoveryLeg,
        RecoveryLegState,
        WriteFailureReason,
    )

    def report_via_scheduler(worker):
        sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
        sched.vllm_config.parallel_config.tensor_parallel_size = 1
        sched.vllm_config.parallel_config.pipeline_parallel_size = 1
        _set_recovery_enabled(sched, True)
        reporter = StrictRouterAuthorizer(PermitDecision.DENY)
        sched._write_recovery.authorizer = reporter
        sched._write_recovery.executor = None
        sched._write_recovery.report_scopes[RID] = _scope()
        meta = IluNixlPushConnector.build_connector_worker_meta(
            NS(connector_worker=worker)
        )
        assert meta is not None
        sched._apply_registration_safety(
            NS(finished_recving=set(), kv_connector_worker_meta=meta)
        )
        return reporter

    # SOURCE_KV_UNAVAILABLE: never calls authorize, reports via Scheduler.
    authorizer = StrictRouterAuthorizer(PermitDecision.DENY)
    worker, emitted, _reg = _make_write_recovery_worker(authorizer)
    worker._wr.generation_plans[RID] = []
    assert worker._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))
    assert authorizer.calls == []
    assert worker._wr.failed_epochs[RID]["reason"] == "source_kv_unavailable"
    assert any(
        kwargs.get("reason") is WriteFailureReason.SOURCE_KV_UNAVAILABLE
        for _args, kwargs in emitted
    )
    reporter = report_via_scheduler(worker)
    assert len(reporter.failures) == 1
    _scope_out, failure, leg, evidence = reporter.failures[0]
    assert leg is RecoveryLeg.PREFILL
    assert failure.reason is WriteFailureReason.SOURCE_KV_UNAVAILABLE
    assert evidence.state is RecoveryLegState.TERMINATED
    assert evidence.ranks_total == 1
    assert evidence.ranks_confirmed == ("0",)

    # DRAIN_UNPROVEN: never calls authorize, reports via Scheduler.
    authorizer2 = StrictRouterAuthorizer(PermitDecision.DENY)
    worker2, emitted2, _reg2 = _make_write_recovery_worker(authorizer2)
    epoch = worker2._wr.generation_info[RID]["epoch"]
    worker2._wr.mark_unproven(RID, epoch)
    assert worker2._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))
    assert authorizer2.calls == []
    assert worker2._wr.failed_epochs[RID]["reason"] == "drain_unproven"
    assert any(
        kwargs.get("reason") is WriteFailureReason.DRAIN_UNPROVEN
        for _args, kwargs in emitted2
    )
    reporter2 = report_via_scheduler(worker2)
    assert len(reporter2.failures) == 1
    _scope2, failure2, leg2, evidence2 = reporter2.failures[0]
    assert leg2 is RecoveryLeg.PREFILL
    assert failure2.reason is WriteFailureReason.DRAIN_UNPROVEN
    assert evidence2.state is RecoveryLegState.UNPROVEN

    # WRITE_FAILED denied by the strict Router still records failure via
    # _wr_report_failure and reaches Scheduler reporting.
    authorizer3 = StrictRouterAuthorizer(PermitDecision.DENY)
    worker3, emitted3, _reg3 = _make_write_recovery_worker(authorizer3)
    assert worker3._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))
    assert len(authorizer3.calls) == 1
    assert authorizer3.calls[0][1].reason is WriteFailureReason.WRITE_FAILED
    assert worker3._wr.failed_epochs[RID]["reason"] == "budget_denied"
    assert any(
        kwargs.get("reason") is WriteFailureReason.BUDGET_DENIED
        for _args, kwargs in emitted3
    )
    reporter3 = report_via_scheduler(worker3)
    assert len(reporter3.failures) == 1
    _scope3, failure3, leg3, evidence3 = reporter3.failures[0]
    assert leg3 is RecoveryLeg.PREFILL
    assert failure3.reason is WriteFailureReason.BUDGET_DENIED
    assert evidence3.state is RecoveryLegState.TERMINATED


def test_multichunk_first_chunk_failure_reports_source_unavailable():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushPlan,
        ChunkPushReqMeta,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        PermitDecision,
        WriteFailureReason,
    )

    authorizer = StrictRouterAuthorizer(PermitDecision.GRANT_RETRY)
    worker, emitted, reg = _make_write_recovery_worker(authorizer)
    first = ChunkPushPlan(
        request_id=RID,
        local_block_ids=[[10, 11]],
        decode_engine_id="eng-d0",
        remote_request_id=f"{_CHUNK_PROGRESS_PREFIX}0:{RID}",
        prefill_tokens=0,
        layer_start=0,
        layer_end=0,
        prefill_chunk_index=0,
        is_last_chunk=False,
        registration=dict(reg, request_id=f"{_CHUNK_PROGRESS_PREFIX}0:{RID}"),
    )
    worker._wr.generation_plans[RID] = [first]
    worker._chunk_expected_layers[(RID, 1)] = ("layer1",)
    worker._chunk_pending[(RID, 1)] = ChunkPushReqMeta(
        local_block_ids=((12, 13),),
        decode_engine_id="eng-d0",
        prefill_tokens=128,
        block_offsets=(0,),
        chunk_index=1,
        is_last_chunk=True,
    )
    worker._chunk_inc_pending_locked(RID)
    retry_drain_calls = []
    worker._wr.begin_retry_drain = lambda *a, **k: retry_drain_calls.append((a, k))
    assert worker._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))
    assert authorizer.calls == []
    assert retry_drain_calls == []
    assert worker._wr.failed_epochs[RID]["reason"] == "source_kv_unavailable"
    assert any(
        kwargs.get("reason") is WriteFailureReason.SOURCE_KV_UNAVAILABLE
        for _args, kwargs in emitted
    )
    assert RID not in worker._wr.replay
    assert RID in worker._wr.blocked_reqs

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    sched.vllm_config.parallel_config.tensor_parallel_size = 1
    sched.vllm_config.parallel_config.pipeline_parallel_size = 1
    _set_recovery_enabled(sched, True)
    reporter = StrictRouterAuthorizer(PermitDecision.DENY)
    sched._write_recovery.authorizer = reporter
    sched._write_recovery.executor = None
    sched._write_recovery.report_scopes[RID] = _scope()
    meta = IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=worker))
    assert meta is not None
    sched._apply_registration_safety(
        NS(finished_recving=set(), kv_connector_worker_meta=meta)
    )
    assert len(reporter.failures) == 1
    _scope_out, failure, leg, _evidence = reporter.failures[0]
    assert leg.value == "prefill"
    assert failure.reason is WriteFailureReason.SOURCE_KV_UNAVAILABLE


def test_store_recovery_gate_4096_pressure_keeps_active_probe():
    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    rid = "req-gate-pressure"
    sched._chunk_committed.add(rid)
    sched._producer_admitted_at[rid] = time.perf_counter()
    assert sched.store_load_recovery_gate(rid) == "pending"
    assert rid in sched._store_recovery_gate.probe_reqs
    assert sched._store_recovery_gate.probe_fences[rid] > 0
    sched._write_recovery.clear_request(rid)
    sched._store_recovery_gate.clear_on_request_finished(rid, preserve_gate=True)
    assert rid in sched._store_recovery_gate.finished_reqs

    sched._store_recovery_gate.had_chunks_reqs.update(f"old-{i}" for i in range(4096))
    sched._store_recovery_gate.finished_reqs.update(f"old-f-{i}" for i in range(4096))
    for i in range(32):
        new_rid = f"pressure-{i}"
        sched._chunk_committed.add(new_rid)
        sched._producer_admitted_at[new_rid] = time.perf_counter()
        assert sched.store_load_recovery_gate(new_rid) == "pending"
        sched._write_recovery.clear_request(new_rid)
        sched._store_recovery_gate.clear_on_request_finished(
            new_rid, preserve_gate=True
        )

    assert rid in sched._store_recovery_gate.had_chunks_reqs
    assert rid in sched._store_recovery_gate.finished_reqs
    assert rid in sched._store_recovery_gate.probe_reqs
    assert rid in sched._store_recovery_gate.fenced
    assert sched.store_load_recovery_gate(rid) == "pending"
    assert any(
        f"old-{i}" not in sched._store_recovery_gate.had_chunks_reqs
        for i in range(4096)
    )
    assert any(
        f"old-f-{i}" not in sched._store_recovery_gate.finished_reqs
        for i in range(4096)
    )
    # Active probe/fenced state alone keeps had_chunks true even if the
    # bookkeeping set entry was lost.
    sched._store_recovery_gate.had_chunks_reqs.discard(rid)
    assert sched._store_recovery_gate._had_chunks(rid) is True
    assert sched.store_load_recovery_gate(rid) == "pending"
    sched._store_recovery_gate.clear(rid)
    assert rid not in sched._store_recovery_gate.finished_reqs
    assert rid not in sched._store_recovery_gate.had_chunks_reqs


def test_wr_state_lock_survives_concurrent_handle_and_transfer_churn():
    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    worker._worker_global_rank = 0
    epoch = "a" * 32
    worker._wr.record_fenced_epoch(RID, epoch)

    def seed_generation():
        worker._wr.record_plan(
            RID,
            [[1]],
            {
                "request_id": RID,
                "reg_epoch": epoch,
                "reg_seq": 1,
                "decode_engine_id": "eng-d0",
            },
        )

    seed_generation()
    errors: list[BaseException] = []
    done = threading.Event()

    def churn():
        try:
            for i in range(300):
                for j in range(16):
                    handle = (i, j)
                    worker._wr.note_submit(RID, handle)
                    with worker._sending_transfers_lock:
                        worker._sending_transfers[RID] = [handle]
                worker._wr.clear_request(RID)
                with worker._sending_transfers_lock:
                    worker._sending_transfers.pop(RID, None)
                seed_generation()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    def query():
        try:
            while not done.is_set():
                worker._wr.failed_epoch_state(RID, epoch)
                worker.request_staging_safe_state(RID)
                IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=worker)
                )
        except BaseException as exc:
            errors.append(exc)

    churn_thread = Thread(target=churn, daemon=True)
    query_thread = Thread(target=query, daemon=True)
    churn_thread.start()
    query_thread.start()
    churn_thread.join(timeout=10)
    done.set()
    query_thread.join(timeout=10)
    assert not churn_thread.is_alive()
    assert not query_thread.is_alive()
    assert errors == []


def test_start_load_kv_release_reqs_is_single_owner_with_live_writer():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        IluNixlPushConnectorMetadata,
    )

    worker = _make_p_worker()
    worker._evict_finished_request = Mock()
    worker._writer_is_live = lambda: True
    worker._push_writer_wake = Mock()
    meta = IluNixlPushConnectorMetadata()
    meta.write_recovery_release_reqs = (RID,)
    worker.start_load_kv(meta)
    assert worker._evict_finished_inbox.get_nowait() == RID
    assert worker._evict_finished_inbox.empty()
    worker._push_writer_wake.set.assert_called_once()
    worker._evict_finished_request.assert_not_called()

    worker._evict_finished_request = Mock()
    worker._writer_is_live = lambda: False
    worker._push_writer_wake = Mock()
    meta2 = IluNixlPushConnectorMetadata()
    meta2.write_recovery_release_reqs = (RID,)
    worker.start_load_kv(meta2)
    worker._evict_finished_request.assert_called_once_with(RID)
    assert worker._evict_finished_inbox.empty()
    worker._push_writer_wake.set.assert_not_called()


class _GateEvent:
    def __init__(self, entered=None, release=None, ready=False):
        self.entered = entered
        self.release = release
        self.ready = ready

    def query(self):
        if self.entered is not None:
            self.entered.set()
        if self.release is not None:
            self.release.wait(timeout=5.0)
        return self.ready


@pytest.mark.parametrize("mode", ["fence", "reset", "blocked"])
def test_chunk_deferred_concurrent_cleanup_keeps_other_requests(mode):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
        _ChunkBulkTask,
    )

    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    victim = "req-deferred-victim"
    keep = "req-deferred-keep"
    entered = threading.Event()
    release = threading.Event()
    worker._chunk_deferred = [
        _ChunkBulkTask(victim, 0, "layer0", _GateEvent(ready=False)),
        _ChunkBulkTask(
            keep,
            0,
            "layer0",
            _GateEvent(entered=entered, release=release, ready=False),
        ),
    ]
    errors: list[BaseException] = []

    def drain():
        try:
            worker._drain_chunk_inbox()
        except BaseException as exc:
            errors.append(exc)

    writer = Thread(target=drain, daemon=True)
    writer.start()
    assert entered.wait(timeout=5.0)
    if mode == "fence":
        worker._wr.fence_failed_request(victim, "a" * 32)
    elif mode == "reset":
        worker._wr.reset_store_recovery(victim)
    else:
        worker._wr.mark_store_recovery_blocked(victim)
    release.set()
    writer.join(timeout=5.0)
    assert not writer.is_alive()
    assert errors == []
    remaining = [task.request_id for task in worker._chunk_deferred]
    assert keep in remaining
    assert victim not in remaining


def test_p_terminated_marks_converged_and_probe_resets_it():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        PermitDecision,
    )

    authorizer = StrictRouterAuthorizer(PermitDecision.DENY)
    worker, _emitted, _reg = _make_write_recovery_worker(authorizer)
    epoch = "a" * 32
    worker._wr.note_failed_epoch(RID, epoch, "write_failed")
    assert worker._wr.failed_epoch_state(RID, epoch) == "terminated"
    entry = worker._wr.failed_epochs[RID]
    assert entry.get("converged_at") is not None
    assert all(
        rid != RID for rid, _epoch, _reason in worker._wr.failed_epochs_snapshot()
    )
    assert RID not in worker._wr.failed_epochs

    worker._wr.probe_failed_epoch(RID, epoch)
    assert worker._wr.failed_epochs[RID].get("converged_at") is None
    assert worker._wr.failed_epoch_state(RID, epoch) == "terminated"
    assert worker._wr.failed_epochs[RID].get("converged_at") is not None


def test_request_staging_safe_state_counts_chunk_draining():
    draining_worker = _make_p_worker()
    draining_worker._chunk_draining_reqs = {"req-drain-only"}
    draining_state = draining_worker.request_staging_safe_state("req-drain-only")
    assert not draining_state["safe"] and draining_state["staging_busy"]


def test_chunk_draining_blocks_probe_drained_and_late_write():
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _sample_push_reg,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.chunk_tracker import (
        _ChunkBulkTask,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushPlan,
    )

    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    worker._worker_global_rank = 0
    worker._recovery = NS(staging_states=queue.SimpleQueue(), limit=2)
    worker.local_region_ids_by_group = {"eng-d0": {}}
    worker.remote_region_ids_by_group = {"eng-d0": {}}
    worker._engine_last_active = {}
    worker._physical_blocks_per_logical_kv_block = 1
    worker._logical_to_kernel_block_ids = lambda block_ids, ratio: block_ids
    writes: list[str] = []
    worker._xfer_blocks_for_req = lambda req_id, meta: writes.append(req_id)
    victim = "req-draining-victim"
    keep = "req-draining-keep"
    epoch = "a" * 32

    def _reg(rid):
        return dict(
            _sample_push_reg(rid),
            reg_epoch=epoch,
            reg_seq=1,
            decode_engine_id="eng-d0",
            remote_engine_id="eng-p0",
            decode_tp_size=1,
            remote_tp_size=1,
            remote_pp_size=1,
            write_generation=0,
        )

    for rid in (victim, keep):
        worker._chunk_plans[(rid, 0)] = ChunkPushPlan(
            request_id=rid,
            local_block_ids=[],
            decode_engine_id="eng-d0",
            remote_request_id=rid,
            prefill_tokens=0,
            layer_start=0,
            layer_end=0,
            prefill_chunk_index=0,
            is_last_chunk=True,
            registration=_reg(rid),
        )
        worker._chunk_inc_plan_locked(rid)
        worker._chunk_expected_layers[(rid, 0)] = ("layer0",)
        worker._wr.started_reqs.add(rid)

    entered = threading.Event()
    release = threading.Event()
    worker._chunk_deferred = [
        _ChunkBulkTask(
            victim,
            0,
            "layer0",
            _GateEvent(entered=entered, release=release, ready=True),
        ),
        _ChunkBulkTask(keep, 0, "layer0", None),
    ]
    errors: list[BaseException] = []

    def drain():
        try:
            worker._drain_chunk_inbox()
        except BaseException as exc:
            errors.append(exc)

    writer = Thread(target=drain, daemon=True)
    writer.start()
    assert entered.wait(timeout=5.0)
    assert worker._chunk_deferred == []
    draining_snapshot = getattr(worker, "_chunk_draining_reqs", None)
    state = worker.request_staging_safe_state(victim)
    assert not state["safe"] and state["staging_busy"]

    worker._wr.probe_store_recovery(victim, 1)
    reported = worker._recovery.staging_states.get_nowait()
    release.set()
    writer.join(timeout=5.0)
    assert not writer.is_alive()
    assert errors == []
    assert (reported, writes) == ((victim, "pending", 1), [keep])
    assert draining_snapshot == {victim, keep}
    assert victim not in writes
    assert writes == [keep]
    assert worker._chunk_draining_reqs == set()
    assert not worker._chunk_plans
    assert not worker._chunk_expected_layers
    assert not worker._chunk_pending_counts
    assert not worker._chunk_live_counts
    assert not worker._chunk_open
    assert not worker._sending_transfers

    worker._wr.probe_store_recovery(victim, 2)
    assert worker._recovery.staging_states.get_nowait() == (victim, "drained", 2)


def test_legacy_empty_rank_done_reporting_is_consistent_under_concurrency():
    from tests.distributed.kv_transfer.kv_connector.v1.test_ilu_nixl_push_cancel import (
        _sample_push_reg,
    )

    rid = "req-legacy-empty-concurrent"
    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    worker._empty_producer_rank = True
    worker._is_predictable_empty_producer = lambda: True
    worker._recovery = NS(limit=2)
    payload = PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(_sample_push_reg(rid))
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)
    rounds = 100

    def notif_side():
        try:
            for _ in range(rounds):
                barrier.wait(timeout=5.0)
                worker._handle_push_reg_notif(payload)
        except BaseException as exc:
            errors.append(exc)

    def result_side():
        try:
            for _ in range(rounds):
                barrier.wait(timeout=5.0)
                if not worker._wr.track_result(rid, False):
                    worker._writer_done_sending.put((rid, False))
        except BaseException as exc:
            errors.append(exc)

    notif_thread = Thread(target=notif_side, daemon=True)
    result_thread = Thread(target=result_side, daemon=True)
    notif_thread.start()
    result_thread.start()
    notif_thread.join(timeout=10.0)
    result_thread.join(timeout=10.0)
    assert not notif_thread.is_alive()
    assert not result_thread.is_alive()
    assert errors == []
    assert rid in worker._wr.legacy_regs
    assert worker._wr.done_pending_epoch == {}
    items = []
    while True:
        try:
            items.append(worker._writer_done_sending.get_nowait())
        except queue.Empty:
            break
    assert items == [(rid, False)] * rounds


def test_recovery_config_enables_reliable_reg_when_preoutput_recovery_on():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.recovery import (
        recovery_config,
    )

    assert recovery_config(NS(kv_connector_extra_config={})) == (0, 1.0)
    assert recovery_config(
        NS(kv_connector_extra_config={"enable_preoutput_recovery": True})
    ) == (2, 1.0)
    assert recovery_config(
        NS(
            kv_connector_extra_config={
                "enable_preoutput_recovery": True,
                "push_registration_max_retries": 0,
            }
        )
    ) == (0, 1.0)
    assert recovery_config(
        NS(
            kv_connector_extra_config={
                "enable_preoutput_recovery": True,
                "push_registration_max_retries": 4,
            }
        )
    ) == (4, 1.0)


def test_clear_request_preserves_unreported_failed_epoch_until_converged(monkeypatch):
    b = WriteRecoveryBus(monkeypatch)
    authorizer = FakeAuthorizer(lambda scope, failure: "deny")
    _enable_recovery(b, authorizer)
    b.start()
    b.blocks()
    p = b.ps[1]
    epoch = b.data["allocation_epoch"]
    for handle in p._sending_transfers.pop(RID, ()):
        p._wr.note_handle_terminal(handle, True)
    p._wr.generation_plans.pop(RID, None)
    assert p._wr.handle_write_failure(RID, ("eng-d0", RID, [0]))

    # Simulate PUSH_REG_CANCEL / done_sending eviction racing ahead of the
    # scheduler's next build_connector_worker_meta() poll.
    p._evict_finished_request(RID)
    assert RID in p._wr.failed_epochs

    meta = IluNixlPushConnector.build_connector_worker_meta(NS(connector_worker=p))
    assert meta is not None
    assert meta.write_failure_reasons == {RID: "source_kv_unavailable"}
    assert meta.write_failure_epochs == {RID: epoch}
    assert (RID, epoch, 1, "terminated") in meta.write_drain_evidence

    # Once terminal evidence has been emitted, clear_request can reclaim it.
    p._wr.clear_request(RID)
    assert RID not in p._wr.failed_epochs


def test_release_via_worker_clears_lease_and_never_reemits_on_expiry(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(push_worker.time, "perf_counter", lambda: now[0])

    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    worker._worker_global_rank = 0
    worker._kv_lease_duration_cfg = 30.0
    worker._reqs_to_process.add(RID)
    worker._send_failures.add(RID)  # Simulate gen=0 failure before gen=1 success

    rel_meta = IluNixlPushConnectorMetadata()
    rel_meta.write_recovery_release_reqs = (RID,)
    worker.start_load_kv(rel_meta)

    # Before request_finished registers _reqs_to_send, _send_ready_to_report
    # must hold completion (no premature free before Scheduler finishes req).
    res0 = worker.get_transfer_results()
    assert RID not in res0.finished_sending
    assert RID in worker._send_done_pending

    # Register send lease & hard deadline (normal request_finished boundary).
    worker._reqs_to_send[RID] = now[0] + 30.0
    worker._lease_hard_deadlines = {RID: now[0] + 60.0}
    worker.consumer_notification_counts_by_req[RID] = 1
    res1 = worker.get_transfer_results()
    assert res1.finished_sending == {RID}
    assert RID not in worker._reqs_to_send
    assert RID not in worker._reqs_to_process
    assert RID not in worker._lease_hard_deadlines
    assert RID not in worker.consumer_notification_counts_by_req
    assert RID not in worker._send_done_pending

    # Advancing well past lease and hard deadline must never re-emit RID.
    now[0] += 600.0
    res2 = worker.get_transfer_results()
    assert not res2.finished_sending

    # Late release for an already-expired/absent lease must evict without
    # re-emitting finished_sending.
    worker._evict_finished_request = MagicMock()
    worker.start_load_kv(rel_meta)
    worker._evict_finished_request.assert_called_once_with(RID)
    assert not worker.get_transfer_results().finished_sending


def test_unproven_capacity_overflow_and_ttl_never_upgrade_to_terminated(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(push_worker.time, "perf_counter", lambda: now[0])

    worker = _make_p_worker()
    _set_recovery_enabled(worker, True)
    epoch0 = "a" * 32

    # (a) 4096 expired entries are pruned before inserting the 4097th -> NO overflow!
    for idx in range(4096):
        worker._wr.mark_unproven(f"expired-req-{idx}", "e" * 32)
    assert worker._wr.unproven_overflow_until == 0.0
    now[0] += worker._wr.unproven_window() + 1.0
    worker._wr.mark_unproven(RID, epoch0)
    assert worker._wr.unproven_overflow_until == 0.0
    assert len(worker._wr.unproven) == 1
    worker._evict_finished_request(RID)
    assert worker._wr.failed_epoch_state(RID, epoch0) == "unproven"

    # (b) Overflowing 4096 unexpired entries sets bounded watermark fail-closed
    # within the overlap window so evicted RID cannot upgrade to terminated.
    for idx in range(4100):
        worker._wr.mark_unproven(f"other-req-{idx}", "b" * 32)
    assert len(worker._wr.unproven) <= 4096
    assert worker._wr.unproven_overflow_until > now[0]
    worker._wr.probe_failed_epoch(RID, epoch0)
    assert worker._wr.failed_epoch_state(RID, epoch0) == "unproven"

    # (c) After the bounded overflow watermark expires, a brand-new request
    # recovers normally and is NOT permanently stuck fail-closed.
    now[0] = worker._wr.unproven_overflow_until + 1.0
    brand_new_rid = "req-brand-new-after-overflow"
    brand_new_ep = "c" * 32
    assert worker._wr.is_unproven(brand_new_rid, brand_new_ep) is False
    worker._wr.probe_failed_epoch(brand_new_rid, brand_new_ep)
    assert worker._wr.failed_epoch_state(brand_new_rid, brand_new_ep) == "terminated"
    assert worker.request_staging_safe_state(brand_new_rid)["safe"] is True


def _tp2_result(rid: str, epoch: str, rank: int, status: str) -> bytes:
    body = format_push_notif(rid, 2, 1, src_pp=0, src_tp=rank, status=status)
    return recovery.REG_RESULT + msgspec.msgpack.encode((epoch, "eng-p0", body))


def test_tp2_partial_failure_syncs_settled_peer_d_rank_and_mints_retry(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    epoch0 = "a" * 32
    d_workers = []
    for d_rank in (0, 1):
        dw = _make_d_worker()
        dw._worker_global_rank = d_rank
        dw.tp_rank = d_rank
        dw.world_size = 2
        dw.pp_world_size = 1
        _set_recovery_enabled(dw, True)
        dw._push_reg_retried_reqs = set()
        dw._session_accepts_work = lambda _eid: True
        dw._complete_d_recv_notif = lambda rid, w=dw: w._recving_transfers.__setitem__(
            rid, True
        )
        dw._recovery = recovery.RegistrationRecovery(dw)
        dw._recovery.limit = 2
        dw._recovery.peers["eng-p0"] = {0: True, 1: True}
        dw._recovery.write_recovery_peers["eng-p0"] = True
        d_workers.append(dw)

    sched = _make_push_scheduler()
    sched.vllm_config.parallel_config.tensor_parallel_size = 2
    _set_recovery_enabled(sched, True)
    sched._reg_retries = 2
    sched._reg_seq = 1
    sched._reg_block_pool = Mock()
    sched._reg_isolated = {}
    sched._write_recovery.retry_used = set()
    sched._write_recovery.retry_rejections = []
    sched._write_recovery.failures = {}
    sched._pending_reg_staged_at = {}
    sched._push_registration_deadlines[RID] = time.perf_counter() + 60.0
    sched._reg_allocations[RID] = (epoch0, (NS(block_id=10),))
    sched._write_recovery.reg_registration_templates = {
        RID: {
            "request_id": RID,
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5555,
            "remote_tp_size": 2,
            "remote_pp_size": 1,
            "remote_dcp_size": 1,
            "remote_pp_split": "",
            "decode_tp_size": 2,
            "decode_pp_size": 1,
            "decode_dcp_size": 1,
            "decode_pp_split": "",
            "local_block_ids": ((10,),),
            "allocation_epoch": epoch0,
            "reg_epoch": epoch0,
            "reg_seq": 1,
        }
    }
    sent_notifs: list[tuple[int, str, bytes]] = []
    for d_rank, dw in enumerate(d_workers):
        dw.nixl_wrapper = NS(
            send_notif=lambda agent, notif_msg, r=d_rank: sent_notifs.append(
                (r, agent, notif_msg)
            )
        )
        dw._recving_metadata[RID] = NS(remote=NS(engine_id="eng-p0"))
        reg = dict(sched._write_recovery.reg_registration_templates[RID])
        dw._recovery.activate(
            RID, epoch0, time.perf_counter() + 60.0, has_recovery_scope=True
        )
        assert dw._recovery.start(reg, {d_rank: f"p-agent-{d_rank}"})

    # D1 receives OK from P1 (held because multi-rank gen=0 sync is active).
    d_workers[1]._recovery.consume(
        _tp2_result(RID, epoch0, 1, "OK"),
        source="p-agent-1",
    )
    d_workers[1]._recovery.deliver_terminals()
    assert RID not in d_workers[1]._recving_transfers

    # D0 receives WRITE_RETRY from P0, cancels P0, and gets CANCEL ACK.
    d_workers[0]._recovery.consume(
        _tp2_result(RID, epoch0, 0, WRITE_RETRY_STATUS),
        source="p-agent-0",
    )
    d_workers[0]._recovery.consume(
        _tp2_result(RID, epoch0, 0, "CANCEL"),
        source="p-agent-0",
    )

    # Step 1: Scheduler sees D0 retry + D1 settled -> broadcasts write_retry_sync_reqs.
    outs1 = [
        NS(
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=dw)
                )
            )
        )
        for dw in d_workers
    ]
    merged1 = KVOutputAggregator(expected_finished_count=2).aggregate(outs1)
    sched._apply_registration_safety(merged1.kv_connector_output)
    assert (RID, epoch0) in sched._write_recovery.retry_sync_pending
    assert RID not in sched._push_pending_registrations

    # Step 2: D1 receives write_retry_sync_reqs and joins retry_requests.
    sync_meta = IluNixlPushConnectorMetadata()
    sync_meta.write_retry_sync_reqs = tuple(sched._write_recovery.retry_sync_pending)
    sched._write_recovery.retry_sync_pending.clear()
    for dw in d_workers:
        for req_id, ep in sync_meta.write_retry_sync_reqs:
            dw._recovery.sync_write_retry(req_id, ep)

    outs2 = [
        NS(
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=dw)
                )
            )
        )
        for dw in d_workers
    ]
    merged2 = KVOutputAggregator(expected_finished_count=2).aggregate(outs2)
    sched._apply_registration_safety(merged2.kv_connector_output)
    assert RID in sched._push_pending_registrations
    new_reg = sched._push_pending_registrations[RID]
    assert new_reg["write_generation"] == 1
    assert new_reg["reg_seq"] == 2
    assert new_reg["reg_epoch"] != epoch0

    # Verify P1 (which completed gen=0 OK without CANCEL) accepts gen=1 replay!
    p1 = _make_p_worker()
    _set_recovery_enabled(p1, True)
    p1._worker_global_rank = 1
    p1._wr.scopes[RID] = _scope()
    old_reg = dict(sched._write_recovery.reg_registration_templates[RID])
    p1._producer_regs[RID] = old_reg
    p1._producer_ids[registration_key(old_reg)] = RID
    p1._wr.generation_info[RID] = {
        "epoch": epoch0,
        "reg_seq": 1,
        "engine": "eng-d0",
        "remote_request_id": RID,
        "generation": 0,
        "submitted": True,
        "submit_ambiguous": False,
        "registration": old_reg,
    }
    p1._wr.generation_plans[RID] = [
        ChunkPushPlan(
            request_id=RID,
            local_block_ids=((1,),),
            decode_engine_id="eng-d0",
            remote_request_id=RID,
            prefill_tokens=64,
            layer_start=0,
            layer_end=1,
            prefill_chunk_index=0,
            is_last_chunk=True,
            block_offsets=(0,),
            registration=old_reg,
            ordered_layers=("layer0",),
            armed_at=0.0,
        )
    ]
    p1._report_source_write(RID, False)
    assert (RID, epoch0) in p1._wr.retry_drained
    p1._wr.progress_replay = MagicMock()
    p1._bind_producer_locked = MagicMock(return_value=True)
    assert p1._wr.handle_new_generation(RID, new_reg, None) is True
    assert RID not in p1._wr.failed_epochs
    assert p1._wr.generation_info[RID]["generation"] == 1
    assert p1._wr.generation_info[RID]["epoch"] == new_reg["reg_epoch"]
    p1._wr.progress_replay.assert_called_once_with(RID)
    assert len(p1._wr.replay[RID]) == 1
    assert p1._wr.replay[RID][0].registration["write_generation"] == 1
    assert p1._wr.replay[RID][0].registration["reg_epoch"] == new_reg["reg_epoch"]


def test_tp2_inflight_retry_sync_unretryable_wakeup_and_healthy_commit():
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    epoch0 = "c" * 32

    def _setup_tp2(rid_val: str):
        dws = []
        sent: list[tuple[int, bytes]] = []
        for r in (0, 1):
            dw = _make_d_worker()
            dw._worker_global_rank = r
            dw.tp_rank = r
            dw.world_size = 2
            dw.pp_world_size = 1
            _set_recovery_enabled(dw, True)
            dw._push_reg_retried_reqs = set()
            dw._session_accepts_work = lambda _eid: True
            dw._complete_d_recv_notif = (
                lambda rid, w=dw: w._recving_transfers.__setitem__(rid, True)
            )
            dw._recovery = recovery.RegistrationRecovery(dw)
            dw._recovery.limit = 2
            dw._recovery.peers["eng-p0"] = {0: True, 1: True}
            dw._recovery.write_recovery_peers["eng-p0"] = True
            dw.nixl_wrapper = NS(
                send_notif=lambda _agent, notif_msg, rank=r: sent.append(
                    (rank, notif_msg)
                )
            )
            dw._recving_metadata[rid_val] = NS(remote=NS(engine_id="eng-p0"))
            reg = {
                "request_id": rid_val,
                "remote_engine_id": "eng-p0",
                "remote_host": "127.0.0.1",
                "remote_port": 5555,
                "remote_tp_size": 2,
                "remote_pp_size": 1,
                "remote_dcp_size": 1,
                "local_block_ids": ((10,),),
                "allocation_epoch": epoch0,
                "reg_epoch": epoch0,
                "reg_seq": 1,
            }
            dw._recovery.activate(
                rid_val, epoch0, time.perf_counter() + 60.0, has_recovery_scope=True
            )
            dw._recovery.start(reg, {r: f"p-agent-{r}"})
            dws.append(dw)
        sc = _make_push_scheduler()
        sc.vllm_config.parallel_config.tensor_parallel_size = 2
        _set_recovery_enabled(sc, True)
        return dws, sc, sent

    # Case 1: D1 still inflight when retry sync arrives -> cancels P1 with write_retry_drain
    dws1, _sc1, sent1 = _setup_tp2("req-inflight-sync")
    sent1.clear()
    assert dws1[1]._recovery.sync_write_retry("req-inflight-sync", epoch0) is True
    assert dws1[1]._recovery.pending["req-inflight-sync"].cancelling is True
    assert dws1[1]._recovery.pending["req-inflight-sync"].retry_requested is True
    assert len(sent1) == 1
    dws1[1]._recovery.consume(
        _tp2_result("req-inflight-sync", epoch0, 1, "CANCEL"),
        source="p-agent-1",
    )
    assert dws1[1]._recovery.retry_requests.get_nowait() == (
        "req-inflight-sync",
        epoch0,
        1,
    )

    # Case 2: D1 settled OK (held) while D0 fails unretryably -> Scheduler wakes D1 via rejection
    dws2, sc2, _ = _setup_tp2("req-unretryable-peer")
    dws2[1]._recovery.consume(
        _tp2_result("req-unretryable-peer", epoch0, 1, "OK"),
        source="p-agent-1",
    )
    dws2[0]._recovery.consume(
        _tp2_result("req-unretryable-peer", epoch0, 0, "ERR_SOURCE_UNAVAILABLE"),
        source="p-agent-0",
    )
    dws2[0]._recovery.consume(
        _tp2_result("req-unretryable-peer", epoch0, 0, "CANCEL"),
        source="p-agent-0",
    )
    outs = [
        NS(
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=dw)
                )
            )
        )
        for dw in dws2
    ]
    merged = KVOutputAggregator(expected_finished_count=2).aggregate(outs)
    sc2._apply_registration_safety(merged.kv_connector_output)
    assert any(
        item[0] == "req-unretryable-peer"
        for item in sc2._write_recovery.retry_rejections
    )
    for req_id, ep, reason in sc2._write_recovery.retry_rejections:
        dws2[1]._recovery.reject_retry(req_id, ep, reason)
    assert dws2[1]._failed_recv_reqs.get_nowait() == "req-unretryable-peer"

    # Case 3: Healthy TP2 -> both D0 and D1 settle OK -> commit_recv releases both
    dws3, sc3, _ = _setup_tp2("req-healthy-tp2")
    for r in (0, 1):
        dws3[r]._recovery.consume(
            _tp2_result("req-healthy-tp2", epoch0, r, "OK"),
            source=f"p-agent-{r}",
        )
    outs3 = [
        NS(
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=dw)
                )
            )
        )
        for dw in dws3
    ]
    merged3 = KVOutputAggregator(expected_finished_count=2).aggregate(outs3)
    sc3._apply_registration_safety(merged3.kv_connector_output)
    assert ("req-healthy-tp2", epoch0) in sc3._write_recovery.recv_commit_pending
    for dw in dws3:
        assert dw._recovery.commit_recv("req-healthy-tp2", epoch0) is True
        dw._recovery.deliver_terminals()
        assert "req-healthy-tp2" in dw._recving_transfers


def test_generation_released_table_bounded_and_late_result_not_recreated():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )

    sched = _make_push_scheduler()
    sched.vllm_config.parallel_config.tensor_parallel_size = 1
    _set_recovery_enabled(sched, True)
    for idx in range(5000):
        rid = f"req-gen-{idx}"
        sched._write_recovery.clear_request(rid)
        sched._store_recovery_gate.clear(rid)
        out = NS(
            finished_recving=set(),
            finished_sending=set(),
            kv_connector_worker_meta=RegistrationSafety(
                write_generation_results={(rid, f"e{idx:031d}", 1, 0, True)}
            ),
        )
        sched._apply_registration_safety(out)
        sched._write_recovery.release_pending.clear()

    assert len(sched._write_recovery.generation_released) <= 4096
    assert len(sched._write_recovery.generation_results) == 0

    # Late result for a released request must neither re-create results nor re-release.
    last_rid = "req-gen-4999"
    late = NS(
        finished_recving=set(),
        finished_sending=set(),
        kv_connector_worker_meta=RegistrationSafety(
            write_generation_results={(last_rid, "e" * 32, 1, 0, True)}
        ),
    )
    sched._apply_registration_safety(late)
    assert last_rid not in sched._write_recovery.generation_results
    assert sched._write_recovery.release_pending == []


def test_evidence_report_retries_after_timeout_and_response_loss_without_reauthorize(
    monkeypatch,
):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RouterRecoveryAuthorizer,
    )

    now = [1000.0]
    monkeypatch.setattr(push_scheduler_mod.time, "perf_counter", lambda: now[0])

    # Case 1: First HTTP timeout -> retryable -> second attempt succeeds
    calls: list[str] = []
    auth_calls: list[str] = []
    outcomes = [TimeoutError("read timed out"), {"code": "recorded"}]

    authorizer = RouterRecoveryAuthorizer(timeout_s=0.5)
    monkeypatch.setattr(
        authorizer,
        "authorize",
        lambda *a, **kw: auth_calls.append("authorize"),
    )

    def fake_post(scope, failure, path, **kwargs):
        calls.append(path)
        item = outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(authorizer, "_post", fake_post)

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    sched.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "recovery_router_url": "http://127.0.0.1:16587",
    }
    _set_recovery_enabled(sched, True)
    sched._write_recovery.authorizer = authorizer
    sched._write_recovery.evidence_retry_backoffs = (0.1, 0.2, 0.4)
    sched._write_recovery.executor = NS(submit=lambda fn: fn())

    epoch0 = "d" * 32
    sched._write_recovery.report_scopes[RID] = _scope()
    sched._write_recovery.report_reasons[RID] = ("source_kv_unavailable", epoch0)
    sched._write_recovery.report_evidence[(RID, epoch0)] = {0: "terminated"}

    # Attempt 1: times out -> NOT marked reported, probes remain active
    sched._write_recovery.maybe_report_evidence()
    assert len(calls) == 1
    assert (RID, "prefill") not in sched._write_recovery.evidence_reported
    assert (RID, epoch0) in sched._write_recovery.pending_evidence_probes()

    # Before backoff elapses, do not spam
    sched._write_recovery.maybe_report_evidence()
    assert len(calls) == 1

    # After backoff elapses, retry delivers and confirms terminal proof
    now[0] += 0.2
    sched._write_recovery.maybe_report_evidence()
    assert len(calls) == 2
    assert sched._write_recovery.evidence_reported[(RID, "prefill")][1] == "terminated"
    assert sched._write_recovery.pending_evidence_probes() == ()
    assert auth_calls == []

    # Case 2: Response loss (invalid/non-dict response) -> retries and succeeds
    calls2: list[str] = []
    outcomes2 = ["truncated-non-dict", {"code": "recorded"}]
    auth2 = RouterRecoveryAuthorizer(timeout_s=0.5)
    monkeypatch.setattr(
        auth2,
        "_post",
        lambda scope, failure, path, **kw: (calls2.append(path), outcomes2.pop(0))[1],
    )
    sched._write_recovery.authorizer = auth2
    rid2 = "req-resp-loss"
    sched._write_recovery.report_scopes[rid2] = _scope()
    sched._write_recovery.report_reasons[rid2] = ("source_kv_unavailable", epoch0)
    sched._write_recovery.report_evidence[(rid2, epoch0)] = {0: "terminated"}
    sched._write_recovery.maybe_report_evidence()
    assert len(calls2) == 1
    assert (rid2, "prefill") not in sched._write_recovery.evidence_reported
    now[0] += 0.2
    sched._write_recovery.maybe_report_evidence()
    assert len(calls2) == 2
    assert sched._write_recovery.evidence_reported[(rid2, "prefill")][1] == "terminated"

    # Case 3: Permanent 4xx rejection -> stop retrying, do not spam
    calls3: list[str] = []
    auth3 = RouterRecoveryAuthorizer(timeout_s=0.5)

    def permanent_4xx(scope, failure, path, **kw):
        calls3.append(path)
        raise urllib.error.HTTPError(
            "http://127.0.0.1:16587/internal/pd/recovery/failure",
            401,
            "Unauthorized",
            {},
            None,
        )

    monkeypatch.setattr(auth3, "_post", permanent_4xx)
    sched._write_recovery.authorizer = auth3
    rid3 = "req-perm-401"
    sched._write_recovery.report_scopes[rid3] = _scope()
    sched._write_recovery.report_reasons[rid3] = ("source_kv_unavailable", epoch0)
    sched._write_recovery.report_evidence[(rid3, epoch0)] = {0: "terminated"}
    sched._write_recovery.maybe_report_evidence()
    assert len(calls3) == 1
    assert sched._write_recovery.evidence_reported[(rid3, "prefill")][1] == "terminated"
    now[0] += 1.0
    sched._write_recovery.maybe_report_evidence()
    assert len(calls3) == 1


def test_step0_fast_completion_same_batch_reqs_to_send_and_release_single_report(
    monkeypatch,
):
    """Step-0 fast completion delivers reqs_to_send and write_recovery_release_reqs
    in the same metadata batch; worker must report finished_sending once and clean
    all lease state without double-reporting at lease expiry."""
    now = [100.0]
    monkeypatch.setattr(push_worker.time, "perf_counter", lambda: now[0])

    p = _make_p_worker()
    _set_recovery_enabled(p, True)
    p._writer_is_live = lambda: False
    # Step 0 armed the request into _reqs_to_process; Step 1 delivers both
    # reqs_to_send and write_recovery_release_reqs in the same metadata batch.
    p._reqs_to_process.add(RID)

    meta = IluNixlPushConnectorMetadata()
    meta.reqs_to_send[RID] = now[0] + 30.0
    meta.write_recovery_release_reqs = (RID,)
    p.start_load_kv(meta)

    assert RID in p._reqs_to_send
    assert RID in p._send_done_pending
    assert RID in p._lease_hard_deadlines

    res1 = p.get_transfer_results()
    assert res1.finished_sending == {RID}
    assert RID not in p._reqs_to_send
    assert RID not in p._reqs_to_process
    assert RID not in p._send_done_pending
    assert RID not in p._lease_hard_deadlines

    # Advance well past lease expiry and hard deadline: must NOT report again.
    now[0] += 600.0
    res2 = p.get_transfer_results()
    assert not res2.finished_sending


def test_pp2_retry_drain_preserves_unstarted_downstream_rank_chunks_for_gen1():
    """Downstream PP/TP rank bound to E0 before finishing forward must keep its
    unstarted chunk state across write_retry_drain and push KV once Gen 1 arrives."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )

    def _run_case(*, forward_finishes_before_gen1: bool) -> None:
        rid = (
            "req-pp2-fwd-first"
            if forward_finishes_before_gen1
            else "req-pp2-gen1-first"
        )
        ep0 = "1" * 32
        ep1 = "2" * 32

        p1 = _make_p_worker()
        _set_recovery_enabled(p1, True)
        p1._worker_global_rank = 1
        p1.pp_rank = 1
        p1.tp_rank = 0
        p1.world_size = 1
        p1.pp_world_size = 2
        p1._empty_producer_rank = False
        p1._engine_last_active = {}
        p1._remote_agents = {"eng-d0": {0: "d-agent-0"}}
        p1.transfer_topo = NS(get_engine_info=lambda _eid: NS(remote_tp_size=1))
        p1._effective_pp_producers_for_remote = lambda _eid, _pp: 2
        p1._ordered_local_layers = lambda: ("layer1",)
        p1._pp_local_layer_range = lambda: (1, 2)
        p1._record_chunk_event = lambda: None
        p1._event_ready = lambda _ev: True
        p1._host_staging_producer = False
        p1._recovery = recovery.RegistrationRecovery(p1)
        p1._recovery.limit = 2

        pushed: list[tuple[str, Any, dict[str, Any]]] = []
        sent_notifs: list[tuple[str, bytes]] = []
        p1.nixl_wrapper = NS(
            send_notif=lambda agent, notif_msg=b"": sent_notifs.append(
                (agent, notif_msg)
            )
        )

        def _fake_do_start(req_id, local_blocks, reg_data):
            p1._wr.record_plan(req_id, local_blocks, reg_data)
            handle = object()
            p1._wr.note_submit(req_id, handle)
            pushed.append((req_id, local_blocks, dict(reg_data)))

        p1._do_start_push_kv = _fake_do_start

        # Step 0: P1 arms chunk 0 and binds E0 into _chunk_plans before forward finishes.
        chunk_meta = ChunkPushReqMeta(
            local_block_ids=((7, 8),),
            decode_engine_id="eng-d0",
            prefill_tokens=32,
            block_offsets=(0,),
            chunk_index=0,
            is_last_chunk=True,
        )
        reg0 = {
            "request_id": rid,
            "producer_request_id": rid,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 5555,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "",
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5556,
            "remote_tp_size": 1,
            "remote_pp_size": 2,
            "remote_pp_split": "",
            "local_block_ids": ((10, 11),),
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
            "write_generation": 0,
        }
        p1._arm_one_chunk_request(rid, chunk_meta)
        p1._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
        p1._activate_pending_chunks()
        assert (rid, 0) in p1._chunk_plans
        assert (rid, 0) not in p1._chunk_pending
        assert rid not in p1._wr.generation_info

        # P0 fails and triggers write_retry_drain(E0) while P1 has not run _do_start_push_kv.
        sent_notifs.clear()
        cancel0 = dict(reg0, cancel_active_recv=True, write_retry_drain=True)
        p1._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel0))
        # E0 retired, CANCEL ACK emitted, and unstarted chunk demoted back to _chunk_pending.
        assert (rid, 0) not in p1._chunk_plans
        assert (rid, 0) in p1._chunk_pending
        assert (rid, 0) in p1._chunk_expected_layers
        assert rid in p1._chunk_open
        assert len(sent_notifs) == 1
        assert b"CANCEL" in sent_notifs[0][1]

        if forward_finishes_before_gen1:
            p1.finish_chunked_bulk_forward()
            p1._drain_chunk_inbox()
            assert pushed == []
            assert any(t.request_id == rid for t in p1._chunk_deferred)

        # Gen 1 PUSH_REG(E1) arrives at P1.
        reg1 = dict(
            reg0,
            allocation_epoch=ep1,
            reg_epoch=ep1,
            reg_seq=2,
            write_generation=1,
        )
        p1._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg1))
        p1._activate_pending_chunks()
        assert (rid, 0) in p1._chunk_plans
        assert p1._chunk_plans[(rid, 0)].registration["reg_epoch"] == ep1
        assert p1._chunk_plans[(rid, 0)].registration["write_generation"] == 1

        if not forward_finishes_before_gen1:
            p1.finish_chunked_bulk_forward()
        p1._drain_chunk_inbox()

        assert len(pushed) == 1
        assert pushed[0][0] == rid
        assert pushed[0][2]["reg_epoch"] == ep1
        assert pushed[0][2]["write_generation"] == 1
        assert p1._wr.generation_info[rid]["generation"] == 1
        assert p1._wr.generation_info[rid]["epoch"] == ep1
        assert p1._wr.track_result(rid, True) is True
        res = p1._wr.results.get_nowait()
        assert res == (rid, ep1, 2, 1, True)

    _run_case(forward_finishes_before_gen1=False)
    _run_case(forward_finishes_before_gen1=True)


def test_wr_chunk_open_and_replay_lock_discipline():
    """All _chunk_open mutations hold _sending_transfers_lock and _wr_reset_store_recovery
    holds _wr_state_lock while clearing _wr_replay / _wr_retry_drained."""

    class _TrackingLock:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self.depth = 0

        def __enter__(self):
            self._lock.acquire()
            self.depth += 1
            return self

        def __exit__(self, exc_type, exc, tb):
            self.depth -= 1
            self._lock.release()
            return False

    p = _make_p_worker()
    _set_recovery_enabled(p, True)
    send_lock = _TrackingLock()
    state_lock = _TrackingLock()
    p._sending_transfers_lock = send_lock
    p._wr.state_lock = state_lock

    orig_mark = p._mark_chunk_open_locked
    orig_unmark = p._unmark_chunk_open_locked
    seen_marks: list[bool] = []
    seen_unmarks: list[bool] = []

    def _checked_mark(req_id: str) -> None:
        assert send_lock.depth > 0, "_mark_chunk_open_locked called without lock"
        seen_marks.append(True)
        orig_mark(req_id)

    def _checked_unmark(req_id: str) -> None:
        assert send_lock.depth > 0, "_unmark_chunk_open_locked called without lock"
        seen_unmarks.append(True)
        orig_unmark(req_id)

    p._mark_chunk_open_locked = _checked_mark
    p._unmark_chunk_open_locked = _checked_unmark

    ep0 = "a" * 32
    ep1 = "b" * 32
    old_reg = {
        "request_id": RID,
        "producer_request_id": RID,
        "decode_engine_id": "eng-d0",
        "local_block_ids": ((10,),),
        "allocation_epoch": ep0,
        "reg_epoch": ep0,
        "reg_seq": 1,
        "write_generation": 0,
    }
    new_reg = dict(
        old_reg,
        allocation_epoch=ep1,
        reg_epoch=ep1,
        reg_seq=2,
        write_generation=1,
    )
    p._wr.scopes[RID] = _scope()
    p._wr.generation_info[RID] = {
        "epoch": ep0,
        "reg_seq": 1,
        "engine": "eng-d0",
        "remote_request_id": RID,
        "generation": 0,
        "submitted": True,
        "submit_ambiguous": False,
        "registration": old_reg,
    }
    p._wr.generation_plans[RID] = [
        ChunkPushPlan(
            request_id=RID,
            local_block_ids=[[1]],
            decode_engine_id="eng-d0",
            remote_request_id=RID,
            prefill_tokens=16,
            layer_start=0,
            layer_end=1,
            prefill_chunk_index=0,
            is_last_chunk=True,
            block_offsets=(0,),
            registration=old_reg,
            ordered_layers=["layer0"],
            armed_at=0.0,
        )
    ]
    p._wr.retry_drained.add((RID, ep0))
    p._bind_producer_locked = lambda *_a, **_k: True
    p._do_start_push_kv = lambda *_a, **_k: None

    # 1) _wr_handle_new_generation + _wr_progress_replay
    assert p._wr.handle_new_generation(RID, new_reg, None) is True
    assert len(seen_marks) >= 1
    assert len(seen_unmarks) >= 1

    # 2) _wr_fence_failed_request
    p._wr.fence_failed_request(RID, ep1)
    assert len(seen_unmarks) >= 2

    # 3) _wr_finalize_local_failure
    p._wr.finalize_local_failure(RID)
    assert len(seen_unmarks) >= 3

    # 4) _wr_reset_store_recovery (checks both _sending_transfers_lock and _wr_state_lock)
    class _LockedDict(dict):
        def pop(self, *args, **kwargs):
            assert state_lock.depth > 0, "_wr_replay mutated without _wr_state_lock"
            return super().pop(*args, **kwargs)

    class _LockedSet(set):
        def difference_update(self, *args, **kwargs):
            assert state_lock.depth > 0, (
                "_wr_retry_drained mutated without _wr_state_lock"
            )
            return super().difference_update(*args, **kwargs)

    p._wr.replay = _LockedDict({RID: []})
    p._wr.retry_drained = _LockedSet({(RID, ep1)})
    p._wr.reset_store_recovery(RID)
    assert len(seen_unmarks) >= 4
    assert RID not in p._wr.replay
    assert not p._wr.retry_drained


def test_tp2_direct_recv_failure_and_prestart_retry_sync_and_reject():
    """Cover reviewer P1-1 (direct handshake/_send failure waking settled sibling)
    and P1-2 (pre-start sibling missing initial retry sync or receiving reject_retry)."""
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput

    def _make_tp2_env(rid_val: str, ep0: str, *, start_ranks: tuple[int, ...]):
        dws = []
        sent: list[tuple[int, bytes]] = []
        reg = {
            "request_id": rid_val,
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5555,
            "remote_tp_size": 2,
            "remote_pp_size": 1,
            "remote_dcp_size": 1,
            "remote_pp_split": "",
            "decode_tp_size": 2,
            "decode_pp_size": 1,
            "decode_dcp_size": 1,
            "decode_pp_split": "",
            "local_block_ids": ((10,),),
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
        }
        for r in (0, 1):
            dw = _make_d_worker()
            dw._worker_global_rank = r
            dw.tp_rank = r
            dw.world_size = 2
            dw.pp_world_size = 1
            _set_recovery_enabled(dw, True)
            dw._push_reg_retried_reqs = set()
            dw._session_accepts_work = lambda _eid: True
            dw._complete_d_recv_notif = (
                lambda req, w=dw: w._recving_transfers.__setitem__(req, True)
            )
            dw._recovery = recovery.RegistrationRecovery(dw)
            dw._recovery.limit = 2
            dw._recovery.peers["eng-p0"] = {0: True, 1: True}
            dw._recovery.write_recovery_peers["eng-p0"] = True
            dw.nixl_wrapper = NS(
                send_notif=lambda _agent, notif_msg, rank=r: sent.append(
                    (rank, notif_msg)
                )
            )
            dw._recving_metadata[rid_val] = NS(remote=NS(engine_id="eng-p0"))
            dw._recovery.activate(
                rid_val, ep0, time.perf_counter() + 60.0, has_recovery_scope=True
            )
            if r in start_ranks:
                assert dw._recovery.start(dict(reg), {r: f"p-agent-{r}"})
            dws.append(dw)
        sc = _make_push_scheduler()
        sc.vllm_config.parallel_config.tensor_parallel_size = 2
        _set_recovery_enabled(sc, True)
        sc._reg_retries = 2
        sc._reg_seq = 1
        sc._reg_block_pool = Mock()
        sc._reg_isolated = {}
        sc._write_recovery.retry_used = set()
        sc._write_recovery.retry_rejections = []
        sc._write_recovery.failures = {}
        sc._pending_reg_staged_at = {}
        sc._push_registration_deadlines[rid_val] = time.perf_counter() + 60.0
        sc._reg_allocations[rid_val] = (ep0, (NS(block_id=10),))
        sc._write_recovery.reg_registration_templates = {rid_val: dict(reg)}
        return dws, sc, reg, sent

    # P1-1a: D0 settled OK; D1 fails handshake (state is None) -> finished() emits
    # recv_failed -> Scheduler rejects -> D0 wakes immediately without 480s timeout.
    ep_a = "d" * 32
    dws_a, sc_a, _reg_a, _ = _make_tp2_env("req-p1-1a", ep_a, start_ranks=(0,))
    dws_a[0]._recovery.consume(_tp2_result("req-p1-1a", ep_a, 0, "OK"), "p-agent-0")
    dws_a[1]._recovery.finished("req-p1-1a", failed=True)
    outs_a = [
        NS(
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=dw)
                )
            )
        )
        for dw in dws_a
    ]
    merged_a = KVOutputAggregator(expected_finished_count=2).aggregate(outs_a)
    sc_a._apply_registration_safety(merged_a.kv_connector_output)
    assert any(r[0] == "req-p1-1a" for r in sc_a._write_recovery.retry_rejections)
    for rid_r, ep_r, reason_r in sc_a._write_recovery.retry_rejections:
        dws_a[0]._recovery.reject_retry(rid_r, ep_r, reason_r)
    assert dws_a[0]._failed_recv_reqs.get_nowait() == "req-p1-1a"
    dws_a[0]._recovery.finished("req-p1-1a", failed=True)
    assert not dws_a[0]._recovery.active
    assert not dws_a[0]._recovery.pending
    assert not dws_a[0]._recovery._deadlines
    assert not dws_a[0]._recovery._recovery_scoped
    assert not dws_a[0]._recovery._aborted_epochs

    # New generation entries must NOT be clobbered by old-epoch cleanup.
    ep_new = "0" * 32
    dws_a[0]._recovery.activate(
        "req-p1-1a", ep_new, time.perf_counter() + 60.0, has_recovery_scope=True
    )
    dws_a[0]._recovery.mark_aborted("req-p1-1a")
    with dws_a[0]._recovery._lock:
        dws_a[0]._recovery._clear_epoch_aux_locked("req-p1-1a", ep_a)
    assert dws_a[0]._recovery._recovery_scoped.get("req-p1-1a") == ep_new
    assert dws_a[0]._recovery._aborted_epochs.get("req-p1-1a") == ep_new
    dws_a[0]._recovery.finished("req-p1-1a", failed=True)
    assert not dws_a[0]._recovery._recovery_scoped
    assert not dws_a[0]._recovery._aborted_epochs

    # P1-1b: D0 settled OK; D1 direct _send() failure (state is not None, bypassed
    # _queue_terminal) -> finished() emits recv_failed AND isolates DMA -> D0 wakes.
    ep_b = "e" * 32
    dws_b, sc_b, _reg_b, _ = _make_tp2_env("req-p1-1b", ep_b, start_ranks=(0, 1))
    dws_b[0]._recovery.consume(_tp2_result("req-p1-1b", ep_b, 0, "OK"), "p-agent-0")
    dws_b[1]._recovery.finished("req-p1-1b", failed=True)
    assert ("req-p1-1b", ep_b) in dws_b[1]._recovery.draining
    outs_b = [
        NS(
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=dw)
                )
            )
        )
        for dw in dws_b
    ]
    merged_b = KVOutputAggregator(expected_finished_count=2).aggregate(outs_b)
    sc_b._apply_registration_safety(merged_b.kv_connector_output)
    assert any(r[0] == "req-p1-1b" for r in sc_b._write_recovery.retry_rejections)
    for rid_r, ep_r, reason_r in sc_b._write_recovery.retry_rejections:
        dws_b[0]._recovery.reject_retry(rid_r, ep_r, reason_r)
    assert dws_b[0]._failed_recv_reqs.get_nowait() == "req-p1-1b"

    # P1-2a: D1 pre-start misses initial write_retry_sync_reqs -> starts later and
    # settles OK -> Scheduler re-broadcasts write_retry_sync_reqs -> mints Gen 1.
    ep_c = "f" * 32
    dws_c, sc_c, reg_c, _ = _make_tp2_env("req-p1-2a", ep_c, start_ranks=(0,))
    dws_c[0]._recovery.consume(
        _tp2_result("req-p1-2a", ep_c, 0, WRITE_RETRY_STATUS), "p-agent-0"
    )
    dws_c[0]._recovery.consume(_tp2_result("req-p1-2a", ep_c, 0, "CANCEL"), "p-agent-0")
    outs_c1 = [
        NS(
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=dw)
                )
            )
        )
        for dw in dws_c
    ]
    sc_c._apply_registration_safety(
        KVOutputAggregator(expected_finished_count=2)
        .aggregate(outs_c1)
        .kv_connector_output
    )
    assert ("req-p1-2a", ep_c) in sc_c._write_recovery.retry_sync_pending
    # Initial broadcast arrives while D1 has not started yet -> D1 pre-start
    # fences ep_c immediately and joins the retry barrier without stalling on
    # handshake.
    sc_c._write_recovery.retry_sync_pending.clear()
    assert dws_c[1]._recovery.sync_write_retry("req-p1-2a", ep_c) is True
    assert dws_c[1]._recovery.registration_current(reg_c) is False
    # Late start(reg_c) on D1 is fenced and never resurrects Gen 0 pending state.
    assert dws_c[1]._recovery.start(dict(reg_c), {1: "p-agent-1"}) is True
    assert "req-p1-2a" not in dws_c[1]._recovery.pending
    outs_c3 = [
        NS(
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=IluNixlPushConnector.build_connector_worker_meta(
                    NS(connector_worker=dw)
                )
            )
        )
        for dw in dws_c
    ]
    sc_c._apply_registration_safety(
        KVOutputAggregator(expected_finished_count=2)
        .aggregate(outs_c3)
        .kv_connector_output
    )
    assert "req-p1-2a" in sc_c._push_pending_registrations
    assert sc_c._push_pending_registrations["req-p1-2a"]["write_generation"] == 1

    # P1-2b: D1 pre-start receives reject_retry -> fails immediately, late start()
    # rejected by registration_current(), and finished() does not echo recv_failed.
    ep_d = "9" * 32
    dws_d, _sc_d, reg_d, _ = _make_tp2_env("req-p1-2b", ep_d, start_ranks=(0,))
    assert dws_d[1]._recovery.reject_retry("req-p1-2b", ep_d, "write_failed") is True
    assert dws_d[1]._failed_recv_reqs.get_nowait() == "req-p1-2b"
    assert dws_d[1]._recovery.registration_current(reg_d) is False
    assert dws_d[1]._recovery.start(dict(reg_d), {1: "p-agent-1"}) is True
    assert "req-p1-2b" not in dws_d[1]._recovery.pending
    dws_d[1]._recovery.finished("req-p1-2b", failed=True)
    assert dws_d[1]._recovery.recv_failed.empty()


def test_recovery_evidence_retry_resets_on_state_upgrade(monkeypatch):
    """Exhausting transient retries on unproven must not suppress a later
    upgraded terminated proof once all ranks drain."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RouterRecoveryAuthorizer,
    )

    now = [200.0]
    monkeypatch.setattr(push_scheduler_mod.time, "perf_counter", lambda: now[0])
    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    _set_recovery_enabled(sched, True)
    sched._write_recovery.evidence_max_retries = 2
    sched._write_recovery.evidence_retry_backoffs = (0.1, 0.1)
    sched.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "enable_preoutput_recovery": True,
        "recovery_router_url": "http://127.0.0.1:16587",
    }

    calls: list[str] = []
    outcomes: list[Any] = [
        TimeoutError("transient-1"),
        TimeoutError("transient-2"),
        {"code": "recorded"},
    ]
    auth = RouterRecoveryAuthorizer(timeout_s=0.5)

    def _fake_post(scope, failure, path, **kw):
        calls.append(path)
        item = outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(auth, "_post", _fake_post)
    sched._write_recovery.authorizer = auth
    sched._write_recovery.executor = NS(submit=lambda fn: fn())

    ep0 = "8" * 32
    rid = "req-upgrade-reset"
    sched._write_recovery.report_scopes[rid] = _scope()
    sched._write_recovery.report_reasons[rid] = ("source_kv_unavailable", ep0)
    sched._write_recovery.report_evidence[(rid, ep0)] = {0: "unproven"}

    # Two transient timeouts exhaust max_retries=2 for unproven.
    sched._write_recovery.maybe_report_evidence()
    now[0] += 0.2
    sched._write_recovery.maybe_report_evidence()
    assert len(calls) == 2
    now[0] += 0.2
    sched._write_recovery.maybe_report_evidence()
    assert len(calls) == 2

    # Proof upgrades to terminated -> retry counter resets and delivers!
    sched._write_recovery.report_evidence[(rid, ep0)] = {0: "terminated"}
    sched._write_recovery.maybe_report_evidence()
    assert len(calls) == 3
    assert sched._write_recovery.evidence_reported[(rid, "prefill")][1] == "terminated"


def test_opt_nixl_proxy_random_request_id_suffix_matches_push_reg_and_gen1_replay():
    """With enable_preoutput_recovery=true (push_registration_max_retries auto=2)
    and --opt-nixl-proxy omitting remote_request_id, randomized P/D request ID
    suffixes must still match Gen 0 PUSH_REG and Gen 1 WRITE retry replay."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )

    p_rid = "cmpl-proxy-0-1234abcd"
    d_rid = "cmpl-proxy-0-deadbeef"
    base_rid = "cmpl-proxy-0"

    # 1) Decode side: on_proxy_new_request derives remote_request_id -> scheduler
    # emits base ID as producer_request_id while preserving remote_request_id.
    d_sched = _make_push_scheduler(role="kv_consumer")
    _set_recovery_enabled(d_sched, True)
    d_sched._reg_retries = 2
    d_sched._reg_seq = 0
    d_sched._proxy_meta_cache = {}
    d_sched._fill_remote_topology_from_proxy = lambda _p: None

    params_derived = {
        "do_remote_prefill": True,
        "remote_engine_id": "eng-p0",
        "remote_host": "127.0.0.1",
        "remote_port": "5556",
        "tp_size": "1",
        "pp_size": "1",
        "dcp_size": "1",
    }
    req_derived = NS(request_id=d_rid, kv_transfer_params=params_derived)
    d_sched.on_proxy_new_request(req_derived)
    assert params_derived["remote_request_id"] == d_rid
    assert d_sched._resolve_producer_request_id(d_rid, params_derived) == base_rid

    # Explicit upstream remote_request_id is preserved verbatim (exact match).
    exact_d_rid = "cmpl-exact-0-deadbeef"
    exact_p_rid = "cmpl-exact-0-1234abcd"
    params_exact = {
        "do_remote_prefill": True,
        "remote_request_id": exact_p_rid,
        "remote_engine_id": "eng-p0",
        "remote_host": "127.0.0.1",
        "remote_port": 5556,
        "tp_size": 1,
        "pp_size": 1,
        "dcp_size": 1,
    }
    req_exact = NS(request_id=exact_d_rid, kv_transfer_params=params_exact)
    d_sched.on_proxy_new_request(req_exact)
    assert (
        d_sched._resolve_producer_request_id(exact_d_rid, params_exact) == exact_p_rid
    )

    # 2) Prefill side: Gen 0 PUSH_REG with producer_request_id=base_rid matches
    # P's randomized p_rid, and Gen 1 replay resolves p_rid from base_rid.
    ep0 = "3" * 32
    ep1 = "4" * 32
    p = _make_p_worker()
    _set_recovery_enabled(p, True)
    p._worker_global_rank = 0
    p.pp_rank = 0
    p.tp_rank = 0
    p.world_size = 1
    p.pp_world_size = 1
    p._empty_producer_rank = False
    p._engine_last_active = {}
    p._remote_agents = {"eng-d0": {0: "d-agent-0"}}
    p.transfer_topo = NS(get_engine_info=lambda _eid: NS(remote_tp_size=1))
    p._effective_pp_producers_for_remote = lambda _eid, _pp: 1
    p._ordered_local_layers = lambda: ("layer0",)
    p._pp_local_layer_range = lambda: (0, 1)
    p._record_chunk_event = lambda: None
    p._event_ready = lambda _ev: True
    p._host_staging_producer = False
    p._recovery = recovery.RegistrationRecovery(p)
    p._recovery.limit = 2
    p.nixl_wrapper = NS(send_notif=lambda agent, notif_msg=b"": None)

    pushed: list[tuple[str, dict[str, Any]]] = []

    def _fake_do_start(req_id, local_blocks, reg_data):
        p._wr.record_plan(req_id, local_blocks, reg_data)
        handle = object()
        p._wr.note_submit(req_id, handle)
        p._wr.note_handle_terminal(handle, True)
        pushed.append((req_id, dict(reg_data)))

    p._do_start_push_kv = _fake_do_start

    chunk_meta = ChunkPushReqMeta(
        local_block_ids=((5, 6),),
        decode_engine_id="eng-d0",
        prefill_tokens=32,
        block_offsets=(0,),
        chunk_index=0,
        is_last_chunk=True,
    )
    reg0 = {
        "request_id": d_rid,
        "producer_request_id": base_rid,
        "decode_engine_id": "eng-d0",
        "decode_host": "127.0.0.1",
        "decode_port": 5555,
        "decode_tp_size": 1,
        "decode_pp_size": 1,
        "decode_pp_split": "",
        "remote_engine_id": "eng-p0",
        "remote_host": "127.0.0.1",
        "remote_port": 5556,
        "remote_tp_size": 1,
        "remote_pp_size": 1,
        "remote_pp_split": "",
        "local_block_ids": ((10, 11),),
        "allocation_epoch": ep0,
        "reg_epoch": ep0,
        "reg_seq": 1,
        "write_generation": 0,
    }
    p._arm_one_chunk_request(p_rid, chunk_meta)
    p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
    p._activate_pending_chunks()
    assert (p_rid, 0) in p._chunk_plans

    p.finish_chunked_bulk_forward()
    p._drain_chunk_inbox()
    assert len(pushed) == 1
    assert pushed[0][0] == p_rid
    assert pushed[0][1]["reg_epoch"] == ep0

    # Drain Gen 0 and deliver Gen 1 with producer_request_id=base_rid.
    cancel0 = dict(reg0, cancel_active_recv=True, write_retry_drain=True)
    p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel0))
    assert (p_rid, ep0) in p._wr.retry_drained

    reg1 = dict(
        reg0,
        allocation_epoch=ep1,
        reg_epoch=ep1,
        reg_seq=2,
        write_generation=1,
    )
    p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg1))
    assert len(pushed) == 2
    assert pushed[1][0] == p_rid
    assert pushed[1][1]["reg_epoch"] == ep1
    assert pushed[1][1]["write_generation"] == 1
    assert p._wr.generation_info[p_rid]["generation"] == 1

    # Verify exact producer_request_id with mismatched suffix is still rejected!
    reg_bad = dict(
        reg0,
        request_id="cmpl-bad-0-deadbeef",
        producer_request_id="cmpl-bad-0-deadbeef",
    )
    p._producer_peers["cmpl-bad-0-1234abcd"] = "eng-d0"
    p._producer_peer_index.add("cmpl-bad-0-1234abcd")
    assert p._registration_targets_producer(reg_bad, "cmpl-bad-0-1234abcd") is False

    # 3) No-write P rank: Gen 0 and Gen 1 with base producer_request_id must
    # emit suffixed p_rid so P Scheduler converges release with writer rank.
    p_nw = _make_p_worker()
    _set_recovery_enabled(p_nw, True)
    p_nw._worker_global_rank = 1
    p_nw._known_no_write_rank = lambda: True
    p_nw._recovery = recovery.RegistrationRecovery(p_nw)
    p_nw._recovery.limit = 2

    # Gen 0 arrives before/after _wr_track_result(p_rid, True)
    p_nw._wr.record_registration(base_rid, reg0)
    assert p_nw._wr.track_result(p_rid, True) is True
    assert p_nw._wr.results.get_nowait() == (p_rid, ep0, 1, 1, True)

    # Gen 1 arrives with base producer_request_id -> must emit p_rid (not base_rid)!
    p_nw._wr.record_registration(base_rid, reg1)
    assert p_nw._wr.results.get_nowait() == (p_rid, ep1, 2, 1, True)

    # Verify P Scheduler converges Gen 1 release across rank 0 (writer) + rank 1 (no-write).
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )

    p_sched = _make_push_scheduler(role="kv_producer")
    _set_recovery_enabled(p_sched, True)
    p_sched.vllm_config.parallel_config.pipeline_parallel_size = 2
    p_sched._apply_registration_safety(
        NS(
            finished_recving=set(),
            finished_sending=set(),
            kv_connector_worker_meta=RegistrationSafety(
                write_generation_results={
                    (p_rid, ep1, 2, 0, True),
                    (p_rid, ep1, 2, 1, True),
                }
            ),
        )
    )
    assert p_rid in p_sched._write_recovery.release_pending


def test_pp2_multichunk_retry_drain_preserves_chunk1_and_replays_gen1():
    """107736: Multi-chunk PP>1 downstream rank with Chunk 0 already recorded
    in _wr_generation_plans and Chunk 1 (tail) still pending/in-forward must
    preserve Chunk 1 across retry drain, replay Chunk 0 on Gen 1, and push
    Chunk 1 on Gen 1 without failing SOURCE_KV_UNAVAILABLE."""
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        ChunkPushReqMeta,
    )

    def _run_multichunk(*, chunk1_armed_before_drain: bool) -> None:
        rid = (
            "req-mc-armed-before" if chunk1_armed_before_drain else "req-mc-armed-after"
        )
        ep0 = "5" * 32
        ep1 = "6" * 32

        p1 = _make_p_worker()
        _set_recovery_enabled(p1, True)
        p1._worker_global_rank = 1
        p1.pp_rank = 1
        p1.tp_rank = 0
        p1.world_size = 1
        p1.pp_world_size = 2
        p1._empty_producer_rank = False
        p1._engine_last_active = {}
        p1._remote_agents = {"eng-d0": {0: "d-agent-0"}}
        p1.transfer_topo = NS(get_engine_info=lambda _eid: NS(remote_tp_size=1))
        p1._effective_pp_producers_for_remote = lambda _eid, _pp: 2
        p1._ordered_local_layers = lambda: ("layer1",)
        p1._pp_local_layer_range = lambda: (1, 2)
        p1._record_chunk_event = lambda: None
        p1._event_ready = lambda _ev: True
        p1._host_staging_producer = False
        p1._recovery = recovery.RegistrationRecovery(p1)
        p1._recovery.limit = 2
        p1.nixl_wrapper = NS(send_notif=lambda agent, notif_msg=b"": None)

        pushed: list[tuple[str, str, int, Any]] = []

        def _fake_do_start(req_id, local_blocks, reg_data):
            p1._wr.record_plan(req_id, local_blocks, reg_data)
            handle = object()
            p1._wr.note_submit(req_id, handle)
            p1._wr.note_handle_terminal(handle, True)
            pushed.append(
                (
                    req_id,
                    str(reg_data.get("reg_epoch") or ""),
                    int(reg_data.get("write_generation", 0) or 0),
                    str(reg_data.get("request_id") or ""),
                )
            )

        p1._do_start_push_kv = _fake_do_start

        reg0 = {
            "request_id": rid,
            "producer_request_id": rid,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 5555,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "",
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5556,
            "remote_tp_size": 1,
            "remote_pp_size": 2,
            "remote_pp_split": "",
            "local_block_ids": ((10, 11, 12, 13),),
            "remote_block_starts": [0],
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
            "write_generation": 0,
        }
        chunk0 = ChunkPushReqMeta(
            local_block_ids=((1, 2),),
            decode_engine_id="eng-d0",
            prefill_tokens=32,
            block_offsets=(0,),
            chunk_index=0,
            is_last_chunk=False,
        )
        chunk1 = ChunkPushReqMeta(
            local_block_ids=((3, 4),),
            decode_engine_id="eng-d0",
            prefill_tokens=64,
            block_offsets=(2,),
            chunk_index=1,
            is_last_chunk=True,
        )

        # Chunk 0 completes on Gen 0 -> recorded in _wr_generation_plans & info.
        p1._arm_one_chunk_request(rid, chunk0)
        p1._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg0))
        p1._activate_pending_chunks()
        p1.finish_chunked_bulk_forward()
        p1._drain_chunk_inbox()
        assert len(pushed) == 1
        assert rid in p1._wr.generation_info
        assert len(p1._wr.generation_plans[rid]) == 1

        if chunk1_armed_before_drain:
            # Case A: Chunk 1 is armed and promoted to _chunk_plans on E0, still in forward.
            p1._arm_one_chunk_request(rid, chunk1)
            p1._activate_pending_chunks()
            assert (rid, 1) in p1._chunk_plans

        # P0 triggers retry drain on E0 while Chunk 1 has not entered _do_start_push_kv.
        cancel0 = dict(reg0, cancel_active_recv=True, write_retry_drain=True)
        p1._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(cancel0))
        assert (rid, ep0) in p1._wr.retry_drained
        assert rid in p1._chunk_open
        if chunk1_armed_before_drain:
            assert (rid, 1) not in p1._chunk_plans
            assert (rid, 1) in p1._chunk_pending

        # Gen 1 arrives: replays Chunk 0 on E1 and leaves E1 bound for Chunk 1!
        reg1 = dict(
            reg0,
            allocation_epoch=ep1,
            reg_epoch=ep1,
            reg_seq=2,
            write_generation=1,
        )
        p1._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg1))
        assert rid not in p1._wr.failed_epochs
        assert len(pushed) == 2
        assert pushed[1][1] == ep1
        assert pushed[1][2] == 1
        assert pushed[1][3].startswith(_CHUNK_PROGRESS_PREFIX)

        if not chunk1_armed_before_drain:
            # Case B: Chunk 1 arrives after Gen 1 already bound E1.
            p1._arm_one_chunk_request(rid, chunk1)
        p1._activate_pending_chunks()
        assert (rid, 1) in p1._chunk_plans
        assert p1._chunk_plans[(rid, 1)].registration["reg_epoch"] == ep1
        assert p1._chunk_plans[(rid, 1)].registration["write_generation"] == 1

        # Chunk 1 forward completes -> pushed on Gen 1 (tail chunk).
        p1.finish_chunked_bulk_forward()
        p1._drain_chunk_inbox()
        assert len(pushed) == 3
        assert pushed[2] == (rid, ep1, 1, rid)
        assert rid not in p1._chunk_open

    _run_multichunk(chunk1_armed_before_drain=True)
    _run_multichunk(chunk1_armed_before_drain=False)


def test_idle_evidence_probe_survives_unproven_retries_and_skips_permanent(
    monkeypatch,
):
    """107737 & 107712: Exhausting HTTP retries on unproven keeps idle-engine
    probing alive until connector metadata delivers terminated; permanent 4xx
    rejection immediately stops probing and does not spin idle engine."""
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RouterRecoveryAuthorizer,
    )

    now = [200.0]
    monkeypatch.setattr(push_scheduler_mod.time, "perf_counter", lambda: now[0])

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    _set_recovery_enabled(sched, True)
    sched._write_recovery.evidence_max_retries = 4
    sched._write_recovery.evidence_retry_backoffs = (0.1, 0.2, 0.4, 0.8)
    sched.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "enable_preoutput_recovery": True,
        "recovery_router_url": "http://127.0.0.1:16587",
    }

    calls: list[tuple[str, str]] = []
    outcomes: list[Any] = [
        TimeoutError("t1"),
        TimeoutError("t2"),
        TimeoutError("t3"),
        TimeoutError("t4"),
        {"code": "recorded"},
    ]
    auth = RouterRecoveryAuthorizer(timeout_s=0.5)

    def _fake_post(scope, failure, path, **kw):
        calls.append((failure.request_id, path))
        item = outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(auth, "_post", _fake_post)
    sched._write_recovery.authorizer = auth
    sched._write_recovery.executor = NS(submit=lambda fn: fn())

    ep1 = "1" * 32
    rid1 = "req-idle-upgrade"
    sched._write_recovery.report_scopes[rid1] = _scope()
    sched._write_recovery.report_reasons[rid1] = ("source_kv_unavailable", ep1)
    sched._write_recovery.report_evidence[(rid1, ep1)] = {0: "unproven"}

    # Exhaust all 4 HTTP retries on unproven.
    for _ in range(4):
        sched._write_recovery.maybe_report_evidence()
        now[0] += 1.0
    assert len(calls) == 4
    # Idle engine MUST still keep probing (no extra HTTP calls while unproven).
    assert (rid1, ep1) in sched._write_recovery.pending_evidence_probes()
    assert sched.has_pending_push_work() is True
    sched._write_recovery.maybe_report_evidence()
    assert len(calls) == 4

    # Deliver upgraded terminated evidence through real connector metadata path.
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_drain_evidence={(rid1, ep1, 0, "terminated")}
            )
        )
    )
    assert len(calls) == 5
    assert sched._write_recovery.evidence_reported[(rid1, "prefill")][1] == "terminated"
    assert (rid1, ep1) not in sched._write_recovery.pending_evidence_probes()
    assert sched.has_pending_push_work() is False

    # Case 2: Permanent 403 rejection on unproven immediately stops probing & HTTP.
    perm_calls: list[str] = []
    auth_perm = RouterRecoveryAuthorizer(timeout_s=0.5)

    def _perm_403(scope, failure, path, **kw):
        perm_calls.append(failure.request_id)
        raise urllib.error.HTTPError(
            "http://127.0.0.1:16587/internal/pd/recovery/failure",
            403,
            "Forbidden",
            {},
            None,
        )

    monkeypatch.setattr(auth_perm, "_post", _perm_403)
    sched._write_recovery.authorizer = auth_perm

    ep2 = "2" * 32
    rid2 = "req-perm-stop"
    sched._write_recovery.report_scopes[rid2] = _scope()
    sched._write_recovery.report_reasons[rid2] = ("source_kv_unavailable", ep2)
    sched._write_recovery.report_evidence[(rid2, ep2)] = {0: "unproven"}
    sched._write_recovery.maybe_report_evidence()
    assert perm_calls == [rid2]
    assert sched._write_recovery.evidence_permanent[(rid2, "prefill")] == ep2
    assert (rid2, ep2) not in sched._write_recovery.pending_evidence_probes()
    assert sched.has_pending_push_work() is False

    # Even if evidence later upgrades to terminated, permanent rejection does not retry.
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_drain_evidence={(rid2, ep2, 0, "terminated")}
            )
        )
    )
    assert perm_calls == [rid2]


def test_opt_nixl_proxy_base_alias_tombstone_and_fence_isolation():
    """107738: Base-ID producer_request_id matches unique aborted tombstone and
    cleans _pending_d_registrations on fence without affecting multi-candidate
    or live sibling attempts sharing the same base ID."""
    p = _make_p_worker()
    _set_recovery_enabled(p, True)
    p._recovery = recovery.RegistrationRecovery(p)
    p._recovery.limit = 2
    p._empty_producer_rank = False
    p._engine_last_active = {}
    p._remote_agents = {"eng-d0": {0: "d-agent-0"}}
    p.transfer_topo = NS(get_engine_info=lambda _eid: NS(remote_tp_size=1))
    p._effective_pp_producers_for_remote = lambda _eid, _pp: 1
    sent_notifs: list[tuple[str, bytes]] = []
    p.nixl_wrapper = NS(
        send_notif=lambda agent, notif_msg=b"": sent_notifs.append((agent, notif_msg))
    )

    # 1) Unique aborted tombstone with suffixed P ID is hit by base-ID PUSH_REG.
    p_rid1 = "cmpl-tomb-0-1111aaaa"
    d_rid1 = "cmpl-tomb-0-2222bbbb"
    base1 = "cmpl-tomb-0"
    ep1 = "a" * 32
    p._producer_peers[p_rid1] = "eng-d0"
    p._record_aborted_req_tombstone(p_rid1, notified=False, use_cancel_quorum=True)
    p._producer_peers.pop(p_rid1, None)

    reg1 = {
        "request_id": d_rid1,
        "producer_request_id": base1,
        "decode_engine_id": "eng-d0",
        "decode_host": "127.0.0.1",
        "decode_port": 5555,
        "decode_tp_size": 1,
        "decode_pp_size": 1,
        "decode_pp_split": "",
        "remote_engine_id": "eng-p0",
        "remote_host": "127.0.0.1",
        "remote_port": 5556,
        "remote_tp_size": 1,
        "remote_pp_size": 1,
        "remote_pp_split": "",
        "local_block_ids": ((10,),),
        "allocation_epoch": ep1,
        "reg_epoch": ep1,
        "reg_seq": 1,
    }
    p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg1))
    assert base1 not in p._pending_d_registrations
    assert any(b"CANCEL" in msg for _, msg in sent_notifs)

    # 2) If a live new attempt with same base ID exists, old tombstone MUST NOT kill it!
    p_rid_old = "cmpl-live-0-1111aaaa"
    p_rid_new = "cmpl-live-0-3333cccc"
    d_rid_new = "cmpl-live-0-4444dddd"
    base2 = "cmpl-live-0"
    ep2 = "b" * 32
    p._record_aborted_req_tombstone(
        p_rid_old, notified=False, use_cancel_quorum=True, decode_engine_id="eng-d0"
    )
    p._producer_peers[p_rid_new] = "eng-d0"
    p._producer_peer_index.add(p_rid_new)
    sent_notifs.clear()
    reg2 = dict(
        reg1,
        request_id=d_rid_new,
        producer_request_id=base2,
        allocation_epoch=ep2,
        reg_epoch=ep2,
        reg_seq=2,
    )
    p._handle_push_reg_notif(PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg2))
    assert base2 in p._pending_d_registrations
    assert not any(b"CANCEL" in msg for _, msg in sent_notifs)

    # 3) Multi-candidate tombstones for same base & engine -> ambiguous, do not hit.
    base3 = "cmpl-multi-0"
    p._record_aborted_req_tombstone(
        "cmpl-multi-0-aaaa1111", notified=False, decode_engine_id="eng-d0"
    )
    p._record_aborted_req_tombstone(
        "cmpl-multi-0-bbbb2222", notified=False, decode_engine_id="eng-d0"
    )
    hit, _, _ = p._consume_aborted_req_tombstone(
        base3, exact=False, decode_engine_id="eng-d0"
    )
    assert hit is False

    # 4) _wr_fence_failed_request cleans epoch-matched base pending reg, but
    # preserves a different-epoch pending reg for the same base ID!
    ep_other = "f" * 32
    p._wr.fence_failed_request(p_rid_new, ep_other)
    assert base2 in p._pending_d_registrations
    p._wr.fence_failed_request(p_rid_new, ep2)
    assert base2 not in p._pending_d_registrations


def test_tp2_unscoped_skips_gen0_barrier_and_client_abort_skips_recv_failed():
    """107739: Unscoped TP=2 Decode requests commit directly without +1 step
    recv_settled barrier; client active abort skips recv_failed and unblocks
    settled D rank immediately."""
    ep0 = "7" * 32

    def _make_d(rank: int, rid_val: str, *, has_scope: bool):
        dw = _make_d_worker()
        dw._worker_global_rank = rank
        dw.tp_rank = rank
        dw.world_size = 2
        dw.pp_world_size = 1
        _set_recovery_enabled(dw, True)
        dw._push_reg_retried_reqs = set()
        dw._session_accepts_work = lambda _eid: True
        dw._complete_d_recv_notif = lambda req, w=dw: w._recving_transfers.__setitem__(
            req, True
        )
        dw._recovery = recovery.RegistrationRecovery(dw)
        dw._recovery.limit = 2
        dw._recovery.peers["eng-p0"] = {0: True, 1: True}
        dw._recovery.write_recovery_peers["eng-p0"] = True
        dw.nixl_wrapper = NS(send_notif=lambda _agent, notif_msg=b"": None)
        dw._recving_metadata[rid_val] = NS(remote=NS(engine_id="eng-p0"))
        reg = {
            "request_id": rid_val,
            "remote_engine_id": "eng-p0",
            "remote_host": "127.0.0.1",
            "remote_port": 5555,
            "remote_tp_size": 2,
            "remote_pp_size": 1,
            "remote_dcp_size": 1,
            "remote_pp_split": "",
            "decode_tp_size": 2,
            "decode_pp_size": 1,
            "decode_dcp_size": 1,
            "decode_pp_split": "",
            "local_block_ids": ((10,),),
            "allocation_epoch": ep0,
            "reg_epoch": ep0,
            "reg_seq": 1,
        }
        dw._recovery.activate(
            rid_val, ep0, time.perf_counter() + 60.0, has_recovery_scope=has_scope
        )
        assert dw._recovery.start(reg, {rank: f"p-agent-{rank}"})
        return dw, reg

    # 1) Unscoped (old router) TP=2 D rank commits immediately without recv_settled.
    dw_unscoped, _ = _make_d(0, "req-tp2-unscoped", has_scope=False)
    dw_unscoped._recovery.consume(
        _tp2_result("req-tp2-unscoped", ep0, 0, "OK"), "p-agent-0"
    )
    assert dw_unscoped._recovery.recv_settled.empty()
    dw_unscoped._recovery.deliver_terminals()
    assert dw_unscoped._recving_transfers.get("req-tp2-unscoped") is True

    # 2) Scoped TP=2 D rank aborted by client while settled -> unblocked
    # immediately and does NOT emit recv_failed!
    dw_abort, reg_abort = _make_d(0, "req-tp2-client-abort", has_scope=True)
    dw_abort._recovery.consume(
        _tp2_result("req-tp2-client-abort", ep0, 0, "OK"), "p-agent-0"
    )
    assert not dw_abort._recovery.recv_settled.empty()
    dw_abort._recovery.mark_aborted("req-tp2-client-abort")
    cancel_reg = dict(reg_abort, cancel_active_recv=True)
    assert dw_abort._recovery.start(cancel_reg, {0: "p-agent-0"}) is True
    assert dw_abort._failed_recv_reqs.get_nowait() == "req-tp2-client-abort"
    dw_abort._recovery.finished("req-tp2-client-abort", failed=True)
    assert dw_abort._recovery.recv_failed.empty()

    # 3) Scoped TP=2 D rank aborted via mark_aborted before _start() -> no recv_failed.
    dw_pre = _make_d_worker()
    dw_pre._worker_global_rank = 1
    dw_pre.world_size = 2
    dw_pre.pp_world_size = 1
    _set_recovery_enabled(dw_pre, True)
    dw_pre._recovery = recovery.RegistrationRecovery(dw_pre)
    dw_pre._recovery.limit = 2
    dw_pre._recovery.activate(
        "req-tp2-pre-abort", ep0, time.perf_counter() + 60.0, has_recovery_scope=True
    )
    dw_pre._recovery.mark_aborted("req-tp2-pre-abort")
    dw_pre._recovery.finished("req-tp2-pre-abort", failed=True)
    assert dw_pre._recovery.recv_failed.empty()


def test_recovery_evidence_probes_round_robin_above_256_without_cursor_drain(
    monkeypatch,
):
    """107860: When >256 requests await evidence probes and the first 256 remain
    unproven, has_pending_push_work() must not advance the cursor, and
    build_connector_meta() must round-robin to reach item #257+ and complete
    its proof reporting."""
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RouterRecoveryAuthorizer,
    )

    now = [500.0]
    monkeypatch.setattr(push_scheduler_mod.time, "perf_counter", lambda: now[0])

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    _set_recovery_enabled(sched, True)
    sched.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "enable_preoutput_recovery": True,
        "recovery_router_url": "http://127.0.0.1:16587",
    }

    reported_rids: list[str] = []
    auth = RouterRecoveryAuthorizer(timeout_s=0.5)

    def _fake_post(scope, failure, path, **kw):
        reported_rids.append(failure.request_id)
        return {"code": "recorded"}

    monkeypatch.setattr(auth, "_post", _fake_post)
    sched._write_recovery.authorizer = auth
    sched._write_recovery.executor = NS(submit=lambda fn: fn())

    ep = "a" * 32
    for idx in range(257):
        rid = f"req-rr-{idx}"
        sched._write_recovery.report_scopes[rid] = _scope()
        sched._write_recovery.report_reasons[rid] = ("source_kv_unavailable", ep)
        sched._write_recovery.report_evidence[(rid, ep)] = {0: "unproven"}

    # Repeated has_pending_push_work() calls must NOT advance the cursor.
    for _ in range(5):
        assert sched.has_pending_push_work() is True
    assert sched._write_recovery.evidence_probe_cursor == 0

    # Round 1 build_connector_meta emits first 256 items and advances cursor to 256.
    empty_sched_out = NS(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={},
        finished_req_ids=set(),
    )
    meta1 = sched.build_connector_meta(empty_sched_out)
    assert len(meta1.write_recovery_evidence_probes) == 256
    assert ("req-rr-0", ep) == meta1.write_recovery_evidence_probes[0]
    assert ("req-rr-256", ep) not in meta1.write_recovery_evidence_probes
    assert sched._write_recovery.evidence_probe_cursor == 256

    # Read-only has_pending_push_work() still preserves cursor=256.
    assert sched.has_pending_push_work() is True
    assert sched._write_recovery.evidence_probe_cursor == 256

    # Round 2 build_connector_meta starts at index 256 and probes req-rr-256!
    meta2 = sched.build_connector_meta(empty_sched_out)
    assert len(meta2.write_recovery_evidence_probes) == 256
    assert meta2.write_recovery_evidence_probes[0] == ("req-rr-256", ep)

    # Worker answers probe for req-rr-256 with terminated -> reported cleanly!
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_drain_evidence={("req-rr-256", ep, 0, "terminated")}
            )
        )
    )
    assert "req-rr-256" in reported_rids
    assert sched._write_recovery.evidence_reported[("req-rr-256", "prefill")][1] == (
        "terminated"
    )


def test_recovery_report_scope_survives_4096_normal_completions(monkeypatch):
    """107968: Normal completed traffic must not FIFO-evict slow in-flight scopes."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        push_scheduler as push_scheduler_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RouterRecoveryAuthorizer,
        parse_recovery_scope,
    )

    now = [100.0]
    monkeypatch.setattr(push_scheduler_mod.time, "perf_counter", lambda: now[0])

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    _set_recovery_enabled(sched, True)
    sched.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "enable_preoutput_recovery": True,
        "recovery_router_url": "http://127.0.0.1:16587",
    }

    reported: list[tuple[str, str]] = []
    auth = RouterRecoveryAuthorizer(timeout_s=0.5)

    def _fake_post(scope, failure, path, **kw):
        evidence = kw.get("evidence")
        state = getattr(getattr(evidence, "state", None), "value", "")
        reported.append((failure.request_id, state))
        return {"code": "recorded"}

    monkeypatch.setattr(auth, "_post", _fake_post)
    sched._write_recovery.authorizer = auth
    sched._write_recovery.executor = NS(submit=lambda fn: fn())

    def _mk_scope(rid: str):
        parsed = parse_recovery_scope(
            {
                **_scope(),
                "logical_request_id": f"log-{rid}",
                "route_attempt_id": f"att-{rid}",
            },
            router_url="http://127.0.0.1:16587",
        )
        assert parsed is not None
        return parsed

    # r0 stays active in _write_recovery_scopes; r0-send finished request_finished()
    # AND build_connector_meta() (clearing _reqs_need_send into meta.reqs_to_send)
    # while its async WRITE is still in flight on the worker.
    empty_sched_out = NS(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={},
        finished_req_ids=set(),
    )
    sched._write_recovery.remember_scope("r0", _mk_scope("r0"))
    sched._write_recovery.remember_scope("r0-send", _mk_scope("r0-send"))
    sched._write_recovery.clear_request("r0-send")
    sched._store_recovery_gate.clear("r0-send")
    sched._reqs_need_send["r0-send"] = now[0] + 30.0
    sched.build_connector_meta(empty_sched_out)
    assert "r0-send" not in sched._reqs_need_send
    assert "r0-send" in sched._write_recovery.inflight_sends

    # Part A: 4096 normal requests complete through _cleanup_write_recovery_request
    # WITHOUT finished_sending (exact reproduction of #107968).
    for idx in range(1, 4097):
        rid = f"norm-{idx}"
        sched._write_recovery.remember_scope(rid, _mk_scope(rid))
        sched._write_recovery.clear_request(rid)
        sched._store_recovery_gate.clear(rid)
        if idx % 512 == 0:
            sched.update_connector_output(KVConnectorOutput())

    assert len(sched._write_recovery.report_scopes) <= 4096
    assert "r0" in sched._write_recovery.report_scopes
    assert "r0-send" in sched._write_recovery.report_scopes

    # Both slow requests fail and receive single-rank terminated proof -> both
    # get probed and reported to the simulated Router once.
    ep0 = "a" * 32
    ep1 = "b" * 32
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_failure_reasons={
                    "r0": "source_kv_unavailable",
                    "r0-send": "source_kv_unavailable",
                },
                write_failure_epochs={"r0": ep0, "r0-send": ep1},
            )
        )
    )
    probes = sched._write_recovery.pending_evidence_probes()
    assert ("r0", ep0) in probes
    assert ("r0-send", ep1) in probes

    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_drain_evidence={
                    ("r0", ep0, 0, "terminated"),
                    ("r0-send", ep1, 0, "terminated"),
                }
            )
        )
    )
    assert ("r0", "terminated") in reported
    assert ("r0-send", "terminated") in reported

    # Part B: Confirmed normal finished_sending eagerly removes normal scopes,
    # while a failed request still waiting on evidence keeps its scope.
    sched._write_recovery.remember_scope("norm-eager", _mk_scope("norm-eager"))
    sched._write_recovery.clear_request("norm-eager")
    sched._store_recovery_gate.clear("norm-eager")
    sched._reqs_need_send["norm-eager"] = now[0] + 30.0
    sched.update_connector_output(KVConnectorOutput(finished_sending={"norm-eager"}))
    assert "norm-eager" not in sched._write_recovery.report_scopes

    sched._write_recovery.remember_scope("fail-keep", _mk_scope("fail-keep"))
    sched._write_recovery.clear_request("fail-keep")
    sched._store_recovery_gate.clear("fail-keep")
    ep2 = "c" * 32
    sched.update_connector_output(
        KVConnectorOutput(
            finished_sending={"fail-keep"},
            kv_connector_worker_meta=RegistrationSafety(
                write_failure_reasons={"fail-keep": "source_kv_unavailable"},
                write_failure_epochs={"fail-keep": ep2},
            ),
        )
    )
    assert "fail-keep" in sched._write_recovery.report_scopes
    assert ("fail-keep", ep2) in sched._write_recovery.pending_evidence_probes()


def test_expired_and_finalized_recovery_reasons_pruned_without_reparsing(monkeypatch):
    """107969: Expired/finalized reasons are pruned before parse_recovery_scope
    and late callbacks cannot revive them."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorOutput

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        push_scheduler as push_scheduler_mod,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.metadata import (
        RegistrationSafety,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push.write_recovery import (
        RouterRecoveryAuthorizer,
        parse_recovery_scope,
    )

    now = [200.0]
    monkeypatch.setattr(push_scheduler_mod.time, "perf_counter", lambda: now[0])

    sched = _init_gate_scheduler(_make_push_scheduler(role="kv_producer"))
    _set_recovery_enabled(sched, True)
    sched.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "enable_preoutput_recovery": True,
        "recovery_router_url": "http://127.0.0.1:16587",
    }

    posted: list[str] = []
    auth = RouterRecoveryAuthorizer(timeout_s=0.5)

    def _fake_post(scope, failure, path, **kw):
        posted.append(failure.request_id)
        return {"code": "recorded"}

    monkeypatch.setattr(auth, "_post", _fake_post)
    sched._write_recovery.authorizer = auth
    sched._write_recovery.executor = NS(submit=lambda fn: fn())

    # Populate 4096 failed records + cleanup.
    for idx in range(4096):
        rid = f"exp-{idx}"
        ep = f"{idx:032x}"
        scope = parse_recovery_scope(
            {
                **_scope(),
                "logical_request_id": f"l-{idx}",
                "route_attempt_id": f"a-{idx}",
            },
            router_url="http://127.0.0.1:16587",
        )
        assert scope is not None
        sched._write_recovery.remember_scope(rid, scope)
        sched._write_recovery.record_failure_context(
            RegistrationSafety(
                write_failure_reasons={rid: "source_kv_unavailable"},
                write_failure_epochs={rid: ep},
            )
        )
        sched._write_recovery.clear_request(rid)
        sched._store_recovery_gate.clear(rid)

    assert len(sched._write_recovery.report_reasons) == 4096

    # Advance past evidence window and spy on parse_recovery_scope.
    now[0] += sched._write_recovery._evidence_window() + 5.0
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        write_recovery_scheduler_controller as wr_sched_mod,
    )

    parse_calls = [0]
    real_parse = wr_sched_mod.parse_recovery_scope

    def _counting_parse(*args, **kwargs):
        parse_calls[0] += 1
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(wr_sched_mod, "parse_recovery_scope", _counting_parse)
    monkeypatch.setattr(
        push_scheduler_mod, "parse_recovery_scope", _counting_parse, raising=False
    )

    # First scheduling step prunes all 4096 expired records without parsing any scope.
    sched.update_connector_output(KVConnectorOutput())
    assert len(sched._write_recovery.report_reasons) == 0
    assert len(sched._write_recovery.evidence_deadlines) == 0
    assert len(sched._write_recovery.report_evidence) == 0
    assert parse_calls[0] == 0

    empty_sched_out = NS(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={},
        finished_req_ids=set(),
    )
    for _ in range(3):
        assert sched.has_pending_push_work() is False
        sched.build_connector_meta(empty_sched_out)
        sched.update_connector_output(KVConnectorOutput())
    assert parse_calls[0] == 0

    # Late callback for expired record (both exact epoch and empty epoch) must NOT revive.
    late_ep = f"{4095:032x}"
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_failure_reasons={"exp-4095": "source_kv_unavailable"},
                write_failure_epochs={"exp-4095": late_ep},
                write_drain_evidence={("exp-4095", late_ep, 0, "terminated")},
            )
        )
    )
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_failure_reasons={"exp-4095": "source_kv_unavailable"},
            )
        )
    )
    assert len(sched._write_recovery.report_reasons) == 0
    assert len(sched._write_recovery.report_evidence) == 0
    assert parse_calls[0] == 0

    # Terminal (terminated) and permanent-rejected records are also retired immediately
    # and cannot be revived by late callbacks for the same epoch, while a newer
    # generation epoch (ep_gen1 != ep_gen0) is still accepted.
    term_rid = "req-term-retire"
    term_ep0 = "d" * 32
    term_scope = real_parse(
        {**_scope(), "logical_request_id": "l-term", "route_attempt_id": "a-term"},
        router_url="http://127.0.0.1:16587",
    )
    assert term_scope is not None
    sched._write_recovery.remember_scope(term_rid, term_scope)
    sched._write_recovery.clear_request(term_rid)
    sched._store_recovery_gate.clear(term_rid)
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_failure_reasons={term_rid: "source_kv_unavailable"},
                write_failure_epochs={term_rid: term_ep0},
                write_drain_evidence={(term_rid, term_ep0, 0, "terminated")},
            )
        )
    )
    assert term_rid in posted
    assert term_rid not in sched._write_recovery.report_reasons
    prev_parse = parse_calls[0]
    prev_posts = len(posted)

    # Late same-epoch callback is ignored.
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_failure_reasons={term_rid: "source_kv_unavailable"},
                write_failure_epochs={term_rid: term_ep0},
                write_drain_evidence={(term_rid, term_ep0, 0, "terminated")},
            )
        )
    )
    assert term_rid not in sched._write_recovery.report_reasons
    assert parse_calls[0] == prev_parse
    assert len(posted) == prev_posts

    # Distinct successor epoch (Gen 1) on the same request is NOT blocked by Gen 0.
    term_ep1 = "e" * 32
    sched._write_recovery.remember_scope(term_rid, term_scope)
    sched.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=RegistrationSafety(
                write_failure_reasons={term_rid: "source_kv_unavailable"},
                write_failure_epochs={term_rid: term_ep1},
            )
        )
    )
    assert term_rid in sched._write_recovery.report_reasons
    assert sched._write_recovery.report_reasons[term_rid][1] == term_ep1


@pytest.mark.parametrize("enable_recovery", [False, True])
def test_real_init_initializes_all_wr_controller_attrs_and_evict_paths(
    monkeypatch, enable_recovery
):
    """Real __init__ must initialize WriteRecoveryWorkerController and all evict paths."""
    from contextlib import contextmanager

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        push_worker as pw,
    )

    class _FakeBase:
        def __init__(self, vllm_config, role, kv_cache_config):
            self.engine_id = "eng-p0"
            self.vllm_config = vllm_config
            self.kv_transfer_config = vllm_config.kv_transfer_config
            self.kv_cache_config = kv_cache_config
            self.use_host_buffer = False
            self._is_hma_required = False
            self._engine_ttl = 3600.0
            self.world_size = 1
            self.tp_rank = 0
            self._sending_transfers = {}
            self._sending_transfers_lock = threading.Lock()
            self._send_failures = set()
            self._push_finished_blocks = {}
            self._pending_d_registrations = {}
            self._reqs_to_send = {}
            self._reqs_to_process = set()
            self._remote_agents = {"eng-d0": {0: "agent-d0-r0"}}
            self.consumer_notification_counts_by_req = {}
            self.expected_consumer_notifications_by_req = {}
            self.xfer_stats = NS(record_kv_expired_req=lambda: None)

        def _pop_done_transfers(self, transfers):
            return set()

        def _nixl_handshake(self, *a, notif_agents_only=False, **kw):
            return None

    class _RealInitWorker(pw.IluNixlPushConnectorWorkerMixin, _FakeBase):
        pass

    extra_cfg = {"enable_preoutput_recovery": enable_recovery}
    kv_cfg = NS(
        kv_role="kv_producer",
        kv_connector_extra_config=dict(extra_cfg),
        get_from_extra_config=lambda k, d=None: extra_cfg.get(k, d),
    )
    vllm_cfg = NS(
        parallel_config=NS(
            pipeline_parallel_size=1,
            data_parallel_index=0,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=True),
        model_config=NS(hf_config=NS(num_hidden_layers=1)),
        kv_transfer_config=kv_cfg,
    )
    kv_cache_cfg = NS(kv_cache_groups=())

    @contextmanager
    def _no_ucx(*_a, **_kw):
        yield False

    monkeypatch.setattr(pw, "ucx_progress", _no_ucx)
    monkeypatch.setattr(pw, "resolve_dsv41_layout", lambda *_a, **_kw: None)
    monkeypatch.setattr(pw, "validate_decode_pp_split", lambda *_a, **_kw: None)
    monkeypatch.setattr(pw, "get_pp_group", lambda: NS(rank_in_group=0, world_size=1))
    monkeypatch.setattr(pw, "resolve_pp_split", lambda *_a, **_kw: "1")

    w = _RealInitWorker(vllm_cfg, "kv_producer", kv_cache_cfg)
    try:
        assert isinstance(w._wr, WriteRecoveryWorkerController)
        assert w._wr.enabled is enable_recovery
        assert w._wr.alias_to_rid == {}
        assert w._chunk_draining_reqs == set()
        assert w._write_recovery_enabled is enable_recovery

        sent_cancels: list[tuple[str, str, int]] = []
        w._emit_cancel_ack_notif = (
            lambda rem_req_id, dst_eid, rkey, *_a: sent_cancels.append(
                (rem_req_id, dst_eid, rkey)
            )
        )
        w._emit_fast_err_notif = lambda *_a, **_kw: None

        # 1. Direct _evict_finished_request must not raise AttributeError.
        rid1 = "chatcmpl-realinit-1111"
        w._chunk_registrations[rid1] = {
            "request_id": rid1,
            "decode_engine_id": "eng-d0",
        }
        w._evict_finished_request(rid1)
        assert rid1 not in w._chunk_registrations

        # 2. Chunk-aborted send must evict cleanly AND notify _writer_done_sending.
        rid2 = "chatcmpl-realinit-2222"
        reg2 = {
            "request_id": rid2,
            "decode_engine_id": "eng-d0",
            "decode_host": "127.0.0.1",
            "decode_port": 6610,
            "decode_tp_size": 1,
            "decode_pp_size": 1,
            "decode_pp_split": "",
            "local_block_ids": ((1,),),
        }
        w._producer_regs[rid2] = reg2
        w._handle_aborted_send_on_writer(rid2, is_chunk_aborted=True)
        assert w._writer_done_sending.get_nowait() == (rid2, False)
        assert (rid2, "eng-d0", 0) in sent_cancels

        # 3. D-side cancel_active_recv with bound producer must evict, notify
        #    _writer_done_sending, AND emit CANCEL ACK (preventing KV isolation).
        sent_cancels.clear()
        rid3 = "chatcmpl-realinit-3333"
        reg3 = dict(reg2, request_id=rid3)
        w._producer_regs[rid3] = reg3
        w._producer_ids[("eng-d0", rid3, None)] = rid3
        cancel_reg3 = dict(reg3, notify_release_only=True, cancel_active_recv=True)
        w._handle_d_cancel_active_recv_on_writer(rid3, cancel_reg3)
        assert w._writer_done_sending.get_nowait() == (rid3, False)
        assert sent_cancels == [(rid3, "eng-d0", 0)]

        # 4. Expired source lease retirement must evict, clear
        #    _source_retirement_requested, and report done_sending.
        rid4 = "chatcmpl-realinit-4444"
        w._source_retirement_requested.add(rid4)
        w._finish_source_retirement(rid4, expired=True)
        assert rid4 not in w._source_retirement_requested
        assert w._writer_done_sending.get_nowait() == (rid4, False)

        # 5. Completed + evicted producer rank cleanly ACKs a subsequent D
        #    cancel_active_recv (legacy mode, retired key) without crashing.
        sent_cancels.clear()
        rid5 = "chatcmpl-realinit-5555"
        reg5 = dict(reg2, request_id=rid5)
        w._producer_regs[rid5] = reg5
        w._producer_ids[("eng-d0", rid5, None)] = rid5
        w._chunk_registrations[rid5] = dict(reg5)
        w._evict_finished_request(rid5)
        assert ("eng-d0", rid5, None) in w._retired_regs
        assert rid5 not in w._chunk_registrations
        cancel_reg5 = dict(reg5, notify_release_only=True, cancel_active_recv=True)
        w._handle_d_cancel_active_recv_on_writer(rid5, cancel_reg5)
        assert sent_cancels == [(rid5, "eng-d0", 0)]

        alias = "cmpl-real-init"
        canonical_rid = "cmpl-real-init-deadbeef"
        w._known_no_write_rank = lambda: True
        w._wr.done_pending_epoch[canonical_rid] = True
        w._wr.record_registration(alias, {"reg_epoch": "f" * 32, "reg_seq": 1})
        if enable_recovery:
            assert w._wr.alias_to_rid.get(alias) == canonical_rid
        else:
            assert w._wr.alias_to_rid == {}
        w._wr.clear_request(canonical_rid)
        assert w._wr.alias_to_rid == {}

    finally:
        w._recovery.shutdown()


def teardown_module(module):
    # Worker test doubles form reference cycles via bound lambdas; collect them
    # before later modules monkeypatch class-level shutdown methods.
    gc.collect()
