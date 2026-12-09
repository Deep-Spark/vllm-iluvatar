# SPDX-License-Identifier: Apache-2.0
"""CPU tests for scheduler-side KV load failure recovery."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_iluvatar.ilu_patch.general_patches import (
    patch_kv_load_failure_recovery as patch,
)
from vllm_iluvatar.ilu_patch.general_patches.patch_kv_load_failure_recovery import (
    _NEW_XFER,
    _OLD_XFER,
)


def test_connector_update_runs_before_failed_receive_handling():
    seen: list[str] = []

    class Connector:
        def update_connector_output(self, connector_output):
            seen.append("connector")
            connector_output.failed_recving.add("req-1")

    class Scheduler:
        connector = Connector()

        def update_from_output(self, scheduler_output, model_runner_output):
            seen.append("handle")
            failed = model_runner_output.kv_connector_output.failed_recving
            assert "req-1" in failed
            return "ok"

    wrapped = patch.make_scheduler_update_from_output(Scheduler.update_from_output)
    output = SimpleNamespace(
        kv_connector_output=SimpleNamespace(failed_recving=set())
    )
    assert wrapped(Scheduler(), None, output) == "ok"
    assert seen == ["connector", "handle"]


def test_connector_update_skipped_without_output():
    seen: list[str] = []

    class Scheduler:
        connector = SimpleNamespace(
            update_connector_output=lambda _output: seen.append("connector")
        )

        def update_from_output(self, scheduler_output, model_runner_output):
            seen.append("handle")

    wrapped = patch.make_scheduler_update_from_output(Scheduler.update_from_output)
    wrapped(Scheduler(), None, SimpleNamespace(kv_connector_output=None))
    assert seen == ["handle"]


def test_patch_kv_xfer_finished_source_drops_late_call():
    source = (
        "def _update_from_kv_xfer_finished(self, kv_connector_output):\n"
        + _OLD_XFER
        + "    for req_id in kv_connector_output.finished_recving or ():\n"
        + "        return req_id\n"
    )
    patched = patch.patch_kv_xfer_finished_source(source)
    assert "self.connector.update_connector_output" not in patched
    assert _NEW_XFER in patched
    assert "finished_recving" in patched
    assert patch.patch_kv_xfer_finished_source(patched) == patched


def test_patch_kv_xfer_finished_source_rejects_drift():
    with pytest.raises(RuntimeError, match="re-sync"):
        patch.patch_kv_xfer_finished_source("def _update_from_kv_xfer_finished(self):\n    return\n")


def test_fully_failed_async_prefills_release_their_block_reservations():
    import torch

    from vllm import SamplingParams
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.request import Request, RequestStatus

    patch._apply()
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16)
    config = KVCacheConfig(32, [], [KVCacheGroupSpec(["layer"], spec)])
    manager = KVCacheManager(config, max_model_len=1024, scheduler_block_size=16,
                             hash_block_size=16, enable_caching=False)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler.num_spec_tokens = scheduler.prefix_replay_tokens = 0
    scheduler.max_model_len = 1024
    scheduler.recompute_kv_load_failures = True
    scheduler.connector = object()
    scheduler._inflight_prefills = set()
    scheduler.failed_recving_kv_req_ids = set()
    scheduler.requests = {
        rid: Request(rid, list(range(320)), SamplingParams(max_tokens=8), None)
        for rid in ("a", "b")
    }
    scheduler.finished_recving_kv_req_ids = set(scheduler.requests)
    initial_free = manager.block_pool.get_num_free_blocks()
    for request in scheduler.requests.values():
        assert manager.allocate_slots(request, 0, num_external_computed_tokens=64,
                                      delay_cache_blocks=True) is not None
        request.num_computed_tokens = 64
        request.num_preemptions = 1
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler._inflight_prefills.add(request)

    assert manager.block_pool.get_num_free_blocks() == initial_free - 8
    scheduler._handle_failed_recving(set(scheduler.requests))
    for request in scheduler.requests.values():
        assert scheduler._try_promote_blocked_waiting_request(request)
        assert request.status == RequestStatus.PREEMPTED
    assert manager.block_pool.get_num_free_blocks() == initial_free
    reserved = scheduler._inflight_prefill_reserved_blocks()
    assert manager.allocate_slots(scheduler.requests["a"], 0, num_external_computed_tokens=64,
                                  delay_cache_blocks=True, reserved_blocks=reserved) is not None
    assert reserved == 0


@pytest.mark.parametrize("failed,computed", [(False, 64), (False, 0), (True, 32)])
def test_retained_remote_prefill_keeps_its_reservation(failed, computed):
    from unittest.mock import Mock

    from vllm import SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request, RequestStatus

    patch._apply()
    request = Request("held", list(range(192)), SamplingParams(max_tokens=8), None)
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    request.num_computed_tokens = computed
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.connector = object()
    scheduler.kv_cache_manager = Mock()
    scheduler.prefix_replay_tokens = 0
    scheduler.needs_kv_cache_zeroing = False
    scheduler._inflight_prefills = {request}
    scheduler.finished_recving_kv_req_ids = {request.request_id}
    scheduler.failed_recving_kv_req_ids = {request.request_id} if failed else set()
    assert scheduler._try_promote_blocked_waiting_request(request)
    assert scheduler._inflight_prefills == {request}
    scheduler.kv_cache_manager.free.assert_not_called()
