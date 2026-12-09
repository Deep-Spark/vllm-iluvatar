# SPDX-License-Identifier: Apache-2.0
"""Unit tests for polling OffloadingConnector after execute_dummy_batch."""

from __future__ import annotations

from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

from vllm_iluvatar.v1.worker.gpu_worker import _poll_kv_connector_output_after_dummy


def _make_stub_offloading_connector(
    finished_recving: set[str] | None = None,
) -> OffloadingConnector:
    conn = object.__new__(OffloadingConnector)
    conn._connector_metadata = None
    worker_meta = OffloadingWorkerMetadata()
    if finished_recving:
        worker_meta.mark_completed(42)

    class _StubWorker:
        def get_finished(self, finished_req_ids: set[str]):
            return set(), set(finished_recving or ())

        def build_connector_worker_meta(self):
            return worker_meta if worker_meta.completed_jobs else None

    conn.connector_worker = _StubWorker()
    conn.connector_scheduler = None
    return conn


def test_poll_after_dummy_handles_standalone_offloading_connector():
    conn = _make_stub_offloading_connector(finished_recving={"req-1"})
    assert not conn.has_connector_metadata()

    runner = SimpleNamespace(kv_connector=SimpleNamespace(kv_connector=conn))
    out = _poll_kv_connector_output_after_dummy(runner)

    assert out is not None
    assert out.kv_connector_output is not None
    assert out.kv_connector_output.finished_recving == {"req-1"}
    assert out.kv_connector_output.kv_connector_worker_meta is not None
    assert out.kv_connector_output.kv_connector_worker_meta.completed_jobs == {42: 1}
    # Temporarily bound metadata must be cleared on exit.
    assert not conn.has_connector_metadata()


def test_poll_after_dummy_handles_multi_connector_with_offloading_child():
    offload = _make_stub_offloading_connector(finished_recving={"req-2"})
    multi = object.__new__(MultiConnector)
    multi._connector_metadata = None
    multi._connectors = [offload]
    multi._extra_async_saves = {}
    multi.get_kv_connector_stats = lambda: None
    multi.get_kv_connector_kv_cache_events = lambda: None
    multi.build_connector_worker_meta = lambda: offload.build_connector_worker_meta()

    runner = SimpleNamespace(kv_connector=SimpleNamespace(kv_connector=multi))
    out = _poll_kv_connector_output_after_dummy(runner)

    assert out is not None
    assert out.kv_connector_output is not None
    assert out.kv_connector_output.finished_recving == {"req-2"}
    assert not offload.has_connector_metadata()
