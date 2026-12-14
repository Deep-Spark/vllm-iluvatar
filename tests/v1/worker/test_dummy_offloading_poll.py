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

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.connector import (
    IluMooncakeStoreConnector,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.layout import (
    MooncakeStoreConnectorMetadata,
)
from vllm_iluvatar.v1.worker.gpu_worker import (
    _model_output_has_kv_events,
    _poll_kv_connector_output_after_dummy,
)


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


def _make_stub_ilu_mooncake_connector(
    finished_sending: set[str] | None = None,
) -> IluMooncakeStoreConnector:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorTransferResults,
    )

    conn = object.__new__(IluMooncakeStoreConnector)
    conn._connector_metadata = None

    class _StubWorker:
        enable_kv_events = False
        kv_send_thread = None

        def get_transfer_results(
            self, finished_req_ids: set[str], metadata: MooncakeStoreConnectorMetadata
        ):
            assert isinstance(metadata, MooncakeStoreConnectorMetadata)
            assert metadata.preempted_req_ids == set()
            return KVConnectorTransferResults(
                finished_sending=set(finished_sending or ()),
                finished_recving=set(),
            )

        def get_block_ids_with_load_errors(self):
            return set()

        def get_kv_connector_stats(self):
            return None

        def build_connector_worker_meta(self):
            return None

        def close(self):
            return None

    conn.connector_worker = _StubWorker()
    conn.connector_scheduler = None
    return conn


def test_poll_after_dummy_handles_ilu_mooncake_standalone_and_multi():
    mc = _make_stub_ilu_mooncake_connector(finished_sending={"req-mc-1"})
    assert not mc.has_connector_metadata()

    runner = SimpleNamespace(kv_connector=SimpleNamespace(kv_connector=mc))
    out = _poll_kv_connector_output_after_dummy(runner)
    assert out is not None
    assert out.kv_connector_output is not None
    assert out.kv_connector_output.finished_sending == {"req-mc-1"}
    assert not mc.has_connector_metadata()

    mc2 = _make_stub_ilu_mooncake_connector(finished_sending={"req-mc-2"})
    multi = object.__new__(MultiConnector)
    multi._connector_metadata = None
    multi._connectors = [mc2]
    multi._extra_async_saves = {}
    multi.get_kv_connector_stats = lambda: None
    multi.get_kv_connector_kv_cache_events = lambda: None
    multi.build_connector_worker_meta = lambda: None

    runner_multi = SimpleNamespace(kv_connector=SimpleNamespace(kv_connector=multi))
    out_multi = _poll_kv_connector_output_after_dummy(runner_multi)
    assert out_multi is not None
    assert out_multi.kv_connector_output is not None
    assert out_multi.kv_connector_output.finished_sending == {"req-mc-2"}
    assert not mc2.has_connector_metadata()


def test_model_output_has_kv_events_detects_worker_meta_only():
    worker_meta = OffloadingWorkerMetadata()
    worker_meta.mark_completed(7)
    out = SimpleNamespace(
        kv_connector_output=SimpleNamespace(
            finished_recving=None,
            finished_sending=None,
            failed_recving=None,
            kv_connector_worker_meta=worker_meta,
        )
    )
    assert _model_output_has_kv_events(out) is True
