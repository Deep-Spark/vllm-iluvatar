# SPDX-License-Identifier: Apache-2.0
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    push_worker,
)


@pytest.fixture
def progress():
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
        progress,
    )

    return progress


def config(**options):
    return SimpleNamespace(get_from_extra_config=options.get)


def test_native_progress_config_is_scoped_to_the_worker(monkeypatch, progress):
    monkeypatch.setattr(progress.base_worker, "nixl_agent_config", dict)
    monkeypatch.setattr(progress, "_installed", False)
    kwargs = {"num_threads": 4, "capture_telemetry": True}
    with (
        pytest.raises(RuntimeError, match="construction failed"),
        progress.ucx_progress(config(enable_prog_thread=False)) as explicit,
    ):
        assert explicit
        factory = progress.base_worker.nixl_agent_config
        assert factory(**kwargs) == dict(
            kwargs, num_threads=0, enable_prog_thread=False
        )
        with progress.ucx_progress(config()):
            assert factory(**kwargs) == kwargs
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(factory, **kwargs).result(timeout=2) == kwargs
        raise RuntimeError("construction failed")
    with progress.ucx_progress(config()) as explicit:
        assert not explicit
        assert factory(**kwargs) == kwargs


@pytest.mark.parametrize(
    "options",
    [
        {"enable_prog_thread": "false"},
        {"enable_prog_thread": False, "num_threads": 2},
        {"enable_prog_thread": False, "backends": ["UCX", "GDS"]},
    ],
)
def test_invalid_explicit_progress_config(options, progress):
    with pytest.raises(ValueError), progress.ucx_progress(config(**options)):
        pytest.fail("invalid configuration accepted")


def test_idle_writer_receives_remote_notification_without_engine_wake(monkeypatch):
    worker = object.__new__(push_worker.IluNixlPushConnectorWorker)
    worker._explicit_ucx_progress = True
    worker._cuda_device_id = 0
    monkeypatch.setattr(push_worker, "current_platform", Mock())
    for name in (
        "_reg_send_inbox",
        "_deferred_push_inbox",
        "_finished_blocks_inbox",
        "_evict_finished_inbox",
        "_chunk_inbox",
        "_pending_completion_notifs",
    ):
        setattr(worker, name, queue.Queue())
    worker._chunk_deferred = []
    worker._chunk_pending = {}
    worker._push_finished_blocks = {}
    worker._sending_transfers = {}
    worker._ensure_req_indices = lambda: None
    worker._drain_single_owner_inboxes = lambda: None
    worker._activate_pending_chunks = lambda: None
    worker._drain_chunk_inbox = lambda: None
    worker._push_writer_stop = threading.Event()
    worker._push_writer_wake = threading.Event()
    first_poll = threading.Event()
    remote = queue.Queue()

    def poll():
        try:
            return {"peer": [remote.get_nowait()]}
        except queue.Empty:
            first_poll.set()
            return {}

    worker.nixl_wrapper = SimpleNamespace(get_new_notifs=poll)
    thread = threading.Thread(target=worker._push_writer_loop)
    thread.start()
    try:
        assert first_poll.wait(timeout=2)
        remote.put(b"remote-completion")
        assert worker._pending_completion_notifs.get(timeout=1) == b"remote-completion"
    finally:
        worker._push_writer_stop.set()
        worker._push_writer_wake.set()
        thread.join(timeout=2)
    assert not thread.is_alive()
