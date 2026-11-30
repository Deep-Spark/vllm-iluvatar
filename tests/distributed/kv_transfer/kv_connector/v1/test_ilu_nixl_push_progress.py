# SPDX-License-Identifier: Apache-2.0
import queue
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_push import (
    push_worker,
    registration,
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


@contextmanager
def idle_writer(monkeypatch, *, explicit, wrapper):
    worker = object.__new__(push_worker.IluNixlPushConnectorWorker)
    worker._explicit_ucx_progress = explicit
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
    in_idle_wait = threading.Event()
    registrations = queue.Queue()

    class IdleWake(threading.Event):
        def wait(self, timeout=None):
            in_idle_wait.set()
            return super().wait(timeout)

    worker._handle_push_reg_notif = registrations.put
    worker._push_writer_wake = IdleWake()
    worker.nixl_wrapper = wrapper
    thread = threading.Thread(target=worker._push_writer_loop, daemon=True)
    thread.start()
    try:
        yield in_idle_wait, registrations, worker._pending_completion_notifs
    finally:
        worker._push_writer_stop.set()
        worker._push_writer_wake.set()
        thread.join(timeout=2)
        assert not thread.is_alive()


def expect_remote_messages(inbox, send, *, timeout):
    in_idle_wait, registrations, completions = inbox
    registration = push_worker.PUSH_REG_NOTIF_PREFIX + b"test"
    assert in_idle_wait.wait(timeout=timeout)
    send(registration)
    assert registrations.get(timeout=timeout) == registration
    in_idle_wait.clear()
    assert in_idle_wait.wait(timeout=timeout)
    send(b"remote-completion")
    assert completions.get(timeout=timeout) == b"remote-completion"


@pytest.mark.parametrize("explicit", [False, True], ids=["background", "explicit"])
def test_idle_writer_receives_remote_notifications_without_engine_wake(
    monkeypatch, explicit
):
    remote = queue.Queue()

    def poll():
        try:
            return {"peer": [remote.get_nowait()]}
        except queue.Empty:
            return {}

    wrapper = SimpleNamespace(get_new_notifs=poll)
    with idle_writer(monkeypatch, explicit=explicit, wrapper=wrapper) as inbox:
        expect_remote_messages(inbox, remote.put, timeout=1)


@pytest.mark.parametrize(
    ("progress_thread", "num_threads"),
    [(True, 4), (False, 0)],
    ids=["background-4", "explicit-0"],
)
def test_native_nixl_idle_writer(monkeypatch, progress_thread, num_threads):
    nixl = pytest.importorskip("nixl._api")
    receiver = nixl.nixl_agent(
        str(uuid.uuid4()),
        nixl.nixl_agent_config(
            backends=["UCX"],
            enable_prog_thread=progress_thread,
            enable_listen_thread=False,
            num_threads=num_threads,
        ),
    )
    sender = nixl.nixl_agent(
        str(uuid.uuid4()),
        nixl.nixl_agent_config(
            backends=["UCX"], enable_prog_thread=True, enable_listen_thread=False
        ),
    )
    sender.add_remote_agent(receiver.get_agent_metadata())
    receiver.add_remote_agent(sender.get_agent_metadata())

    def send(notif):
        sender.send_notif(receiver.name, notif)

    with idle_writer(
        monkeypatch, explicit=not progress_thread, wrapper=receiver
    ) as inbox:
        expect_remote_messages(inbox, send, timeout=5)
    sender.remove_remote_agent(receiver.name)
    receiver.remove_remote_agent(sender.name)


def test_shutdown_keeps_native_handles_until_writer_has_stopped(monkeypatch):
    worker = object.__new__(push_worker.IluNixlPushConnectorWorker)
    worker._push_writer_stop = threading.Event()
    worker._push_writer_wake = threading.Event()
    writer = Mock()
    worker._push_writer_thread = writer
    shutdown_native = Mock()
    monkeypatch.setattr(
        push_worker.NixlPushConnectorWorker, "shutdown", shutdown_native
    )

    writer.is_alive.return_value = True
    with pytest.raises(RuntimeError, match="writer did not stop"):
        worker.shutdown()
    assert worker._push_writer_stop.is_set()
    assert worker._push_writer_wake.is_set()
    assert worker._push_writer_thread is writer
    shutdown_native.assert_not_called()

    writer.is_alive.return_value = False
    worker.shutdown()
    assert worker._push_writer_thread is None
    shutdown_native.assert_called_once_with()


@pytest.mark.parametrize("mixed_memory", [False, True])
def test_plain_kv_registration_finishes_before_writer_launch(monkeypatch, mixed_memory):
    worker = object.__new__(push_worker.IluNixlPushConnectorWorker)
    worker.pp_size = 2
    worker._is_packed_kv_cache = lambda _: False
    worker._mixed_mem_types = mixed_memory
    worker.layer_region_ids = {"attention": 0}
    worker.region_num_blocks = [20]
    worker._normalize_single_pp_split = Mock()
    worker._build_region_ids_by_group = Mock()
    worker._build_hma_transfer_regions = Mock(
        return_value=[SimpleNamespace(num_blocks=20)]
    )
    worker._compute_push_compat_hash = Mock()
    calls = Mock()
    worker._set_push_handshake_metadata = calls.publish_handshake
    worker._start_push_writer = calls.start_writer
    caches = {"attention": object()}
    monkeypatch.setattr(registration, "get_skip_layers", set)

    def register(instance, supplied_caches):
        assert instance is worker and supplied_caches == caches
        assert worker.pp_size == 1
        calls.register()

    monkeypatch.setattr(
        registration.NixlBaseConnectorWorker, "register_kv_caches", register
    )
    if mixed_memory:
        with pytest.raises(NotImplementedError, match="mixed-memory KV"):
            worker.register_kv_caches(caches)
        assert calls.mock_calls == [call.register()]
    else:
        worker.register_kv_caches(caches)
        assert calls.mock_calls == [
            call.register(),
            call.publish_handshake(),
            call.start_writer(),
        ]
    assert worker.pp_size == 2
