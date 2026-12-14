# SPDX-License-Identifier: Apache-2.0
"""Configure progress and notification wakeup for an Ilu push worker."""

import os
import select
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import copy
from functools import wraps
from threading import Lock

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker
from vllm.logger import init_logger

from ..ilu_nixl_common.device_mapping import resolve_rank_nixl_devices

logger = init_logger(__name__)

_background_progress: ContextVar[bool | None] = ContextVar(
    "ilu_push_background_progress", default=None
)
_writer_wake: ContextVar["PushWriterWake | None"] = ContextVar(
    "ilu_push_writer_wake", default=None
)
_install_lock = Lock()
_installed = False


class PushWriterWake:
    """Wait on the local eventfd and any UCX worker fd registered by NIXL."""

    def __init__(self):
        self._epoll = None
        self._event_fd = None
        self._lock = Lock()

    @property
    def enabled(self) -> bool:
        return self._epoll is not None

    def open(self) -> dict[str, str]:
        epoll = select.epoll()
        event_fd = None
        try:
            event_fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
            epoll.register(event_fd, select.EPOLLIN)
        except BaseException:
            if event_fd is not None:
                os.close(event_fd)
            epoll.close()
            raise
        self._epoll = epoll
        self._event_fd = event_fd
        return {
            "notification_event_fd": str(event_fd),
            "notification_epoll_fd": str(epoll.fileno()),
        }

    def set(self) -> None:
        with self._lock:
            if self._event_fd is not None:
                # A saturated eventfd is already readable.
                with suppress(BlockingIOError):
                    os.eventfd_write(self._event_fd, 1)

    def clear(self) -> None:
        with suppress(BlockingIOError):
            os.eventfd_read(self._event_fd)

    def wait(self, timeout: float | None = None) -> bool:
        return bool(self._epoll.poll(-1 if timeout is None else timeout, 1))

    def close(self) -> None:
        with self._lock:
            if self._event_fd is not None:
                os.close(self._event_fd)
                self._event_fd = None
                self._epoll.close()
                self._epoll = None


def _scoped_config(factory):
    @wraps(factory)
    def config(*args, **kwargs):
        background = _background_progress.get()
        if background is False:
            kwargs.update(enable_prog_thread=False, num_threads=0)
        agent_config = factory(*args, **kwargs)
        if background is not None:
            logger.info(
                "NIXL push agent config: enable_prog_thread=%s num_threads=%s",
                getattr(agent_config, "enable_pthread", None),
                getattr(agent_config, "num_threads", None),
            )
        return agent_config

    return config


def _scoped_agent(factory):
    @wraps(factory)
    def create(agent_name, config):
        in_scope = _background_progress.get() is not None
        wake = _writer_wake.get()
        if not in_scope and wake is None:
            return factory(agent_name, config)

        backends = getattr(config, "backends", None)
        has_ucx = backends is not None and "UCX" in backends
        device_list = resolve_rank_nixl_devices() if (in_scope and has_ucx) else None
        use_wake = (
            wake is not None
            and backends == ["UCX"]
            and not getattr(config, "enable_listen", False)
            and hasattr(os, "eventfd")
        )
        if not use_wake and device_list is None:
            return factory(agent_name, config)

        deferred_config = copy(config)
        deferred_config.backends = [b for b in backends if b != "UCX"]
        agent = factory(agent_name, deferred_config)
        num_threads = getattr(config, "num_threads", 0)
        options = {"num_threads": str(num_threads)} if num_threads else {}
        if device_list is not None:
            options["device_list"] = device_list
        if "UCX" not in agent.get_plugin_list():
            logger.warning("Skipping backend registration because UCX is unavailable")
            return agent
        wake_opened = False
        if use_wake and "notification_event_fd" in agent.get_plugin_params("UCX"):
            options.update(wake.open())
            wake_opened = True
        try:
            agent.create_backend("UCX", options)
        except BaseException:
            if wake_opened:
                wake.close()
            raise
        return agent

    return create


def _install_dispatcher():
    # Upstream constructs the agent inline. Install one dispatcher and restrict
    # its override to this constructor, including when other engines start in
    # parallel. Swapping the factory back on exit would race other constructors.
    global _installed
    with _install_lock:
        if not _installed:
            base_worker.nixl_agent_config = _scoped_config(
                base_worker.nixl_agent_config
            )
            if base_worker.NixlWrapper is not None:
                base_worker.NixlWrapper = _scoped_agent(base_worker.NixlWrapper)
            _installed = True


@contextmanager
def ucx_progress(kv_config, wake: PushWriterWake | None = None):
    background = True
    if kv_config is not None:
        get = kv_config.get_from_extra_config
        background = get("enable_prog_thread", True)
        if not isinstance(background, bool):
            raise ValueError("enable_prog_thread must be a boolean")
        if not background and (
            get("backends", ["UCX"]) != ["UCX"] or get("num_threads", 0) != 0
        ):
            raise ValueError(
                "Explicit push progress requires only UCX and num_threads=0"
            )
    if base_worker.nixl_agent_config is not None:
        _install_dispatcher()
    elif not background:
        raise RuntimeError("Explicit push progress requires NIXL agent config")
    token = _background_progress.set(background)
    wake_token = _writer_wake.set(wake)
    try:
        yield not background
    finally:
        _writer_wake.reset(wake_token)
        _background_progress.reset(token)
