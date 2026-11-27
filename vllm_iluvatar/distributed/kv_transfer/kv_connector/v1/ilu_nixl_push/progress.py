# SPDX-License-Identifier: Apache-2.0
"""Select explicit UCX progress for an Ilu push worker during agent creation."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

_explicit_progress = ContextVar("ilu_push_explicit_progress", default=False)
_install_lock = Lock()
_installed = False


def _scoped_config(factory):
    @wraps(factory)
    def config(*args, **kwargs):
        if _explicit_progress.get():
            kwargs.update(enable_prog_thread=False, num_threads=0)
        return factory(*args, **kwargs)

    return config


def _install_dispatcher():
    # Upstream constructs the agent inline. Install one dispatcher and restrict
    # its override to this constructor, including when other engines start in
    # parallel. Swapping the factory back on exit would race other constructors.
    global _installed
    with _install_lock:
        if not _installed:
            if base_worker.nixl_agent_config is None:
                raise RuntimeError("Explicit push progress requires NIXL agent config")
            base_worker.nixl_agent_config = _scoped_config(
                base_worker.nixl_agent_config
            )
            _installed = True


@contextmanager
def ucx_progress(kv_config):
    background = True
    if kv_config is not None:
        get = kv_config.get_from_extra_config
        background = get("enable_prog_thread", True)
        if not isinstance(background, bool):
            raise ValueError("enable_prog_thread must be a boolean")
        if not background:
            if get("backends", ["UCX"]) != ["UCX"] or get("num_threads", 0) != 0:
                raise ValueError(
                    "Explicit push progress requires only UCX and num_threads=0"
                )
            _install_dispatcher()
    token = _explicit_progress.set(not background)
    try:
        yield not background
    finally:
        _explicit_progress.reset(token)
