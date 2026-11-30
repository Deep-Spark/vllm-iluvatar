# SPDX-License-Identifier: Apache-2.0
"""Select explicit UCX progress for an Ilu push worker during agent creation."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker
from vllm.logger import init_logger

logger = init_logger(__name__)

_background_progress: ContextVar[bool | None] = ContextVar(
    "ilu_push_background_progress", default=None
)
_install_lock = Lock()
_installed = False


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
            _installed = True


@contextmanager
def ucx_progress(kv_config):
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
    try:
        yield not background
    finally:
        _background_progress.reset(token)
