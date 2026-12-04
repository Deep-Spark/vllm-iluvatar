# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve NIXL PD addresses without baking localhost into the env readers.

``VLLM_ILU_NIXL_{PROXY,SERVER,SCHEDULER}_ADDR`` readers default to ``""``.
Call sites must use these helpers (``is_set`` + config fallback) so multi-machine
PD does not silently dial ``127.0.0.1`` when the env is unset. Matches push
(``proxy_registration``) and opt_nixl.
"""

from __future__ import annotations

import os

from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs

logger = init_logger("vllm." + __name__)

# Same-host scheduler↔worker ZMQ only. Not a PD peer address.
_DEFAULT_SCHEDULER_ADDR = "tcp://127.0.0.1:19001"


def resolve_proxy_addr() -> str:
    """Proxy control-plane address, or ``""`` when unused.

    Prefer ``VLLM_ILU_NIXL_PROXY_ADDR`` when set and non-blank; else
    ``IXLLM_ADDR_PD``. Blank ``PROXY_ADDR`` (``export …=``) is treated as
    unset so scripts still pick up ``IXLLM_ADDR_PD``.
    """
    if ilu_envs.is_set("VLLM_ILU_NIXL_PROXY_ADDR"):
        raw = (ilu_envs.VLLM_ILU_NIXL_PROXY_ADDR or "").strip()
        if raw:
            return raw
    return (os.environ.get("IXLLM_ADDR_PD") or "").strip()


def proxy_zmq_path() -> str | None:
    """``tcp://host:port`` for ZMQ to the proxy, or ``None`` when unused."""
    raw = resolve_proxy_addr()
    if not raw:
        return None
    return raw if "://" in raw else f"tcp://{raw}"


def resolve_server_addr() -> str:
    """This engine's OpenAI HTTP endpoint for the proxy, or ``""`` when unset."""
    if not ilu_envs.is_set("VLLM_ILU_NIXL_SERVER_ADDR"):
        return ""
    return (ilu_envs.VLLM_ILU_NIXL_SERVER_ADDR or "").strip()


def resolve_scheduler_addr() -> str:
    """Scheduler↔worker ZMQ path (local control plane).

    Unset env falls back to localhost — that hop is always same-host, unlike
    PROXY/SERVER which are PD fabric addresses.
    """
    if ilu_envs.is_set("VLLM_ILU_NIXL_SCHEDULER_ADDR"):
        raw = (ilu_envs.VLLM_ILU_NIXL_SCHEDULER_ADDR or "").strip()
        if raw:
            return raw if "://" in raw else f"tcp://{raw}"
    return _DEFAULT_SCHEDULER_ADDR


def require_proxy_zmq_path(*, connector: str = "opt_nixl") -> str:
    """Return proxy ZMQ path or raise at startup (do not wait for first PD req)."""
    path = proxy_zmq_path()
    if not path:
        raise ValueError(
            "VLLM_ILU_NIXL_PROXY_ADDR / IXLLM_ADDR_PD unset; "
            f"required before starting {connector} PD "
            "(previous built-in lab default was removed)"
        )
    return path


def warn_if_server_addr_missing(*, connector: str = "opt_nixl") -> None:
    """Warn once when SERVER_ADDR is unset (call from scheduler only)."""
    if resolve_server_addr():
        return
    logger.warning_once(
        "VLLM_ILU_NIXL_SERVER_ADDR unset: the proxy cannot reach this engine "
        "over HTTP, so requests will not be routed here (%s)",
        connector,
    )
