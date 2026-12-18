# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve NIXL PD addresses without baking localhost into the env readers.

``VLLM_ILU_NIXL_{PROXY,SERVER}_ADDR`` readers default to ``""``.
Call sites must use these helpers (``is_set`` + config fallback) so multi-machine
PD does not silently dial ``127.0.0.1`` when the env is unset.
"""

from __future__ import annotations

import os

from vllm_iluvatar import envs as ilu_envs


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


def resolve_server_addr() -> str:
    """This engine's OpenAI HTTP endpoint for the proxy, or ``""`` when unset."""
    if not ilu_envs.is_set("VLLM_ILU_NIXL_SERVER_ADDR"):
        return ""
    return (ilu_envs.VLLM_ILU_NIXL_SERVER_ADDR or "").strip()
