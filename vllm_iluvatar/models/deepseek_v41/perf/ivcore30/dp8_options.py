# SPDX-License-Identifier: Apache-2.0
"""Read DeepSeek-V4.1 DP8 prefill options under the model performance switch.

``DP8_*`` and ``P1_*`` options select archived TG300 prefill behavior. They
take effect only when ``VLLM_ILU_DSV41_PERF`` is enabled. Otherwise every read
returns the caller's default, so the original model path stays in use.
"""

from __future__ import annotations

import os
from typing import Any


def dp8_perf_enabled() -> bool:
    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.ilu_util import arch

    return arch.is_ivcore30() and bool(ilu_envs.VLLM_ILU_DSV41_PERF)


def dp8_getenv(name: str, default: Any = None) -> Any:
    """Return ``os.environ.get(name, default)`` when the performance switch is on."""
    if not dp8_perf_enabled():
        return default
    return os.environ.get(name, default)


def dp8_option_set(name: str) -> bool:
    """Return whether ``name`` is present while the performance switch is on."""
    return dp8_perf_enabled() and name in os.environ


def dp8_option_value(name: str) -> str:
    """Return ``os.environ[name]`` when the performance switch is on."""
    if not dp8_perf_enabled():
        raise KeyError(name)
    return os.environ[name]
