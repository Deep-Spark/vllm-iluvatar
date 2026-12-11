# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) BS2 decode performance helpers backed by dsv41_kernels.ivcore11.

All operators are strictly opt-in behind ``VLLM_ILU_DSV41_IVCORE11_BS2=1`` (and
gated on ``is_ivcore11()``). Routed MoE consumes unmodified upstream ``ixmm``
origin/master directly (FC1 V4, SwiGLU quant, combine v1, dispatch v2, fused AG/AR).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from vllm_iluvatar import envs
from vllm_iluvatar.ilu_util.arch import is_ivcore11


def ivcore11_bs2_enabled() -> bool:
    """Return True iff the BI-V150S BS2 fast path is explicitly enabled on ivcore11."""
    return bool(envs.VLLM_ILU_DSV41_IVCORE11_BS2) and is_ivcore11()


@lru_cache(maxsize=1)
def load_ivcore11_kernels() -> Any | None:
    """Lazily import ``dsv41_kernels.ivcore11``; returns None if unavailable."""
    if not is_ivcore11():
        return None
    try:
        import dsv41_kernels.ivcore11 as iv11

        return iv11
    except (ImportError, OSError, AttributeError, RuntimeError):
        return None
