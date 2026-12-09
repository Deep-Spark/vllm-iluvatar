# SPDX-License-Identifier: Apache-2.0
"""Per-step scratch cache shared across KV-cache groups during metadata build.

``vllm.v1.worker.gpu.attn_utils.build_attn_metadata`` iterates over all
KV-cache groups in a step. Models with multiple KV-cache groups that share
the same sequence geometry (e.g. DeepSeek-V4.1 indexer / SWA groups) can
reuse pure-function metadata computed by the first group within the same
``build_attn_metadata`` invocation without modifying community ``vllm``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_STEP_CACHE: dict[Any, Any] | None = None


def get_attn_step_cache() -> dict[Any, Any] | None:
    """Return the active step-scoped cache dict, or None outside a step."""
    return _STEP_CACHE


@contextmanager
def attn_metadata_step_scope() -> Iterator[dict[Any, Any]]:
    """Create a fresh step-scoped cache for one ``build_attn_metadata`` call."""
    global _STEP_CACHE
    prev = _STEP_CACHE
    cache: dict[Any, Any] = {}
    _STEP_CACHE = cache
    try:
        yield cache
    finally:
        _STEP_CACHE = prev
