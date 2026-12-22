# SPDX-License-Identifier: Apache-2.0
"""Optional predicates that model implementations may register for quantization."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_GROUPED_INT8_EXCLUSION: Callable[[Any], bool] | None = None


def register_grouped_int8_exclusion(predicate: Callable[[Any], bool]) -> None:
    """Register a predicate that keeps grouped ``wo_a`` on its FP8 method."""
    global _GROUPED_INT8_EXCLUSION
    _GROUPED_INT8_EXCLUSION = predicate


def grouped_int8_excluded(vllm_config: Any) -> bool:
    if _GROUPED_INT8_EXCLUSION is None or vllm_config is None:
        return False
    return bool(_GROUPED_INT8_EXCLUSION(vllm_config))
