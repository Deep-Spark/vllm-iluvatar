# SPDX-License-Identifier: Apache-2.0
"""ivcore11 Engram: parent implementation + producer-aware decode linear.

The full Engram stack lives in ``models.deepseek_v41.engram``. This module
only overrides the decode-linear switch (env flag on the default tree;
``is_producer`` here) and re-exports the symbols ivcore11 model / PD code
imports.
"""

from __future__ import annotations

from vllm.config import get_current_vllm_config

from vllm_iluvatar.models.deepseek_v41.engram import (  # noqa: F401
    EngramLayout,
    NgramHashState,
    _window_metadata,
    build_compressed_token_map,
    compute_hash_multipliers,
    prepare_prefix_engram,
)
from vllm_iluvatar.models.deepseek_v41.engram import (
    IluEngram as _BaseIluEngram,
)

from .config import is_producer


class IluEngram(_BaseIluEngram):
    """Same as parent; decode linear follows producer/consumer role."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.use_decode_linear = not is_producer(get_current_vllm_config())
