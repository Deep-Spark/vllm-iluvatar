# SPDX-License-Identifier: Apache-2.0
"""Model-layer registration entry point for logical KV capabilities."""

from __future__ import annotations


def register_builtin_logical_kv_capabilities() -> None:
    """Register built-in model logical KV capability providers."""
    from vllm_iluvatar.models.deepseek_v41.logical_kv import (
        register_logical_kv_capability,
    )

    register_logical_kv_capability()
