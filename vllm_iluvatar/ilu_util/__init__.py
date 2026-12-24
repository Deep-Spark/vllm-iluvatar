# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the Iluvatar vLLM plugin (no vllm-internal side effects)."""

from __future__ import annotations

from typing import Any

_PD_KV_ROLES = frozenset({"kv_producer", "kv_consumer", "kv_both"})


def is_pd_endpoint(vllm_config: Any) -> bool:
    """True when this engine is a PD producer, consumer, or ``kv_both`` peer.

    ``kv_transfer_config is not None`` is not enough: a connector without one
    of the three roles is not a PD tap/MLA contract endpoint.
    """
    cfg = getattr(vllm_config, "kv_transfer_config", None)
    if cfg is None:
        return False
    return getattr(cfg, "kv_role", None) in _PD_KV_ROLES
