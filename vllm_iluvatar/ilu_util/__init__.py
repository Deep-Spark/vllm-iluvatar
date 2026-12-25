# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the Iluvatar vLLM plugin (no vllm-internal side effects)."""

from __future__ import annotations

from typing import Any

_PD_KV_ROLES = frozenset({"kv_producer", "kv_consumer", "kv_both"})


def is_pd_endpoint(vllm_config: Any) -> bool:
    """True when this engine is a PD producer, consumer, or ``kv_both`` peer.

    Matches upstream ``KVTransferConfig.is_kv_transfer_instance``: both a
    connector name and one of the three PD roles are required.
    """
    cfg = getattr(vllm_config, "kv_transfer_config", None)
    if cfg is None:
        return False
    return (
        getattr(cfg, "kv_connector", None) is not None
        and getattr(cfg, "kv_role", None) in _PD_KV_ROLES
    )
