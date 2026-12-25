# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic logical KV layout capability protocol and registry.

Common KV connectors (Mooncake Store and NIXL Push) query this registry instead
of inspecting ``hf.model_type`` or model-specific layer-sharing rules directly.
Models that support logical KV layouts register their own providers from
``vllm_iluvatar.models``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LogicalKvCapability:
    """Logical KV layout, compression, and PP split contract declared by a model."""

    model_family: str
    layout: Any
    supports_logical_store: bool = True
    has_valid_compression_shape: bool = True
    validate_decode_pp_split_fn: Callable[[Any, str | None], None] | None = None

    def validate_decode_pp_split(
        self,
        vllm_config: Any,
        pp_split: str | None = None,
    ) -> None:
        if self.validate_decode_pp_split_fn is not None:
            self.validate_decode_pp_split_fn(vllm_config, pp_split)


LogicalKvCapabilityProvider = Callable[[Any], LogicalKvCapability | None]

_PROVIDERS: dict[str, LogicalKvCapabilityProvider] = {}
_BUILTINS_LOCK = threading.RLock()
_BUILTINS_LOADED: bool = False
_BUILTINS_LOADING: bool = False


def register_logical_kv_capability_provider(
    name: str,
    provider: LogicalKvCapabilityProvider,
) -> None:
    """Register or replace a model-side logical KV capability provider."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("capability provider name must be a non-empty string")
    with _BUILTINS_LOCK:
        _ensure_builtin_providers()
        _PROVIDERS[name] = provider


def unregister_logical_kv_capability_provider(name: str) -> None:
    """Remove a registered logical KV capability provider if present."""
    with _BUILTINS_LOCK:
        _ensure_builtin_providers()
        _PROVIDERS.pop(name, None)


def _ensure_builtin_providers() -> None:
    global _BUILTINS_LOADED, _BUILTINS_LOADING
    if _BUILTINS_LOADED or _BUILTINS_LOADING:
        return
    with _BUILTINS_LOCK:
        if _BUILTINS_LOADED or _BUILTINS_LOADING:
            return
        _BUILTINS_LOADING = True
        try:
            from vllm_iluvatar.models.logical_kv import (
                register_builtin_logical_kv_capabilities,
            )

            register_builtin_logical_kv_capabilities()
            _BUILTINS_LOADED = True
        finally:
            _BUILTINS_LOADING = False


def resolve_logical_kv_capability(vllm_config: Any) -> LogicalKvCapability | None:
    """Resolve model-declared logical KV capability shared by Store and Push."""
    with _BUILTINS_LOCK:
        _ensure_builtin_providers()
        providers = tuple(_PROVIDERS.values())
    for provider in providers:
        capability = provider(vllm_config)
        if capability is not None:
            return capability
    return None
