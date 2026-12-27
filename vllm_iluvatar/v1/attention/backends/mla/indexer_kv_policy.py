# SPDX-License-Identifier: Apache-2.0
"""Model-declared indexer KV dtype policy registry (R1 decoupling).

Models with arch- or config-specific indexer KV dtype rules (e.g. GLM-5.3 /
``glm_moe_dsa``) register an :class:`IndexerKVDtypePolicy` describing how to
match a ``vllm_config`` and resolve its effective indexer KV dtype.

Common indexer builder and store-hashing code queries this registry instead of
hardcoding model names, model types, or architectures. Kept pure-Python and
zero-``ixformer`` so lightweight connector/metadata modules can import it
safely on NVIDIA decode nodes.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IndexerKVDtypePolicy:
    """Indexer KV dtype matching and resolution contract declared by a model."""

    name: str
    matches: Callable[[Any], bool]
    resolve: Callable[[Any], str]


_POLICIES: dict[str, IndexerKVDtypePolicy] = {}

# Pure wiring to built-in model modules that declare indexer KV dtype policies.
# Missing/removed model modules are ignored so common layers stay decoupled.
_DEFAULT_POLICY_MODULES: tuple[str, ...] = (
    "vllm_iluvatar.models.glm_moe_dsa.kv_compatibility",
)
_LOADED_DEFAULT_MODULES: set[str] = set()


def register_indexer_kv_dtype_policy(policy: IndexerKVDtypePolicy) -> None:
    """Register (or update) a model's indexer KV dtype policy by name."""
    if not policy.name:
        raise ValueError("IndexerKVDtypePolicy.name must be non-empty")
    _POLICIES[policy.name] = policy


def unregister_indexer_kv_dtype_policy(name: str) -> None:
    """Remove a registered indexer KV dtype policy by name (no-op if absent)."""
    _POLICIES.pop(name, None)


def _ensure_default_policies_loaded() -> None:
    for mod_name in _DEFAULT_POLICY_MODULES:
        if mod_name in _LOADED_DEFAULT_MODULES:
            continue
        try:
            importlib.import_module(mod_name)
        except ImportError:
            continue
        _LOADED_DEFAULT_MODULES.add(mod_name)


def registered_indexer_kv_dtype_policies() -> tuple[IndexerKVDtypePolicy, ...]:
    """Return all currently registered indexer KV dtype policies."""
    _ensure_default_policies_loaded()
    return tuple(_POLICIES.values())


def resolve_indexer_kv_dtype_policy(
    vllm_config: Any,
) -> IndexerKVDtypePolicy | None:
    """Return the indexer KV dtype policy matching ``vllm_config``, or None."""
    if vllm_config is None:
        return None
    _ensure_default_policies_loaded()
    for policy in _POLICIES.values():
        if policy.matches(vllm_config):
            return policy
    return None
