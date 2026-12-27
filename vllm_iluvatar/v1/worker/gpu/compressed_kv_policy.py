# SPDX-License-Identifier: Apache-2.0
"""Model-declared compressed main-KV policy registry (R1 decoupling).

Models that opt into signed grouped compressed main-KV (e.g. DeepSeek-V4.1
pool-mirroring scales, GLM-5.3-Flash compact hybrid scales, or future models)
register their own :class:`CompressedKVPolicy` describing:
  * how to match a ``vllm_config``,
  * format environment variable priority (preserving legacy model-scoped envs),
  * whether physical scale storage uses compact per-layer planes,
  * model-specific worker admission checks and mapper memory credit.

Common worker, memory-budgeting, and connector code consumes the resolved
policy instead of importing sibling model packages or branching on model types.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vllm_iluvatar import envs


@dataclass(frozen=True)
class CompressedKVPolicy:
    """Capability and layout contract declared by one compressed-KV model."""

    name: str
    matches: Callable[[Any], bool]
    raw_format_name: Callable[[Any], str]
    resolve_format: Callable[[Any], Any] | None = None
    compact_scales: bool = False
    validate_worker: Callable[[Any], None] | None = None
    retained_mapper_bytes: Callable[[Any], int] | None = None


_POLICIES: dict[str, CompressedKVPolicy] = {}

# Pure wiring to built-in model packages that declare compressed-KV policies.
# Missing/removed model packages are ignored so common layers stay decoupled.
_DEFAULT_POLICY_MODULES: tuple[str, ...] = (
    "vllm_iluvatar.models.deepseek_v41.compressed_kv",
    "vllm_iluvatar.models.glm5next.compressed_kv",
)
_LOADED_DEFAULT_MODULES: set[str] = set()


def raw_generic_compressed_kv_format_name() -> str:
    """Resolve only the model-agnostic ``VLLM_ILU_COMPRESSED_KV_FORMAT`` switch."""
    generic = (
        str(getattr(envs, "VLLM_ILU_COMPRESSED_KV_FORMAT", "") or "").strip().lower()
    )
    return generic or "none"


def register_compressed_kv_policy(policy: CompressedKVPolicy) -> None:
    """Register (or update) a model's compressed main-KV policy by name."""
    if not policy.name:
        raise ValueError("CompressedKVPolicy.name must be non-empty")
    _POLICIES[policy.name] = policy


def unregister_compressed_kv_policy(name: str) -> None:
    """Remove a registered compressed-KV policy by name (no-op if absent)."""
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


def registered_compressed_kv_policies() -> tuple[CompressedKVPolicy, ...]:
    """Return all currently registered compressed-KV policies."""
    _ensure_default_policies_loaded()
    return tuple(_POLICIES.values())


def resolve_compressed_kv_policy(vllm_config: Any) -> CompressedKVPolicy | None:
    """Return the compressed-KV policy matching ``vllm_config``, or None."""
    if vllm_config is None:
        return None
    _ensure_default_policies_loaded()
    for policy in _POLICIES.values():
        if policy.matches(vllm_config):
            return policy
    return None


def has_model_identity(vllm_config: Any) -> bool:
    """Return True when ``vllm_config`` carries a model architecture or model_type."""
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    if getattr(model_config, "architectures", None) or getattr(
        model_config, "architecture", None
    ):
        return True
    for attr in ("hf_text_config", "hf_config"):
        hf = getattr(model_config, attr, None)
        if hf is None:
            continue
        inner = getattr(hf, "text_config", hf)
        if getattr(hf, "model_type", None) or getattr(inner, "model_type", None):
            return True
        if getattr(hf, "architectures", None) or getattr(inner, "architectures", None):
            return True
    return False


def resolve_raw_compressed_kv_format_name(vllm_config: Any) -> str:
    """Resolve raw format string via the matched model policy (or generic env)."""
    policy = resolve_compressed_kv_policy(vllm_config)
    if policy is not None:
        return policy.raw_format_name(vllm_config)
    return raw_generic_compressed_kv_format_name()


def resolve_compressed_kv_format(vllm_config: Any):
    """Resolve the active QuantizedKVFormat object for ``vllm_config``, or None."""
    policy = resolve_compressed_kv_policy(vllm_config)
    if policy is not None:
        if policy.resolve_format is not None:
            return policy.resolve_format(vllm_config)
        value = policy.raw_format_name(vllm_config)
    else:
        value = raw_generic_compressed_kv_format_name()
    if value == "none":
        return None
    from ixformer.inference.functions.models.deepseek_v41.kv.common.quantized_kv_format import (
        resolve_quant_format,
    )

    return resolve_quant_format(value)


def uses_compact_compressed_kv_for_config(vllm_config: Any) -> bool:
    """Return True iff the matched model policy requests compact scale planes."""
    policy = resolve_compressed_kv_policy(vllm_config)
    return bool(policy is not None and policy.compact_scales)
