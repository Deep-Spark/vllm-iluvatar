# SPDX-License-Identifier: Apache-2.0
"""Model-declared FP8 DS-MLA wire dialect registry (R1 decoupling).

Models that support heterogeneous ``fp8_ds_mla`` PD wire staging declare their
wire dialect either by registering an :class:`FP8WireDialectPolicy` or by
exposing ``fp8_wire_dialect`` on their HF config.

Common wire-layout planning queries this registry instead of hardcoding model
type whitelists, while remaining fail-closed for undeclared models and pure-
Python / zero-``ixformer`` so NVIDIA decode nodes can import it cleanly.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

WIRE_DIALECT_DSV4_584 = "dsv4_584"
WIRE_DIALECT_DSV41_584 = "dsv41_584"
WIRE_DIALECT_DS_MLA_656 = "ds_mla_656"

VALID_FP8_WIRE_DIALECTS = frozenset(
    {
        WIRE_DIALECT_DSV4_584,
        WIRE_DIALECT_DSV41_584,
        WIRE_DIALECT_DS_MLA_656,
    }
)


@dataclass(frozen=True)
class FP8WireDialectPolicy:
    """FP8 wire dialect matching contract declared by one model family."""

    name: str
    matches: Callable[[Any], bool]
    dialect: str


_POLICIES: dict[str, FP8WireDialectPolicy] = {}

# Pure wiring to built-in model packages that declare FP8 wire dialects.
# Order ensures DeepSeek-V4.1 precedes DeepSeek-V4; missing/removed model
# modules are ignored so common connector layers stay decoupled and
# zero-ixformer on NVIDIA decode nodes.
_DEFAULT_POLICY_MODULES: tuple[str, ...] = (
    "vllm_iluvatar.models.deepseek_v41.compressed_kv",
    "vllm_iluvatar.models.deepseek_v4",
    "vllm_iluvatar.models.deepseek_v32",
    "vllm_iluvatar.models.glm_moe_dsa.kv_compatibility",
)
_LOADED_DEFAULT_MODULES: set[str] = set()


def _hf_text_config(vllm_config: Any) -> Any:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    hf = getattr(model_config, "hf_text_config", None)
    if hf is None:
        hf = getattr(model_config, "hf_config", None)
    return getattr(hf, "text_config", hf)


def extract_wire_model_type(vllm_config: Any) -> str | None:
    """Return raw non-empty ``model_type`` string from ``vllm_config``, or None."""
    hf_text = _hf_text_config(vllm_config)
    raw = getattr(hf_text, "model_type", None)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def declared_fp8_wire_dialect(vllm_config: Any) -> str | None:
    """Return ``fp8_wire_dialect`` declared directly on the model config, or None."""
    hf_text = _hf_text_config(vllm_config)
    raw = getattr(hf_text, "fp8_wire_dialect", None)
    if raw is None:
        return None
    if not isinstance(raw, str) or raw.strip() not in VALID_FP8_WIRE_DIALECTS:
        raise ValueError(
            "Invalid model-declared fp8_wire_dialect="
            f"{raw!r}; expected one of {sorted(VALID_FP8_WIRE_DIALECTS)}"
        )
    return raw.strip()


def register_fp8_wire_dialect_policy(policy: FP8WireDialectPolicy) -> None:
    """Register (or update) a model's FP8 wire dialect policy by name."""
    if not policy.name:
        raise ValueError("FP8WireDialectPolicy.name must be non-empty")
    if policy.dialect not in VALID_FP8_WIRE_DIALECTS:
        raise ValueError(
            f"Unsupported FP8 wire dialect {policy.dialect!r}; "
            f"expected one of {sorted(VALID_FP8_WIRE_DIALECTS)}"
        )
    _POLICIES[policy.name] = policy


def unregister_fp8_wire_dialect_policy(name: str) -> None:
    """Remove a registered FP8 wire dialect policy by name (no-op if absent)."""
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


def registered_fp8_wire_dialect_policies() -> tuple[FP8WireDialectPolicy, ...]:
    """Return all currently registered FP8 wire dialect policies."""
    _ensure_default_policies_loaded()
    return tuple(_POLICIES.values())


def resolve_fp8_wire_dialect_policy(
    vllm_config: Any,
) -> FP8WireDialectPolicy | None:
    """Return the FP8 wire dialect policy matching ``vllm_config``, or None."""
    if vllm_config is None:
        return None
    _ensure_default_policies_loaded()
    for policy in _POLICIES.values():
        if policy.matches(vllm_config):
            return policy
    return None
