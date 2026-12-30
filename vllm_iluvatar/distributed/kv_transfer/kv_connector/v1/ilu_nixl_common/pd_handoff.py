# SPDX-License-Identifier: Apache-2.0
"""Model-declared PD handoff requirements consumed by the Ilu NIXL connectors."""

from __future__ import annotations

from typing import Any

from vllm_iluvatar.ilu_util import is_pd_endpoint


def _hf_text_config(vllm_config: Any) -> Any:
    model_config = getattr(vllm_config, "model_config", None)
    return getattr(model_config, "hf_text_config", None)


def pd_handoff_alignment(vllm_config: Any) -> int:
    """Token boundary declared by the model config; 1 when undeclared."""
    text = _hf_text_config(vllm_config)
    declared = getattr(text, "pd_handoff_alignment", None)
    if declared is None:
        return 1
    return max(1, int(declared))


def pd_required_connectors(vllm_config: Any) -> frozenset[str]:
    """Connector names the model declares able to carry its PD state."""
    text = _hf_text_config(vllm_config)
    declared = getattr(text, "pd_required_connectors", None) or ()
    return frozenset(str(name) for name in declared)


def _connector_names_from_config(vllm_config: Any) -> tuple[str, ...]:
    """Return concrete KV connector names (expanding MultiConnector)."""
    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if kv_cfg is None:
        return ()
    connector = getattr(kv_cfg, "kv_connector", None)
    if not connector:
        return ()
    if str(connector) == "MultiConnector":
        extra = getattr(kv_cfg, "kv_connector_extra_config", None) or {}
        sub_names = tuple(
            str(entry["kv_connector"])
            for entry in (extra.get("connectors") or ())
            if isinstance(entry, dict) and entry.get("kv_connector")
        )
        return sub_names
    return (str(connector),)


def pd_supports_aux_state_handoff(vllm_config: Any) -> bool:
    """True when the model persists sub-alignment tail state in Mamba aux slots."""
    text = _hf_text_config(vllm_config)
    return bool(getattr(text, "pd_supports_aux_state_handoff", False))


def pd_endpoint_satisfies_requirements(vllm_config: Any) -> bool:
    """True when PD is active and its connector satisfies the model declaration."""
    if not is_pd_endpoint(vllm_config):
        return False
    required = pd_required_connectors(vllm_config)
    if not required:
        return True
    names = _connector_names_from_config(vllm_config)
    return bool(names) and all(name in required for name in names)


def pd_keep_tokens(num_prompt_tokens: int, backoff: int, alignment: int) -> int:
    """Prompt tokens the prefiller may compute for a PD handoff.

    Mamba backoff leaves the decoder at ``N - backoff``. A model can require
    the keep count to resume on a declared alignment boundary, so the keep
    count is rounded down to ``alignment``. The decoder recomputes the extra
    held-back tokens.
    """
    if backoff and num_prompt_tokens > backoff:
        keep = num_prompt_tokens - backoff
    else:
        keep = num_prompt_tokens
    if alignment > 1 and keep > 0:
        keep = (keep // alignment) * alignment
    return keep


def check_pd_connector_support(
    vllm_config: Any,
    *,
    connector_name: str,
    supports_keep_alignment: bool,
    supports_aux_mamba_states: bool = False,
) -> None:
    """Reject a connector that cannot satisfy the model's PD requirements."""
    alignment = pd_handoff_alignment(vllm_config)
    can_carry_aux = supports_aux_mamba_states and pd_supports_aux_state_handoff(
        vllm_config
    )
    if alignment > 1 and not supports_keep_alignment and not can_carry_aux:
        raise ValueError(
            f"{connector_name} cannot honour the model's PD handoff alignment "
            f"{alignment}; it does not implement prefiller keep rounding."
        )
    required = pd_required_connectors(vllm_config)
    if not required:
        return
    names = (
        _connector_names_from_config(vllm_config)
        if connector_name == "MultiConnector"
        else (connector_name,)
    )
    if not names or not all(name in required for name in names):
        raise ValueError(
            f"{connector_name} cannot satisfy the model's PD transport "
            f"requirements; use one of {sorted(required)}."
        )
