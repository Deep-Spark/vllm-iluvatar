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


def pd_endpoint_satisfies_requirements(vllm_config: Any) -> bool:
    """True when PD is active and its connector satisfies the model declaration."""
    if not is_pd_endpoint(vllm_config):
        return False
    required = pd_required_connectors(vllm_config)
    if not required:
        return True
    connector = getattr(vllm_config.kv_transfer_config, "kv_connector", None)
    return connector in required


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
) -> None:
    """Reject a connector that cannot satisfy the model's PD requirements."""
    alignment = pd_handoff_alignment(vllm_config)
    if alignment > 1 and not supports_keep_alignment:
        raise ValueError(
            f"{connector_name} cannot honour the model's PD handoff alignment "
            f"{alignment}; it does not implement prefiller keep rounding."
        )
    required = pd_required_connectors(vllm_config)
    if required and connector_name not in required:
        raise ValueError(
            f"{connector_name} cannot satisfy the model's PD transport "
            f"requirements; use one of {sorted(required)}."
        )
