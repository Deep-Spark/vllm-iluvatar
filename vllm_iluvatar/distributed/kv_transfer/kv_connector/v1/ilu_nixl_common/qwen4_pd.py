# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PD keep / QSA-group facts shared by pull and push schedulers."""

from __future__ import annotations

from typing import Any

_QWEN4_MODEL_TYPES = frozenset(
    {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"}
)


def qwen4_compress_ratio(vllm_config: Any) -> int:
    """QSA group size when the served model is Qwen4; otherwise 0."""
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return 0
    hf_text = getattr(model_config, "hf_text_config", None)
    model_type = str(getattr(hf_text, "model_type", "") or "")
    architectures = [
        str(arch) for arch in (getattr(model_config, "architectures", None) or ())
    ]
    is_qwen4 = model_type in _QWEN4_MODEL_TYPES or any(
        "Qwen4" in arch for arch in architectures
    )
    if not is_qwen4 or hf_text is None:
        return 0
    return int(getattr(hf_text, "indexer_compress_ratio", 0) or 0)


def qwen4_pd_keep_tokens(
    num_prompt_tokens: int, backoff: int, compress_ratio: int
) -> int:
    """Prompt tokens the prefiller may compute for a Qwen4 PD handoff.

    Mamba backoff leaves the decoder at ``N - backoff``. QSA can resume only
    on a compression-group boundary, so the keep count is rounded down to
    ``compress_ratio``. The decoder recomputes the extra held-back tokens.
    """
    if backoff and num_prompt_tokens > backoff:
        keep = num_prompt_tokens - backoff
    else:
        keep = num_prompt_tokens
    if compress_ratio > 1 and keep > 0:
        keep = (keep // compress_ratio) * compress_ratio
    return keep
