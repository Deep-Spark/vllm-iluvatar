# SPDX-License-Identifier: Apache-2.0
"""Preserve text-only mode for DeepSeek-V4.1 KV consumers without EC transfer.

Corresponds to: vllm/config/vllm.py

ILU general-plugins patch, auto-discovered from
``ilu_patch.general_patches`` during ``register_general``.

Target   : vllm.config.vllm.VllmConfig._resolve_mm_embedding_inputs
Baseline : v0.31.0 (341bf7d4)
Why      : upstream ``VllmConfig._resolve_mm_embedding_inputs`` unconditionally
           flips ``enable_mm_embeds=True`` for any ``kv_consumer`` on a VL
           checkpoint, even when ``--language-model-only`` is explicitly set and
           ``ec_transfer_config`` is absent (text-only PD decode). That breaks
           ``supports_multimodal_inputs`` checks on DeepSeek-V4.1 text-only
           decode workers.
How      : wrap ``VllmConfig._resolve_mm_embedding_inputs`` and keep
           ``allow_missing_mm_embeddings=False`` without forcing
           ``enable_mm_embeds=True`` strictly for DeepSeek-V4.1 +
           ``language_model_only=True`` + ``not enable_mm_embeds`` +
           ``kv_role == "kv_consumer"`` + ``ec_transfer_config is None``.
Scope    : DeepSeek-V4.1 text-only KV consumer deployments.
Remove   : when upstream honours ``language_model_only=True`` inside
           ``VllmConfig._resolve_mm_embedding_inputs``.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.models.deepseek_v41.perf.text_consumer import (
    make_resolve_mm_embedding_inputs,
)


def register() -> None:
    """Register the DeepSeek-V4.1 text-only KV consumer config guard."""
    p.register_once(
        __name__,
        _apply,
        detail="VllmConfig._resolve_mm_embedding_inputs text-only DeepSeek-V4.1 kv_consumer",
    )


def _apply() -> None:
    from vllm.config import VllmConfig

    VllmConfig._resolve_mm_embedding_inputs = make_resolve_mm_embedding_inputs(
        VllmConfig._resolve_mm_embedding_inputs
    )
