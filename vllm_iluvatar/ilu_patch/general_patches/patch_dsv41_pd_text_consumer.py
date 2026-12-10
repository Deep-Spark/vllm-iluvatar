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

from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_model_config


def register() -> None:
    """Register the DeepSeek-V4.1 text-only KV consumer config guard."""
    p.register_once(
        __name__,
        _apply,
        detail="VllmConfig._resolve_mm_embedding_inputs text-only DeepSeek-V4.1 kv_consumer",
    )


def _should_keep_text_only(cfg) -> bool:
    model = getattr(cfg, "model_config", None)
    mm = getattr(model, "multimodal_config", None) if model is not None else None
    kv = getattr(cfg, "kv_transfer_config", None)
    return bool(
        mm is not None
        and is_ilu_dsv41_model_config(model)
        and getattr(mm, "language_model_only", False)
        and not getattr(mm, "enable_mm_embeds", False)
        and getattr(cfg, "ec_transfer_config", None) is None
        and kv is not None
        and getattr(kv, "kv_role", None) == "kv_consumer"
    )


def make_resolve_mm_embedding_inputs(original):
    """Build wrapped ``_resolve_mm_embedding_inputs`` preserving text-only PD decode."""
    if getattr(original, "_ilu_dsv41_text_consumer", False):
        return original

    @wraps(original)
    def _resolve(cfg):
        if _should_keep_text_only(cfg):
            cfg.model_config.multimodal_config.allow_missing_mm_embeddings = False
            return None
        return original(cfg)

    _resolve._ilu_dsv41_text_consumer = True  # type: ignore[attr-defined]
    return _resolve


def _apply() -> None:
    from vllm.config import VllmConfig

    VllmConfig._resolve_mm_embedding_inputs = make_resolve_mm_embedding_inputs(
        VllmConfig._resolve_mm_embedding_inputs
    )
