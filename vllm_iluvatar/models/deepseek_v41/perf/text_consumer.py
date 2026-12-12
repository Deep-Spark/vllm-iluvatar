# SPDX-License-Identifier: Apache-2.0
from functools import wraps

from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_model_config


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
