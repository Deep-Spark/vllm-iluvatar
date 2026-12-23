# SPDX-License-Identifier: Apache-2.0
"""Model-side FP8 KV cache compatibility factors for GLM DSA and GLM-Loop."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

GLM_FP8_KV_MODEL_TYPES = ("glm_loop", "glm_loop_text", "glm_moe_dsa")
_GLM_LOOP_MODEL_TYPES = ("glm_loop", "glm_loop_text")


def _extract_model_type(vllm_config: Any) -> str:
    model_cfg = getattr(vllm_config, "model_config", None)
    hf_text = getattr(model_cfg, "hf_text_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    return str(
        getattr(hf_text, "model_type", None) or getattr(hf_cfg, "model_type", "") or ""
    )


def requires_glm_fp8_kv_compat_hash(vllm_config: Any) -> bool:
    """Return True when GLM FP8 KV scale compatibility must be enforced."""
    if vllm_config is None:
        return False
    cache_cfg = getattr(vllm_config, "cache_config", None)
    cache_dtype = str(getattr(cache_cfg, "cache_dtype", "") or "").lower()
    return (
        cache_dtype.startswith("fp8")
        and _extract_model_type(vllm_config) in GLM_FP8_KV_MODEL_TYPES
    )


def expected_glm_fp8_kv_scale_layers(vllm_config: Any) -> tuple[str, ...]:
    """Return canonical FP8 KV attention layer keys required by the full model.

    PP-agnostic: every PP stage computes the same complete layer set so both P
    and D validate full-table coverage and derive identical compatibility hashes.
    """
    model_type = _extract_model_type(vllm_config)
    if model_type not in GLM_FP8_KV_MODEL_TYPES:
        return ()

    model_cfg = getattr(vllm_config, "model_config", None)
    hf_text = getattr(model_cfg, "hf_text_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    has_mtp = (
        spec_cfg is not None
        and getattr(spec_cfg, "method", None) == "mtp"
        and int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0) > 0
    )

    def _resolve_num_mtp_layers() -> int:
        draft_cfg = getattr(spec_cfg, "draft_model_config", None)
        for cfg in (
            getattr(draft_cfg, "hf_text_config", None),
            getattr(draft_cfg, "hf_config", None),
            hf_text,
            hf_cfg,
        ):
            val = getattr(cfg, "num_nextn_predict_layers", None)
            if val is not None and int(val) > 0:
                return int(val)
        return 1

    num_mtp = _resolve_num_mtp_layers() if has_mtp else 0
    if model_type in _GLM_LOOP_MODEL_TYPES:
        from vllm_iluvatar.models.glm_loop.layout import (
            expected_glm_loop_kv_scale_layers,
        )

        text_cfg = hf_text if hf_text is not None else hf_cfg
        fallback_layers = (
            int(model_cfg.get_total_num_hidden_layers())
            if model_cfg is not None
            and callable(getattr(model_cfg, "get_total_num_hidden_layers", None))
            else None
        )
        return expected_glm_loop_kv_scale_layers(
            text_cfg,
            num_mtp_layers=num_mtp,
            fallback_num_layers=fallback_layers,
        )

    # glm_moe_dsa: non-looped layers; MTP layers register under
    # layers.{num_hidden_layers + m}.self_attn.attn (no .mtp_block. marker).
    num_layers_raw = (
        getattr(hf_text, "num_hidden_layers", None)
        or getattr(hf_cfg, "num_hidden_layers", None)
        or model_cfg.get_total_num_hidden_layers()
    )
    num_layers = int(num_layers_raw)
    layers = [f"layers.{idx}.self_attn.attn" for idx in range(num_layers)]
    if num_mtp > 0:
        layers.extend(f"layers.{num_layers + m}.self_attn.attn" for m in range(num_mtp))
    return tuple(layers)


def _validate_local_glm_fp8_kv_scales(
    vllm_config: Any,
    expected: float | dict[str, float],
    source_desc: str,
) -> None:
    """Verify locally instantiated GLM FP8 KV layers are frozen to ``expected``."""
    from .attention import canonicalize_glm_dsa_fp8_kv_scale_key

    compilation_cfg = getattr(vllm_config, "compilation_config", None)
    forward_ctx = getattr(compilation_cfg, "static_forward_context", None)
    if not isinstance(forward_ctx, dict) or not forward_ctx:
        return

    for layer_name, layer in forward_ctx.items():
        if not (
            getattr(layer, "use_fp8_kv", False) or getattr(layer, "use_fp8_attn", False)
        ):
            continue
        k_scale = getattr(layer, "_k_scale", None)
        if k_scale is None:
            continue
        if not bool(getattr(layer, "_fp8_kv_scale_frozen", False)):
            raise ValueError(
                f"GLM FP8 KV layer {layer_name!r} is not frozen before PD KV "
                f"transfer (source={getattr(layer, '_fp8_kv_scale_source', 'unknown')!r}, "
                f"expected from {source_desc}). Set the FP8 KV scale env var before "
                "model initialization."
            )
        actual = float(k_scale.detach().reshape(-1)[0].item())
        if not math.isfinite(actual) or actual <= 0.0:
            raise ValueError(
                f"GLM FP8 KV layer {layer_name!r} has invalid _k_scale={actual!r}."
            )
        if isinstance(expected, dict):
            canon = canonicalize_glm_dsa_fp8_kv_scale_key(layer_name)
            if canon not in expected:
                raise ValueError(
                    f"Locally instantiated GLM FP8 KV layer {layer_name!r} "
                    f"(canonical={canon!r}) is missing from calibrated scale table "
                    f"{source_desc}."
                )
            target = expected[canon]
        else:
            target = expected
        if not math.isclose(actual, target, rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError(
                f"GLM FP8 KV layer {layer_name!r} runtime _k_scale={actual:.12g} "
                f"diverges from {source_desc} scale {target:.12g}. Ensure P and D "
                "load the same calibration table before model initialization."
            )


def _glm_fp8_kv_scale_digest(vllm_config: Any) -> str | None:
    """Validate and return a canonical digest of GLM DSA/Loop FP8 KV scales.

    GLM DSA / GLM-Loop packed 640-byte FP8 KV rows carry no per-token scale;
    both Prefill and Decode must use identical per-layer ``_k_scale`` values
    before KV transfer. Uncalibrated ``online_amax`` or incomplete scale tables
    are rejected fail-closed so mismatched P/D scales can never pass handshake.
    """
    if not requires_glm_fp8_kv_compat_hash(vllm_config):
        return None
    model_type = _extract_model_type(vllm_config)

    from vllm_iluvatar import envs as ilu_envs

    from .attention import (
        _load_glm_dsa_fp8_kv_scale_table,
        _validate_glm_dsa_fp8_kv_scale_value,
        canonicalize_glm_dsa_fp8_kv_scale_key,
    )

    scale_env = ilu_envs.VLLM_ILU_GLM_DSA_FP8_KV_SCALE
    if scale_env:
        scale_val = _validate_glm_dsa_fp8_kv_scale_value(
            scale_env, "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"
        )
        _validate_local_glm_fp8_kv_scales(
            vllm_config, scale_val, "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"
        )
        return f"const:{scale_val:.12g}"

    scale_path = ilu_envs.VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH
    if scale_path:
        path = Path(scale_path)
        if not path.is_file():
            raise ValueError(
                f"VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH={scale_path!r} does not exist "
                f"or is not a file; PD FP8 KV transfer for {model_type!r} requires "
                "a readable, complete calibration table on both P and D."
            )
        table = _load_glm_dsa_fp8_kv_scale_table(str(path))
        # Preserve '.mtp_block.' distinctions so looped virtual layer indices
        # (e.g. layer 78) can never collide with MTP physical layer indices;
        # normalize only optional leading 'language_model.' / 'model.' prefixes.
        canonical_table: dict[str, float] = {
            canonicalize_glm_dsa_fp8_kv_scale_key(k): float(v) for k, v in table.items()
        }
        required_layers = expected_glm_fp8_kv_scale_layers(vllm_config)
        missing = [layer for layer in required_layers if layer not in canonical_table]
        if missing:
            preview = ", ".join(missing[:5])
            suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise ValueError(
                f"VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH={scale_path!r} is incomplete "
                f"for {model_type!r}: missing {len(missing)}/{len(required_layers)} "
                f"required FP8 KV scale entries ({preview}{suffix}). Every virtual "
                "layer and explicit '.mtp_block.' MTP layer must be calibrated so "
                "no layer falls back to online amax in PD mode."
            )
        _validate_local_glm_fp8_kv_scales(
            vllm_config,
            canonical_table,
            f"VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH={scale_path!r}",
        )
        normalized = [
            (layer, round(canonical_table[layer], 12))
            for layer in sorted(required_layers)
        ]
        blob = json.dumps(normalized, separators=(",", ":")).encode("utf-8")
        return "table:" + hashlib.sha256(blob).hexdigest()[:16]

    raise ValueError(
        f"PD KV transfer with FP8 KV cache for {model_type!r} cannot use "
        "uncalibrated online amax scaling because Prefill (e.g. eager first "
        "batch) and Decode (e.g. V2 warmup / CUDA-graph decode) freeze different "
        "per-layer scales. Provide the same complete per-layer calibration table "
        "via VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH or an explicit shared float via "
        "VLLM_ILU_GLM_DSA_FP8_KV_SCALE on both P and D, or use "
        "--kv-cache-dtype bfloat16."
    )


def get_glm_kv_compatibility(vllm_config: Any) -> tuple[bool, dict[str, Any]]:
    """Return ``(requires_compat, hash_factors)`` for GLM FP8 KV transfer.

    Non-GLM or non-FP8 KV configs return ``(False, {})``. Applicable GLM FP8 KV
    configs validate calibration tables and local runtime ``_k_scale`` buffers
    fail-closed and return ``(True, {"model_type": ..., "glm_fp8_kv_scale": digest})``.
    """
    digest = _glm_fp8_kv_scale_digest(vllm_config)
    if digest is None:
        return False, {}
    return True, {
        "model_type": _extract_model_type(vllm_config),
        "glm_fp8_kv_scale": digest,
    }
