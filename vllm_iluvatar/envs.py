# SPDX-License-Identifier: Apache-2.0
"""
Iluvatar-specific environment variable definitions and community-default
overrides.  Implementation layer — no side effects on import.

Corresponds to: vllm/envs.py
Applied by:      vllm_iluvatar.register_platform()

Naming policy:
  - Canonical name: VLLM_ILU_<suffix> (Iluvatar namespace, kept apart from
    real community vars).
  - Legacy alias:   VLLM_<suffix> (the original, non-standard fork name).
  - Both `envs.VLLM_ILU_X` and `envs.VLLM_X` resolve to the same value, and
    both OS env keys are honoured (VLLM_ILU_X preferred, then VLLM_X, then
    default).  Existing call sites (envs.VLLM_X) and launch scripts keep
    working unchanged; new code should migrate to VLLM_ILU_X.
  - NIXL community-style names stay ``VLLM_NIXL_*`` (e.g. upstream
    ``VLLM_NIXL_SIDE_CHANNEL_*``, and plugin ``VLLM_NIXL_DEVICE_MAPPING`` via
    ``os.getenv`` — not registered here).
  - Iluvatar-only NIXL knobs use ``VLLM_ILU_NIXL_*`` only (no ``VLLM_NIXL_*``
    legacy alias).

Contents:
  1. _ILU_DEFAULTS    — community vars whose default differs for Iluvatar
                        (NOT renamed; they are real community vars).
  2. _ILU_ENV_VARS    — new Iluvatar env vars with legacy aliases.
  3. _ILU_CANONICAL_ONLY_ENV_VARS — Iluvatar-only vars without aliases.
  4. _ILU_ENV_ALIASES — legacy VLLM_* names mapped to aliased readers.
  5. _ILU_DEPRECATED_ENV_VARS — old canonical names (readable + warning).
  6. apply()          — inject defaults + register env readers; after
                        apply, registered names delegate to vllm.envs so
                        community enable_envs_cache() freezes both paths
                        (AttributeError falls back to the local reader).

Only names in the Iluvatar registries are exposed. Attribute access is
lazy until community ``enable_envs_cache()`` runs (EngineCore / multiproc
worker after init); after that ``envs.X`` returns the frozen value and the
reader does not re-run. ``is_set(name)`` is separate: it always checks live
OS presence (non-blank), never the value cache. Before ``apply()``, host-only
checks use local readers with no cache so unit tests can monkeypatch freely.
Do not mutate Iluvatar env vars after the service enables the cache.

Readers accept opt-in ``default=None`` (unset/blank → None). TYPE_CHECKING
stubs use ``X | None`` only for knobs that actually register ``default=None``;
other stubs stay non-optional so call sites are not forced to handle None.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from vllm_iluvatar.ilu_util.arch import is_ivcore30

logger = logging.getLogger(__name__)

_TRUE_VALS = ("1", "true", "yes", "on", "y")
_FALSE_VALS = ("0", "false", "no", "off", "n")
_T = TypeVar("_T")


def _legacy_name(name: str) -> str:
    """VLLM_ILU_FOO → VLLM_FOO."""
    return "VLLM_" + name[len("VLLM_ILU_") :]


def _env_get(name: str, *, legacy: bool = False) -> str | None:
    """Return env text if present and non-blank; None when unset or blank.

    Blank / whitespace-only is treated as unset so ``export FOO=`` keeps the
    reader default (and, with legacy=, can still honour ``VLLM_*``).

    With ``legacy=True``, a hit on the ``VLLM_*`` secondary key logs a
    deprecation warning once.
    """
    keys = (name, _legacy_name(name)) if legacy else (name,)
    for i, key in enumerate(keys):
        val = os.environ.get(key)
        if val is None or not val.strip():
            continue
        if i > 0:
            # Call-time lookup: ``_DEPRECATED_REPLACEMENTS`` is filled later in
            # this module (before any reader runs).
            repl = _DEPRECATED_REPLACEMENTS.get(name, name)
            _warn_deprecated_once(key, repl)
        return val
    return None


def _resolve_default(default: _T | Callable[[], _T]) -> _T:
    return default() if callable(default) else default


def _invalid(
    name: str,
    raw: object,
    expected: str,
    *,
    raise_error: bool,
    using: object | None = None,
) -> None:
    """Shared env reject path: raise, or warn (optionally with the fallback used)."""
    msg = f"Invalid {name}={raw!r}; expected {expected}"
    if raise_error:
        raise ValueError(msg)
    if using is not None:
        msg = f"{msg}; using {using!r}"
    logger.warning("%s", msg)


def _clamp(value, *, minimum=None, maximum=None):
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _parse_bool(name: str, raw: str, *, raise_error: bool) -> bool:
    """Map one env token to bool via _TRUE_VALS / _FALSE_VALS."""
    token = raw.strip().lower()
    if token in _TRUE_VALS:
        return True
    if token in _FALSE_VALS:
        return False
    _invalid(
        name,
        raw,
        f"one of {_TRUE_VALS + _FALSE_VALS}",
        raise_error=raise_error,
        using=False,
    )
    return False


def _bool_reader(
    name: str,
    default: str | None | Callable[[], str | None] = "0",
    *,
    legacy: bool = False,
    raise_error: bool = False,
) -> Callable[[], bool | None]:
    """Bool env via _TRUE_VALS / _FALSE_VALS.

    default may be a token ("0"/"1"/...), None, or a zero-arg callable
    evaluated only when unset or blank. ``default=None`` is opt-in unset
    semantics: return None instead of a bool (tri-state).
    legacy=True also honour VLLM_* (VLLM_ILU_FOO → VLLM_FOO).
    raise_error=True rejects non-blank tokens outside the known true/false sets;
    otherwise warn and return False (even when ``default=None`` — illegal
    tokens are not treated as unset; prefer raise_error=True for tri-state).
    """

    def read() -> bool | None:
        raw = _env_get(name, legacy=legacy)
        if raw is None:
            resolved = _resolve_default(default)
            if resolved is None:
                return None
            raw = resolved
        return _parse_bool(name, raw, raise_error=raise_error)

    return read


def _bool_reader_names(
    *names: str,
    default: str | None | Callable[[], str | None] = "0",
    raise_error: bool = False,
) -> Callable[[], bool | None]:
    """Prefer the first non-blank name among ``names``, else ``default``.

    Same token / raise_error / ``default=None`` rules as ``_bool_reader``.
    Names are tried as-is (no VLLM_ILU→VLLM rewrite); pass every alias
    explicitly. Non-canonical hits log a deprecation warning once. Attaches
    ``os_keys`` so ``is_set(canonical)`` also sees alternate names.
    """
    if not names:
        raise ValueError("_bool_reader_names requires at least one name")
    canonical = names[0]

    def read() -> bool | None:
        for name in names:
            raw = _env_get(name)
            if raw is None:
                continue
            if name != canonical:
                _warn_deprecated_once(name, canonical)
            return _parse_bool(name, raw, raise_error=raise_error)
        resolved = _resolve_default(default)
        if resolved is None:
            return None
        return _parse_bool(canonical, resolved, raise_error=raise_error)

    read.os_keys = names  # type: ignore[attr-defined]
    return read


def _str_reader_names(
    *names: str,
    default: str | None | Callable[[], str | None] = "",
    lower: bool = False,
    upper: bool = False,
    valid: Sequence[str] | None = None,
) -> Callable[[], str | None]:
    """Prefer the first non-blank name among ``names``, else ``default``.

    Same strip / case / valid rules as ``_str_reader``. Names are tried as-is
    (no VLLM_ILU→VLLM rewrite). Non-canonical hits log a deprecation warning
    once. Attaches ``os_keys`` so ``is_set(canonical)`` also sees alternates.
    """
    if not names:
        raise ValueError("_str_reader_names requires at least one name")
    canonical = names[0]

    def read() -> str | None:
        for name in names:
            raw = _env_get(name)
            if raw is None:
                continue
            if name != canonical:
                _warn_deprecated_once(name, canonical)
            return _parse_str(name, raw, lower=lower, upper=upper, valid=valid)
        resolved = _resolve_default(default)
        if resolved is None:
            return None
        return _parse_str(canonical, resolved, lower=lower, upper=upper, valid=valid)

    read.os_keys = names  # type: ignore[attr-defined]
    return read


def _int_reader(
    name: str,
    default: int | None | Callable[[], int | None],
    *,
    minimum: int | None = None,
    legacy: bool = False,
    raise_error: bool = False,
) -> Callable[[], int | None]:
    """Int env reader.

    default may be an int, None, or a zero-arg callable evaluated only when
    unset or blank. ``default=None`` returns None when unset/blank (opt-in).
    With raise_error=False, a non-integer token also falls back to that None
    (warn ``using None``); prefer raise_error=True for optional ints.
    legacy=True also honour VLLM_* (VLLM_ILU_FOO → VLLM_FOO).
    raise_error=True re-raises on non-integer values; otherwise warn + default.
    Out-of-range values are always clamped to ``minimum`` (not raised).
    """

    def fallback() -> int | None:
        resolved = _resolve_default(default)
        if resolved is None:
            return None
        return _clamp(resolved, minimum=minimum)

    def read() -> int | None:
        raw = _env_get(name, legacy=legacy)
        if raw is None:
            return fallback()
        try:
            return _clamp(int(raw), minimum=minimum)
        except ValueError:
            resolved = fallback()
            _invalid(name, raw, "an int", raise_error=raise_error, using=resolved)
            return resolved

    return read


def _float_range_expected(minimum: float | None, maximum: float | None) -> str:
    if minimum is not None and maximum is not None:
        return f"a float in [{minimum}, {maximum}]"
    if minimum is not None:
        return f"a float >= {minimum}"
    return f"a float <= {maximum}"


def _float_reader(
    name: str,
    default: float | None | Callable[[], float | None],
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    legacy: bool = False,
    raise_error: bool = False,
) -> Callable[[], float | None]:
    """Float env reader (same options as _int_reader, plus ``maximum``).

    ``default=None`` returns None when unset/blank (opt-in). With
    raise_error=False, illegal/out-of-range values also fall back to that
    None (warn ``using None``); prefer raise_error=True for optional floats.
    minimum/maximum — out-of-range raises when raise_error=True, else clamps.
    Blank/whitespace is treated as unset (use default), same as other readers.
    """

    def fallback() -> float | None:
        resolved = _resolve_default(default)
        if resolved is None:
            return None
        return _clamp(float(resolved), minimum=minimum, maximum=maximum)

    def reject(raw: str, expected: str) -> float | None:
        resolved = fallback()
        _invalid(name, raw, expected, raise_error=raise_error, using=resolved)
        return resolved

    def read() -> float | None:
        raw = _env_get(name, legacy=legacy)
        if raw is None:
            return fallback()
        try:
            value = float(raw)
        except ValueError:
            return reject(raw, "a float")
        if not math.isfinite(value):
            return reject(raw, "a finite float")
        in_range = (minimum is None or value >= minimum) and (
            maximum is None or value <= maximum
        )
        if in_range:
            return value
        if raise_error:
            _invalid(
                name,
                raw,
                _float_range_expected(minimum, maximum),
                raise_error=True,
            )
        return _clamp(value, minimum=minimum, maximum=maximum)

    return read


def _parse_str(
    name: str,
    raw: str,
    *,
    lower: bool,
    upper: bool,
    valid: Sequence[str] | None,
) -> str:
    """Strip / case-fold / validate one env string (shared by str readers)."""
    value = raw.strip()
    if lower:
        value = value.lower()
    elif upper:
        value = value.upper()
    if valid is not None and value not in valid:
        _invalid(name, value, f"one of {tuple(valid)}", raise_error=True)
    return value


def _str_reader(
    name: str,
    default: str | None | Callable[[], str | None] = "",
    *,
    lower: bool = False,
    upper: bool = False,
    legacy: bool = False,
    valid: Sequence[str] | None = None,
) -> Callable[[], str | None]:
    """String env with strip.

    default may be a str, None, or a zero-arg callable evaluated only when
    unset or blank. ``default=None`` returns None when unset/blank (opt-in).
    lower/upper — case fold for enum-like switches (mutually exclusive intent).
    legacy=True — also honour VLLM_* (VLLM_ILU_FOO → VLLM_FOO).
    valid=... — value must be one of these (after strip / case fold); always raises.
    """

    def read() -> str | None:
        raw = _env_get(name, legacy=legacy)
        if raw is None:
            resolved = _resolve_default(default)
            if resolved is None:
                return None
            raw = resolved
        return _parse_str(
            name,
            raw,
            lower=lower,
            upper=upper,
            valid=valid,
        )

    read.legacy = legacy  # type: ignore[attr-defined]
    return read


_warned_deprecated: set[str] = set()


def _warn_deprecated_once(name: str, replacement: str | None) -> None:
    """Log once per process when a deprecated OS env name is actually set."""
    if name in _warned_deprecated:
        return
    _warned_deprecated.add(name)
    repl = replacement if replacement is not None else "see changelog"
    logger.warning(
        "%s is deprecated and will be removed in the future; use %s",
        name,
        repl,
    )


def _deprecated_os_lookup(name: str, *, legacy: bool) -> tuple[str | None, str]:
    """Resolve tombstone OS text without ``_env_get`` legacy warn (one warn later).

    Prefer the canonical tombstone name, then optional ``VLLM_*`` twin. Returns
    ``(raw, key_used)``; ``raw is None`` means unset.
    """
    raw = _env_get(name)
    if raw is not None:
        return raw, name
    if legacy:
        leg = _legacy_name(name)
        raw = _env_get(leg)
        if raw is not None:
            return raw, leg
    return None, name


def _deprecated_str_reader(
    name: str,
    *,
    lower: bool = False,
    legacy: bool = False,
) -> Callable[[], str]:
    """Tombstone str reader: warn via ``_DEPRECATED_REPLACEMENTS[name]`` when set."""

    def read() -> str:
        raw, key = _deprecated_os_lookup(name, legacy=legacy)
        if raw is not None:
            # Warn for the key the user actually set (not also via ``_env_get`` legacy).
            _warn_deprecated_once(key, _DEPRECATED_REPLACEMENTS.get(name))
            return _parse_str(name, raw, lower=lower, upper=False, valid=None)
        return ""

    read.legacy = legacy  # type: ignore[attr-defined]
    return read


def _deprecated_bool_reader(
    name: str,
    *,
    default: str = "0",
    legacy: bool = False,
    raise_error: bool = False,
) -> Callable[[], bool]:
    """Tombstone bool reader: warn via ``_DEPRECATED_REPLACEMENTS[name]`` when set."""

    def read() -> bool:
        raw, key = _deprecated_os_lookup(name, legacy=legacy)
        if raw is not None:
            _warn_deprecated_once(key, _DEPRECATED_REPLACEMENTS.get(name))
            return _parse_bool(name, raw, raise_error=raise_error)
        return _parse_bool(name, default, raise_error=raise_error)

    read.legacy = legacy  # type: ignore[attr-defined]
    return read


# Community default -> Iluvatar default. These are real community vars, so they
# are NOT renamed; we only change their default via os.environ.setdefault.
#   VLLM_USE_FLASHINFER_SAMPLER       : "1"   -> "0"
#   VLLM_DISABLE_SHARED_EXPERTS_STREAM: "0"   -> "1"
#   VLLM_MOE_SKIP_PADDING             : "1"   -> "0"
_ILU_DEFAULTS: dict[str, str] = {
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "1",
    "VLLM_MOE_SKIP_PADDING": "0",
}


def _malloc_tail_pad_default() -> str:
    """Auto-on only when IXMM LL decode is on and arch is ivcore11."""
    ixmm = _env_get("VLLM_ILU_V41_IXMM_LL_DECODE") or "0"
    if not _parse_bool("VLLM_ILU_V41_IXMM_LL_DECODE", ixmm, raise_error=False):
        return "0"
    from vllm_iluvatar.ilu_util.arch import is_ivcore11

    return "1" if is_ivcore11() else "0"


_malloc_tail_pad_enabled = _bool_reader(
    "VLLM_ILU_MALLOC_TAIL_PAD", _malloc_tail_pad_default
)


if TYPE_CHECKING:
    # Canonical names (new code should use these).
    VLLM_ILU_STEP5_SPARSE_ATTENTION: bool = True
    VLLM_ILU_STEP5_SPARSE_FP8: bool = False
    VLLM_ILU_STEP5_FP32_TP: bool = False
    VLLM_ILU_STEP5_FP32_EP: bool = False
    VLLM_ILU_STEP5_FP8_KV_SCALE_PATH: str = ""
    VLLM_ILU_STEP5_FP8_ATTENTION_BACKEND: str = "ixformer_native"
    VLLM_ILU_STEP5_FP4_SMALL_TILES: bool = False
    VLLM_ILU_MLA_CUSTOMIZE: bool = True
    VLLM_ILU_FLASH_ATTN_QUANT_TYPE: str = ""
    VLLM_ILU_FLASH_ATTN_V_SCALE_PATH: str = ""
    VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH: str = ""
    VLLM_ILU_MLA_ATTN_QUANT_TYPE: str = ""
    VLLM_ILU_MLA_CHUNKED_PREFILL_MAX_WS_SIZE: int = 0
    VLLM_ILU_HYV4_FUSE_IHC: bool = True
    VLLM_ILU_HYV4_NATIVE_MROPE: bool = True
    VLLM_ILU_HYV4_FUSE_INDEXER_K: bool = True
    VLLM_ILU_HYV4_FUSE_KV_UP: bool = True
    VLLM_ILU_HYV4_FUSE_KV_UP_GATE: bool = True
    VLLM_ILU_HYV4_FUSE_MLA_KV: bool = True

    # Onto-only extras (kept at end for review vs unify tip).
    VLLM_ILU_HYV4_FUSE_IHC_NORM: bool = True
    VLLM_ILU_HYV4_FUSE_QA_NORM_QUANT: bool = True
    VLLM_ILU_HYV4_FUSE_MLA_REMAP: bool = True
    VLLM_ILU_HYV4_PP_OFFLOAD_FIRST_INDEXER: bool = False
    VLLM_ILU_HYV4_PP_OFFLOAD_RATIO: float = 0.42
    VLLM_ILU_HYV4_PP_OFFLOAD_MIN_TOKENS: int = 256
    VLLM_ILU_HYV4_PP_OFFLOAD_MIN_HALF_TOKENS: int = 88
    VLLM_ILU_HYV4_PP_PACK_TENSORS: bool = True
    VLLM_ILU_HYV4_PP_ACT_FP8: bool = False
    VLLM_ILU_HYV4_IHC_FP8_RES: bool = False
    VLLM_ILU_HYV4_STAGE_TIMER: bool = False
    VLLM_ILU_HYV4_STAGE_TIMER_STEPS: int = 8
    VLLM_ILU_HYV4_DSA_FP8_KV_SCALE: str = ""
    VLLM_ILU_HYV4_DSA_FP8_KV_SCALE_PATH: str = ""
    VLLM_ILU_MXFP4_MOE_PREQUANT: bool = False
    # Legacy aliases kept for existing scripts / getattr call sites.
    VLLM_ILU_PP_ACT_FP8_FUSED: bool = False
    VLLM_ILU_IHC_FP8_RES: bool = False
    VLLM_ILU_HYV4_MOE_EXPAND_PREQUANT: bool = False
    VLLM_ILU_USE_LORA_FUSION: bool = False
    VLLM_ILU_VIT_ATTN_OPT_LEVEL: int = 0
    VLLM_ILU_VIT_ATTN_LAYER: str = ""
    VLLM_ILU_LINEAR_FP8: bool = False
    VLLM_ILU_LINEAR_FP8_GEMM_MIN_M: int = 16
    VLLM_ILU_LM_HEAD_FP8: bool = False
    VLLM_ILU_AUDIO_LAYERNORM_IXF: bool = True
    VLLM_ILU_GDN_ATTN_BACKEND: bool = False
    VLLM_ILU_GDN_IXFORMER_SPEC: bool = True
    VLLM_ILU_FORCE_NCCL_COMM: bool = False
    VLLM_ILU_CUDAGRAPH_ASYNC_REPLAY: bool = False
    VLLM_ILU_COMPACT_RAGGED_GATHER: bool = False
    VLLM_ILU_DP_VOCAB_GROUP_SIZE: int = 0
    VLLM_ILU_FUSE_EP_COMBINE: bool = False
    VLLM_ILU_E25_COMPACT_ENGRAM: bool = False
    VLLM_ILU_DS41_DECODE_KV_RESTORE: bool = False
    VLLM_ILU_DS41_GROUPED_INT8_O_PROJ: bool = True
    VLLM_ILU_DS41_IVCORE30_FP8_WOA_INT8: bool = False
    VLLM_ILU_DSV41_PERF: bool = False
    VLLM_ILU_DSV41_ONLINE_EPLB: bool = True
    VLLM_ILU_DS41_WOA_INPUT_MODE: str = "reader_int8"
    VLLM_ILU_DS41_PRODUCER_TAIL_FFN: bool = False
    VLLM_ILU_DS4_CANDIDATE_FILTER: bool = False
    VLLM_ILU_DS4_PREFILL_OPT: bool = False
    VLLM_ILU_DS4_PREFILL_AS_DECODE: bool = False
    VLLM_ILU_DS4_FP8_PREFILL_SPARSE: bool = True
    VLLM_ILU_DS4_ATTN_MODE: str = "packed"
    VLLM_ILU_DS4_C4A_FUSED_INDEXCOMPRESS: bool = False
    VLLM_ILU_WO_A_QUANT: str = "marlin"
    VLLM_ILU_WO_A_MSD_MIN_TOKENS: int = 256
    VLLM_ILU_DS41_INDEXER_KV_LAYOUT: str = "legacy"
    VLLM_ILU_DS41_COMPRESSED_KV_FORMAT: str = "none"
    VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED: bool = False
    VLLM_ILU_ONCHIP_CHECK: bool = False
    VLLM_ILU_ONCHIP_CHECK_LEVEL_MASK: int = 0
    VLLM_ILU_ONCHIP_CHECK_KMSG: bool = False
    VLLM_ILU_ONCHIP_CHECK_STARTUP_RETRIES: int = 2
    VLLM_ILU_ONCHIP_CHECK_RETRY_DELAY_MS: float = 100.0
    VLLM_ILU_ONCHIP_CHECK_INCOMPLETE_LOG_INTERVAL: int = 100
    VLLM_ILU_HBM_ECC_CHECK: bool = False
    VLLM_ILU_HBM_ECC_POLL_INTERVAL_MS: float = 1000.0
    VLLM_ILU_HBM_ECC_HEARTBEAT_TIMEOUT_MS: float = 5000.0
    VLLM_ILU_HBM_ECC_MAX_QUERY_FAILURES: int = 3
    VLLM_ILU_HBM_ECC_KMSG: bool = False
    VLLM_ILU_HBM_ECC_KILL_PROCESS_GROUP: bool = False
    VLLM_ILU_MALLOC_TAIL_PAD: bool = False
    VLLM_ILU_FUSE_NORM_QUANT: bool = True
    VLLM_ILU_FUSE_MOE_W13: bool = True
    VLLM_ILU_GLM_SAMPLING_MODE: str = "off"
    VLLM_ILU_GLM_MOE_PREPARE_FUSION: bool = False
    VLLM_ILU_GLM_DSA_PREPARE_FUSION: bool = False
    VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV: bool = True
    VLLM_ILU_GLM_MTP_FP8_LM_HEAD: bool = True
    VLLM_ILU_GLM_DSA_FP8_ABSORB_UP: bool = True
    VLLM_ILU_MOE_DECODE_PREQUANT_FP8: bool = True
    VLLM_ILU_GLM_DSA_TOPK_CONVERT_CACHE: bool = True
    VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS: bool = False
    # Unset/blank -> "". V4.1/DS4 effective default stays fp8 via indexer_kv_dtype().
    VLLM_ILU_INDEXER_KV_DTYPE: str = ""
    VLLM_ILU_GLM5NEXT_MLA_POOL4_DECODE: bool = True
    VLLM_ILU_GLM5NEXT_MHC_DECODE_SPLITK: bool = False
    VLLM_ILU_GLM5NEXT_DRAFT_HEAD_W8A8: bool = True
    VLLM_ILU_GLM5NEXT_MLA_PROJ_W8A8: bool = True
    VLLM_ILU_GLM5NEXT_KDA_PROJ_W8A8: bool = True
    VLLM_ILU_GLM5NEXT_GATHER_BEFORE_GATE: bool = True
    VLLM_ILU_GLM5_PROFILE: str | None = None
    VLLM_ILU_GLM5_FP8_ATTN: bool = False
    VLLM_ILU_GLM_LL_SHARED_DISPATCH_OVERLAP: bool = False
    VLLM_ILU_MOE_AG_SHARED_OVERLAP: bool = False
    VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP: bool = False
    VLLM_ILU_V41_IXMM_LL_DECODE: bool = False
    VLLM_ILU_V41_LL_SHARED_DISPATCH_OVERLAP: bool = False
    VLLM_ILU_V41_AGRS_TP1_RS: bool = False
    VLLM_ILU_V41_DRAFT_MARKOV_BOUNDS: bool = False
    VLLM_ILU_V41_DRAFT_CONTEXT_KV: bool = False
    VLLM_ILU_V41_DECODE_FMHADSA: bool = False
    VLLM_ILU_V41_GROUPED_SWA: bool = False
    VLLM_ILU_V41_TARGET_VOCAB_GREEDY: bool = False
    VLLM_ILU_V41_PACKED_FP8_DISPATCH: bool = False
    VLLM_ILU_V41_PACKED_FP8_FUSED_QUANT: bool = False
    VLLM_ILU_V41_PACKED_INT8_DISPATCH: bool = False
    VLLM_ILU_V41_PACKED_PREFILL_DISPATCH: bool = False
    VLLM_ILU_V41_MOE_SKIP_SORT: bool = False
    VLLM_ILU_V41_DECODE_MOE_MODE1: bool = False
    VLLM_ILU_V41_PREFILL_UNSORTED: bool = False
    VLLM_ILU_V41_PREFILL_FP8_O_PROJ: bool = False
    VLLM_ILU_V41_PREFILL_SCORE_MASK: bool = False
    # OS knob alone (default off). Effective fused-Q gate stays default ON via
    # VLLM_ILU_V41_FUSED_Q_QUANT, which ORs this legacy name.
    VLLM_ILU_V41_PREFILL_FUSED_Q: bool = False
    VLLM_ILU_V41_FUSED_Q_QUANT: bool = True
    VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS: str = ""
    VLLM_ILU_V41_FP8_NORM_SMALL_BATCH: bool = True
    VLLM_ILU_V41_FP8_INDEXER_BACKEND: str = "ixformer_native"
    VLLM_ILU_V41_INDEXER_KV_DTYPE: str = ""
    VLLM_ILU_V41_MHC_FUSE_REDUCTIONS: bool = True
    VLLM_ILU_V41_FUSE_FP8_NORM: bool = True
    VLLM_ILU_V41_ALLREDUCE_MHC_POST: bool = True
    VLLM_ILU_GLM_DSA_INDEXER_PREPARE_FUSION: bool = True
    # Empty when unset; call sites use is_set / ilu_nixl_common.addrs helpers
    # (not these stubs) so multi-machine PD does not dial localhost by accident.
    VLLM_ILU_NIXL_PROXY_ADDR: str = ""
    VLLM_ILU_NIXL_SCHEDULER_ADDR: str = ""
    VLLM_ILU_NIXL_FORCE_PER_RANK_SEND: bool = False
    VLLM_ILU_NIXL_SERVER_ADDR: str = ""
    VLLM_ILU_NIXL_IO_THREAD: bool = True
    VLLM_ILU_NIXL_UCX_PROVIDER: str = ""
    VLLM_ILU_LINEAR_BACKEND: str = ""
    VLLM_ILU_DP_LB_EXACT_INFLIGHT: bool = False
    VLLM_ILU_DEEPEP_USE_INT8: bool = False
    VLLM_ILU_DISABLE_DEEPEP: bool = False
    VLLM_ILU_DEEPEP_USE_SCATTER: bool = True
    VLLM_ILU_LL_FUSED_AG_AR: bool = True
    VLLM_ILU_DECODE_EP_BACKEND: str | None = None
    VLLM_ILU_DP_ROUND_ROBIN_LB: bool = False
    VLLM_ILU_DP_ROUND_ROBIN_LB_FILE: str = ""
    VLLM_ILU_DP_ENABLE_SYNC_PREFILLS: bool = False
    VLLM_ILU_DP_SYNC_READY_REPLAY: bool = False
    VLLM_ILU_DP_PREFILL_REARM: bool = True
    VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS: int = 8
    VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS: float = 0.0
    VLLM_ILU_PP_PREFILL_COALESCE_MS: float = 0.0
    VLLM_ILU_PP_MAX_CONCURRENT_BATCHES: int = 0
    VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P: bool = False
    VLLM_ILU_PP_SYNC_SENDRECV: bool = True

    VLLM_ILU_MOE_RUNTIME_LAYOUT: str | None = None
    VLLM_ILU_MOE_W4A8_GEMV_PERF: bool = False
    VLLM_ILU_MOE_EP_LL_MOE_ALGO: str = "GEMV"
    VLLM_ILU_MOE_EP_RS_TP_AG: bool = False
    VLLM_ILU_ROUTER_GATE_GEMM_N_THRESHOLD: int = 256
    VLLM_ILU_REJECTION_SAMPLER_MAX_CHUNK_BYTES: int = 128 * 1024 * 1024
    # GLM DSA fp8 KV: single float shared by ALL layers. Prefer PATH for
    # per-layer tables; empty -> online amax/448 on first eager insert.
    VLLM_ILU_GLM_DSA_FP8_KV_SCALE: str = ""
    VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH: str = ""
    # Cap num_cpus passed to ray.init() for fresh local cluster starts, so the
    # raylet does not pre-start host-count workers and thrash the driver connect
    # in containers without a cgroup CPU quota. See
    # ilu_patch/general_patches/patch_ray_init_num_cpus.py.
    VLLM_ILU_RAY_NUM_CPUS: int = 16
    # None / unset -> leave PyTorch default; else float in (0, 1].
    VLLM_ILU_CUDA_MEM_FRACTION: float | None = None

    # Appended vs 1d9238b9 (refactor / not in that tree order).
    # Canonical-only / misc (registered, previously missing from stubs).
    VLLM_ILU_BACKEND_IMPORT_GUARD: bool = True
    VLLM_ILU_DS41_INDEXER_PREFIX_SUBPAGE: bool = True
    VLLM_ILU_DS4_INDEXER_KV_DTYPE: str = ""
    VLLM_ILU_ENGRAM_LINEAR: bool = False
    VLLM_ILU_FLASH_ATTN_TOTAL_KV_HEADS: int = -1
    VLLM_ILU_HMA_MODEL_COMMIT_HASH: str = ""
    VLLM_ILU_MQ_MAX_CHUNKS: int | None = None
    VLLM_ILU_PD_PREFILL_FULL_DEPTH: bool = False
    VLLM_ILU_V41_DISABLE_ENGRAM: bool = False
    VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2: bool = True
    VLLM_ILU_PLE_CPU_OFFLOAD: bool = True
    VLLM_ILU_V41_DEBUG_TOPK: bool = False
    # Mooncake / KV-event (canonical-only).
    VLLM_ILU_MOONCAKE_AUTO_KV_EVENTS: bool = True
    VLLM_ILU_MOONCAKE_KV_EVENTS_ENDPOINT: str = "tcp://0.0.0.0:0"
    VLLM_ILU_MOONCAKE_KV_EVENTS_TOPIC: str = ""
    VLLM_ILU_KV_POOL_METRICS_URL: str = ""
    VLLM_ILU_KV_OFFLOAD_SHARED: str = ""
    # FP8 host-wire staging / xfer debug; legacy OS names are VLLM_FP8_*.
    VLLM_ILU_FP8_STAGE_PROF: bool = False
    VLLM_ILU_FP8_STAGE_PROF_INTERVAL: float = 10.0
    VLLM_ILU_FP8_STAGE_PROF_DIR: str = "/workspace/scripts/logs/fp8_stage_prof"
    VLLM_ILU_FP8_STAGE_PROF_STRICT: bool = False
    VLLM_ILU_FP8_XFER_TRACE: bool = False
    VLLM_ILU_FP8_XFER_TRACE_DIR: str = "/workspace/scripts/logs/fp8_xfer_trace"

    # Guard / feature-toggle names (_ILU_GUARD_ENV_VARS).
    VLLM_ILU_ENABLE_FLY_REJECTION: bool = False
    VLLM_ILU_TOP_P_BF16_SORT: bool = True
    VLLM_ILU_TOP_P_BF16_HIST: bool = False
    VLLM_ILU_PD_PREFILL_KV_ONLY: bool = True
    VLLM_ILU_DSPARK_FUSED_MARKOV: bool = True
    VLLM_ILU_DSPARK_BACKBONE_CG: bool = True
    VLLM_ILU_MERGE_DP_SYNC: bool = True
    VLLM_ILU_PATCH_CHECK_SIGNATURE: bool = True
    VLLM_ILU_PATCH_CHECK_FINGERPRINT: bool = True
    VLLM_ILU_PATCH_VERBOSE: bool = False
    VLLM_ILUVATAR_ENABLE_STARTUP_PATCH: bool = False


def _cuda_mem_fraction_reader() -> Callable[[], float | None]:
    """Optional fraction in (0, 1]; unset/blank -> None; 0 raises."""
    base = _float_reader(
        "VLLM_ILU_CUDA_MEM_FRACTION",
        None,
        minimum=0.0,
        maximum=1.0,
        raise_error=True,
    )

    def read() -> float | None:
        value = base()
        if value is not None and not (0.0 < value <= 1.0):
            raise ValueError(
                f"VLLM_ILU_CUDA_MEM_FRACTION must be in (0, 1], got {value!r}"
            )
        return value

    return read


# Effective fused-Q = FUSED_Q_QUANT (default ON) OR PREFILL_FUSED_Q (tombstone,
# still OR'd until the next release). Call sites must read FUSED_Q_QUANT only.
# ``_v41_prefill_fused_q`` is bound in the will-deprecate block below.
_FUSED_Q_QUANT = "VLLM_ILU_V41_FUSED_Q_QUANT"
_v41_fused_q_quant = _bool_reader(_FUSED_Q_QUANT, "1", legacy=True)

# Shared by table entries and DP sync hybrid defaults (avoid dict self-lookup).
_decode_ep_backend = _str_reader(
    "VLLM_ILU_DECODE_EP_BACKEND",
    None,
    valid=("naive", "deepep_low_latency"),
)
_dp_round_robin_lb = _bool_reader("VLLM_ILU_DP_ROUND_ROBIN_LB", "0")


def _hybrid_dp_sync_prefills_default() -> bool:
    return _decode_ep_backend() == "deepep_low_latency" and _dp_round_robin_lb()


def _linear_backend() -> str:
    """Lowercase LINEAR_BACKEND and normalize hyphens to underscores."""
    raw = _env_get("VLLM_ILU_LINEAR_BACKEND")
    if raw is None:
        return ""
    return raw.strip().lower().replace("-", "_")


# Canonical (VLLM_ILU_*) readers. Each lambda preserves the exact parsing the
# fork used in vllm/envs.py, and reads VLLM_ILU_* first then the legacy VLLM_*.
_ILU_ENV_VARS: dict[str, Callable[[], Any]] = {
    "VLLM_ILU_V41_AGRS_TP1_RS": _bool_reader(
        "VLLM_ILU_V41_AGRS_TP1_RS", "0", legacy=True
    ),
    "VLLM_ILU_FORCE_NCCL_COMM": _bool_reader(
        "VLLM_ILU_FORCE_NCCL_COMM", "0", legacy=True
    ),
    "VLLM_ILU_PLE_CPU_OFFLOAD": _bool_reader(
        "VLLM_ILU_PLE_CPU_OFFLOAD", "1", legacy=True
    ),
    "VLLM_ILU_V41_DEBUG_TOPK": _bool_reader(
        "VLLM_ILU_V41_DEBUG_TOPK", "0", legacy=True
    ),
    "VLLM_ILU_MOE_EP_RS_TP_AG": _bool_reader(
        "VLLM_ILU_MOE_EP_RS_TP_AG", "0", legacy=True
    ),
    "VLLM_ILU_ROUTER_GATE_GEMM_N_THRESHOLD": _int_reader(
        "VLLM_ILU_ROUTER_GATE_GEMM_N_THRESHOLD",
        lambda: int(os.environ.get("IXFORMER_ROUTER_GATE_GEMM_N_THRESHOLD", "256")),
        legacy=True,
    ),
    "VLLM_ILU_DS4_ATTN_MODE": _str_reader(
        "VLLM_ILU_DS4_ATTN_MODE",
        "packed",
        lower=True,
        legacy=True,
        valid=("packed", "plain_direct"),
    ),
    "VLLM_ILU_DS4_FP8_PREFILL_SPARSE": _bool_reader(
        "VLLM_ILU_DS4_FP8_PREFILL_SPARSE", "1", legacy=True
    ),
    # Step5: raise_error so unknown tokens (e.g. "auto") fail closed instead of
    # silently becoming False. Still accepts the usual true/false spellings
    # (_TRUE_VALS / _FALSE_VALS), not literal 0/1 only.
    "VLLM_ILU_STEP5_SPARSE_ATTENTION": _bool_reader(
        "VLLM_ILU_STEP5_SPARSE_ATTENTION", "1", legacy=True, raise_error=True
    ),
    "VLLM_ILU_STEP5_SPARSE_FP8": _bool_reader(
        "VLLM_ILU_STEP5_SPARSE_FP8", "0", legacy=True, raise_error=True
    ),
    "VLLM_ILU_STEP5_FP32_TP": _bool_reader(
        "VLLM_ILU_STEP5_FP32_TP", "0", legacy=True, raise_error=True
    ),
    "VLLM_ILU_STEP5_FP32_EP": _bool_reader(
        "VLLM_ILU_STEP5_FP32_EP", "0", legacy=True, raise_error=True
    ),
    "VLLM_ILU_STEP5_FP8_KV_SCALE_PATH": _str_reader(
        "VLLM_ILU_STEP5_FP8_KV_SCALE_PATH", "", legacy=True
    ),
    "VLLM_ILU_STEP5_FP8_ATTENTION_BACKEND": _str_reader(
        "VLLM_ILU_STEP5_FP8_ATTENTION_BACKEND",
        "ixformer_native",
        legacy=True,
        valid=("ixformer_native", "ixattn"),
    ),
    "VLLM_ILU_STEP5_FP4_SMALL_TILES": _bool_reader(
        "VLLM_ILU_STEP5_FP4_SMALL_TILES", "0", legacy=True, raise_error=True
    ),
    "VLLM_ILU_MLA_CUSTOMIZE": _bool_reader("VLLM_ILU_MLA_CUSTOMIZE", "1", legacy=True),
    "VLLM_ILU_USE_LORA_FUSION": _bool_reader(
        "VLLM_ILU_USE_LORA_FUSION", "0", legacy=True
    ),
    # ViT attention quantization level
    "VLLM_ILU_VIT_ATTN_OPT_LEVEL": _int_reader(
        "VLLM_ILU_VIT_ATTN_OPT_LEVEL", 0, legacy=True, raise_error=True
    ),
    # Comma-separated ViT block indices on which VLLM_VIT_ATTN_OPT_LEVEL
    # takes effect (e.g. "0,1,2,5,10").
    "VLLM_ILU_VIT_ATTN_LAYER": _str_reader(
        "VLLM_ILU_VIT_ATTN_LAYER", "", upper=True, legacy=True
    ),
    # Gate the Iluvatar GDN attention backend. CoreX30 defaults to ixformer;
    # other arches keep the community path. Explicit env values always win.
    "VLLM_ILU_GDN_ATTN_BACKEND": _bool_reader(
        "VLLM_ILU_GDN_ATTN_BACKEND",
        lambda: "1" if is_ivcore30() else "0",
        legacy=True,
    ),
    "VLLM_ILU_DS4_PREFILL_OPT": _bool_reader(
        "VLLM_ILU_DS4_PREFILL_OPT", "0", legacy=True
    ),
    # attn.wo_a grouped BMM backend: marlin | msd | w8a8. Call sites
    # (deepseek_v4/attention.py module-level + weight loading) read this reader.
    "VLLM_ILU_WO_A_QUANT": _str_reader(
        "VLLM_ILU_WO_A_QUANT", "marlin", lower=True, legacy=True
    ),
    "VLLM_ILU_WO_A_MSD_MIN_TOKENS": _int_reader(
        "VLLM_ILU_WO_A_MSD_MIN_TOKENS", 256, minimum=0, legacy=True
    ),
    # Route DeepSeek-V4 prefill through the per-token *decode* sparse MLA
    # kernel (ds4_flash_mla_with_kvcache) instead of the workspace-gather
    # prefill kernel. bf16 KV cache only. See
    # IluDeepseekV4MLAAttention._forward_prefill_as_decode.
    "VLLM_ILU_DS4_PREFILL_AS_DECODE": _bool_reader(
        "VLLM_ILU_DS4_PREFILL_AS_DECODE", "0", legacy=True
    ),
    # Collapse a C4A layer's indexer compressor + weights_proj + main
    # compressor into the single ``ds4_c4a_indexcompress`` op (one concatenated
    # GEMM plus one task-split paged post). Only eligible on decode batches
    # (plain or MTP verify) with a bf16 main KV cache; see
    # IluDeepseekV4MultiHeadLatentAttentionWrapper._use_c4a_fused.
    "VLLM_ILU_DS4_C4A_FUSED_INDEXCOMPRESS": _bool_reader(
        "VLLM_ILU_DS4_C4A_FUSED_INDEXCOMPRESS", "0", legacy=True
    ),
    # DeepSeek-V4.1 optimization switches. Keep these in the same reader
    # registry as the other Iluvatar switches so both canonical and legacy
    # names are recognized and values are read at use time.
    "VLLM_ILU_V41_DRAFT_MARKOV_BOUNDS": _bool_reader(
        "VLLM_ILU_V41_DRAFT_MARKOV_BOUNDS", "0", legacy=True
    ),
    "VLLM_ILU_V41_DRAFT_CONTEXT_KV": _bool_reader(
        "VLLM_ILU_V41_DRAFT_CONTEXT_KV", "0", legacy=True
    ),
    "VLLM_ILU_V41_DECODE_FMHADSA": _bool_reader(
        "VLLM_ILU_V41_DECODE_FMHADSA", "0", legacy=True
    ),
    "VLLM_ILU_V41_GROUPED_SWA": _bool_reader(
        "VLLM_ILU_V41_GROUPED_SWA", "0", legacy=True
    ),
    "VLLM_ILU_V41_TARGET_VOCAB_GREEDY": _bool_reader(
        "VLLM_ILU_V41_TARGET_VOCAB_GREEDY", "0", legacy=True
    ),
    "VLLM_ILU_V41_PACKED_FP8_DISPATCH": _bool_reader(
        "VLLM_ILU_V41_PACKED_FP8_DISPATCH", "0", legacy=True
    ),
    "VLLM_ILU_V41_PACKED_FP8_FUSED_QUANT": _bool_reader(
        "VLLM_ILU_V41_PACKED_FP8_FUSED_QUANT", "0", legacy=True
    ),
    "VLLM_ILU_V41_PACKED_INT8_DISPATCH": _bool_reader(
        "VLLM_ILU_V41_PACKED_INT8_DISPATCH", "0", legacy=True
    ),
    "VLLM_ILU_V41_MOE_SKIP_SORT": _bool_reader(
        "VLLM_ILU_V41_MOE_SKIP_SORT", "0", legacy=True
    ),
    "VLLM_ILU_V41_DECODE_MOE_MODE1": _bool_reader(
        "VLLM_ILU_V41_DECODE_MOE_MODE1", "0", legacy=True
    ),
    "VLLM_ILU_V41_PREFILL_UNSORTED": _bool_reader(
        "VLLM_ILU_V41_PREFILL_UNSORTED", "0", legacy=True
    ),
    "VLLM_ILU_V41_PREFILL_FP8_O_PROJ": _bool_reader(
        "VLLM_ILU_V41_PREFILL_FP8_O_PROJ", "0", legacy=True
    ),
    "VLLM_ILU_V41_PREFILL_SCORE_MASK": _bool_reader(
        "VLLM_ILU_V41_PREFILL_SCORE_MASK", "0", legacy=True
    ),
    "VLLM_ILU_V41_FUSED_Q_QUANT": lambda: (
        _v41_fused_q_quant() or _v41_prefill_fused_q()  # keep OR until next release
    ),
    "VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS": _str_reader(
        "VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS", legacy=True
    ),
    "VLLM_ILU_V41_FP8_NORM_SMALL_BATCH": _bool_reader(
        "VLLM_ILU_V41_FP8_NORM_SMALL_BATCH", "1", legacy=True
    ),
    "VLLM_ILU_V41_FP8_INDEXER_BACKEND": _str_reader(
        "VLLM_ILU_V41_FP8_INDEXER_BACKEND", "ixformer_native", legacy=True
    ),
    "VLLM_ILU_V41_MHC_FUSE_REDUCTIONS": _bool_reader(
        "VLLM_ILU_V41_MHC_FUSE_REDUCTIONS", "1", legacy=True
    ),
    "VLLM_ILU_V41_FUSE_FP8_NORM": _bool_reader(
        "VLLM_ILU_V41_FUSE_FP8_NORM", "1", legacy=True
    ),
    "VLLM_ILU_V41_ALLREDUCE_MHC_POST": _bool_reader(
        "VLLM_ILU_V41_ALLREDUCE_MHC_POST", "1", legacy=True
    ),
    # FP8 host-wire staging / xfer debug. Prefer VLLM_ILU_FP8_*; honour
    # pre-existing VLLM_FP8_* launchers via legacy=.
    "VLLM_ILU_FP8_STAGE_PROF": _bool_reader(
        "VLLM_ILU_FP8_STAGE_PROF", "0", legacy=True
    ),
    "VLLM_ILU_FP8_STAGE_PROF_INTERVAL": _float_reader(
        "VLLM_ILU_FP8_STAGE_PROF_INTERVAL",
        10.0,
        minimum=0.0,
        legacy=True,
        raise_error=True,
    ),
    "VLLM_ILU_FP8_STAGE_PROF_DIR": _str_reader(
        "VLLM_ILU_FP8_STAGE_PROF_DIR",
        "/workspace/scripts/logs/fp8_stage_prof",
        legacy=True,
    ),
    "VLLM_ILU_FP8_STAGE_PROF_STRICT": _bool_reader(
        "VLLM_ILU_FP8_STAGE_PROF_STRICT", "0", legacy=True
    ),
    "VLLM_ILU_FP8_XFER_TRACE": _bool_reader(
        "VLLM_ILU_FP8_XFER_TRACE", "0", legacy=True
    ),
    "VLLM_ILU_FP8_XFER_TRACE_DIR": _str_reader(
        "VLLM_ILU_FP8_XFER_TRACE_DIR",
        "/workspace/scripts/logs/fp8_xfer_trace",
        legacy=True,
    ),
    # Appended vs 1d9238b9 (refactor / not in that tree order).
    # VLLM_ILU_V41_PREFILL_FUSED_Q: tombstone in will-deprecate block.
    # VLLM_NIXL_DEVICE_MAPPING: community-style OS key via os.getenv in
    # opt_nixl (same family as VLLM_NIXL_SIDE_CHANNEL_*); not registered here.
}


_dsv41_perf_requested = _bool_reader("VLLM_ILU_DSV41_PERF", "0")


_ILU_CANONICAL_ONLY_ENV_VARS: dict[str, Callable[[], Any]] = {
    "VLLM_ILU_LINEAR_FP8": _bool_reader("VLLM_ILU_LINEAR_FP8", "0"),
    "VLLM_ILU_LINEAR_FP8_GEMM_MIN_M": _int_reader(
        "VLLM_ILU_LINEAR_FP8_GEMM_MIN_M", 16, minimum=1
    ),
    "VLLM_ILU_LM_HEAD_FP8": _bool_reader("VLLM_ILU_LM_HEAD_FP8", "0"),
    "VLLM_ILU_AUDIO_LAYERNORM_IXF": _bool_reader("VLLM_ILU_AUDIO_LAYERNORM_IXF", "1"),
    "VLLM_ILU_MOE_RUNTIME_LAYOUT": _str_reader(
        "VLLM_ILU_MOE_RUNTIME_LAYOUT",
        None,
        upper=True,
        valid=("NN", "TN"),
    ),
    # Opt in to supported NN MoE W4A8 GEMV perf kernels; layout is separate.
    "VLLM_ILU_MOE_W4A8_GEMV_PERF": _bool_reader("VLLM_ILU_MOE_W4A8_GEMV_PERF", "0"),
    "VLLM_ILU_GLM5NEXT_MHC_DECODE_SPLITK": _bool_reader(
        "VLLM_ILU_GLM5NEXT_MHC_DECODE_SPLITK", "0"
    ),
    "VLLM_ILU_GLM5NEXT_DRAFT_HEAD_W8A8": _bool_reader(
        "VLLM_ILU_GLM5NEXT_DRAFT_HEAD_W8A8", "1"
    ),
    "VLLM_ILU_GLM5NEXT_MLA_PROJ_W8A8": _bool_reader(
        "VLLM_ILU_GLM5NEXT_MLA_PROJ_W8A8", "1"
    ),
    "VLLM_ILU_GLM5NEXT_KDA_PROJ_W8A8": _bool_reader(
        "VLLM_ILU_GLM5NEXT_KDA_PROJ_W8A8", "1"
    ),
    "VLLM_ILU_GLM5NEXT_MLA_POOL4_DECODE": _bool_reader(
        "VLLM_ILU_GLM5NEXT_MLA_POOL4_DECODE", "1"
    ),
    "VLLM_ILU_GLM5NEXT_GATHER_BEFORE_GATE": _bool_reader(
        "VLLM_ILU_GLM5NEXT_GATHER_BEFORE_GATE", "1"
    ),
    # Unset/blank -> None. Legacy unprefixed ILU_GLM5_PROFILE is no longer read.
    "VLLM_ILU_GLM5_PROFILE": _str_reader("VLLM_ILU_GLM5_PROFILE", None),
    "VLLM_ILU_GLM5_FP8_ATTN": _bool_reader("VLLM_ILU_GLM5_FP8_ATTN", "0"),
    # VLLM_ILU_INDEXER_KV_DTYPE: installed in the will-deprecate block below.
    "VLLM_ILU_HYV4_FUSE_IHC": _bool_reader("VLLM_ILU_HYV4_FUSE_IHC", "1"),
    "VLLM_ILU_HYV4_NATIVE_MROPE": _bool_reader("VLLM_ILU_HYV4_NATIVE_MROPE", "1"),
    "VLLM_ILU_HYV4_FUSE_INDEXER_K": _bool_reader("VLLM_ILU_HYV4_FUSE_INDEXER_K", "1"),
    "VLLM_ILU_HYV4_FUSE_KV_UP": _bool_reader("VLLM_ILU_HYV4_FUSE_KV_UP", "1"),
    "VLLM_ILU_HYV4_FUSE_KV_UP_GATE": _bool_reader("VLLM_ILU_HYV4_FUSE_KV_UP_GATE", "1"),
    "VLLM_ILU_HYV4_FUSE_MLA_KV": _bool_reader("VLLM_ILU_HYV4_FUSE_MLA_KV", "1"),
    # Onto-only extras (appended for review vs unify tip).
    "VLLM_ILU_HYV4_FUSE_IHC_NORM": _bool_reader("VLLM_ILU_HYV4_FUSE_IHC_NORM", "1"),
    "VLLM_ILU_HYV4_FUSE_QA_NORM_QUANT": _bool_reader(
        "VLLM_ILU_HYV4_FUSE_QA_NORM_QUANT", "1"
    ),
    "VLLM_ILU_HYV4_FUSE_MLA_REMAP": _bool_reader("VLLM_ILU_HYV4_FUSE_MLA_REMAP", "1"),
    "VLLM_ILU_HYV4_PP_OFFLOAD_FIRST_INDEXER": _bool_reader(
        "VLLM_ILU_HYV4_PP_OFFLOAD_FIRST_INDEXER", "0"
    ),
    # raise_error so hy_v4 call sites can except ValueError and fail closed.
    "VLLM_ILU_HYV4_PP_OFFLOAD_RATIO": _float_reader(
        "VLLM_ILU_HYV4_PP_OFFLOAD_RATIO", 0.42, minimum=0.0, raise_error=True
    ),
    "VLLM_ILU_HYV4_PP_OFFLOAD_MIN_TOKENS": _int_reader(
        "VLLM_ILU_HYV4_PP_OFFLOAD_MIN_TOKENS", 256, minimum=0, raise_error=True
    ),
    "VLLM_ILU_HYV4_PP_OFFLOAD_MIN_HALF_TOKENS": _int_reader(
        "VLLM_ILU_HYV4_PP_OFFLOAD_MIN_HALF_TOKENS", 88, minimum=0, raise_error=True
    ),
    "VLLM_ILU_HYV4_PP_PACK_TENSORS": _bool_reader("VLLM_ILU_HYV4_PP_PACK_TENSORS", "1"),
    # Prefer VLLM_ILU_HYV4_PP_ACT_FP8; VLLM_ILU_PP_ACT_FP8_FUSED is legacy.
    "VLLM_ILU_HYV4_PP_ACT_FP8": _bool_reader_names(
        "VLLM_ILU_HYV4_PP_ACT_FP8",
        "VLLM_ILU_PP_ACT_FP8_FUSED",
        default="0",
    ),
    # Prefer VLLM_ILU_HYV4_IHC_FP8_RES; VLLM_ILU_IHC_FP8_RES is legacy.
    "VLLM_ILU_HYV4_IHC_FP8_RES": _bool_reader_names(
        "VLLM_ILU_HYV4_IHC_FP8_RES",
        "VLLM_ILU_IHC_FP8_RES",
        default="0",
    ),
    "VLLM_ILU_HYV4_STAGE_TIMER": _bool_reader("VLLM_ILU_HYV4_STAGE_TIMER", "0"),
    "VLLM_ILU_HYV4_STAGE_TIMER_STEPS": _int_reader(
        "VLLM_ILU_HYV4_STAGE_TIMER_STEPS", 8, minimum=0, raise_error=True
    ),
    # VLLM_ILU_HYV4_DSA_FP8_KV_SCALE{,_PATH}: tombstone in will-deprecate.
    # Shared MXFP4 MoE prequant; legacy alias HYV4_MOE_EXPAND_PREQUANT.
    "VLLM_ILU_MXFP4_MOE_PREQUANT": _bool_reader_names(
        "VLLM_ILU_MXFP4_MOE_PREQUANT",
        "VLLM_ILU_HYV4_MOE_EXPAND_PREQUANT",
        default="0",
    ),
    "VLLM_ILU_CUDAGRAPH_ASYNC_REPLAY": _bool_reader(
        "VLLM_ILU_CUDAGRAPH_ASYNC_REPLAY", "0", raise_error=True
    ),
    "VLLM_ILU_COMPACT_RAGGED_GATHER": _bool_reader(
        "VLLM_ILU_COMPACT_RAGGED_GATHER", "0", raise_error=True
    ),
    "VLLM_ILU_FUSE_EP_COMBINE": _bool_reader("VLLM_ILU_FUSE_EP_COMBINE", "0"),
    "VLLM_ILU_E25_COMPACT_ENGRAM": _bool_reader(
        "VLLM_ILU_E25_COMPACT_ENGRAM", "0", raise_error=True
    ),
    "VLLM_ILU_ONCHIP_CHECK": _bool_reader("VLLM_ILU_ONCHIP_CHECK", "0"),
    "VLLM_ILU_ONCHIP_CHECK_LEVEL_MASK": _int_reader(
        "VLLM_ILU_ONCHIP_CHECK_LEVEL_MASK", 0
    ),
    "VLLM_ILU_ONCHIP_CHECK_KMSG": _bool_reader("VLLM_ILU_ONCHIP_CHECK_KMSG", "0"),
    "VLLM_ILU_ONCHIP_CHECK_STARTUP_RETRIES": _int_reader(
        "VLLM_ILU_ONCHIP_CHECK_STARTUP_RETRIES", 2, minimum=0
    ),
    "VLLM_ILU_ONCHIP_CHECK_RETRY_DELAY_MS": _float_reader(
        "VLLM_ILU_ONCHIP_CHECK_RETRY_DELAY_MS", 100.0, minimum=0.0, raise_error=True
    ),
    "VLLM_ILU_ONCHIP_CHECK_INCOMPLETE_LOG_INTERVAL": _int_reader(
        "VLLM_ILU_ONCHIP_CHECK_INCOMPLETE_LOG_INTERVAL", 100, minimum=1
    ),
    "VLLM_ILU_HBM_ECC_CHECK": _bool_reader("VLLM_ILU_HBM_ECC_CHECK", "0"),
    "VLLM_ILU_HBM_ECC_POLL_INTERVAL_MS": _float_reader(
        "VLLM_ILU_HBM_ECC_POLL_INTERVAL_MS", 1000.0, minimum=0.0, raise_error=True
    ),
    "VLLM_ILU_HBM_ECC_HEARTBEAT_TIMEOUT_MS": _float_reader(
        "VLLM_ILU_HBM_ECC_HEARTBEAT_TIMEOUT_MS",
        5000.0,
        minimum=0.0,
        raise_error=True,
    ),
    "VLLM_ILU_HBM_ECC_MAX_QUERY_FAILURES": _int_reader(
        "VLLM_ILU_HBM_ECC_MAX_QUERY_FAILURES", 3, minimum=1
    ),
    "VLLM_ILU_HBM_ECC_KMSG": _bool_reader("VLLM_ILU_HBM_ECC_KMSG", "0"),
    "VLLM_ILU_HBM_ECC_KILL_PROCESS_GROUP": _bool_reader(
        "VLLM_ILU_HBM_ECC_KILL_PROCESS_GROUP", "0"
    ),
    "VLLM_ILU_DS41_DECODE_KV_RESTORE": _bool_reader(
        "VLLM_ILU_DS41_DECODE_KV_RESTORE", "0"
    ),
    "VLLM_ILU_DS41_GROUPED_INT8_O_PROJ": _bool_reader(
        "VLLM_ILU_DS41_GROUPED_INT8_O_PROJ", "1"
    ),
    "VLLM_ILU_DS41_IVCORE30_FP8_WOA_INT8": _bool_reader(
        "VLLM_ILU_DS41_IVCORE30_FP8_WOA_INT8", "0"
    ),
    "VLLM_ILU_DSV41_PERF": lambda: _dsv41_perf_requested() and is_ivcore30(),
    "VLLM_ILU_DSV41_ONLINE_EPLB": _bool_reader("VLLM_ILU_DSV41_ONLINE_EPLB", "1"),
    "VLLM_ILU_DS41_WOA_INPUT_MODE": _str_reader(
        "VLLM_ILU_DS41_WOA_INPUT_MODE", "reader_int8"
    ),
    "VLLM_ILU_DS41_PRODUCER_TAIL_FFN": _bool_reader(
        "VLLM_ILU_DS41_PRODUCER_TAIL_FFN", "0"
    ),
    "VLLM_ILU_DS4_CANDIDATE_FILTER": _bool_reader("VLLM_ILU_DS4_CANDIDATE_FILTER", "0"),
    "VLLM_ILU_DS41_COMPRESSED_KV_FORMAT": _str_reader(
        "VLLM_ILU_DS41_COMPRESSED_KV_FORMAT", "none"
    ),
    "VLLM_ILU_DS41_INDEXER_KV_LAYOUT": _str_reader(
        "VLLM_ILU_DS41_INDEXER_KV_LAYOUT", "legacy"
    ),
    "VLLM_ILU_FLASH_ATTN_QUANT_TYPE": _str_reader(
        "VLLM_ILU_FLASH_ATTN_QUANT_TYPE", "", upper=True
    ),
    "VLLM_ILU_FLASH_ATTN_TOTAL_KV_HEADS": _int_reader(
        "VLLM_ILU_FLASH_ATTN_TOTAL_KV_HEADS", -1, raise_error=True
    ),
    "VLLM_ILU_MLA_ATTN_QUANT_TYPE": _str_reader(
        "VLLM_ILU_MLA_ATTN_QUANT_TYPE", "", upper=True
    ),
    "VLLM_ILU_MLA_CHUNKED_PREFILL_MAX_WS_SIZE": _int_reader(
        "VLLM_ILU_MLA_CHUNKED_PREFILL_MAX_WS_SIZE", 0, raise_error=True
    ),
    "VLLM_ILU_FLASH_ATTN_V_SCALE_PATH": _str_reader(
        "VLLM_ILU_FLASH_ATTN_V_SCALE_PATH", ""
    ),
    "VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH": _str_reader(
        "VLLM_ILU_FLASH_ATTN_FP8_SCALE_PATH", ""
    ),
    # Empty defaults; resolve in ilu_nixl_common.addrs:
    # PROXY -> is_set + IXLLM_ADDR_PD; SERVER -> is_set only; SCHEDULER -> localhost.
    "VLLM_ILU_NIXL_PROXY_ADDR": _str_reader("VLLM_ILU_NIXL_PROXY_ADDR", ""),
    "VLLM_ILU_NIXL_SCHEDULER_ADDR": _str_reader("VLLM_ILU_NIXL_SCHEDULER_ADDR", ""),
    "VLLM_ILU_NIXL_FORCE_PER_RANK_SEND": _bool_reader(
        "VLLM_ILU_NIXL_FORCE_PER_RANK_SEND", "0"
    ),
    "VLLM_ILU_NIXL_SERVER_ADDR": _str_reader("VLLM_ILU_NIXL_SERVER_ADDR", ""),
    # When unset, call sites use is_set() and fall back to kv_transfer config.
    "VLLM_ILU_NIXL_IO_THREAD": _bool_reader("VLLM_ILU_NIXL_IO_THREAD", "1"),
    # Optional path to a libibverbs provider .so preloaded before NIXL/UCX init.
    "VLLM_ILU_NIXL_UCX_PROVIDER": _str_reader("VLLM_ILU_NIXL_UCX_PROVIDER", ""),
    "VLLM_ILU_LINEAR_BACKEND": _linear_backend,
    "VLLM_ILU_DP_LB_EXACT_INFLIGHT": _bool_reader("VLLM_ILU_DP_LB_EXACT_INFLIGHT", "0"),
    "VLLM_ILU_DEEPEP_USE_INT8": _bool_reader("VLLM_ILU_DEEPEP_USE_INT8", "0"),
    "VLLM_ILU_DISABLE_DEEPEP": _bool_reader("VLLM_ILU_DISABLE_DEEPEP", "0"),
    "VLLM_ILU_DEEPEP_USE_SCATTER": _bool_reader("VLLM_ILU_DEEPEP_USE_SCATTER", "1"),
    "VLLM_ILU_LL_FUSED_AG_AR": _bool_reader("VLLM_ILU_LL_FUSED_AG_AR", "1"),
    "VLLM_ILU_DECODE_EP_BACKEND": _decode_ep_backend,
    "VLLM_ILU_DP_ROUND_ROBIN_LB": _dp_round_robin_lb,
    "VLLM_ILU_DP_ROUND_ROBIN_LB_FILE": _str_reader(
        "VLLM_ILU_DP_ROUND_ROBIN_LB_FILE", ""
    ),
    "VLLM_ILU_DP_ENABLE_SYNC_PREFILLS": _bool_reader(
        "VLLM_ILU_DP_ENABLE_SYNC_PREFILLS",
        lambda: "1" if _hybrid_dp_sync_prefills_default() else "0",
    ),
    "VLLM_ILU_DP_SYNC_READY_REPLAY": _bool_reader(
        "VLLM_ILU_DP_SYNC_READY_REPLAY",
        "0",
    ),
    "VLLM_ILU_DP_PREFILL_REARM": _bool_reader("VLLM_ILU_DP_PREFILL_REARM", "1"),
    "VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS": _int_reader(
        "VLLM_ILU_DP_PREFILL_MAX_DEFER_STEPS", 8, minimum=0, raise_error=True
    ),
    "VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS": _float_reader(
        "VLLM_ILU_DP_MAX_REPLACEMENT_WAIT_MS",
        lambda: 5.0 if _hybrid_dp_sync_prefills_default() else 0.0,
        minimum=0.0,
        raise_error=True,
    ),
    "VLLM_ILU_MOE_EP_LL_MOE_ALGO": _str_reader(
        "VLLM_ILU_MOE_EP_LL_MOE_ALGO", "GEMV", upper=True
    ),
    "VLLM_ILU_PP_PREFILL_COALESCE_MS": _float_reader(
        "VLLM_ILU_PP_PREFILL_COALESCE_MS", 0.0, minimum=0.0, raise_error=True
    ),
    "VLLM_ILU_PP_MAX_CONCURRENT_BATCHES": _int_reader(
        "VLLM_ILU_PP_MAX_CONCURRENT_BATCHES", 0, minimum=0
    ),
    "VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P": _bool_reader(
        "VLLM_ILU_ENABLE_V2_PP_TOKEN_P2P", "0"
    ),
    "VLLM_ILU_PP_SYNC_SENDRECV": _bool_reader("VLLM_ILU_PP_SYNC_SENDRECV", "1"),
    "VLLM_ILU_REJECTION_SAMPLER_MAX_CHUNK_BYTES": _int_reader(
        "VLLM_ILU_REJECTION_SAMPLER_MAX_CHUNK_BYTES",
        128 * 1024 * 1024,
        minimum=1,
    ),
    "VLLM_ILU_FUSE_NORM_QUANT": _bool_reader("VLLM_ILU_FUSE_NORM_QUANT", "1"),
    "VLLM_ILU_FUSE_MOE_W13": _bool_reader("VLLM_ILU_FUSE_MOE_W13", "1"),
    "VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV": _bool_reader(
        "VLLM_ILU_GLM_DSA_RMS_ROPE_FP8_KV", "1"
    ),
    "VLLM_ILU_MOE_DECODE_PREQUANT_FP8": _bool_reader(
        "VLLM_ILU_MOE_DECODE_PREQUANT_FP8", "1"
    ),
    "VLLM_ILU_GLM_MTP_FP8_LM_HEAD": _bool_reader("VLLM_ILU_GLM_MTP_FP8_LM_HEAD", "1"),
    "VLLM_ILU_GLM_DSA_FP8_ABSORB_UP": _bool_reader(
        "VLLM_ILU_GLM_DSA_FP8_ABSORB_UP", "1"
    ),
    "VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS": _bool_reader(
        "VLLM_ILU_GLM_DSA_NATIVE_MQA_LOGITS", "0"
    ),
    "VLLM_ILU_GLM_DSA_TOPK_CONVERT_CACHE": _bool_reader(
        "VLLM_ILU_GLM_DSA_TOPK_CONVERT_CACHE", "1"
    ),
    # GLM first, then V41 synonym (os_keys). V41 also tombstoned below.
    "VLLM_ILU_GLM_LL_SHARED_DISPATCH_OVERLAP": _bool_reader_names(
        "VLLM_ILU_GLM_LL_SHARED_DISPATCH_OVERLAP",
        "VLLM_ILU_V41_LL_SHARED_DISPATCH_OVERLAP",
        default="0",
    ),
    "VLLM_ILU_V41_IXMM_LL_DECODE": _bool_reader("VLLM_ILU_V41_IXMM_LL_DECODE", "0"),
    # VLLM_ILU_V41_LL_SHARED_DISPATCH_OVERLAP: tombstone in will-deprecate.
    # DeepSeek-V4.1 eager Prefill/Mixed packed INT8 dispatch (512-byte rank
    # alignment) for ivcore11 W4A8 v2 experts (online IxInfer NN v2 and
    # offline compressed-tensors TN v2). Distinct from the decode-only
    # VLLM_ILU_V41_PACKED_FP8_DISPATCH and VLLM_ILU_V41_PACKED_INT8_DISPATCH
    # switches.
    "VLLM_ILU_V41_PACKED_PREFILL_DISPATCH": _bool_reader(
        "VLLM_ILU_V41_PACKED_PREFILL_DISPATCH", "0"
    ),
    "VLLM_ILU_DP_VOCAB_GROUP_SIZE": _int_reader(
        "VLLM_ILU_DP_VOCAB_GROUP_SIZE", 0, minimum=0
    ),
    "VLLM_ILU_GLM_SAMPLING_MODE": _str_reader(
        "VLLM_ILU_GLM_SAMPLING_MODE",
        "off",
        lower=True,
        valid=("off", "sorted", "radix"),
    ),
    "VLLM_ILU_GLM_MOE_PREPARE_FUSION": _bool_reader(
        "VLLM_ILU_GLM_MOE_PREPARE_FUSION", "0"
    ),
    "VLLM_ILU_GLM_DSA_PREPARE_FUSION": _bool_reader(
        "VLLM_ILU_GLM_DSA_PREPARE_FUSION", "0"
    ),
    "VLLM_ILU_MOE_AG_SHARED_OVERLAP": _bool_reader(
        "VLLM_ILU_MOE_AG_SHARED_OVERLAP", "0"
    ),
    "VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP": _bool_reader(
        "VLLM_ILU_MOE_SHARED_ROUTED_OVERLAP", "0"
    ),
    "VLLM_ILU_GLM_DSA_INDEXER_PREPARE_FUSION": _bool_reader(
        "VLLM_ILU_GLM_DSA_INDEXER_PREPARE_FUSION", "1"
    ),
    # GLM first, then HYV4 synonym (os_keys). HYV4 also tombstoned below.
    "VLLM_ILU_GLM_DSA_FP8_KV_SCALE": _str_reader_names(
        "VLLM_ILU_GLM_DSA_FP8_KV_SCALE",
        "VLLM_ILU_HYV4_DSA_FP8_KV_SCALE",
    ),
    "VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH": _str_reader_names(
        "VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH",
        "VLLM_ILU_HYV4_DSA_FP8_KV_SCALE_PATH",
    ),
    # Unset/blank → None (auto-scale in patch_message_queue). Explicit 0 keeps
    # the community default of 10 and disables ILU auto-scale.
    "VLLM_ILU_MQ_MAX_CHUNKS": _int_reader(
        "VLLM_ILU_MQ_MAX_CHUNKS", None, minimum=0, raise_error=True
    ),
    "VLLM_ILU_RAY_NUM_CPUS": _int_reader("VLLM_ILU_RAY_NUM_CPUS", 16, minimum=1),
    # Optional per-process PyTorch CUDA caching allocator memory fraction in
    # (0, 1]. Unset/blank -> None (leave PyTorch default untouched).
    # Applied in IluWorker.init_device() via
    # torch.cuda.set_per_process_memory_fraction().
    # Note: lowering this only caps the PyTorch caching allocator; vLLM does
    # not automatically shrink its KV cache budget (physical total_memory *
    # gpu_memory_utilization). Also lower --gpu-memory-utilization when a
    # smaller automatic KV cache budget is needed.
    # (0, 1]; unset/blank -> None. 0 is rejected (baseline exclusive lower bound).
    "VLLM_ILU_CUDA_MEM_FRACTION": _cuda_mem_fraction_reader(),
    # Temporary UMD guard-page workaround: disabled by default and auto-enabled
    # on ivcore11 (MR) only when VLLM_ILU_V41_IXMM_LL_DECODE=1.
    "VLLM_ILU_MALLOC_TAIL_PAD": _malloc_tail_pad_enabled,
    # Appended vs 1d9238b9 (refactor / not in that tree order).
    "VLLM_ILU_BACKEND_IMPORT_GUARD": _bool_reader("VLLM_ILU_BACKEND_IMPORT_GUARD", "1"),
    "VLLM_ILU_DS41_INDEXER_PREFIX_SUBPAGE": _bool_reader(
        "VLLM_ILU_DS41_INDEXER_PREFIX_SUBPAGE", "1", raise_error=True
    ),
    "VLLM_ILU_ENGRAM_LINEAR": _bool_reader("VLLM_ILU_ENGRAM_LINEAR", "0"),
    "VLLM_ILU_GDN_IXFORMER_SPEC": _bool_reader("VLLM_ILU_GDN_IXFORMER_SPEC", "1"),
    "VLLM_ILU_HMA_MODEL_COMMIT_HASH": _str_reader("VLLM_ILU_HMA_MODEL_COMMIT_HASH"),
    "VLLM_ILU_PD_PREFILL_FULL_DEPTH": _bool_reader(
        "VLLM_ILU_PD_PREFILL_FULL_DEPTH", "0"
    ),
    "VLLM_ILU_V41_DISABLE_ENGRAM": _bool_reader("VLLM_ILU_V41_DISABLE_ENGRAM", "0"),
    "VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2": _bool_reader(
        "VLLM_ILU_V41_REMOTE_REPLAY_ALIGN2", "1"
    ),
    # Mooncake / KV-event (was getenv-only; register for validate_environ).
    "VLLM_ILU_MOONCAKE_AUTO_KV_EVENTS": _bool_reader(
        "VLLM_ILU_MOONCAKE_AUTO_KV_EVENTS", "1"
    ),
    "VLLM_ILU_MOONCAKE_KV_EVENTS_ENDPOINT": _str_reader(
        "VLLM_ILU_MOONCAKE_KV_EVENTS_ENDPOINT", "tcp://0.0.0.0:0"
    ),
    "VLLM_ILU_MOONCAKE_KV_EVENTS_TOPIC": _str_reader(
        "VLLM_ILU_MOONCAKE_KV_EVENTS_TOPIC", ""
    ),
    "VLLM_ILU_KV_POOL_METRICS_URL": _str_reader("VLLM_ILU_KV_POOL_METRICS_URL", ""),
    "VLLM_ILU_KV_OFFLOAD_SHARED": _str_reader(
        "VLLM_ILU_KV_OFFLOAD_SHARED", "", lower=True
    ),
}


# --- will deprecate (synonym window; remove in a later release) ---
# Old INDEXER OS keys feed the *canonical* attribute. No ``os_keys`` —
# ``is_set(INDEXER)`` remains global-only (presence ≠ merged value).
# PREFILL_FUSED_Q tombstone; FUSED_Q_QUANT keeps OR'ing it until next release.
# HYV4 DSA scale{,_PATH} tombstone; GLM reader keeps synonym via os_keys.
# V41 LL shared-dispatch overlap tombstone; GLM reader keeps synonym.
_INDEXER_KV_DTYPE = "VLLM_ILU_INDEXER_KV_DTYPE"
_INDEXER_KV_DTYPE_V41 = "VLLM_ILU_V41_INDEXER_KV_DTYPE"
_INDEXER_KV_DTYPE_DS4 = "VLLM_ILU_DS4_INDEXER_KV_DTYPE"
_PREFILL_FUSED_Q = "VLLM_ILU_V41_PREFILL_FUSED_Q"
_GLM_DSA_FP8_KV_SCALE = "VLLM_ILU_GLM_DSA_FP8_KV_SCALE"
_GLM_DSA_FP8_KV_SCALE_PATH = "VLLM_ILU_GLM_DSA_FP8_KV_SCALE_PATH"
_HYV4_DSA_FP8_KV_SCALE = "VLLM_ILU_HYV4_DSA_FP8_KV_SCALE"
_HYV4_DSA_FP8_KV_SCALE_PATH = "VLLM_ILU_HYV4_DSA_FP8_KV_SCALE_PATH"
_GLM_LL_SHARED_DISPATCH_OVERLAP = "VLLM_ILU_GLM_LL_SHARED_DISPATCH_OVERLAP"
_V41_LL_SHARED_DISPATCH_OVERLAP = "VLLM_ILU_V41_LL_SHARED_DISPATCH_OVERLAP"

# Single source for "old → canonical" warn text (tombstone readers + legacy path).
_DEPRECATED_REPLACEMENTS: dict[str, str | None] = {
    _INDEXER_KV_DTYPE_V41: _INDEXER_KV_DTYPE,
    _INDEXER_KV_DTYPE_DS4: _INDEXER_KV_DTYPE,
    _PREFILL_FUSED_Q: _FUSED_Q_QUANT,
    _HYV4_DSA_FP8_KV_SCALE: _GLM_DSA_FP8_KV_SCALE,
    _HYV4_DSA_FP8_KV_SCALE_PATH: _GLM_DSA_FP8_KV_SCALE_PATH,
    _V41_LL_SHARED_DISPATCH_OVERLAP: _GLM_LL_SHARED_DISPATCH_OVERLAP,
}

# Same pattern as PREFILL: tombstone readers are OR'd into the canonical
# value. Do **not** use ``_str_reader_names`` here — that would put V41/DS4 on
# ``os_keys`` and make ``is_set(INDEXER)`` true when only an old key is set.
_indexer_kv_dtype_v41 = _deprecated_str_reader(
    _INDEXER_KV_DTYPE_V41, lower=True, legacy=True
)
_indexer_kv_dtype_ds4 = _deprecated_str_reader(_INDEXER_KV_DTYPE_DS4, lower=True)
_indexer_kv_dtype_global = _str_reader(_INDEXER_KV_DTYPE, "", lower=True)


def _indexer_kv_dtype_os_read() -> str:
    """Canonical value: V41 (legacy) → DS4 → global → \"\"."""
    return (
        _indexer_kv_dtype_v41()
        or _indexer_kv_dtype_ds4()
        or _indexer_kv_dtype_global()
        or ""
    )


# Canonical-only: do **not** put this in ``_ILU_ENV_VARS`` or a mechanical
# ``VLLM_INDEXER_KV_DTYPE`` alias appears that never participates in the merge.
_ILU_CANONICAL_ONLY_ENV_VARS[_INDEXER_KV_DTYPE] = _indexer_kv_dtype_os_read


def indexer_kv_dtype_global_override() -> str:
    """``VLLM_ILU_INDEXER_KV_DTYPE`` OS value only (no V41/DS4 synonyms).

    GLM5Next uses this so leftover V41/DS4 exports do not override an explicit
    global knob (or the model default when the global key is unset).
    """
    return _indexer_kv_dtype_global() or ""


_v41_prefill_fused_q = _deprecated_bool_reader(
    _PREFILL_FUSED_Q, default="0", legacy=True
)

_v41_ll_shared_dispatch_overlap = _deprecated_bool_reader(
    _V41_LL_SHARED_DISPATCH_OVERLAP, default="0"
)

_ILU_DEPRECATED_ENV_VARS: dict[str, Callable[[], Any]] = {
    _INDEXER_KV_DTYPE_V41: _indexer_kv_dtype_v41,
    _INDEXER_KV_DTYPE_DS4: _indexer_kv_dtype_ds4,
    _PREFILL_FUSED_Q: _v41_prefill_fused_q,
    _HYV4_DSA_FP8_KV_SCALE: _deprecated_str_reader(_HYV4_DSA_FP8_KV_SCALE),
    _HYV4_DSA_FP8_KV_SCALE_PATH: _deprecated_str_reader(_HYV4_DSA_FP8_KV_SCALE_PATH),
    _V41_LL_SHARED_DISPATCH_OVERLAP: _v41_ll_shared_dispatch_overlap,
}
# --- end will deprecate ---


# Legacy VLLM_* aliases -> same reader as the canonical name. Keeps existing
# `envs.VLLM_X` call sites working. Also cover deprecated names that shipped
# with legacy=True so validate_environ still accepts VLLM_V41_INDEXER_KV_DTYPE.
# Each alias entry is wrapped so reading via the alias name warns when that OS
# key is set.
_HAND_ALIAS_REPLACEMENTS: dict[str, str] = {
    "VLLM_ILU_PP_ACT_FP8_FUSED": "VLLM_ILU_HYV4_PP_ACT_FP8",
    "VLLM_ILU_IHC_FP8_RES": "VLLM_ILU_HYV4_IHC_FP8_RES",
    "VLLM_ILU_HYV4_MOE_EXPAND_PREQUANT": "VLLM_ILU_MXFP4_MOE_PREQUANT",
}


def _alias_replacement(alias: str) -> str:
    """Canonical name shown in the alias deprecation warning."""
    hand = _HAND_ALIAS_REPLACEMENTS.get(alias)
    if hand is not None:
        return hand
    if alias.startswith("VLLM_") and not alias.startswith("VLLM_ILU_"):
        ilu = "VLLM_ILU_" + alias[len("VLLM_") :]
        return _DEPRECATED_REPLACEMENTS.get(ilu, ilu)
    return alias


def _wrap_alias_reader(alias: str, reader: Callable[[], Any]) -> Callable[[], Any]:
    """Warn once when ``alias`` OS key is set, then delegate to ``reader``."""
    replacement = _alias_replacement(alias)

    def read() -> Any:
        if _env_get(alias) is not None:
            _warn_deprecated_once(alias, replacement)
        return reader()

    # Do not copy ``legacy`` / ``os_keys``: ``is_set(alias)`` must check the
    # alias OS key only (copying ``legacy`` would invent ``VLLM_E_*`` keys).
    read.__wrapped__ = reader  # type: ignore[attr-defined]
    return read


_ILU_ENV_ALIASES: dict[str, Callable[[], Any]] = {
    _legacy_name(canonical): reader for canonical, reader in _ILU_ENV_VARS.items()
}
for _dep_name, _dep_reader in _ILU_DEPRECATED_ENV_VARS.items():
    if getattr(_dep_reader, "legacy", False):
        _ILU_ENV_ALIASES[_legacy_name(_dep_name)] = _dep_reader

# Hand-renamed VLLM_ILU_* names (same readers as HYV4 / MXFP4 canonical).
_ILU_ENV_ALIASES["VLLM_ILU_PP_ACT_FP8_FUSED"] = _ILU_CANONICAL_ONLY_ENV_VARS[
    "VLLM_ILU_HYV4_PP_ACT_FP8"
]
_ILU_ENV_ALIASES["VLLM_ILU_IHC_FP8_RES"] = _ILU_CANONICAL_ONLY_ENV_VARS[
    "VLLM_ILU_HYV4_IHC_FP8_RES"
]
_ILU_ENV_ALIASES["VLLM_ILU_HYV4_MOE_EXPAND_PREQUANT"] = _ILU_CANONICAL_ONLY_ENV_VARS[
    "VLLM_ILU_MXFP4_MOE_PREQUANT"
]

_ILU_ENV_ALIASES = {
    alias: _wrap_alias_reader(alias, reader)
    for alias, reader in _ILU_ENV_ALIASES.items()
}


# Plugin / feature toggles kept out of the main ILU tables (no legacy alias).
# Most call sites now read via this module's readers; registering here also
# keeps Platform.validate_environ from warning about unknown VLLM_* keys.
# Early-bootstrap names that may still touch os.environ before apply():
#   VLLM_ILU_PATCH_CHECK_* / VLLM_ILU_PATCH_VERBOSE
#       -> vllm_iluvatar/ilu_patch/general_patch.py
#   VLLM_ILUVATAR_ENABLE_STARTUP_PATCH
#       -> vllm_iluvatar/__init__.py (STARTUP_PATCH_ENV)
_ILU_GUARD_ENV_VARS: dict[str, Callable[[], Any]] = {
    "VLLM_ILU_ENABLE_FLY_REJECTION": _bool_reader("VLLM_ILU_ENABLE_FLY_REJECTION", "0"),
    "VLLM_ILU_TOP_P_BF16_SORT": _bool_reader("VLLM_ILU_TOP_P_BF16_SORT", "1"),
    "VLLM_ILU_TOP_P_BF16_HIST": _bool_reader("VLLM_ILU_TOP_P_BF16_HIST", "0"),
    "VLLM_ILU_PD_PREFILL_KV_ONLY": _bool_reader("VLLM_ILU_PD_PREFILL_KV_ONLY", "1"),
    "VLLM_ILU_DSPARK_FUSED_MARKOV": _bool_reader("VLLM_ILU_DSPARK_FUSED_MARKOV", "1"),
    "VLLM_ILU_DSPARK_BACKBONE_CG": _bool_reader("VLLM_ILU_DSPARK_BACKBONE_CG", "1"),
    "VLLM_ILU_MERGE_DP_SYNC": _bool_reader("VLLM_ILU_MERGE_DP_SYNC", "1"),
    "VLLM_ILU_PATCH_CHECK_SIGNATURE": _bool_reader(
        "VLLM_ILU_PATCH_CHECK_SIGNATURE", "1"
    ),
    "VLLM_ILU_PATCH_CHECK_FINGERPRINT": _bool_reader(
        "VLLM_ILU_PATCH_CHECK_FINGERPRINT", "1"
    ),
    "VLLM_ILU_PATCH_VERBOSE": _bool_reader("VLLM_ILU_PATCH_VERBOSE", "0"),
    "VLLM_ILUVATAR_ENABLE_STARTUP_PATCH": _bool_reader(
        "VLLM_ILUVATAR_ENABLE_STARTUP_PATCH", "0"
    ),
    "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED": _bool_reader(
        "VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED", "0"
    ),
}


# After apply(), attribute access goes through vllm.envs so community
# enable_envs_cache() freezes both `vllm.envs.X` and `vllm_iluvatar.envs.X`.
_applied = False


def _registered_readers() -> tuple[dict[str, Callable[[], Any]], ...]:
    return (
        _ILU_ENV_VARS,
        _ILU_ENV_ALIASES,
        _ILU_CANONICAL_ONLY_ENV_VARS,
        _ILU_GUARD_ENV_VARS,
        _ILU_DEPRECATED_ENV_VARS,
    )


def _is_locally_registered(name: str) -> bool:
    return any(name in readers for readers in _registered_readers())


def _lookup_local(name: str) -> Any:
    """Resolve a registered knob via the local reader (no community import)."""
    for readers in _registered_readers():
        if name in readers:
            return readers[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_set(name: str) -> bool:
    """True when a registered OS key for ``name`` is set to a non-blank value.

    Presence check only — not the parsed bool/int/str. Blank / whitespace-only
    counts as unset (same as readers / ``_env_get``). For ``_ILU_ENV_VARS`` this
    also checks the legacy ``VLLM_*`` key. Readers from ``_bool_reader_names``
    expose ``os_keys`` so alternate names count too.

    Always live against ``os.environ``. Unlike ``envs.X`` (which freezes after
    ``enable_envs_cache()``), this never uses the value cache; mutating the OS
    env after freeze can make ``is_set`` disagree with ``envs.X`` (unsupported
    after service init). Raises AttributeError if ``name`` is not a registered
    Iluvatar env.
    """
    reader: Callable[[], Any] | None = None
    for readers in _registered_readers():
        if name in readers:
            reader = readers[name]
            break
    if reader is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    os_keys = getattr(reader, "os_keys", None)
    if os_keys is not None:
        return any(_env_get(key) is not None for key in os_keys)
    legacy = bool(getattr(reader, "legacy", False)) or name in _ILU_ENV_VARS
    if legacy:
        return _env_get(name, legacy=True) is not None
    return _env_get(name) is not None


def __getattr__(name: str) -> Any:
    """Resolved env **value** for ``name`` (not presence; see ``is_set``).

    Only Iluvatar-registered names are visible. Before ``apply()``: local
    readers (host-only / unit tests, no cache). After ``apply()``: prefer
    ``vllm.envs`` so ``enable_envs_cache()`` freezes both access paths; if the
    community registry was replaced or lacks the key, fall back to the local
    reader. Once the community cache is enabled, repeated delegated access
    returns the frozen value.
    """
    if not _is_locally_registered(name):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if _applied:
        import vllm.envs as community

        try:
            # Must use getattr (not environment_variables[name]()) so the
            # community functools.cache wrapper on __getattr__ is hit.
            return getattr(community, name)
        except AttributeError:
            return _lookup_local(name)
    return _lookup_local(name)


def enable_envs_cache() -> None:
    """Freeze ``envs.X`` values; thin alias of ``vllm.envs.enable_envs_cache``.

    Requires ``apply()`` first so Iluvatar keys are in ``environment_variables``.
    Does not affect ``is_set()`` (still live OS presence). After this call,
    changing OS env vars must not be relied on for ``envs.X``.
    """
    if not _applied:
        raise RuntimeError(
            "vllm_iluvatar.envs.enable_envs_cache() requires apply() first"
        )
    import vllm.envs as community

    community.enable_envs_cache()


def disable_envs_cache() -> None:
    """Drop the community envs cache (for unit-test isolation)."""
    import vllm.envs as community

    community.disable_envs_cache()


def ixformer_torch_ops_enabled() -> bool:
    """Read the live IxFormer mode used by its operator facades."""
    try:
        from ixformer.core import config

        return bool(config.IXFORMER_USE_TORCH_OPS)
    except ImportError:
        return False


def _ixformer_kernel_backend() -> str | None:
    try:
        from ixformer.core import config

        return config.IXFORMER_KERNEL_BACKEND
    except ImportError:
        return None


def _ixformer_projection_runtime_overrides() -> tuple[tuple[str, str], ...]:
    from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
        projection_runtime_overrides,
    )

    return projection_runtime_overrides()


def apply() -> None:
    """Inject Iluvatar env defaults and register env readers."""
    global _applied

    for key, value in _ILU_DEFAULTS.items():
        os.environ.setdefault(key, value)
        logger.debug("ILU envs: setdefault %s=%s", key, value)

    import vllm.envs as envs

    envs.environment_variables.update(_ILU_ENV_VARS)
    envs.environment_variables.update(_ILU_ENV_ALIASES)
    envs.environment_variables.update(_ILU_CANONICAL_ONLY_ENV_VARS)
    envs.environment_variables.update(_ILU_GUARD_ENV_VARS)
    envs.environment_variables.update(_ILU_DEPRECATED_ENV_VARS)
    # vLLM hashes registered readers for both AOT and Inductor caches.
    envs.environment_variables["IXFORMER_USE_TORCH_OPS"] = ixformer_torch_ops_enabled
    envs.environment_variables["IXFORMER_KERNEL_BACKEND"] = _ixformer_kernel_backend
    envs.environment_variables["IXFORMER_PROJECTION_RUNTIME_OVERRIDES"] = (
        _ixformer_projection_runtime_overrides
    )
    _applied = True
    logger.debug(
        "ILU envs: registered %d canonical + %d legacy-alias + "
        "%d canonical-only + %d guard + %d deprecated "
        "(getattr → vllm.envs)",
        len(_ILU_ENV_VARS),
        len(_ILU_ENV_ALIASES),
        len(_ILU_CANONICAL_ONLY_ENV_VARS),
        len(_ILU_GUARD_ENV_VARS),
        len(_ILU_DEPRECATED_ENV_VARS),
    )
