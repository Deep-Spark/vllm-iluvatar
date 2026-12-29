# SPDX-License-Identifier: Apache-2.0
"""Load-time execution preferences, independent of checkpoint quantization."""

from vllm.config import get_current_vllm_config

_MOE_QUANT_METHODS = ("legacy", "humming", "mse", "mse_rescaled")
_MXFP4_DIRECT_QUANT_FORMATS = (
    "ixinfer_w4a8_nn_v2",
    "ixinfer_w4a8_tn_v2",
    "ixmm_w4a8_nn",
)
_W4A8_FORMAT_IDS = (
    "ixmm_w4a8_nn",
    "ixinfer_w4a8_nn_v2",
    "ixinfer_w4a8_tn_v2",
    "ixinfer_w4a8_nn_v1",
)
_NATIVE_BF16_SOURCE = "native BF16/FP16"
_NATIVE_W4A8_FORMAT_IDS = (
    "ixinfer_w4a8_nn_v2",
    "ixinfer_w4a8_tn_v2",
)
# Declarative capability matrix: (checkpoint source, target weight format_id)
# -> supported ilu_compute.moe.quant_method values. Any pair absent from this
# table permits only "legacy".
_MOE_QUANT_METHOD_SUPPORT: dict[tuple[str, str], tuple[str, ...]] = {
    **{
        ("MXFP4", fmt): ("legacy", "humming", "mse", "mse_rescaled")
        for fmt in _MXFP4_DIRECT_QUANT_FORMATS
    },
    **{
        (source, fmt): ("legacy", "humming", "mse")
        for source in ("block-FP8", "MXFP8")
        for fmt in _W4A8_FORMAT_IDS
    },
    **{
        (_NATIVE_BF16_SOURCE, fmt): ("legacy", "humming", "mse")
        for fmt in _NATIVE_W4A8_FORMAT_IDS
    },
}
_MOE_QUANT_METHOD_SOURCES = frozenset(source for source, _ in _MOE_QUANT_METHOD_SUPPORT)


def compute_options(section: str) -> dict:
    try:
        config = get_current_vllm_config()
    except AssertionError:
        return {}
    raw = (config.additional_config or {}).get("ilu_compute", {})
    if not isinstance(raw, dict):
        raise ValueError("ilu_compute must be an object")
    allowed = {
        "linear": {"fp8_backend", "native_backend"},
        "moe": {"mode", "quant_method"},
        "ple": {"backend"},
    }
    if set(raw) - {"schema_version", *allowed}:
        raise ValueError("Unknown ilu_compute field")
    if (
        type(raw.get("schema_version", 1)) is not int
        or raw.get("schema_version", 1) != 1
    ):
        raise ValueError("ilu_compute.schema_version must be 1")
    for key, fields in allowed.items():
        value = raw.get(key, {})
        if not isinstance(value, dict) or set(value) - fields:
            raise ValueError(f"Invalid ilu_compute.{key} fields")
    method = raw.get("moe", {}).get("quant_method", "legacy")
    if method not in _MOE_QUANT_METHODS:
        raise ValueError(f"Unsupported ilu_compute.moe.quant_method: {method!r}")
    return raw.get(section, {})


def has_moe_compute_override() -> bool:
    options = compute_options("moe")
    return (
        options.get("mode", "auto") != "auto"
        or options.get("quant_method", "legacy") != "legacy"
    )


def reject_non_legacy_moe_quant_method(
    *, source: str, reason: str | None = None
) -> dict:
    """Reject non-legacy quant_method before delegating to a non-converting path."""
    options = compute_options("moe")
    method = options.get("quant_method", "legacy")
    if method != "legacy":
        detail = f" ({reason})" if reason else ""
        raise ValueError(
            f"ilu_compute.moe.quant_method={method!r} is not supported for "
            f"{source}{detail}"
        )
    return options


def validate_moe_quant_method(
    source: str,
    format_id: str,
    quant_method: str,
    *,
    arch: str | None = None,
) -> str:
    """Validate that (source, format_id) supports quant_method."""
    if quant_method not in _MOE_QUANT_METHODS:
        raise ValueError(f"Unsupported ilu_compute.moe.quant_method: {quant_method!r}")
    if quant_method == "legacy":
        return quant_method
    allowed = _MOE_QUANT_METHOD_SUPPORT.get((source, format_id), ("legacy",))
    if quant_method in allowed:
        return quant_method
    formats_for_method = tuple(
        fmt
        for (src, fmt), methods in _MOE_QUANT_METHOD_SUPPORT.items()
        if src == source and quant_method in methods
    )
    if arch is not None and arch in _EXPERT_MODES:
        arch_modes = _EXPERT_MODES[arch]
        arch_formats = tuple(fmt for fmt in formats_for_method if fmt in arch_modes)
        if arch_formats:
            formats_for_method = arch_formats
    if len(formats_for_method) == 1:
        raise ValueError(
            f"ilu_compute.moe.quant_method={quant_method!r} for {source} "
            f"requires {formats_for_method[0]}, got {format_id}"
        )
    if formats_for_method:
        supported = ", ".join(formats_for_method)
        raise ValueError(
            f"ilu_compute.moe.quant_method={quant_method!r} for {source} "
            f"requires one of ({supported}), got {format_id}"
        )
    if len(allowed) > 1:
        raise ValueError(
            f"ilu_compute.moe.quant_method={quant_method!r} is not supported "
            f"for {source} ({format_id}); supported: {allowed}"
        )
    raise ValueError(
        f"ilu_compute.moe.quant_method={quant_method!r} is not supported for {source}"
    )


def moe_compute_options(*, source: str) -> dict:
    options = compute_options("moe")
    method = options.get("quant_method", "legacy")
    if method != "legacy" and source not in _MOE_QUANT_METHOD_SOURCES:
        raise ValueError(
            f"ilu_compute.moe.quant_method={method!r} is not supported for "
            f"{source}; supported sources: {tuple(sorted(_MOE_QUANT_METHOD_SOURCES))}"
        )
    return options


def fp8_linear_backend() -> str:
    from vllm_iluvatar.ilu_util.arch import cuda_arch

    backend = compute_options("linear").get("fp8_backend", "auto")
    if backend not in ("auto", "fp8", "w8a8_int8"):
        raise ValueError(f"Unsupported FP8 Linear backend: {backend!r}")
    arch = cuda_arch()
    if backend == "auto":
        return "w8a8_int8" if arch == "ivcore11" else "fp8"
    if backend == "fp8" and arch != "ivcore30":
        raise ValueError(f"Explicit FP8 Linear backend is not supported on {arch}")
    if backend == "w8a8_int8" and arch not in ("ivcore11", "ivcore30"):
        raise ValueError(f"INT8 W8A8 Linear backend is not supported on {arch}")
    return backend


# Keeps whichever dtype vLLM selected for the native model, so the mode is
# named after that intent rather than after one of the dtypes it may resolve to.
NATIVE_PRECISION_MODE = "original"


def native_linear_backend() -> str:
    backend = compute_options("linear").get("native_backend", "auto")
    if backend in ("auto", "w8a8_int8"):
        return "w8a8_int8"
    if backend == NATIVE_PRECISION_MODE:
        return NATIVE_PRECISION_MODE
    raise ValueError(f"Unsupported ilu_compute.linear.native_backend: {backend!r}")


def native_ple_backend() -> str:
    backend = compute_options("ple").get("backend", "auto")
    if backend == "auto":
        return "int8"
    if backend in ("int8", "int8_cpu", NATIVE_PRECISION_MODE):
        return backend
    raise ValueError(f"Unsupported ilu_compute.ple.backend: {backend!r}")


def _native_moe_mode_and_quant_method() -> tuple[str, str]:
    options = moe_compute_options(source=_NATIVE_BF16_SOURCE)
    mode = options.get("mode", "auto")
    quant_method = options.get("quant_method", "legacy")
    return mode, quant_method


def native_moe_compute():
    """The expert compute for a native checkpoint, or ``None`` to stay W16A16."""
    mode, quant_method = _native_moe_mode_and_quant_method()
    if mode == NATIVE_PRECISION_MODE:
        reject_non_legacy_moe_quant_method(
            source=_NATIVE_BF16_SOURCE, reason="original precision"
        )
        return None
    resolved_mode = _EXPERT_DEFAULTS["ivcore11"] if mode == "auto" else mode
    selection = select_four_bit_expert_compute(
        "ivcore11", mode, source=_NATIVE_BF16_SOURCE
    )
    validate_moe_quant_method(
        _NATIVE_BF16_SOURCE, resolved_mode, quant_method, arch="ivcore11"
    )
    return selection


def native_moe_quant_method() -> str:
    """Validated ``ilu_compute.moe.quant_method`` for native BF16/FP16 experts."""
    mode, quant_method = _native_moe_mode_and_quant_method()
    if mode == NATIVE_PRECISION_MODE:
        reject_non_legacy_moe_quant_method(
            source=_NATIVE_BF16_SOURCE, reason="original precision"
        )
        return "legacy"
    resolved_mode = _EXPERT_DEFAULTS["ivcore11"] if mode == "auto" else mode
    select_four_bit_expert_compute("ivcore11", mode, source=_NATIVE_BF16_SOURCE)
    return validate_moe_quant_method(
        _NATIVE_BF16_SOURCE, resolved_mode, quant_method, arch="ivcore11"
    )


# Public four-bit expert execution modes. Backend/layout mechanics remain internal; source
# compatibility and the supported platform matrix belong to the Method policy.
_EXPERT_MODES = {
    "ivcore11": {
        "ixinfer_w4a8_nn_v2": ("ixinfer_w4a8", "NN"),
        "ixinfer_w4a8_tn_v2": ("ixinfer_w4a8", "TN"),
        "ixinfer_w4a8_nn_v1": ("ixinfer_w4a8_nn_v1", "NN"),
        "ixmm_w4a8_nn": ("ixmm_w4a8", "NN"),
    },
    "ivcore30": {
        "ixmm_fp4fp8": ("ixmm_fp4fp8", "fp4fp8"),
        "ixmm_w4a8_nn": ("ixmm_w4a8", "NN"),
    },
}
# These ivcore11 modes can only load these source formats.
_IVCORE11_CONVERTED_MODES = ("ixinfer_w4a8_nn_v1", "ixmm_w4a8_nn")
_IVCORE11_CONVERTED_SOURCES = ("block-FP8", "MXFP4", "MXFP8")
_EXPERT_DEFAULTS = {"ivcore11": "ixinfer_w4a8_nn_v2", "ivcore30": "ixmm_fp4fp8"}


def select_four_bit_expert_compute(arch, mode, *, source):
    """Resolve one public mode before loading; reject unsupported overrides."""
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (
        select_moe_backend,
    )

    modes = _EXPERT_MODES.get(arch, {})
    if arch == "ivcore30" and source == "MXFP4":
        modes = {**modes, "ixmm_mxfp4fp8": ("ixmm_mxfp4fp8", "mxfp4fp8")}
    if mode == "auto":
        mode = _EXPERT_DEFAULTS.get(arch)
    if not isinstance(mode, str) or mode not in modes:
        raise ValueError(
            f"Unsupported {source} mode {mode!r} on {arch}; supported: {tuple(modes)}"
        )
    if (
        arch == "ivcore11"
        and mode in _IVCORE11_CONVERTED_MODES
        and source not in _IVCORE11_CONVERTED_SOURCES
    ):
        raise ValueError(
            f"Unsupported {source} mode {mode!r} on {arch}; "
            f"requires one of {_IVCORE11_CONVERTED_SOURCES}"
        )
    name, layout = modes[mode]
    return select_moe_backend(arch, name=name, layout=layout)
