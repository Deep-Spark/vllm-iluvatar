# SPDX-License-Identifier: Apache-2.0
"""Pure-Python INT8 KV capability descriptor for Step-5 models."""

from __future__ import annotations

import os
from typing import Any

from vllm_iluvatar.config.ilu_kv import (
    CompanionPlaneSpec,
    Int8KvDescriptor,
    KvPlan,
    register_int8_kv_descriptor,
)
from vllm_iluvatar.v1.core.companion_kv import register_companion_plane_resolver

STEP5_ARCHS: tuple[str, ...] = (
    "Step5ForCausalLM",
    "Step5ForConditionalGeneration",
)

MR_INT8_GQA_STATIC_V = "mr_int8_gqa_static_v"
MR_INT8_GQA_TOKENWISE_V = "mr_int8_gqa_tokenwise_v"
STEP5_INT8_HEAD_DIM = 192
STEP5_INT8_SUPPORTED_SLIDING_WINDOW = 512


def validate_step5_int8_sliding_window(
    sliding_window: Any,
) -> tuple[int, int] | None:
    """Validate and normalize Step-5 INT8 GQA sliding_window.

    Step-5 INT8 GQA kernels only support full attention (``None`` / ``(-1, -1)``)
    or ``sliding_window=512`` (``(511, 0)``).
    """
    if sliding_window is None:
        return None
    if isinstance(sliding_window, int) and not isinstance(sliding_window, bool):
        if sliding_window == -1:
            return (-1, -1)
        if sliding_window == STEP5_INT8_SUPPORTED_SLIDING_WINDOW:
            return (STEP5_INT8_SUPPORTED_SLIDING_WINDOW - 1, 0)
    elif (
        isinstance(sliding_window, (tuple, list))
        and len(sliding_window) == 2
        and isinstance(sliding_window[0], int)
        and not isinstance(sliding_window[0], bool)
        and isinstance(sliding_window[1], int)
        and not isinstance(sliding_window[1], bool)
    ):
        normalized = (int(sliding_window[0]), int(sliding_window[1]))
        if normalized in (
            (-1, -1),
            (STEP5_INT8_SUPPORTED_SLIDING_WINDOW - 1, 0),
        ):
            return normalized
    raise ValueError(
        "Step-5 INT8 GQA only supports full attention (None / (-1, -1)) or "
        f"sliding_window={STEP5_INT8_SUPPORTED_SLIDING_WINDOW} "
        f"(({STEP5_INT8_SUPPORTED_SLIDING_WINDOW - 1}, 0)), got {sliding_window!r}"
    )


def _cudagraph_mode_name(compilation_config: Any) -> str:
    mode = getattr(compilation_config, "cudagraph_mode", None)
    if mode is None:
        return "NONE"
    return str(getattr(mode, "name", mode)).upper()


def _validate_step5_first_eager(vllm_config: Any) -> None:
    parallel = getattr(vllm_config, "parallel_config", None)
    dp_size = int(getattr(parallel, "data_parallel_size", 1) or 1)
    if dp_size != 1:
        raise ValueError(
            "Step-5 INT8 KV scale_mode='first' requires "
            f"data_parallel_size == 1, got {dp_size}"
        )
    model_config = getattr(vllm_config, "model_config", None)
    enforce_eager = getattr(model_config, "enforce_eager", None)
    compilation = getattr(vllm_config, "compilation_config", None)
    raw_mode = getattr(compilation, "cudagraph_mode", None)
    mode_name = _cudagraph_mode_name(compilation)
    if mode_name != "NONE" or (raw_mode is None and enforce_eager is False):
        raise ValueError(
            "Step-5 INT8 KV scale_mode='first' requires eager mode "
            "(cudagraph_mode='NONE' or --enforce-eager), got "
            f"cudagraph_mode={mode_name!r}, enforce_eager={enforce_eager!r}; "
            "calibrate in eager mode and switch to scale_mode='static' "
            "for CUDA Graphs."
        )


def _validate_step5_bf16_dtype(vllm_config: Any, scale_mode: str) -> None:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return
    raw_dtype = getattr(model_config, "dtype", None)
    if raw_dtype is None or str(raw_dtype).strip().lower() == "auto":
        hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(
            model_config, "hf_config", None
        )
        raw_dtype = getattr(hf_cfg, "dtype", None) or getattr(
            hf_cfg, "torch_dtype", None
        )
    if raw_dtype is None:
        return
    norm = str(raw_dtype).strip().lower().removeprefix("torch.")
    if norm not in ("bfloat16", "bf16", "auto"):
        raise ValueError(
            f"Step-5 INT8 KV scale_mode={scale_mode!r} requires bfloat16 model "
            f"dtype (L2 paged_fmha_int8 only accepts BF16 output), got {raw_dtype!r}"
        )


def _validate_local_v_scale_topology(vllm_config: Any, scale_mode: str) -> None:
    parallel = getattr(vllm_config, "parallel_config", None)
    dp_size = int(getattr(parallel, "data_parallel_size", 1) or 1)
    if dp_size != 1:
        raise ValueError(
            f"Step-5 INT8 KV scale_mode={scale_mode!r} requires "
            f"data_parallel_size == 1, got {dp_size}"
        )
    compilation = getattr(vllm_config, "compilation_config", None)
    mode_name = _cudagraph_mode_name(compilation)
    if mode_name in ("FULL", "FULL_AND_PIECEWISE", "PIECEWISE"):
        raise ValueError(
            f"Step-5 INT8 KV scale_mode={scale_mode!r} requires eager prefill "
            f"(cudagraph_mode NONE or FULL_DECODE_ONLY), got {mode_name!r}"
        )


def _step5_companion_planes_static_v(spec: Any) -> tuple[CompanionPlaneSpec, ...]:
    num_kv_heads = int(getattr(spec, "num_kv_heads", 0))
    block_size = int(getattr(spec, "block_size", 0))
    head_size = int(getattr(spec, "head_size_v", getattr(spec, "head_size", 0)))
    if num_kv_heads <= 0 or block_size <= 0 or head_size != STEP5_INT8_HEAD_DIM:
        raise ValueError(
            f"Step-5 INT8 static-V companion spec requires head_size={STEP5_INT8_HEAD_DIM}, "
            f"got num_kv_heads={num_kv_heads}, block_size={block_size}, head_size={head_size}"
        )
    return (
        CompanionPlaneSpec("v_cache", "int8", (num_kv_heads, block_size, head_size)),
        CompanionPlaneSpec("k_scale", "float32", (num_kv_heads, block_size)),
    )


def _step5_companion_planes_tokenwise_v(spec: Any) -> tuple[CompanionPlaneSpec, ...]:
    num_kv_heads = int(getattr(spec, "num_kv_heads", 0))
    block_size = int(getattr(spec, "block_size", 0))
    head_size = int(getattr(spec, "head_size_v", getattr(spec, "head_size", 0)))
    if num_kv_heads <= 0 or block_size != 16 or head_size != STEP5_INT8_HEAD_DIM:
        raise ValueError(
            "Step-5 INT8 tokenwise-V companion spec requires block_size=16 and "
            f"head_size={STEP5_INT8_HEAD_DIM}, got num_kv_heads={num_kv_heads}, "
            f"block_size={block_size}, head_size={head_size}"
        )
    return (
        CompanionPlaneSpec("v_cache", "int8", (num_kv_heads, block_size, head_size)),
        CompanionPlaneSpec("k_scale", "float32", (num_kv_heads, block_size)),
        CompanionPlaneSpec("v_scale", "float32", (num_kv_heads, block_size)),
    )


def _resolve_step5_plan(
    vllm_config: Any,
    options: dict[str, Any],
    architecture: str,
) -> KvPlan:
    if (os.environ.get("VLLM_ILU_STEP5_SPARSE_FP8") or "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        raise ValueError(
            "Step-5 INT8 KV cannot be combined with VLLM_ILU_STEP5_SPARSE_FP8"
        )

    model_config = getattr(vllm_config, "model_config", None)
    if model_config is not None:
        hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(
            model_config, "hf_config", None
        )
        raw_sw = getattr(hf_cfg, "sliding_window", None)
        layer_types = getattr(hf_cfg, "layer_types", None)
        if raw_sw is not None and (
            layer_types is None
            or any(str(lt) != "full_attention" for lt in layer_types)
        ):
            validate_step5_int8_sliding_window(raw_sw)

    scale_mode = options.get("scale_mode", "static")
    scale_path = options.get("scale_path")
    cache_config = getattr(vllm_config, "cache_config", None)
    block_size = getattr(cache_config, "block_size", None)

    if scale_mode == "static":
        if not scale_path:
            raise ValueError(
                "Step-5 INT8 KV scale_mode='static' requires "
                "additional_config.ilu_kv.scale_path"
            )
        if block_size is not None and block_size not in (16, 32):
            raise ValueError(
                f"Step-5 INT8 KV static V requires block_size in (16, 32), got {block_size}"
            )
        cache_dtype_tag = MR_INT8_GQA_STATIC_V
        required_caps = ("decode_gqa_mr_int8_d192",)
        resolved_block_size = block_size
    elif scale_mode == "first":
        if not scale_path:
            raise ValueError(
                "Step-5 INT8 KV scale_mode='first' requires "
                "additional_config.ilu_kv.scale_path (calibration directory)"
            )
        if block_size is not None and block_size not in (16, 32):
            raise ValueError(
                f"Step-5 INT8 KV first V requires block_size in (16, 32), got {block_size}"
            )
        _validate_step5_first_eager(vllm_config)
        cache_dtype_tag = MR_INT8_GQA_STATIC_V
        required_caps = ("decode_gqa_mr_int8_d192",)
        resolved_block_size = block_size
    elif scale_mode == "dynamic":
        if scale_path is not None:
            raise ValueError(
                "Step-5 INT8 KV scale_mode='dynamic' does not accept scale_path"
            )
        if block_size is not None and block_size != 16:
            raise ValueError(
                f"Step-5 INT8 KV scale_mode='dynamic' (tokenwise V) requires "
                f"block_size == 16, got {block_size}"
            )
        _validate_step5_bf16_dtype(vllm_config, scale_mode)
        _validate_local_v_scale_topology(vllm_config, scale_mode)
        cache_dtype_tag = MR_INT8_GQA_TOKENWISE_V
        required_caps = (
            "decode_gqa_mr_int8_d192",
            "decode_gqa_mr_int8_d192_tokenwise_v",
            "fmha_dense_mr_int8_tokenwise_v",
        )
        resolved_block_size = 16
        if (
            cache_config is not None
            and getattr(cache_config, "block_size", None) is None
        ):
            cache_config.block_size = 16
    else:
        raise ValueError(f"Unsupported Step-5 INT8 KV scale_mode={scale_mode!r}")

    return KvPlan(
        model_id="step5",
        architecture=architecture,
        layout_kind="gqa_companion_planes",
        cache_dtype_tag=cache_dtype_tag,
        supported_archs=("ivcore11",),
        required_l2_capabilities=required_caps,
        kv_layout="LBHNC",
        block_size=resolved_block_size,
        page_alignment=64,
        state_content_bytes=STEP5_INT8_HEAD_DIM,
        uses_companion_planes=True,
        companion_planes_kind=cache_dtype_tag,
        allow_kv_transfer=False,
        scale_mode=scale_mode,
        scale_path=scale_path,
        options=tuple(sorted(options.items())),
    )


STEP5_INT8_KV_DESCRIPTOR = Int8KvDescriptor(
    model_id="step5",
    architectures=STEP5_ARCHS,
    layout_kind="gqa_companion_planes",
    supported_archs=("ivcore11",),
    required_l2_capabilities=("decode_gqa_mr_int8_d192",),
    allowed_options=frozenset({"scale_mode", "scale_path"}),
    allow_kv_transfer=False,
    allow_pcp=False,
    allow_dcp=False,
    supports_shared_mtp_cache=True,
    shared_mtp_architectures=("Step5MTP",),
    resolver=_resolve_step5_plan,
)


def register_int8_kv_descriptor_builtin() -> None:
    register_int8_kv_descriptor(STEP5_INT8_KV_DESCRIPTOR)
    register_companion_plane_resolver(
        MR_INT8_GQA_STATIC_V, _step5_companion_planes_static_v
    )
    register_companion_plane_resolver(
        MR_INT8_GQA_TOKENWISE_V, _step5_companion_planes_tokenwise_v
    )
