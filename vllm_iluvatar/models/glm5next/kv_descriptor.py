# SPDX-License-Identifier: Apache-2.0
"""Pure-Python INT8 KV capability descriptor and KDA hybrid aligner for GLM-5.3."""

from __future__ import annotations

import math
from typing import Any

from vllm_iluvatar.config.ilu_kv import (
    DTYPE_ELEMENT_BYTES,
    Int8KvDescriptor,
    KvPlan,
    register_int8_kv_descriptor,
)

GLM5_NEXT_ARCHS: tuple[str, ...] = (
    "Glm5NextForConditionalGeneration",
    "Glm5NextForCausalLM",
)

MR_INT8_GLM_MLA = "mr_int8_glm_mla"
MR_INT8_GLM_MLA_BYTES = 516  # 512B signed INT8 latent + 4B FP32 per-row scale


def _normalize_dtype_name(raw: Any, default: str) -> str:
    if raw is None:
        return default
    text = str(raw).strip()
    if text.startswith("torch."):
        text = text.removeprefix("torch.")
    if not text or text == "auto":
        return default
    return text


def _compute_glm_kda_state_bytes(vllm_config: Any) -> int:
    """Compute local KDA recurrent + conv state bytes purely from config metadata.

    Mirrors ``MambaStateShapeCalculator.kda_state_shape`` and
    ``MambaStateDtypeCalculator.kda_state_dtype`` without importing ``torch``
    or resolving model classes via ``ModelRegistry``.
    """
    model_config = getattr(vllm_config, "model_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    spec_config = getattr(vllm_config, "speculative_config", None)

    hf_text = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    if hf_text is None:
        raise ValueError("GLM-5.3 INT8 hybrid alignment requires hf_text_config")

    num_heads = int(getattr(hf_text, "linear_num_heads"))
    head_dim = int(getattr(hf_text, "linear_head_dim"))
    conv_kernel = int(getattr(hf_text, "linear_conv_kernel_dim"))
    tp_size = int(getattr(parallel_config, "tensor_parallel_size", 1) or 1)
    if tp_size <= 0 or num_heads % tp_size != 0:
        raise ValueError(
            f"GLM-5.3 KDA linear_num_heads={num_heads} must be divisible by "
            f"tensor_parallel_size={tp_size}"
        )
    local_heads = num_heads // tp_size
    num_spec = (
        int(getattr(spec_config, "num_speculative_tokens", 0) or 0)
        if spec_config is not None
        else 0
    )

    model_dtype = _normalize_dtype_name(
        getattr(model_config, "dtype", None), "bfloat16"
    )
    conv_dtype = _normalize_dtype_name(
        getattr(cache_config, "mamba_cache_dtype", None), model_dtype
    )
    ssm_dtype = _normalize_dtype_name(
        getattr(cache_config, "mamba_ssm_cache_dtype", None), "float32"
    )
    if ssm_dtype not in ("float32", "bfloat16"):
        raise ValueError(
            f"GLM-5.3 KDA recurrent state supports float32/bfloat16, got {ssm_dtype!r}"
        )
    if conv_dtype not in DTYPE_ELEMENT_BYTES:
        raise ValueError(f"Unsupported GLM-5.3 KDA conv state dtype {conv_dtype!r}")

    conv_elements = 3 * local_heads * head_dim * (conv_kernel - 1 + num_spec)
    recurrent_elements = local_heads * head_dim * head_dim
    return (
        conv_elements * DTYPE_ELEMENT_BYTES[conv_dtype]
        + recurrent_elements * DTYPE_ELEMENT_BYTES[ssm_dtype]
    )


def align_glm5next_int8_hybrid_block_size(
    vllm_config: Any,
    plan: KvPlan,
    indexer_alignment: int | None,
) -> None:
    """Pure-Python hybrid block alignment for GLM-5.3 KDA + 516B INT8 MLA pages."""
    del plan
    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config

    alignment = math.lcm(cache_config.block_size, 128, indexer_alignment or 1)
    if getattr(cache_config, "mamba_cache_mode", None) == "all":
        chunk_size = (
            cache_config.mamba_block_size
            if getattr(cache_config, "user_specified_mamba_block_size", False)
            else model_config.get_mamba_chunk_size()
        )
        if chunk_size is None:
            raise ValueError("GLM-5.3 mamba_cache_mode='all' requires chunk_size")
        alignment = math.lcm(alignment, int(chunk_size))
    match_unit = getattr(cache_config, "prefix_match_unit", None)
    if match_unit:
        alignment = math.lcm(alignment, int(match_unit))

    state_bytes = _compute_glm_kda_state_bytes(vllm_config)
    unit_bytes = alignment * MR_INT8_GLM_MLA_BYTES
    num_aligned_blocks = (state_bytes + unit_bytes - 1) // unit_bytes
    cache_config.block_size = max(1, num_aligned_blocks) * alignment
    if getattr(cache_config, "mamba_cache_mode", None) in ("align", "all"):
        cache_config.mamba_block_size = cache_config.block_size
    cache_config.mamba_page_size_padded = (
        cache_config.block_size * MR_INT8_GLM_MLA_BYTES
    )


def _resolve_glm5next_plan(
    vllm_config: Any,
    options: dict[str, Any],
    architecture: str,
) -> KvPlan:
    attn_config = getattr(vllm_config, "attention_config", None)
    if getattr(attn_config, "hisparse_config", None) is not None:
        raise ValueError("GLM-5.3 INT8 KV does not support HiSparse")

    scale_mode = options.get("scale_mode", "dynamic")
    scale_path = options.get("scale_path")
    pool4 = bool(options.get("pool4", True))
    observe = bool(options.get("observe", False))
    compute_mode = options.get("compute_mode", "auto")

    if scale_mode in ("static", "first"):
        if not scale_path:
            raise ValueError(
                f"GLM-5.3 INT8 KV scale_mode={scale_mode!r} requires "
                "additional_config.ilu_kv.scale_path"
            )
    elif scale_mode == "dynamic":
        if scale_path is not None:
            raise ValueError(
                "GLM-5.3 INT8 KV scale_mode='dynamic' does not accept scale_path"
            )
        if observe:
            raise ValueError(
                "GLM-5.3 INT8 KV observe=True requires scale_mode='static' or 'first'"
            )
    else:
        raise ValueError(f"Unsupported GLM-5.3 INT8 KV scale_mode={scale_mode!r}")

    parallel = getattr(vllm_config, "parallel_config", None)
    dp_size = int(getattr(parallel, "data_parallel_size", 1) or 1)
    if (scale_mode == "first" or observe) and dp_size > 1:
        raise ValueError(
            "GLM-5.3 INT8 KV online calibration/observation (scale_mode='first' "
            f"or observe=True) requires data_parallel_size == 1, got {dp_size}; "
            "use read-only scale_mode='static' with observe=False for DP>1 serving"
        )

    required_caps_list: list[str] = ["decode_sparse_mla_mr_int8"]
    if pool4:
        required_caps_list.append("decode_sparse_mla_mr_int8_pool4")
    if compute_mode == "s8_mma":
        required_caps_list.append("decode_sparse_mla_mr_int8_s8_mma")
    required_caps: tuple[str, ...] = tuple(required_caps_list)

    return KvPlan(
        model_id="glm5next",
        architecture=architecture,
        layout_kind="mla_packed_footer",
        cache_dtype_tag=MR_INT8_GLM_MLA,
        supported_archs=("ivcore11",),
        required_l2_capabilities=required_caps,
        kv_layout=None,
        block_size=None,
        page_alignment=64,
        state_content_bytes=MR_INT8_GLM_MLA_BYTES,
        uses_companion_planes=False,
        allow_kv_transfer=False,
        scale_mode=scale_mode,
        scale_path=scale_path,
        pool4=pool4,
        observe=observe,
        options=tuple(sorted(options.items())),
    )


GLM5_NEXT_INT8_KV_DESCRIPTOR = Int8KvDescriptor(
    model_id="glm5next",
    architectures=GLM5_NEXT_ARCHS,
    layout_kind="mla_packed_footer",
    supported_archs=("ivcore11",),
    required_l2_capabilities=("decode_sparse_mla_mr_int8",),
    allowed_options=frozenset(
        {"scale_mode", "scale_path", "pool4", "observe", "compute_mode"}
    ),
    allow_kv_transfer=False,
    allow_pcp=False,
    allow_dcp=False,
    supports_shared_mtp_cache=True,
    resolver=_resolve_glm5next_plan,
    hybrid_aligner=align_glm5next_int8_hybrid_block_size,
)


def register_int8_kv_descriptor_builtin() -> None:
    register_int8_kv_descriptor(GLM5_NEXT_INT8_KV_DESCRIPTOR)
