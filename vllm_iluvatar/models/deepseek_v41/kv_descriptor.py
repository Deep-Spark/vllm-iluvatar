# SPDX-License-Identifier: Apache-2.0
"""Pure-Python INT8 KV capability descriptor for DeepSeek-V4.1 models."""

from __future__ import annotations

import os
from typing import Any

from vllm_iluvatar.config.ilu_kv import (
    Int8KvDescriptor,
    KvPlan,
    register_int8_kv_descriptor,
)

DEEPSEEK_V41_ARCHS: tuple[str, ...] = (
    "DeepseekV41ForCausalLM",
    "IluDeepseekV41ForCausalLM",
    "IluDeepseekV41VLForCausalLM",
)

MR_INT8_DS_MLA = "mr_int8_ds_mla"
MR_INT8_DS_MLA_BYTES = 580  # 448B INT8 NoPE + 128B BF16 RoPE + 4B FP32 scale


def _resolve_deepseek_v41_plan(
    vllm_config: Any,
    options: dict[str, Any],
    architecture: str,
) -> KvPlan:
    del vllm_config
    if (os.environ.get("VLLM_ILU_DS41_MAIN_KV_FORMAT") or "").strip():
        raise ValueError(
            "DeepSeek-V4.1 INT8 KV cannot be combined with "
            "VLLM_ILU_DS41_MAIN_KV_FORMAT"
        )
    compute_mode = options.get("compute_mode", "auto")
    required_caps: tuple[str, ...] = (
        ("decode_sparse_mla_mr_int8", "decode_sparse_mla_mr_int8_s8_mma")
        if compute_mode == "s8_mma"
        else ("decode_sparse_mla_mr_int8",)
    )
    return KvPlan(
        model_id="deepseek_v41",
        architecture=architecture,
        layout_kind="mla_packed_footer",
        cache_dtype_tag=MR_INT8_DS_MLA,
        supported_archs=("ivcore11",),
        required_l2_capabilities=required_caps,
        kv_layout="BLNHC",
        block_size=None,
        page_alignment=64,
        state_content_bytes=MR_INT8_DS_MLA_BYTES,
        uses_companion_planes=False,
        pp_circular_split_enabled=True,
        circular_split_role="compressor_ring",
        allow_kv_transfer=False,
        scale_mode="dynamic",
        options=tuple(sorted(options.items())),
    )


DEEPSEEK_V41_INT8_KV_DESCRIPTOR = Int8KvDescriptor(
    model_id="deepseek_v41",
    architectures=DEEPSEEK_V41_ARCHS,
    layout_kind="mla_packed_footer",
    supported_archs=("ivcore11",),
    required_l2_capabilities=("decode_sparse_mla_mr_int8",),
    allowed_options=frozenset({"compute_mode"}),
    allow_kv_transfer=False,
    allow_pcp=False,
    allow_dcp=False,
    supports_pp_circular_split=True,
    circular_split_role="compressor_ring",
    supports_shared_mtp_cache=False,
    resolver=_resolve_deepseek_v41_plan,
)


def register_int8_kv_descriptor_builtin() -> None:
    register_int8_kv_descriptor(DEEPSEEK_V41_INT8_KV_DESCRIPTOR)
