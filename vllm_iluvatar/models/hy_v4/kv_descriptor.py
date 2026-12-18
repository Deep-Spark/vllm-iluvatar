# SPDX-License-Identifier: Apache-2.0
"""Pure-Python INT8 KV capability descriptor for HYV4 models."""

from __future__ import annotations

from typing import Any

from vllm_iluvatar.config.ilu_kv import (
    Int8KvDescriptor,
    KvPlan,
    register_int8_kv_descriptor,
)

from .layer_types import is_hyv4_sparse_layer

HYV4_ARCHS: tuple[str, ...] = (
    "HYV4ForCausalLM",
    "HYV4VLForConditionalGeneration",
)

MR_INT8_HYV4_MLA = "mr_int8_hyv4_mla"
MR_INT8_HYV4_MLA_BYTES = 644  # 512B INT8 NoPE + 128B BF16 RoPE + 4B FP32 scale


def _resolve_hyv4_plan(
    vllm_config: Any,
    options: dict[str, Any],
    architecture: str,
) -> KvPlan:
    attn_config = getattr(vllm_config, "attention_config", None)
    if getattr(attn_config, "hisparse_config", None) is not None:
        raise ValueError(
            "HYV4 INT8 KV does not support HiSparse; disable hisparse_config or "
            "use BF16/FP8 KV cache."
        )
    model_config = vllm_config.model_config
    config = getattr(model_config, "hf_text_config", None) or model_config.hf_config
    num_layers = getattr(config, "num_hidden_layers", 0)
    if not num_layers or any(
        not is_hyv4_sparse_layer(config, layer) for layer in range(num_layers)
    ):
        raise ValueError(
            "HYV4 INT8 KV requires all target layers to use sparse attention; "
            "use BF16/FP8 KV cache for configurations with full_attention layers."
        )
    return KvPlan(
        model_id="hy_v4",
        architecture=architecture,
        layout_kind="mla_packed_footer",
        cache_dtype_tag=MR_INT8_HYV4_MLA,
        supported_archs=("ivcore11",),
        required_l2_capabilities=("decode_sparse_mla_mr_int8",),
        kv_layout=None,
        block_size=None,
        page_alignment=64,
        state_content_bytes=MR_INT8_HYV4_MLA_BYTES,
        uses_companion_planes=False,
        allow_kv_transfer=False,
        scale_mode="dynamic",
        options=tuple(sorted(options.items())),
    )


HYV4_INT8_KV_DESCRIPTOR = Int8KvDescriptor(
    model_id="hy_v4",
    architectures=HYV4_ARCHS,
    layout_kind="mla_packed_footer",
    supported_archs=("ivcore11",),
    required_l2_capabilities=("decode_sparse_mla_mr_int8",),
    allowed_options=frozenset(),
    allow_kv_transfer=False,
    allow_pcp=False,
    allow_dcp=False,
    supports_shared_mtp_cache=True,
    resolver=_resolve_hyv4_plan,
)


def register_int8_kv_descriptor_builtin() -> None:
    register_int8_kv_descriptor(HYV4_INT8_KV_DESCRIPTOR)
