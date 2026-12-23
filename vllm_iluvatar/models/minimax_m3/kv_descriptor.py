# SPDX-License-Identifier: Apache-2.0
"""Pure-Python INT8 KV capability descriptor for MiniMax-M3.1 W4A8 models."""

from __future__ import annotations

from typing import Any

from vllm_iluvatar.config.ilu_kv import (
    Int8KvDescriptor,
    KvPlan,
    register_int8_kv_descriptor,
)

MINIMAX_M3_ARCHS: tuple[str, ...] = (
    "IluMiniMaxM3SparseForCausalLM",
    "IluMiniMaxM3SparseForConditionalGeneration",
)

MR_INT8_MINIMAX_GQA = "mr_int8_minimax_gqa"


def _resolve_minimax_m3_plan(
    vllm_config: Any,
    options: dict[str, Any],
    architecture: str,
) -> KvPlan:
    scale_mode = options.get("scale_mode", "static")
    if scale_mode != "static":
        raise ValueError(
            "MiniMax-M3.1 INT8 KV requires offline-calibrated static channel "
            f"scales (scale_mode='static'), got scale_mode={scale_mode!r}"
        )
    scale_path = options.get("scale_path")
    if not scale_path:
        raise ValueError(
            "MiniMax-M3.1 INT8 KV requires additional_config.ilu_kv.scale_path "
            "(directory of calibrated per-channel K/V scale JSON files)"
        )

    cache_config = getattr(vllm_config, "cache_config", None)
    block_size = getattr(cache_config, "block_size", None)
    if block_size is not None and block_size != 128:
        raise ValueError(
            f"MiniMax-M3.1 INT8 KV requires block_size == 128, got {block_size}"
        )

    model_config = vllm_config.model_config
    text_config = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    sparse_config = getattr(text_config, "sparse_attention_config", None) or {}
    frequencies = sparse_config.get("sparse_attention_freq")
    num_layers = getattr(text_config, "num_hidden_layers", 0)
    if (
        not isinstance(frequencies, (list, tuple))
        or not num_layers
        or len(frequencies) < num_layers
        or any(
            not isinstance(freq, int) or freq == 0 for freq in frequencies[:num_layers]
        )
    ):
        raise ValueError(
            "MiniMax-M3.1 INT8 KV requires nonzero sparse_attention_freq "
            "for every model layer"
        )

    return KvPlan(
        model_id="minimax_m3",
        architecture=architecture,
        layout_kind="gqa_packed_channel",
        cache_dtype_tag=MR_INT8_MINIMAX_GQA,
        supported_archs=("ivcore11",),
        required_l2_capabilities=("decode_gqa",),
        kv_layout="LBHNC",
        block_size=128,
        page_alignment=64,
        state_content_bytes=256,
        uses_companion_planes=False,
        allow_kv_transfer=False,
        scale_mode="static",
        scale_path=scale_path,
        options=tuple(sorted(options.items())),
    )


MINIMAX_M3_INT8_KV_DESCRIPTOR = Int8KvDescriptor(
    model_id="minimax_m3",
    architectures=MINIMAX_M3_ARCHS,
    layout_kind="gqa_packed_channel",
    supported_archs=("ivcore11",),
    required_l2_capabilities=("decode_gqa",),
    allowed_options=frozenset({"scale_mode", "scale_path"}),
    allow_kv_transfer=False,
    allow_pcp=False,
    allow_dcp=False,
    supports_shared_mtp_cache=False,
    resolver=_resolve_minimax_m3_plan,
)


def register_int8_kv_descriptor_builtin() -> None:
    register_int8_kv_descriptor(MINIMAX_M3_INT8_KV_DESCRIPTOR)
