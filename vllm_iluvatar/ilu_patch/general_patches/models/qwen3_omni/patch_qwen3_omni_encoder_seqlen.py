# SPDX-License-Identifier: Apache-2.0
"""Convert Qwen3-Omni encoder Flash Attention lengths once per forward."""

from __future__ import annotations

from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(__name__, _apply, detail="Qwen3-Omni encoder host max_seqlen")


def _apply() -> None:
    try:
        from vllm.model_executor.models.qwen3_omni_moe_thinker import (
            Qwen3Omni_VisionTransformer,
            Qwen3OmniMoeAudioEncoder,
        )
    except ImportError:
        return

    _convert_at_producer(Qwen3OmniMoeAudioEncoder, "layers", "self_attn")
    _convert_at_producer(Qwen3Omni_VisionTransformer, "blocks", "attn")


def _convert_at_producer(encoder, layers_attr: str, attn_attr: str) -> None:
    import torch
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_iluvatar.model_executor.layers.attention.mm_encoder_attention import (
        IluMMEncoderAttention,
    )

    original = encoder.compute_attn_mask_seqlen

    @wraps(original)
    def compute_attn_mask_seqlen(self, cu_seqlens):
        value = original(self, cu_seqlens)
        layers = getattr(self, layers_attr)
        if isinstance(value, torch.Tensor) and value.is_cuda and layers:
            attn = getattr(layers[0], attn_attr).attn
            if (
                isinstance(attn, IluMMEncoderAttention)
                and attn.attn_backend == AttentionBackendEnum.FLASH_ATTN
            ):
                return int(value.item())
        return value

    encoder.compute_attn_mask_seqlen = compute_attn_mask_seqlen
