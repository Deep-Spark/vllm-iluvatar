# SPDX-License-Identifier: Apache-2.0
"""Resolve shared CUDA sequence lengths once per multimodal encoder forward."""

from __future__ import annotations

from functools import wraps
from importlib import import_module

import torch

from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.model_executor.layers.attention.mm_encoder_attention import (
    _ENCODER_SEQ_LEN_CACHE,
)

# These forward methods construct a scalar and pass it unchanged to their
# attention blocks. Keep CUDA lengths as tensors for the other backends.
_ENCODERS_WITH_SHARED_LENGTHS = (
    ("dots_ocr", "DotsVisionTransformer"),
    ("mimo_v2_omni", "MiMoVisionTransformer"),
    ("paddleocr_vl", "SiglipEncoder"),
)


def register() -> None:
    p.register_once(__name__, _apply, detail="multimodal encoder host max_seqlen")


def _apply() -> None:
    for module_name, encoder_name in _ENCODERS_WITH_SHARED_LENGTHS:
        try:
            module = import_module(f"vllm.model_executor.models.{module_name}")
        except ImportError:
            continue
        encoder = getattr(module, encoder_name, None)
        if encoder is not None:
            _scope_encoder_forward(encoder)


def _scope_encoder_forward(encoder) -> None:
    original = encoder.forward

    @wraps(original)
    def forward(self, *args, **kwargs):
        if torch.compiler.is_compiling():
            return original(self, *args, **kwargs)
        token = _ENCODER_SEQ_LEN_CACHE.set({})
        try:
            return original(self, *args, **kwargs)
        finally:
            _ENCODER_SEQ_LEN_CACHE.reset(token)

    encoder.forward = forward
