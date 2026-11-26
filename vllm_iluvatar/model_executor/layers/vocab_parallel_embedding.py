# SPDX-License-Identifier: Apache-2.0
"""Iluvatar overrides for unquantized ``ParallelLMHead`` (logits GEMM).

Corresponds to: vllm/model_executor/layers/vocab_parallel_embedding.py

Weight is static, so per-channel FP8 is built once at load (or lazily on first
apply) and cached on the lm_head module. Activations stay dynamic per-token
quant. The BF16 ``weight`` is left intact because ASR / Qwen3 tie lm_head to
``embed_tokens``; embedding lookup still needs the original tensor.
"""

from __future__ import annotations

import logging
import os

import ixformer.inference.functions as ixf_ops
import torch

from vllm_iluvatar.model_executor.layers.utils import (
    _get_or_create_fp8_weight,
)

logger = logging.getLogger(__name__)
_LOGGED_PREQUANT = False
_LOGGED_APPLY = False


def _lm_head_fp8_enabled() -> bool:
    return os.environ.get("VLLM_ILU_LM_HEAD_FP8", "1").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _weight_eligible_for_fp8(weight: torch.Tensor) -> bool:
    if weight.ndim != 2:
        return False
    # Quantizer upcasts to fp32 internally; production ASR weights are bf16,
    # but a float32 Parameter is still a valid source for the cached FP8 copy.
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    k = weight.shape[1]
    return k >= 64 and k % 64 == 0


def maybe_prequant_lm_head(layer: torch.nn.Module) -> None:
    """Load-time: stash FP8(weight) + per-row scale on the logits module.

    ASR / Qwen3 with ``tie_word_embeddings`` alias ``lm_head`` to
    ``embed_tokens`` (a ``VocabParallelEmbedding``), so we cannot key off
    ``ParallelLMHead`` alone. Token embedding still uses ``.embedding()`` on
    the BF16 ``weight``; the FP8 copy is only consumed by ``.apply()``.
    """
    if not _lm_head_fp8_enabled():
        return
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    if not isinstance(layer, VocabParallelEmbedding):
        return
    weight = getattr(layer, "weight", None)
    if weight is None or not _weight_eligible_for_fp8(weight):
        return
    _get_or_create_fp8_weight(layer, weight)
    global _LOGGED_PREQUANT
    if not _LOGGED_PREQUANT:
        _LOGGED_PREQUANT = True
        msg = (
            "ILU: cached FP8 lm_head weight "
            f"{tuple(layer._ilu_fp8_w.shape)} {layer._ilu_fp8_w.dtype} "
            f"(~{(layer._ilu_fp8_w.nbytes + layer._ilu_fp8_ws.nbytes) / 1e6:.1f} MB); "
            "BF16 weight kept"
        )
        logger.info(msg)


def _can_use_fp8_lm_head(layer: torch.nn.Module, x: torch.Tensor) -> bool:
    if not _lm_head_fp8_enabled():
        return False
    if torch.compiler.is_compiling():
        return False
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        return False
    weight = getattr(layer, "weight", None)
    if weight is None or not _weight_eligible_for_fp8(weight):
        return False
    if x.shape[-1] != weight.shape[1]:
        return False
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    return isinstance(layer, VocabParallelEmbedding)


def fp8_lm_head(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    had_cache = getattr(layer, "_ilu_fp8_w", None) is not None
    w_fp8, w_scale = _get_or_create_fp8_weight(layer, layer.weight)
    global _LOGGED_APPLY
    if not _LOGGED_APPLY:
        _LOGGED_APPLY = True
        msg = (
            "ILU: lm_head FP8 GEMM "
            f"M={x2d.shape[0]} K={x2d.shape[1]} N={w_fp8.shape[0]} "
            f"load_time_cache={had_cache}"
        )
        logger.info(msg)
    a_fp8, a_scale = ixf_ops.fp8_per_token_dynamic_scaled(x2d)
    bias_bf16 = None
    if bias is not None:
        bias_bf16 = bias if bias.dtype == torch.bfloat16 else bias.to(torch.bfloat16)
    out = ixf_ops.fp8_per_channel_mm(
        a_fp8,
        w_fp8,
        a_scale,
        w_scale,
        bias=bias_bf16,
    )
    if out.dtype != x.dtype:
        out = out.to(x.dtype)
    return out.view(*orig_shape[:-1], layer.weight.shape[0])
