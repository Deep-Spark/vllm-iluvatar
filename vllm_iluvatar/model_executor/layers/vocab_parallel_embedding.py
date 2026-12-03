# SPDX-License-Identifier: Apache-2.0
"""Iluvatar overrides for unquantized ``ParallelLMHead`` (logits GEMM).

Corresponds to: vllm/model_executor/layers/vocab_parallel_embedding.py

When ``VLLM_ILU_LM_HEAD_FP8=1`` and native FP8 kernels are available on the
active architecture, per-channel FP8 weight is built once at load on
``ParallelLMHead`` (or lazily on first logits projection for models that reuse
``VocabParallelEmbedding`` directly as ``lm_head`` without ``ParallelLMHead``)
and cached on that logits module. Plain input ``embed_tokens`` modules never
allocate an unused FP8 copy, while the original FP16/BF16 ``weight`` stays
intact for token embedding lookup.
"""

from __future__ import annotations

import logging

import ixformer.inference.functions as ixf_ops
import torch

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.model_executor.layers.utils import (
    _clear_single_fp8_weight_cache,
    _get_or_create_fp8_weight,
    _has_native_fp8_gemm_backends,
    _weight_eligible_for_fp8,
)

logger = logging.getLogger(__name__)
_LOGGED_PREQUANT = False
_LOGGED_APPLY = False


def _lm_head_fp8_enabled() -> bool:
    return ilu_envs.VLLM_ILU_LM_HEAD_FP8


def maybe_prequant_lm_head(layer: torch.nn.Module) -> None:
    """Refresh or clear FP8 weight cache after (re)loading weights.

    Only ``ParallelLMHead`` (including tied heads created via
    ``ParallelLMHead.tie_weights(embed_tokens)``) and embedding modules already
    known to participate in logits projection pre-build an FP8 copy. Plain
    input ``VocabParallelEmbedding`` layers do not allocate an unused copy.
    """
    _clear_single_fp8_weight_cache(layer)
    for tied_head in tuple(getattr(layer, "_ilu_tied_lm_heads", ())):
        if tied_head is not layer:
            maybe_prequant_lm_head(tied_head)

    if not _lm_head_fp8_enabled() or not _has_native_fp8_gemm_backends():
        return

    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    if not isinstance(layer, VocabParallelEmbedding):
        return
    if not (
        isinstance(layer, ParallelLMHead)
        or bool(getattr(layer, "_ilu_used_as_lm_head", False))
    ):
        return

    weight = getattr(layer, "weight", None)
    if not _weight_eligible_for_fp8(weight):
        return

    _get_or_create_fp8_weight(layer, weight)
    global _LOGGED_PREQUANT
    if not _LOGGED_PREQUANT:
        _LOGGED_PREQUANT = True
        logger.info(
            "ILU: cached FP8 lm_head weight %s %s (~%.1f MB); BF16/FP16 weight kept",
            tuple(layer._ilu_fp8_w.shape),
            layer._ilu_fp8_w.dtype,
            (layer._ilu_fp8_w.nbytes + layer._ilu_fp8_ws.nbytes) / 1e6,
        )


def _can_use_fp8_lm_head(layer: torch.nn.Module, x: torch.Tensor) -> bool:
    if not _lm_head_fp8_enabled():
        return False
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16) or x.ndim < 1:
        return False
    weight = getattr(layer, "weight", None)
    if not _weight_eligible_for_fp8(weight):
        return False
    if x.shape[-1] != weight.shape[1]:
        return False
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    if not isinstance(layer, VocabParallelEmbedding):
        return False
    return _has_native_fp8_gemm_backends()


def fp8_lm_head(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    orig_shape = x.shape
    if torch.compiler.is_compiling():
        out2d = torch.ops.vllm.ilu_linear_fp8_dispatch(
            x.reshape(-1, x.shape[-1]),
            layer.weight,
            bias,
            0,
            False,
        )
        return out2d.view(*orig_shape[:-1], layer.weight.shape[0])
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    layer._ilu_used_as_lm_head = True
    had_cache = getattr(layer, "__dict__", {}).get("_ilu_fp8_w") is not None
    w_fp8, w_scale = _get_or_create_fp8_weight(layer, layer.weight)
    global _LOGGED_APPLY
    if not _LOGGED_APPLY:
        _LOGGED_APPLY = True
        logger.info(
            "ILU: lm_head FP8 GEMM M=%d K=%d N=%d load_time_cache=%s",
            x2d.shape[0],
            x2d.shape[1],
            w_fp8.shape[0],
            had_cache,
        )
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
