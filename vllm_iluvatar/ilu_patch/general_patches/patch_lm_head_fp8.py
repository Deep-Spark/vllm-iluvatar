# SPDX-License-Identifier: Apache-2.0
"""Wiring for FP8 ParallelLMHead logits GEMM on Iluvatar.

Corresponds to: vllm/model_executor/layers/vocab_parallel_embedding.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

The override implementation lives in
``vllm_iluvatar.model_executor.layers.vocab_parallel_embedding``.

Target   : UnquantizedEmbeddingMethod.process_weights_after_loading,
           UnquantizedEmbeddingMethod.apply,
           UnquantizedEmbeddingMethod.tie_weights,
           LogitsProcessor._apply_head
Baseline : main_61ac3680210
Why      : decode lm_head is [M,2048] x [151936,2048]; BF16 is bandwidth-bound
           on the huge weight. Per-channel FP8 weight (built once at load) plus
           dynamic per-token act quant is ~2x at M=8. Linear layers stay on
           their own VLLM_ILU_LINEAR_FP8 gate; this patch is lm_head-only.
How      : wrap UnquantizedEmbeddingMethod methods (no body copy, so no
           fingerprint). ``apply`` is what ``LogitsProcessor._apply_head``
           calls. Pre-quant attaches ``_ilu_fp8_w`` / ``_ilu_fp8_ws`` on the
           ``ParallelLMHead`` (including tied heads) without allocating an
           unused copy on input ``embed_tokens``.
Scope    : unquantized ParallelLMHead / logits head on Iluvatar, gated by
           ``VLLM_ILU_LM_HEAD_FP8`` (default OFF) and native FP8 backend checks.
Remove   : when community lm_head has a platform FP8 hook.
"""

from __future__ import annotations

import functools
import weakref

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="UnquantizedEmbeddingMethod apply/process -> FP8 ParallelLMHead",
    )


def _apply() -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    from vllm_iluvatar.model_executor.layers.vocab_parallel_embedding import (
        _can_use_fp8_lm_head,
        fp8_lm_head,
        maybe_prequant_lm_head,
    )

    orig_process = UnquantizedEmbeddingMethod.process_weights_after_loading
    orig_apply = UnquantizedEmbeddingMethod.apply
    orig_tie = UnquantizedEmbeddingMethod.tie_weights
    orig_head = LogitsProcessor._apply_head

    @functools.wraps(orig_process)
    def process_weights_after_loading(self, layer):
        orig_process(self, layer)
        maybe_prequant_lm_head(layer)

    @functools.wraps(orig_apply)
    def apply(self, layer, x, bias=None):
        if _can_use_fp8_lm_head(layer, x):
            return fp8_lm_head(layer, x, bias)
        return orig_apply(self, layer, x, bias)

    @functools.wraps(orig_tie)
    def tie_weights(self, layer, embed_tokens):
        tied_head = orig_tie(self, layer, embed_tokens)
        peers = getattr(embed_tokens, "_ilu_tied_lm_heads", None)
        if peers is None:
            peers = weakref.WeakSet()
            embed_tokens._ilu_tied_lm_heads = peers
        peers.add(tied_head)
        return tied_head

    @functools.wraps(orig_head)
    def _apply_head(self, lm_head, hidden_states, embedding_bias=None):
        # Same dtype as hidden_states: this is the unquantized apply() path.
        # Intercept here so we still win if a later logits_processor change
        # stops going through UnquantizedEmbeddingMethod.apply.
        if (
            (self.head_dtype is None or self.head_dtype == hidden_states.dtype)
            and isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            and _can_use_fp8_lm_head(lm_head, hidden_states)
        ):
            return fp8_lm_head(lm_head, hidden_states, embedding_bias)
        return orig_head(self, lm_head, hidden_states, embedding_bias)

    UnquantizedEmbeddingMethod.process_weights_after_loading = (
        process_weights_after_loading
    )
    UnquantizedEmbeddingMethod.apply = apply
    UnquantizedEmbeddingMethod.tie_weights = tie_weights
    LogitsProcessor._apply_head = _apply_head
