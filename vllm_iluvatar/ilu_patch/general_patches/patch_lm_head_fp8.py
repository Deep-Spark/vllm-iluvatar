# SPDX-License-Identifier: Apache-2.0
"""Wiring for FP8 ParallelLMHead logits GEMM on Iluvatar.

Corresponds to: vllm/model_executor/layers/vocab_parallel_embedding.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

The override implementation lives in
``vllm_iluvatar.model_executor.layers.vocab_parallel_embedding``.

Target   : UnquantizedEmbeddingMethod.process_weights_after_loading,
           UnquantizedEmbeddingMethod.apply
Baseline : main_61ac3680210
Why      : decode lm_head is [M,2048] x [151936,2048]; BF16 is bandwidth-bound
           on the huge weight. Per-channel FP8 weight (built once at load) plus
           dynamic per-token act quant is ~2x at M=8. Linear layers stay on
           their own MIN_M gate; this patch is lm_head-only.
How      : wrap the two UnquantizedEmbeddingMethod methods (no body copy, so
           no fingerprint). ``apply`` is what ``LogitsProcessor._apply_head``
           calls. Pre-quant attaches ``_ilu_fp8_w`` / ``_ilu_fp8_ws`` on the
           ``ParallelLMHead`` (or the tied ``VocabParallelEmbedding`` that ASR
           uses as lm_head) and leaves the BF16 ``weight`` for embeddings.
Scope    : unquantized ParallelLMHead on Iluvatar, gated by
           ``VLLM_ILU_LM_HEAD_FP8`` (default ON).
Remove   : when community lm_head has a platform FP8 hook.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="UnquantizedEmbeddingMethod apply/process -> FP8 ParallelLMHead",
    )


def _apply() -> None:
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
    orig_head = LogitsProcessor._apply_head

    def process_weights_after_loading(self, layer):
        orig_process(self, layer)
        maybe_prequant_lm_head(layer)

    def apply(self, layer, x, bias=None):
        if _can_use_fp8_lm_head(layer, x):
            return fp8_lm_head(layer, x, bias)
        return orig_apply(self, layer, x, bias)

    def _apply_head(self, lm_head, hidden_states, embedding_bias=None):
        # Same dtype as hidden_states: this is the unquantized apply() path.
        # Intercept here so we still win if a later logits_processor change
        # stops going through UnquantizedEmbeddingMethod.apply.
        if (
            self.head_dtype is None or self.head_dtype == hidden_states.dtype
        ) and _can_use_fp8_lm_head(lm_head, hidden_states):
            return fp8_lm_head(lm_head, hidden_states, embedding_bias)
        return orig_head(self, lm_head, hidden_states, embedding_bias)

    UnquantizedEmbeddingMethod.process_weights_after_loading = (
        process_weights_after_loading
    )
    UnquantizedEmbeddingMethod.apply = apply
    LogitsProcessor._apply_head = _apply_head
