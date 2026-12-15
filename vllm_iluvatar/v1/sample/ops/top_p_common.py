# SPDX-License-Identifier: Apache-2.0
"""Shared V2 top-p guard for logits processors bypassed by both fast paths."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.sample.sampler import Sampler


def can_skip_logits_processors(sampler: Sampler, idx_mapping_np: np.ndarray) -> bool:
    # Match exactly the upstream no-op conditions. Never silently bypass a
    # custom processor, a subclass, or an active standard processor.
    processors = sampler.logits_processors
    if [type(p) for p in processors] != [LogitBiasState, PenaltiesState, BadWordsState]:
        return False
    bias, penalties, bad_words = processors
    if (
        np.any(bias.use_logit_bias[idx_mapping_np])
        or np.any(penalties.use_penalty[idx_mapping_np])
        or np.any(bad_words.num_bad_words.np[idx_mapping_np])
    ):
        return False
    budget = sampler.thinking_budget_state
    return not (budget.enabled and np.any(budget.use_thinking_budget[idx_mapping_np]))
