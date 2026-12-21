# SPDX-License-Identifier: Apache-2.0
"""Per-step scratch cache shared across KV-cache groups during metadata build.

``vllm.v1.worker.gpu.attn_utils.build_attn_metadata`` iterates over all
KV-cache groups in a step. Models with multiple KV-cache groups that share
the same sequence geometry (e.g. DeepSeek-V4.1 indexer / SWA groups) can
reuse pure-function metadata computed by the first group within the same
``build_attn_metadata`` invocation without modifying community ``vllm``.

``replay_start_cpu_scope`` additionally publishes the host-side
``replay_start`` tensor prepared by ``DeepseekV41ModelState.prepare_attn`` so
SWA builders can compute ``prefill_gather_lens`` and ``prefill_max_seqlen_k``
on the host without GPU-to-CPU ``.item()`` synchronizations.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

_STEP_CACHE: ContextVar[dict[Any, Any] | None] = ContextVar(
    "v41_attn_step", default=None
)
_REPLAY_START_CPU: ContextVar[torch.Tensor | None] = ContextVar(
    "v41_replay_start", default=None
)


def get_attn_step_cache() -> dict[Any, Any] | None:
    """Return the active step-scoped cache dict, or None outside a step."""
    return _STEP_CACHE.get()


def get_replay_start_cpu() -> torch.Tensor | None:
    """Return the host-side replay_start tensor for the active step, if any."""
    return _REPLAY_START_CPU.get()


@contextmanager
def attn_metadata_step_scope() -> Iterator[dict[Any, Any]]:
    """Create a fresh step-scoped cache for one ``build_attn_metadata`` call."""
    cache: dict[Any, Any] = {}
    token = _STEP_CACHE.set(cache)
    try:
        yield cache
    finally:
        _STEP_CACHE.reset(token)


@contextmanager
def replay_start_cpu_scope(tensor: torch.Tensor | None) -> Iterator[None]:
    """Publish host-side ``replay_start`` for ``DeepseekV41ModelState.prepare_attn``."""
    token = _REPLAY_START_CPU.set(tensor)
    try:
        yield
    finally:
        _REPLAY_START_CPU.reset(token)
