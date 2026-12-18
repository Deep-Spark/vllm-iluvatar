# SPDX-License-Identifier: Apache-2.0
"""Corresponds to: vllm/v1/core/sched/async_scheduler.py

ILU single-microbatch coalesced decode helper for V2 async PP scheduling.
Runtime wiring and drift guards live in
``ilu_patch.general_patches.patch_pp_decode_microbatch``.

Target   : vllm.v1.core.sched.async_scheduler.AsyncScheduler.__init__
Baseline : v0.31.0 (341bf7d4)
Why      : With async V2 PP>1, upstream hardcodes ``decode_stagger = pp_size``
           outside XPU, permanently locking staggered concurrent requests into
           disjoint parity microbatches. On weight-bandwidth-bound Looped-PP2
           decode (e.g. GLM-5.4 TP8xPP2), splitting C concurrent requests into
           two microbatches doubles weight reads per step and exposes PP0 to
           SWDRV-5168 stalls from a resident broadcast kernel during the second
           microbatch's forward pass.
How      : wrap ``AsyncScheduler.__init__`` to set ``decode_stagger = 1`` when
           ``VLLM_ILU_PP_DECODE_MICROBATCH=0`` (mirroring upstream's
           ``VLLM_XPU_PP_MICROBATCH=0`` path), paired with ``ring_depth = 1``
           in ``PPHandler`` and ``max_concurrent_batches = 2`` in
           ``VllmConfig``.
Scope    : Opt-in Iluvatar V2 async pipeline-parallel serving.
Remove   : When upstream generalizes ``VLLM_XPU_PP_MICROBATCH`` into a
           platform-agnostic PP decode microbatching control.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps


def make_async_scheduler_single_microbatch_init(
    original_init: Callable[..., None],
) -> Callable[..., None]:
    """Wrap ``AsyncScheduler.__init__`` to coalesce PP decode into 1 microbatch."""

    @wraps(original_init)
    def __init__(self, *args, **kwargs) -> None:
        original_init(self, *args, **kwargs)
        if self.pp_size > 1:
            self.decode_stagger = 1

    return __init__
