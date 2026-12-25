# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-microbatch coalesced decode for V2 async PP scheduling.

Corresponds to:
    vllm/v1/core/sched/async_scheduler.py

Target   : vllm.v1.core.sched.async_scheduler.AsyncScheduler.__init__
Baseline : v0.31.0 (341bf7d4)
Why      : With async V2 PP>1, upstream forces ``decode_stagger = pp_size`` on
           non-XPU platforms, permanently splitting staggered concurrent
           requests into disjoint parity microbatches. In weight-bandwidth-bound
           Looped-PP2 decode (e.g. GLM-5.4 TP8xPP2), running 2 microbatches
           doubles weight reads per step and exposes PP0 to SWDRV-5168 stalls
           from a resident broadcast kernel during the second microbatch's
           forward pass.
How      : when ``VLLM_ILU_PP_DECODE_MICROBATCH=0``, wrap
           ``AsyncScheduler.__init__`` to set ``decode_stagger = 1``.
           Paired with ``PPHandler`` ``ring_depth = 1`` and stream ordering in
           ``patch_pp_utils``, ``max_concurrent_batches = 2`` in
           ``patch_pp_queue``, and ``_pp_send_work`` draining in
           ``IluWorker.sample_tokens``.
Layout   : this file only wires ``AsyncScheduler.__init__``; the helper lives
           in ``vllm_iluvatar/v1/core/sched/async_scheduler.py`` and
           ``PPHandler`` wiring lives in
           ``ilu_patch/general_patches/distributed/patch_pp_utils.py``.
Scope    : Opt-in Iluvatar V2 async pipeline-parallel serving.
Enable   : ``VLLM_ILU_PP_DECODE_MICROBATCH=0``.
Remove   : when upstream exposes a platform-agnostic toggle equivalent to
           ``VLLM_XPU_PP_MICROBATCH=0``.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

from vllm.logger import init_logger

from vllm_iluvatar.ilu_patch import general_patch as p

logger = init_logger(__name__)

# vLLM 341bf7d4; normalized source SHA256.
ASYNC_SCHEDULER_INIT_SHA = (
    "bf4e8fb0c0633f06a7f2411b8f3ac36e363dcb7d29a085f94022da648f0ff12e"
)


def _apply() -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.v1.core.sched.async_scheduler import (
        make_async_scheduler_single_microbatch_init,
    )

    if ilu_envs.VLLM_ILU_PP_DECODE_MICROBATCH:
        return

    if getattr(AsyncScheduler.__init__, "_ilu_single_microbatch_patched", False):
        return

    sched_orig = inspect.unwrap(AsyncScheduler.__init__)
    p.check_fingerprint(
        "AsyncScheduler.__init__",
        inspect.getsource(sched_orig),
        ASYNC_SCHEDULER_INIT_SHA,
        baseline_is_hash=True,
        resync_hint="Review AsyncScheduler.__init__ decode_stagger before updating source hash.",
    )
    wrapped_sched_init = make_async_scheduler_single_microbatch_init(
        AsyncScheduler.__init__
    )
    p.check_signatures(
        SimpleNamespace(__init__=AsyncScheduler.__init__),
        SimpleNamespace(__init__=wrapped_sched_init),
        ["__init__"],
        strict=True,
    )
    wrapped_sched_init._ilu_single_microbatch_patched = True  # type: ignore[attr-defined]
    # [ILU override] Coalesce PP decode steps into 1 microbatch (decode_stagger=1).
    AsyncScheduler.__init__ = wrapped_sched_init  # type: ignore[method-assign]

    logger.info("ILU: disabled V2 async PP decode microbatching (decode_stagger=1).")


def register() -> None:
    """Register the opt-in V2 async PP single-microbatch scheduler patch once."""
    p.register_once(
        __name__,
        _apply,
        detail="V2 async PP single-microbatch coalesced decode (decode_stagger=1)",
    )
