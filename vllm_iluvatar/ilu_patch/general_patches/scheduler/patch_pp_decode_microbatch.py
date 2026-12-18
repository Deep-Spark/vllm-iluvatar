# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-microbatch coalesced decode for V2 async PP serving.

Corresponds to:
    vllm/v1/core/sched/async_scheduler.py
    vllm/v1/worker/gpu/pp_utils.py

Target   : vllm.v1.core.sched.async_scheduler.AsyncScheduler.__init__;
           vllm.v1.worker.gpu.pp_utils.PPHandler.{__init__,
           get_prev_sampled_outputs, broadcast, broadcast_drafts}
Baseline : v0.31.0 (341bf7d4)
Why      : With async V2 PP>1, upstream forces ``decode_stagger = pp_size`` and
           ``ring_depth = pp_size`` on non-XPU platforms, permanently splitting
           staggered concurrent requests into disjoint parity microbatches.
           In weight-bandwidth-bound Looped-PP2 decode (e.g. GLM-5.4 TP8xPP2),
           running 2 microbatches doubles weight reads per step and exposes PP0
           to SWDRV-5168 stalls from a resident broadcast kernel during the
           second microbatch's forward pass.

           When ``ring_depth`` is reduced to 1, step ``T+1`` on non-last ranks
           causally waits for step ``T``'s ``broadcast_group`` completion before
           sending step ``T+1`` hidden states on ``pp_group``. Without explicit
           GPU stream ordering between ``broadcast_stream`` and ``main_stream``
           on the last rank (and draining ``_pp_send_work`` before ``receive``
           on non-last ranks), ``pp_group`` and ``broadcast_group`` NCCL
           kernels can launch concurrently with a circular dependency and
           deadlock across ranks.
How      : when ``VLLM_ILU_PP_DECODE_MICROBATCH=0``, wrap:
           - ``AsyncScheduler.__init__`` to set ``decode_stagger = 1``,
           - ``PPHandler.__init__`` to set ``ring_depth = 1``,
           - ``PPHandler.get_prev_sampled_outputs`` to always order
             ``main_stream`` after the popped event even on ``exclude_mask.all()``,
           - ``PPHandler.broadcast`` (when ``num_speculative_steps == 0``) and
             ``PPHandler.broadcast_drafts`` to order ``main_stream`` after
             ``broadcast_stream``.
           Paired with ``max_concurrent_batches = 2`` in ``patch_pp_queue`` and
           ``_pp_send_work`` draining in ``IluWorker.sample_tokens``.
Layout   : this file only wires the patch; implementations live in
           ``vllm_iluvatar/v1/core/sched/async_scheduler.py`` and
           ``vllm_iluvatar/v1/worker/gpu/pp_utils.py``.
Scope    : Opt-in Iluvatar V2 async pipeline-parallel serving.
Enable   : ``VLLM_ILU_PP_DECODE_MICROBATCH=0``.
Remove   : when upstream exposes a platform-agnostic toggle equivalent to
           ``VLLM_XPU_PP_MICROBATCH=0`` with stream ordering between
           ``broadcast_group`` and ``pp_group``.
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
PPHANDLER_INIT_SHA = "37b6e0d3c3af50e01f69a39ef4483008a6f1555753e5bd130dd061df165c10aa"
PPHANDLER_GET_PREV_SHA = (
    "47ab30382172ebded0b0baf6d5feadface82bcea479557a8bdcc509a6ec37275"
)
PPHANDLER_BROADCAST_SHA = (
    "d8d5e43cd6d22eea6a629537e0780d22af537b6caadecb8cb85ce404e27448cd"
)
PPHANDLER_BROADCAST_DRAFTS_SHA = (
    "e2cb75dabc5f87212ab1147549c8906e510354804245538dc0152ea45f93cda1"
)


def _apply() -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.worker.gpu.pp_utils import PPHandler

    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.v1.core.sched.async_scheduler import (
        make_async_scheduler_single_microbatch_init,
    )
    from vllm_iluvatar.v1.worker.gpu.pp_utils import (
        make_pphandler_single_microbatch_broadcast,
        make_pphandler_single_microbatch_broadcast_drafts,
        make_pphandler_single_microbatch_get_prev,
        make_pphandler_single_microbatch_init,
    )

    if ilu_envs.VLLM_ILU_PP_DECODE_MICROBATCH:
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
    # [ILU override] Coalesce PP decode steps into 1 microbatch (decode_stagger=1).
    AsyncScheduler.__init__ = wrapped_sched_init  # type: ignore[method-assign]

    pp_methods = (
        (
            "__init__",
            PPHANDLER_INIT_SHA,
            make_pphandler_single_microbatch_init,
        ),
        (
            "get_prev_sampled_outputs",
            PPHANDLER_GET_PREV_SHA,
            make_pphandler_single_microbatch_get_prev,
        ),
        (
            "broadcast",
            PPHANDLER_BROADCAST_SHA,
            make_pphandler_single_microbatch_broadcast,
        ),
        (
            "broadcast_drafts",
            PPHANDLER_BROADCAST_DRAFTS_SHA,
            make_pphandler_single_microbatch_broadcast_drafts,
        ),
    )
    for name, expected_sha, factory in pp_methods:
        current_fn = getattr(PPHandler, name)
        p.check_fingerprint(
            f"PPHandler.{name}",
            inspect.getsource(inspect.unwrap(current_fn)),
            expected_sha,
            baseline_is_hash=True,
            resync_hint=f"Review PPHandler.{name} before updating source hash.",
        )
        wrapped = factory(current_fn)
        p.check_signatures(
            SimpleNamespace(**{name: current_fn}),
            SimpleNamespace(**{name: wrapped}),
            [name],
            strict=True,
        )
        # [ILU override] Single-microbatch ring_depth=1 and broadcast/pp stream ordering.
        setattr(PPHandler, name, wrapped)

    logger.info(
        "ILU: disabled V2 async PP decode microbatching "
        "(decode_stagger=1, ring_depth=1, ordered pp/broadcast streams)."
    )


def register() -> None:
    """Register the opt-in V2 async PP single-microbatch decode patch once."""
    p.register_once(
        __name__,
        _apply,
        detail=(
            "V2 async PP single-microbatch coalesced decode "
            "(decode_stagger=1, ring_depth=1, ordered pp/broadcast streams)"
        ),
    )
