# SPDX-License-Identifier: Apache-2.0
"""Fail-fast draining for ``MultiprocExecutor`` / ``RayExecutorV2`` ``FutureWrapper``.

Corresponds to: vllm/v1/executor/multiproc_executor.py
Target        : FutureWrapper.result, MultiprocExecutor.collective_rpc
Baseline      : v0.31.0 (341bf7d4)
Why           : Under PP>1 with ``batch_queue``, ``sample_future.result()`` drains
                the preceding ``execute_model`` future first. Community
                ``FutureWrapper.result`` stores the earlier exception and keeps
                waiting on ``sample_future``, stalling until
                ``VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`` and hiding the root cause.
How           : Wrap ``FutureWrapper.result`` (shared by ``MultiprocExecutor`` and
                ``RayExecutorV2``) to propagate a preceding drained future's
                exception immediately, fail all remaining queued futures with the
                root cause, and mark the owning executor failed (``is_failed``)
                via a thin delegating wrapper on ``MultiprocExecutor.collective_rpc``
                so no subsequent RPC (e.g. consecutive utility calls handled by
                ``EngineCoreProc._invoke_utility_method``) can dequeue stale
                responses from desynchronized ``response_mqs``. Does not touch
                ``execute_dummy_batch`` (already owned by
                ``patch_dp_dummy_kv_harvest``).
Scope         : Covers queue-draining fail-fast once a preceding future's
                ``_wait_for_response()`` has already returned an exception
                (e.g. ``execute_model`` failed on a rank whose earlier ranks
                already replied, before waiting on ``sample_tokens``). Does not
                cover sequential cross-rank ``response_mqs`` dequeue blocking
                inside ``MultiprocExecutor.collective_rpc.get_response()``.
                Fail-closed once unread responses are skipped.
Remove        : When upstream vLLM fails fast in ``FutureWrapper.result`` (and
                ``poll`` if present). The ``collective_rpc`` fail-closed guard
                can be dropped once upstream includes ``call_id`` reply tagging
                (vLLM PR #70454).
"""

from __future__ import annotations

import inspect

from vllm_iluvatar.ilu_patch import general_patch as p

FUTURE_WRAPPER_RESULT_SOURCE = """\
def result(self, timeout=None):
    if timeout is not None:
        raise RuntimeError("timeout not implemented")

    # Drain any futures ahead of us in the queue.
    while not self.done():
        future = self.futures_queue.pop()
        future._wait_for_response()
    return super().result()
"""


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="fail-fast FutureWrapper.result draining with fail-closed executor",
    )


def _apply() -> None:
    from vllm.v1.executor.multiproc_executor import (
        FutureWrapper,
        MultiprocExecutor,
    )

    from vllm_iluvatar.v1.executor.multiproc_executor import (
        make_failfast_collective_rpc,
        make_failfast_future_result,
    )

    # Full-body fingerprint locks both the method signature and body.
    p.check_fingerprint(
        "FutureWrapper.result",
        inspect.getsource(FutureWrapper.result),
        FUTURE_WRAPPER_RESULT_SOURCE,
        resync_hint="Review FutureWrapper.result before updating fail-fast wrapper.",
    )

    FutureWrapper.result = make_failfast_future_result(  # type: ignore[method-assign]
        FutureWrapper.result
    )
    MultiprocExecutor.collective_rpc = make_failfast_collective_rpc(  # type: ignore[method-assign]
        MultiprocExecutor.collective_rpc
    )
