# SPDX-License-Identifier: Apache-2.0
"""Iluvatar wrappers for ``vllm.v1.executor.multiproc_executor``."""

from __future__ import annotations

import weakref
from collections import deque
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, InvalidStateError
from contextlib import suppress
from functools import wraps
from typing import Any


class _TrackedFuturesQueue(deque):
    """``deque`` subclass linking ``FutureWrapper`` back to its executor."""

    __slots__ = ("executor_ref",)

    def __init__(
        self,
        iterable: Any = (),
        *,
        executor_ref: weakref.ReferenceType[Any] | None = None,
    ) -> None:
        super().__init__(iterable)
        self.executor_ref = executor_ref


def _poison_executor_and_queue(self: Any, exc: BaseException) -> None:
    """Fail all remaining queued futures and mark the owning executor failed.

    Called once fail-fast skips unread responses in ``response_mqs``. Setting
    ``executor.is_failed = True`` before failing queued futures ensures neither
    already-queued futures (nor their callbacks) nor subsequent
    ``collective_rpc`` calls can submit or dequeue misaligned worker replies.
    """
    futures_queue = self.futures_queue
    exec_ref = getattr(futures_queue, "executor_ref", None)
    if exec_ref is not None:
        executor = exec_ref()
        if executor is not None:
            executor.is_failed = True
            executor._ilu_failfast_exc = exc

    while futures_queue:
        pending = futures_queue.pop()
        with suppress(InvalidStateError):
            pending.set_exception(exc)
    if not self.done():
        with suppress(InvalidStateError):
            self.set_exception(exc)


def make_failfast_collective_rpc(orig: Callable[..., Any]) -> Callable[..., Any]:
    """Bind ``futures_queue`` to its executor and enforce fail-closed state.

    Pure delegating wrapper over ``MultiprocExecutor.collective_rpc`` (inherited
    by ``RayExecutorV2``). Lazily upgrades ``self.futures_queue`` to a
    ``_TrackedFuturesQueue`` on first use and blocks further RPC submission or
    response consumption once fail-fast has skipped unread MQ responses.
    """

    @wraps(orig)
    def collective_rpc(self, *args, **kwargs):
        if (exc := getattr(self, "_ilu_failfast_exc", None)) is not None:
            raise RuntimeError("Executor failed.") from exc
        q = getattr(self, "futures_queue", None)
        if type(q) is deque:
            tracked = _TrackedFuturesQueue(q, executor_ref=weakref.ref(self))
            for fut in tracked:
                fut.futures_queue = tracked
            self.futures_queue = tracked
        return orig(self, *args, **kwargs)

    return collective_rpc


def make_failfast_future_result(orig: Callable[..., Any]) -> Callable[..., Any]:
    """Fail fast when a preceding queued RPC future already failed.

    In PP>1 ``step_with_batch_queue``, ``sample_future.result()`` drains the
    earlier ``execute_model`` future first. Upstream stores that exception and
    continues waiting on ``sample_future``, which stalls until RPC timeout when
    other PP stages are blocked in inter-stage communication.

    Scope & semantics:
    - Applies only once a preceding drained future has already returned an
      exception from ``_wait_for_response()`` (does not intercept blocking
      sequential ``response_mqs`` dequeue inside ``collective_rpc.get_response``).
    - Fail-closed on skip: skipping unread RPC responses leaves ``response_mqs``
      out of sync, so this wrapper marks the owning executor failed
      (``is_failed = True``) and fails all remaining futures in
      ``futures_queue`` with the root cause before raising.
    """

    @wraps(orig)
    def result(self, timeout=None):
        if timeout is not None:
            raise RuntimeError("timeout not implemented")

        while not self.done():
            future = self.futures_queue.pop()
            future._wait_for_response()
            if future is self:
                break
            try:
                exc = future.exception()
            except CancelledError:
                exc = None
            if exc is not None:
                _poison_executor_and_queue(self, exc)
                raise exc

        return Future.result(self)

    return result
