# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for fail-fast FutureWrapper.result draining."""

from __future__ import annotations

import inspect
from collections import deque

import pytest
from vllm.v1.engine import UtilityOutput
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor import multiproc_executor as upstream_mp

from vllm_iluvatar.ilu_patch import general_patch
from vllm_iluvatar.ilu_patch.general_patches.executor import (
    patch_multiproc_executor_failfast,
)
from vllm_iluvatar.v1.executor.multiproc_executor import (
    make_failfast_collective_rpc,
    make_failfast_future_result,
)


def _make_unpatched_subclass():
    raw_result = inspect.unwrap(upstream_mp.FutureWrapper.result)

    class _SubFutureWrapper(upstream_mp.FutureWrapper):
        result = raw_result

    return _SubFutureWrapper


def _make_patched_subclass():
    cls = _make_unpatched_subclass()
    cls.result = make_failfast_future_result(cls.result)
    return cls


def _make_patched_executor_class():
    raw_rpc = inspect.unwrap(upstream_mp.MultiprocExecutor.collective_rpc)

    class _SubExecutor(upstream_mp.MultiprocExecutor):
        collective_rpc = make_failfast_collective_rpc(raw_rpc)

    return _SubExecutor


def _make_mock_two_rank_executor(monkeypatch, *, fail_sample: bool):
    """Build a MultiprocExecutor backed by shared two-rank FIFO response MQs."""
    monkeypatch.setattr(upstream_mp, "FutureWrapper", _make_patched_subclass())
    exec_cls = _make_patched_executor_class()

    status_ok = upstream_mp.WorkerProc.ResponseStatus.SUCCESS
    status_fail = upstream_mp.WorkerProc.ResponseStatus.FAILURE

    response_queues: list[deque] = [deque(), deque()]
    broadcast_methods: list[str] = []

    class _FakeResponseMQ:
        def __init__(self, rank: int):
            self.rank = rank

        def dequeue(self, timeout=None):
            if not response_queues[self.rank]:
                raise AssertionError(f"rank {self.rank} response_mq underflow")
            return response_queues[self.rank].popleft()

    class _FakeBroadcastMQ:
        def enqueue(self, item):
            method, _args, _kwargs, output_rank = item
            broadcast_methods.append(method)
            ranks = range(2) if output_rank is None else (output_rank,)
            for rank in ranks:
                if method == "sample_tokens" and fail_sample:
                    response_queues[rank].append((status_fail, "sample OOM"))
                elif method == "bad_util":
                    response_queues[rank].append((status_fail, "bad util arg"))
                else:
                    response_queues[rank].append((status_ok, f"{method}{rank}"))

    executor = object.__new__(exec_cls)
    executor.is_failed = False
    executor.rpc_broadcast_mq = _FakeBroadcastMQ()
    executor.response_mqs = [_FakeResponseMQ(0), _FakeResponseMQ(1)]
    executor.futures_queue = deque()
    return executor, response_queues, broadcast_methods


def test_community_future_wrapper_fingerprint_matches():
    raw_result = inspect.unwrap(upstream_mp.FutureWrapper.result)
    assert general_patch.source_sha(
        inspect.getsource(raw_result)
    ) == general_patch.source_sha(
        patch_multiproc_executor_failfast.FUTURE_WRAPPER_RESULT_SOURCE
    )


def test_happy_path_drains_fifo_and_rejects_timeout():
    cls = _make_patched_subclass()
    q = deque()
    order = []

    def resp(name, val):
        def _fn():
            order.append(name)
            return val

        return _fn

    f1 = cls(q, resp("f1", 10), aggregate=lambda x: x + 1)
    f2 = cls(q, resp("f2", 20), aggregate=lambda x: x + 2)

    with pytest.raises(RuntimeError, match="timeout not implemented"):
        f2.result(timeout=1.0)
    assert list(q) == [f2, f1]

    assert f2.result() == 22
    assert f1.result() == 11
    assert order == ["f1", "f2"]
    assert not q


def test_preceding_failure_fails_fast_and_drains_entire_queue():
    cls = _make_patched_subclass()
    q = deque()
    err = RuntimeError("PP0 OOM")

    def fail():
        raise err

    def unexpected():
        raise AssertionError("must not wait on later RPC after earlier failure")

    failed_fut = cls(q, fail)
    mid_fut = cls(q, unexpected)
    target_fut = cls(q, unexpected)
    later_fut = cls(q, unexpected)

    # Queue layout (left -> right): [later_fut, target_fut, mid_fut, failed_fut]
    with pytest.raises(RuntimeError) as exc_info:
        target_fut.result()
    assert exc_info.value is err

    # All queued futures (including entries queued after self) receive root
    # cause so none can dequeue misaligned responses later.
    assert failed_fut.done() and failed_fut.exception() is err
    assert mid_fut.done() and mid_fut.exception() is err
    assert target_fut.done() and target_fut.exception() is err
    assert later_fut.done() and later_fut.exception() is err
    assert not q

    # Repeated .result() calls on failed futures are idempotent.
    for fut in (target_fut, failed_fut, later_fut):
        with pytest.raises(RuntimeError) as exc_info_again:
            fut.result()
        assert exc_info_again.value is err


def test_self_failure_preserves_later_queued_futures():
    cls = _make_patched_subclass()
    q = deque()
    err = RuntimeError("self failed")

    def fail():
        raise err

    self_fut = cls(q, fail)
    later_fut = cls(q, lambda: "still-ok")

    with pytest.raises(RuntimeError) as exc_info:
        self_fut.result()
    assert exc_info.value is err
    assert list(q) == [later_fut]
    assert later_fut.result() == "still-ok"
    assert not q


def test_consecutive_utilities_on_shared_mqs_fail_closed_without_misrouting(
    monkeypatch,
):
    # 1) No preceding failure: utilities A and B receive their own replies.
    ok_exec, ok_mqs, _ = _make_mock_two_rank_executor(monkeypatch, fail_sample=False)
    ok_exec.collective_rpc("execute_model", non_block=True, unique_reply_rank=1)
    ok_exec.collective_rpc("sample_tokens", non_block=True, unique_reply_rank=1)

    ok_outputs: list[UtilityOutput] = []
    for call_id, method in ((1, "A"), (2, "B")):
        EngineCoreProc._invoke_utility_method(
            "collective_rpc",
            lambda m=method: ok_exec.collective_rpc(m),
            UtilityOutput(call_id),
            ok_outputs.append,
        )

    assert [o.failure_message for o in ok_outputs] == [None, None]
    assert [o.result.result for o in ok_outputs] == [["A0", "A1"], ["B0", "B1"]]
    assert not ok_exec.is_failed
    assert not ok_mqs[0] and not ok_mqs[1]

    # 2) Preceding sample_tokens failed: utility A fails with root cause and
    # poisons executor so utility B fails closed instead of reading [A0, A1].
    bad_exec, bad_mqs, sent = _make_mock_two_rank_executor(
        monkeypatch, fail_sample=True
    )
    bad_exec.collective_rpc("execute_model", non_block=True, unique_reply_rank=1)
    sample_fut = bad_exec.collective_rpc(
        "sample_tokens", non_block=True, unique_reply_rank=1
    )

    fail_outputs: list[UtilityOutput] = []
    for call_id, method in ((1, "A"), (2, "B")):
        EngineCoreProc._invoke_utility_method(
            "collective_rpc",
            lambda m=method: bad_exec.collective_rpc(m),
            UtilityOutput(call_id),
            fail_outputs.append,
        )

    assert fail_outputs[0].result is None
    assert "sample OOM" in (fail_outputs[0].failure_message or "")
    assert bad_exec.is_failed is True

    # Utility B must fail closed: never broadcast B, never consume A's replies.
    assert fail_outputs[1].result is None
    assert "Executor failed." in (fail_outputs[1].failure_message or "")
    assert "B" not in sent
    assert list(bad_mqs[0]) == [(upstream_mp.WorkerProc.ResponseStatus.SUCCESS, "A0")]
    assert list(bad_mqs[1]) == [(upstream_mp.WorkerProc.ResponseStatus.SUCCESS, "A1")]

    # Next engine step consuming sample_fut still surfaces the root cause.
    with pytest.raises(RuntimeError, match="sample OOM"):
        sample_fut.result()


def test_self_utility_failure_on_idle_executor_does_not_poison_executor(monkeypatch):
    executor, mqs, _ = _make_mock_two_rank_executor(monkeypatch, fail_sample=False)

    with pytest.raises(RuntimeError, match="bad util arg"):
        executor.collective_rpc("bad_util", unique_reply_rank=1)
    assert executor.is_failed is False

    assert executor.collective_rpc("B") == ["B0", "B1"]
    assert not mqs[0] and not mqs[1]


def test_register_is_idempotent_and_rejects_drifted_source(monkeypatch):
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(
        general_patch,
        "_enabled",
        lambda env: env == general_patch.ENV_CHECK_FINGERPRINT,
    )

    sub_cls = _make_unpatched_subclass()
    raw_rpc = inspect.unwrap(upstream_mp.MultiprocExecutor.collective_rpc)

    class _SubExecutor(upstream_mp.MultiprocExecutor):
        collective_rpc = raw_rpc

    monkeypatch.setattr(upstream_mp, "FutureWrapper", sub_cls)
    monkeypatch.setattr(upstream_mp, "MultiprocExecutor", _SubExecutor)

    patch_multiproc_executor_failfast.register()
    wrapped_result = sub_cls.result
    wrapped_rpc = _SubExecutor.collective_rpc
    assert getattr(wrapped_result, "__wrapped__", None) is not None
    assert getattr(wrapped_rpc, "__wrapped__", None) is not None

    # Second register() is a no-op via register_once.
    patch_multiproc_executor_failfast.register()
    assert sub_cls.result is wrapped_result
    assert _SubExecutor.collective_rpc is wrapped_rpc

    class _DriftedFutureWrapper(upstream_mp.FutureWrapper):
        def result(self, timeout=None):
            if timeout is not None:
                raise RuntimeError("timeout not implemented")
            while not self.done():
                future = self.futures_queue.pop()
                future._wait_for_response()
                # Drifted upstream body
            return super().result()

    class _UntouchedExecutor(upstream_mp.MultiprocExecutor):
        collective_rpc = raw_rpc

    monkeypatch.setattr(upstream_mp, "FutureWrapper", _DriftedFutureWrapper)
    monkeypatch.setattr(upstream_mp, "MultiprocExecutor", _UntouchedExecutor)
    with pytest.raises(RuntimeError, match="source changed vs baseline"):
        patch_multiproc_executor_failfast._apply()
    # Atomic guard: failed fingerprint leaves collective_rpc untouched.
    assert _UntouchedExecutor.collective_rpc is raw_rpc
