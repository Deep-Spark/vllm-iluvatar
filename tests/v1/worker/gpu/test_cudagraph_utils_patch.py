# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for ``patch_cudagraph_utils`` and ``make_capture``."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)

from vllm_iluvatar.ilu_patch import general_patch
from vllm_iluvatar.ilu_patch.general_patches.compilation import patch_cudagraph_utils
from vllm_iluvatar.v1.worker import dp_utils
from vllm_iluvatar.v1.worker.gpu import cudagraph_utils as ilu_cg


@pytest.fixture(autouse=True)
def restore_decode_state():
    previous = dp_utils.get_last_all_ranks_decode_only()
    try:
        yield
    finally:
        dp_utils.set_last_all_ranks_decode_only(previous)


def test_mtp_decode_then_mixed_without_profiling():
    observed = []

    def capture(self, create_forward_fn, progress_bar_desc):
        for count in (4, None):
            desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=8,
                num_reqs=2,
                uniform_token_count=count,
            )
            for warmup in (True, False):
                create_forward_fn(desc, warmup=warmup)

    def factory(desc, warmup):
        observed.append(dp_utils.get_last_all_ranks_decode_only())

    ilu_cg.make_capture(capture)(SimpleNamespace(decode_query_len=4), factory)
    assert observed == [True, True, False, False]


class _ClosurePayload:
    """Weak-referenceable stand-in for warmup attention metadata."""


def _make_desc(mode: CUDAGraphMode, num_tokens: int = 8) -> BatchExecutionDescriptor:
    return BatchExecutionDescriptor(
        cg_mode=mode,
        num_tokens=num_tokens,
        num_reqs=num_tokens,
        uniform_token_count=1 if mode == CUDAGraphMode.FULL else None,
    )


def test_make_capture_flushes_warmup_and_capture_prep_during_full_profiling(
    monkeypatch,
):
    events: list[str] = []
    warmup_payload_ref: list[weakref.ReferenceType[_ClosurePayload]] = []

    monkeypatch.setattr(
        torch.accelerator,
        "synchronize",
        lambda: events.append("sync"),
    )

    def _empty_cache():
        alive = warmup_payload_ref[0]() is not None if warmup_payload_ref else None
        events.append(f"empty_cache(warmup_alive={alive})")

    monkeypatch.setattr(torch.accelerator, "empty_cache", _empty_cache)

    def fake_original(self, create_forward_fn, progress_bar_desc="Capturing"):
        desc = _make_desc(CUDAGraphMode.FULL, num_tokens=24)
        forward_fn = create_forward_fn(desc, warmup=True)
        forward_fn(CUDAGraphMode.NONE)
        forward_fn = create_forward_fn(desc, warmup=False)
        events.append("sample_free_before")
        forward_fn(CUDAGraphMode.NONE)
        events.append("sample_free_after")

    def user_create_forward_fn(desc, warmup):
        events.append(f"create(warmup={warmup})")
        if warmup:
            payload = _ClosurePayload()
            warmup_payload_ref.append(weakref.ref(payload))

            def warmup_fn(cg_mode):
                assert payload is not None
                events.append(f"run_warmup({cg_mode.name})")

            return warmup_fn

        def capture_fn(cg_mode):
            events.append(f"run_capture({cg_mode.name})")

        return capture_fn

    wrapped = ilu_cg.make_capture(fake_original)
    mgr = SimpleNamespace(_capture_mem_samples=[], decode_query_len=1)
    wrapped(mgr, user_create_forward_fn)

    assert events == [
        "create(warmup=True)",
        "run_warmup(NONE)",
        "sync",
        "empty_cache(warmup_alive=False)",
        "create(warmup=False)",
        "sync",
        "empty_cache(warmup_alive=False)",
        "sample_free_before",
        "run_capture(NONE)",
        "sample_free_after",
    ]


def test_make_capture_does_not_mask_warmup_exception(monkeypatch):
    flushes: list[str] = []
    warmup_payload_ref: list[weakref.ReferenceType[_ClosurePayload]] = []

    def fail_sync():
        flushes.append("sync")
        raise RuntimeError("secondary sync failure")

    monkeypatch.setattr(torch.accelerator, "synchronize", fail_sync)
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: flushes.append("empty_cache")
    )

    def fake_original(self, create_forward_fn, progress_bar_desc="Capturing"):
        desc = _make_desc(CUDAGraphMode.FULL, num_tokens=24)
        forward_fn = create_forward_fn(desc, warmup=True)
        forward_fn(CUDAGraphMode.NONE)

    def user_create_forward_fn(desc, warmup):
        payload = _ClosurePayload()
        warmup_payload_ref.append(weakref.ref(payload))

        def warmup_fn(cg_mode):
            assert payload is not None
            raise ValueError("original warmup failure")

        return warmup_fn

    wrapped = ilu_cg.make_capture(fake_original)
    mgr = SimpleNamespace(_capture_mem_samples=[], decode_query_len=1)
    with pytest.raises(ValueError, match="original warmup failure"):
        wrapped(mgr, user_create_forward_fn)

    assert flushes == []
    assert warmup_payload_ref[0]() is None


@pytest.mark.parametrize(
    ("samples", "mode"),
    [
        (None, CUDAGraphMode.FULL),
        ([], CUDAGraphMode.PIECEWISE),
    ],
)
def test_make_capture_skips_flush_when_not_full_profiling(monkeypatch, samples, mode):
    flushes: list[str] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: flushes.append("s"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: flushes.append("e"))

    def fake_original(self, create_forward_fn, progress_bar_desc="Capturing"):
        desc = _make_desc(mode, num_tokens=16)
        fn = create_forward_fn(desc, warmup=True)
        fn(CUDAGraphMode.NONE)
        fn = create_forward_fn(desc, warmup=False)
        fn(mode)

    wrapped = ilu_cg.make_capture(fake_original)
    mgr = SimpleNamespace(_capture_mem_samples=samples, decode_query_len=1)
    wrapped(mgr, lambda _desc, warmup: (lambda _cg_mode: None))

    assert flushes == []


@pytest.mark.parametrize("query_len, expected", [(1, True), (4, False)])
def test_capture_publishes_decode_state_before_both_forwards(
    monkeypatch, query_len, expected
):
    events: list[str] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(
        torch.accelerator, "empty_cache", lambda: events.append("empty_cache")
    )
    monkeypatch.setattr(
        ilu_cg,
        "set_last_all_ranks_decode_only",
        lambda val: events.append(f"decode_only={val}"),
    )

    def fake_original(self, create_forward_fn, progress_bar_desc="Capturing"):
        desc = _make_desc(CUDAGraphMode.FULL, num_tokens=8)
        fn = create_forward_fn(desc, warmup=True)
        fn(CUDAGraphMode.NONE)
        fn = create_forward_fn(desc, warmup=False)
        events.append("sample_free_before")
        fn(CUDAGraphMode.NONE)

    wrapped = ilu_cg.make_capture(fake_original)
    mgr = SimpleNamespace(_capture_mem_samples=[], decode_query_len=query_len)
    wrapped(
        mgr,
        lambda _desc, warmup: (lambda _mode: events.append(f"run(warmup={warmup})")),
    )

    assert events == [
        f"decode_only={expected}",
        "run(warmup=True)",
        "sync",
        "empty_cache",
        f"decode_only={expected}",
        "sync",
        "empty_cache",
        "sample_free_before",
        "run(warmup=False)",
    ]


def test_patch_cudagraph_utils_register_is_idempotent(monkeypatch):
    original_capture = CudaGraphManager.capture
    applied_before = set(general_patch._APPLIED)
    try:
        general_patch._APPLIED.discard(patch_cudagraph_utils.__name__)
        patch_cudagraph_utils.register()
        after_first = CudaGraphManager.capture
        assert after_first is not original_capture

        patch_cudagraph_utils.register()
        assert CudaGraphManager.capture is after_first
    finally:
        CudaGraphManager.capture = original_capture
        general_patch._APPLIED.clear()
        general_patch._APPLIED.update(applied_before)


def test_make_capture_registers_manager_for_invalidation():
    from vllm_iluvatar.ilu_util.cudagraph_registry import (
        invalidate_cuda_graph_managers,
    )

    manager = CudaGraphManager.__new__(CudaGraphManager)
    manager.decode_query_len = 1
    manager.graphs = {"desc": object()}
    manager._graphs_captured = True

    def original(self, create_forward_fn, progress_bar_desc):
        return None

    ilu_cg.make_capture(original)(
        manager, lambda desc, warmup=False: (lambda mode: None)
    )
    assert invalidate_cuda_graph_managers()
    assert manager.graphs == {}
    assert manager._graphs_captured is False
