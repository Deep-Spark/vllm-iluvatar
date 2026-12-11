# SPDX-License-Identifier: Apache-2.0
"""Unit tests for V2 CUDAGraph memory profiling fixes."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_iluvatar.v1.worker.gpu import cudagraph_profiling as cg_prof

MIB = 1024 * 1024


def test_extrapolate_cancels_negative_gc_sample_sign_inversion():
    """Negative GC sample in mem_samples must not inflate measured - sum + est."""
    measured = 272 * MIB
    mem_samples = [6 * MIB, -204 * MIB]
    total_graphs = 4

    full_est = cg_prof.extrapolate_full_graph_memory(mem_samples, total_graphs)
    final = max(measured - sum(mem_samples) + full_est, 0)
    assert final == measured + 2 * MIB


def test_extrapolate_exact_when_all_graphs_captured():
    measured = 348 * MIB
    mem_samples = [100 * MIB, -204 * MIB, 12 * MIB, 0]
    full_est = cg_prof.extrapolate_full_graph_memory(mem_samples, total_graphs=4)
    assert max(measured - sum(mem_samples) + full_est, 0) == measured


def test_extrapolate_matches_upstream_on_positive_samples():
    measured = 250 * MIB
    mem_samples = [100 * MIB, 10 * MIB]
    total_graphs = 10
    full_est = cg_prof.extrapolate_full_graph_memory(mem_samples, total_graphs)
    assert full_est == 190 * MIB
    assert measured - sum(mem_samples) + full_est == measured + 80 * MIB


def test_extrapolate_edge_cases():
    assert cg_prof.extrapolate_full_graph_memory([], 4) == 0
    assert cg_prof.extrapolate_full_graph_memory([10 * MIB], 0) == 0
    assert cg_prof.extrapolate_full_graph_memory([10 * MIB], 1) == 10 * MIB
    assert cg_prof.extrapolate_full_graph_memory([10 * MIB], 3) == 12 * MIB


def test_general_patch_rebinds_and_is_idempotent():
    from vllm.v1.worker.gpu import cudagraph_utils as cgu

    from vllm_iluvatar.ilu_patch.general_patches import (
        patch_cudagraph_memory_profile,
    )

    patch_cudagraph_memory_profile._apply()
    assert cgu._extrapolate_full_graph_memory is cg_prof.extrapolate_full_graph_memory
    patch_cudagraph_memory_profile._apply()
    assert cgu._extrapolate_full_graph_memory is cg_prof.extrapolate_full_graph_memory


def test_cudagraph_profiling_scope_separates_persistent_init_and_small_capture(
    monkeypatch,
):
    # entry:        free=2762 MiB, reserved=28138 MiB
    # capture pre:  free=2634 MiB, reserved=28392 MiB
    # capture post: free=2300 MiB, reserved=28860 MiB
    #   -> clean_free_drop=334 MiB, retained_torch=468 MiB -> effective=468 MiB
    # exit:         free=2480 MiB (persistent_free_drop=282 MiB, +64 MiB buddy)
    #               reserved=28356 MiB (persistent_torch=218 MiB)
    #   -> pure_cg_estimate = 468 - 218 = 250 MiB
    mem_info_seq = iter(
        [
            (2762 * MIB, 32768 * MIB),
            (2634 * MIB, 32768 * MIB),
            (2300 * MIB, 32768 * MIB),
            (2480 * MIB, 32768 * MIB),
        ]
    )
    reserved_seq = iter([28138 * MIB, 28392 * MIB, 28860 * MIB, 28356 * MIB])

    class _DummyCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: _DummyCtx())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _dev=None: next(mem_info_seq)
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda _dev=None: next(reserved_seq)
    )

    observed = {}

    class _FakeRunner:
        device = torch.device("cuda:0")
        cudagraph_manager = SimpleNamespace(
            _max_full_descs_to_capture=2,
            _capture_descs={CUDAGraphMode.FULL: [24, 18, 12, 6]},
        )

        def capture_model(self, profile_only: bool = False) -> int:
            assert profile_only is True
            observed["max_full_during_capture"] = (
                self.cudagraph_manager._max_full_descs_to_capture
            )
            return 334 * MIB

        def profile_cudagraph_memory(self) -> int:
            return self.capture_model(profile_only=True)

    runner = _FakeRunner()
    with cg_prof.cudagraph_memory_profiling_scope(runner):
        pure_est = runner.profile_cudagraph_memory()

    assert observed["max_full_during_capture"] == 4
    assert runner._ilu_persistent_cg_init_bytes == 282 * MIB
    assert pure_est == (468 - 218) * MIB


def test_cudagraph_profiling_scope_keeps_sample_limit_for_large_capture_sets():
    observed = {}

    class _FakeRunner:
        device = torch.device("cpu")
        cudagraph_manager = SimpleNamespace(
            _max_full_descs_to_capture=2,
            _capture_descs={CUDAGraphMode.FULL: list(range(1, 33))},
        )

        def capture_model(self, profile_only: bool = False) -> int:
            observed["max_full"] = self.cudagraph_manager._max_full_descs_to_capture
            return 64 * MIB

        def profile_cudagraph_memory(self) -> int:
            return self.capture_model(profile_only=True)

    runner = _FakeRunner()
    with cg_prof.cudagraph_memory_profiling_scope(runner):
        est = runner.profile_cudagraph_memory()

    assert observed["max_full"] == 2
    assert est == 64 * MIB
    assert runner._ilu_persistent_cg_init_bytes == 0
