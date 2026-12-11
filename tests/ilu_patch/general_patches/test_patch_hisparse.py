# SPDX-License-Identifier: Apache-2.0
"""Functional unit tests for HiSparse CoreX patch (runtime + register_layer)."""

from __future__ import annotations

import inspect

import pytest
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.hisparse import runtime as hisparse_rt

from vllm_iluvatar.ilu_patch.general_patches import patch_hisparse as patch
from vllm_iluvatar.v1.attention.backends.mla.index_group import (
    ilu_hisparse_register_layer,
)
from vllm_iluvatar.v1.hisparse.runtime import IluHiSparseRuntime


def test_ilu_runtime_wait_for_staged_swap_is_same_stream() -> None:
    runtime = object.__new__(IluHiSparseRuntime)
    runtime._swap_staged = True
    runtime.wait_for_staged_swap()
    assert runtime._swap_staged is False

    runtime._swap_staged = False
    with pytest.raises(RuntimeError, match="not prefetched"):
        runtime.wait_for_staged_swap()


def test_apply_rebinds_runtime_and_register_layer(monkeypatch) -> None:
    monkeypatch.setattr(patch.p, "_APPLIED", set())

    patch._apply()

    assert hisparse_rt.HiSparseRuntime is IluHiSparseRuntime
    assert HiSparseMLAIndexGroup.register_layer is ilu_hisparse_register_layer
    assert "HiSparseRuntime" in inspect.getsource(
        hisparse_rt.create_hisparse_cache_handle
    )
