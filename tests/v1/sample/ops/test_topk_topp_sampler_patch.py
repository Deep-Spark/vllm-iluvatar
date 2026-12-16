# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the top-k/top-p sampler general patch.

The implementation imports ``torch`` and the paired community sampler module,
but this patch's ownership is pure Python wiring and branch selection. The tests
therefore inject minimal fake modules instead of requiring a real CoreX runtime.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


def _package(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__path__ = []
    return module


def _install_fake_vllm(monkeypatch, *, is_cpu: bool) -> ModuleType:
    torch = ModuleType("torch")
    torch.Tensor = object

    vllm = _package("vllm")
    vllm.envs = SimpleNamespace(VLLM_ILU_GLM_SAMPLING_MODE="off")
    model = ModuleType("vllm.config.model")
    model.PROCESSED_LOGPROBS_MODES = ()
    monkeypatch.setitem(sys.modules, "vllm.config", _package("vllm.config"))
    monkeypatch.setitem(sys.modules, "vllm.config.model", model)
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(is_cpu=lambda: is_cpu)
    v1 = _package("vllm.v1")
    sample = _package("vllm.v1.sample")
    ops = _package("vllm.v1.sample.ops")
    community = ModuleType("vllm.v1.sample.ops.topk_topp_sampler")

    def apply_top_k_top_p(logits, k, p):
        return "community"

    community.TopKTopPSampler = type(
        "TopKTopPSampler",
        (),
        {
            "forward_native": lambda self, logits, generators, k, p: "native",
        },
    )
    community.HAS_TRITON = True
    community.apply_top_k_top_p = apply_top_k_top_p
    community.apply_top_k_top_p_triton = lambda *args, **kwargs: "triton"
    community.apply_top_k_top_p_pytorch = lambda *args, **kwargs: "pytorch"

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, "vllm.v1", v1)
    monkeypatch.setitem(sys.modules, "vllm.v1.sample", sample)
    monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops", ops)
    monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.topk_topp_sampler", community)

    vllm.platforms = platforms
    vllm.v1 = v1
    v1.sample = sample
    sample.ops = ops
    ops.topk_topp_sampler = community

    return community


def _load_impl(monkeypatch, name):
    parent, _, attr = name.rpartition(".")
    package = importlib.import_module(parent)
    path = Path(__file__).parents[4] / (name.replace(".", "/") + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    monkeypatch.setitem(sys.modules, name, impl)
    monkeypatch.setattr(package, attr, impl, raising=False)
    return impl


@pytest.mark.parametrize("glm_first", [True, False])
def test_sampler_patches_are_independent(monkeypatch, glm_first):
    from vllm_iluvatar.ilu_patch import general_patch
    from vllm_iluvatar.ilu_patch.general_patches.models.glm import patch_sampling
    from vllm_iluvatar.ilu_patch.general_patches.sampling import (
        patch_topk_topp_sampler,
    )

    monkeypatch.setattr(general_patch, "_APPLIED", set())
    community = _install_fake_vllm(monkeypatch, is_cpu=False)
    native = community.TopKTopPSampler.forward_native
    mask = community.apply_top_k_top_p
    states = ModuleType("vllm.v1.worker.gpu.sample.states")
    states.apply_top_k_top_p = mask
    monkeypatch.setitem(sys.modules, states.__name__, states)
    glm = _load_impl(monkeypatch, "vllm_iluvatar.v1.sample.ops.glm_sampling")
    common = _load_impl(monkeypatch, "vllm_iluvatar.v1.sample.ops.topk_topp_sampler")

    if glm_first:
        patch_sampling.register()
        assert community.TopKTopPSampler.forward_native is glm.forward_native
        assert community.apply_top_k_top_p is states.apply_top_k_top_p is mask
    else:
        patch_topk_topp_sampler.register()
        assert community.TopKTopPSampler.forward_native is native
        assert states.apply_top_k_top_p is common.apply_top_k_top_p

    patch_sampling.register()
    patch_topk_topp_sampler.register()
    assert community.TopKTopPSampler.forward_native is glm.forward_native
    assert (
        community.apply_top_k_top_p
        is states.apply_top_k_top_p
        is common.apply_top_k_top_p
    )
    assert glm._original_forward_native is native
    assert common._original_apply_top_k_top_p is mask
    assert community.apply_top_k_top_p(None, None, None) == "community"
    assert community.TopKTopPSampler().forward_native(None, {}, None, None) == "native"
