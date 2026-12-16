# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for compilation backend compatibility patches."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from vllm_iluvatar.ilu_patch.general_patches.compilation import (
    patch_compilation_backends,
)


def _install_fake_modules(monkeypatch, community):
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.compilation", ModuleType("vllm.compilation"))
    monkeypatch.setitem(sys.modules, community.__name__, community)
    caching = ModuleType("vllm.compilation.caching")
    caching.reconstruct_serializable_fn_from_mega_artifact = lambda *args: None
    caching.compile_execution_fn = lambda *args: None
    monkeypatch.setitem(sys.modules, caching.__name__, caching)


def test_vllm_backend_call_accepts_torch_compile_options(monkeypatch):
    calls = []
    wrap_calls = []

    class VllmBackend:
        def __call__(self, graph, example_inputs):
            calls.append((self, graph, example_inputs))
            return "compiled"

    def wrap_with_cudagraph_if_needed(*args):
        wrap_calls.append(args)
        return "wrapped"

    community = ModuleType("vllm.compilation.backends")
    community.VllmBackend = VllmBackend
    community.wrap_with_cudagraph_if_needed = wrap_with_cudagraph_if_needed

    _install_fake_modules(monkeypatch, community)

    patch_compilation_backends._apply()

    backend = VllmBackend()
    graph = SimpleNamespace(name="graph")
    example_inputs = [object()]

    assert backend(graph, example_inputs, options={"mode": "ignored"}) == "compiled"
    assert calls == [(backend, graph, example_inputs)]


def test_piecewise_cudagraph_uses_graph_forward_for_ixformer_torch_ops(
    monkeypatch,
):
    wrap_calls = []

    class VllmBackend:
        def __call__(self, graph, example_inputs):
            return "compiled"

    def wrap_with_cudagraph_if_needed(*args):
        wrap_calls.append(args)
        return "wrapped"

    community = ModuleType("vllm.compilation.backends")
    community.VllmBackend = VllmBackend
    community.wrap_with_cudagraph_if_needed = wrap_with_cudagraph_if_needed

    _install_fake_modules(monkeypatch, community)
    monkeypatch.setattr(
        patch_compilation_backends, "ixformer_torch_ops_enabled", lambda: True
    )

    patch_compilation_backends._apply()

    graph_forward = object()
    piecewise_backend = SimpleNamespace(graph=SimpleNamespace(forward=graph_forward))
    result = community.wrap_with_cudagraph_if_needed(
        piecewise_backend,
        "vllm_config",
        "compilation_config",
        True,
        False,
    )

    assert result == "wrapped"
    assert wrap_calls == [
        (graph_forward, "vllm_config", "compilation_config", True, False)
    ]


def test_piecewise_cudagraph_falls_back_without_graph_forward(
    monkeypatch,
):
    wrap_calls = []

    class VllmBackend:
        def __call__(self, graph, example_inputs):
            return "compiled"

    def wrap_with_cudagraph_if_needed(*args):
        wrap_calls.append(args)
        return "wrapped"

    community = ModuleType("vllm.compilation.backends")
    community.VllmBackend = VllmBackend
    community.wrap_with_cudagraph_if_needed = wrap_with_cudagraph_if_needed

    _install_fake_modules(monkeypatch, community)
    monkeypatch.setattr(
        patch_compilation_backends, "ixformer_torch_ops_enabled", lambda: True
    )

    patch_compilation_backends._apply()

    piecewise_backend = SimpleNamespace(graph=None)
    result = community.wrap_with_cudagraph_if_needed(
        piecewise_backend,
        "vllm_config",
        "compilation_config",
        True,
        True,
    )

    assert result is piecewise_backend
    assert wrap_calls == []


def test_aot_cache_rebinds_fx_forwards_outside_the_artifact(monkeypatch):
    from torch import fx
    from vllm.compilation.codegen import compile_execution_fn

    monkeypatch.setattr(
        patch_compilation_backends, "ixformer_torch_ops_enabled", lambda: True
    )
    code = """
def execution_fn(x, *, __vllm_submods__):
    x = __vllm_submods__[0](x)
    x = x - 1
    return __vllm_submods__[2](x)
"""
    first = fx.symbolic_trace(lambda x: x + 2)
    last = fx.symbolic_trace(lambda x: x * 3)
    compiled_last = last.forward
    subgraphs = {"first": first, "last": last}
    graph = SimpleNamespace(get_submodule=subgraphs.__getitem__)
    wrap_calls = []

    def wrap(forward, config, compilation_config, is_first, is_last):
        wrap_calls.append((forward, is_first, is_last))
        return forward

    def deserialize(data, fake_mode):
        assert data == b"original split graph"
        # A deserialized graph must generate its forward before it can run.
        for subgraph in subgraphs.values():
            subgraph.recompile()
            del type(subgraph).forward
        return graph

    def reconstruct(state, artifacts, *args):
        callables = {name: compiled_last for name in artifacts.submodule_names()}
        return caching.compile_execution_fn(
            state["execution_code"], callables, state["submod_names"]
        )

    caching = SimpleNamespace(
        compile_execution_fn=compile_execution_fn,
        reconstruct_serializable_fn_from_mega_artifact=reconstruct,
        VllmSerializableFunction=SimpleNamespace(deserialize_graph_module=deserialize),
    )
    patch_compilation_backends._patch_aot_reconstruction(caching, wrap)
    state = {
        "execution_code": code,
        "submod_names": ["first", "inlined", "last"],
        "graph_module": b"original split graph",
    }
    artifacts = SimpleNamespace(submodule_names=lambda: [])
    config = SimpleNamespace(compilation_config=object())

    warm = caching.reconstruct_serializable_fn_from_mega_artifact(
        state, artifacts, config, {}, {}, object()
    )
    assert warm(4) == 15
    assert wrap_calls == [(first.forward, True, False), (last.forward, False, True)]

    wrap_calls.clear()
    artifacts.submodule_names = lambda: ["last"]
    warm = caching.reconstruct_serializable_fn_from_mega_artifact(
        state, artifacts, config, {}, {}, object()
    )
    assert warm(4) == 15
    assert wrap_calls == [(first.forward, True, False)]

    # Loading one cache must not leak its restored callables to the next load.
    unrelated = caching.compile_execution_fn(
        code, {"first": lambda x: x, "last": lambda x: x}, state["submod_names"]
    )
    assert unrelated(4) == 3


@pytest.fixture
def fp8_registry(monkeypatch):
    from ixformer.inference import backend_registry as backends

    from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
        FP8_GEMM_OP,
        FP8_QUANT_OP,
    )

    registry = backends.KernelRegistry()
    for op in (FP8_QUANT_OP, FP8_GEMM_OP, "linear", "unrelated"):
        registry.register_op(
            op,
            [backends.Backend("torch", lambda: None)],
            default_backend="torch",
            reference_backend="torch",
        )
    monkeypatch.setattr(backends, "registry", registry)
    monkeypatch.setattr(backends.config, "IXFORMER_KERNEL_BACKEND", None)
    monkeypatch.setenv("VLLM_ILU_LINEAR_FP8", "0")
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
    return registry


def _fp8_worker_config(*, enforce_eager: bool):
    from vllm.config import CompilationMode, CUDAGraphMode

    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=enforce_eager),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        ),
    )


def test_worker_reports_invalid_fp8_backend_even_without_native_backend(
    monkeypatch, fp8_registry
):
    from ixformer.core import config

    from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
        worker_projection_backend_policy,
    )

    monkeypatch.setattr(config, "IXFORMER_KERNEL_BACKEND", "fp8_per_channel_mm:typo")
    with (
        pytest.raises(ValueError, match="unknown backend 'typo'.*fp8_per_channel_mm"),
        worker_projection_backend_policy(_fp8_worker_config(enforce_eager=False)),
    ):
        pytest.fail("an invalid backend cannot enter the worker scope")


@pytest.mark.parametrize("enforce_eager", [True, False])
@pytest.mark.parametrize(
    ("override_op", "lm_head_fp8"), [("fp8_per_channel_mm", "1"), ("linear", "0")]
)
def test_worker_backend_policy_and_runtime_cache_key(
    monkeypatch, fp8_registry, enforce_eager, override_op, lm_head_fp8
):
    from vllm import envs as vllm_envs

    from vllm_iluvatar import envs
    from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
        worker_projection_backend_policy,
    )

    monkeypatch.setattr(
        vllm_envs, "environment_variables", dict(vllm_envs.environment_variables)
    )
    envs.apply()
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", lm_head_fp8)
    key = "IXFORMER_PROJECTION_RUNTIME_OVERRIDES"
    before = vllm_envs.compile_factors()[key]
    fp8_registry.set_backend(override_op, "torch")
    fp8_registry.set_backend("unrelated", "torch")
    after = vllm_envs.compile_factors()[key]
    assert before != after
    assert vllm_envs.environment_variables[key]() == ((override_op, "torch"),)

    with worker_projection_backend_policy(
        _fp8_worker_config(enforce_eager=enforce_eager)
    ):
        if enforce_eager:
            fp8_registry.reset_backend()
            assert vllm_envs.compile_factors()[key] == before
            return

        fp8_registry.set_backend(override_op, "torch")  # idempotent
        with pytest.raises(RuntimeError, match="restart the worker"):
            fp8_registry.reset_backend()
        assert fp8_registry.has_backend_override("unrelated")
        fp8_registry.reset_backend("unrelated")
        assert fp8_registry.has_backend_override(override_op)
        assert vllm_envs.compile_factors()[key] == after

    fp8_registry.reset_backend()
    assert vllm_envs.compile_factors()[key] == before


def test_projection_backend_policy_releases_each_workers_ops(monkeypatch, fp8_registry):
    from vllm_iluvatar.model_executor.layers.fp8_backend_policy import (
        FP8_QUANT_OP,
        worker_projection_backend_policy,
    )

    config = _fp8_worker_config(enforce_eager=False)
    monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "0")
    with worker_projection_backend_policy(config):
        monkeypatch.setenv("VLLM_ILU_LM_HEAD_FP8", "1")
        with worker_projection_backend_policy(config):
            with pytest.raises(RuntimeError, match="linear"):
                fp8_registry.set_backend("linear", "torch")
            with pytest.raises(RuntimeError, match=FP8_QUANT_OP):
                fp8_registry.set_backend(FP8_QUANT_OP, "torch")

        fp8_registry.set_backend(FP8_QUANT_OP, "torch")
        with pytest.raises(RuntimeError, match="linear"):
            fp8_registry.set_backend("linear", "torch")

    fp8_registry.set_backend("linear", "torch")
