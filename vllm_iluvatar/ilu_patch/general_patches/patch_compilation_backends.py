# SPDX-License-Identifier: Apache-2.0
"""Wiring for vLLM compilation backend compatibility.

Corresponds to: vllm/compilation/backends.py

ILU general-plugins patch, auto-discovered from the centralized
``ilu_patch.general_patches`` package during ``register_general``.

Target   : vllm.compilation.backends.VllmBackend.__call__,
           vllm.compilation.backends.wrap_with_cudagraph_if_needed,
           vllm.compilation.caching.reconstruct_serializable_fn_from_mega_artifact
Baseline : v0.31.0 (db9527a468)
Why      : Some CoreX Torch builds invoke custom torch.compile backends with
           extra keyword arguments such as ``options``. Upstream vLLM's backend
           callable accepts only ``(graph, example_inputs)``. Also, with
           ``IXFORMER_USE_TORCH_OPS=1``, replaying piecewise CUDA graphs through
           ``PiecewiseBackend`` can produce incorrect outputs, while capturing
           the FX graph ``forward`` directly is correct on CoreX.
How      : wrap the class method and discard backend kwargs before delegating to
           the upstream implementation. Wrap the cudagraph helper to capture
           ``piecewise_backend.graph.forward`` under ixformer torch-ops
           mode. Restore those FX forwards from the serialized split graph
           when loading the AOT cache.
Scope    : torch.compile backend invocation on CoreX Torch.
Remove   : when paired vLLM accepts backend ``**kwargs`` or CoreX stops passing
           them to callable backends, and when piecewise cudagraph capture is
           correct with ixformer torch-ops mode.
"""

from __future__ import annotations

import re
from contextvars import ContextVar
from functools import wraps

from vllm_iluvatar.envs import ixformer_torch_ops_enabled
from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    """Register VllmBackend callable compatibility wrapper."""
    p.register_once(
        __name__,
        _apply,
        detail="VllmBackend kwargs and piecewise cudagraph compatibility",
    )


def _apply() -> None:
    import vllm.compilation.backends as _m
    from vllm.compilation import caching

    original_call = _m.VllmBackend.__call__

    @wraps(original_call)
    def __call__(self, graph, example_inputs, **kwargs):
        # [ILU override] VllmBackend.__call__ - delta: CoreX Torch may pass
        # backend kwargs (for example ``options``); upstream ignores them.
        return original_call(self, graph, example_inputs)

    _m.VllmBackend.__call__ = __call__

    original_wrap = _m.wrap_with_cudagraph_if_needed

    @wraps(original_wrap)
    def wrap_with_cudagraph_if_needed(
        piecewise_backend,
        vllm_config,
        compilation_config,
        is_first_graph,
        is_last_graph,
    ):
        if not ixformer_torch_ops_enabled():
            return original_wrap(
                piecewise_backend,
                vllm_config,
                compilation_config,
                is_first_graph,
                is_last_graph,
            )

        # [ILU override] wrap_with_cudagraph_if_needed - delta: capture the FX
        # graph forward directly with ixformer torch ops. This avoids replaying
        # through PiecewiseBackend, which produced incorrect outputs with
        # IXFORMER_USE_TORCH_OPS=1 in CoreX validation.
        graph = getattr(piecewise_backend, "graph", None)
        graph_forward = getattr(graph, "forward", None)
        if graph_forward is None:
            return piecewise_backend
        return original_wrap(
            graph_forward,
            vllm_config,
            compilation_config,
            is_first_graph,
            is_last_graph,
        )

    _m.wrap_with_cudagraph_if_needed = wrap_with_cudagraph_if_needed

    _patch_aot_reconstruction(caching, original_wrap)


# Match the calls emitted by generate_execution_code, excluding submodules
# that codegen already inlined into the stitching function.
_SUBMODULE_CALL = re.compile(r"__vllm_submods__\[(\d+)\]\(")


def _patch_aot_reconstruction(caching, wrap_cudagraph) -> None:
    restore = ContextVar("ilu_aot_graph_forwards", default=None)
    original_reconstruct = caching.reconstruct_serializable_fn_from_mega_artifact
    original_compile = caching.compile_execution_fn

    @wraps(original_reconstruct)
    def reconstruct(
        state,
        standalone_compile_artifacts,
        vllm_config,
        sym_shape_indices_map,
        returns_tuple_map,
        fake_mode,
    ):
        args = (
            state,
            standalone_compile_artifacts,
            vllm_config,
            sym_shape_indices_map,
            returns_tuple_map,
            fake_mode,
        )
        code = state.get("execution_code")
        names = state.get("submod_names")
        if not ixformer_torch_ops_enabled() or code is None or names is None:
            return original_reconstruct(*args)

        graph_calls = [
            names[i] for i in sorted({int(n) for n in _SUBMODULE_CALL.findall(code)})
        ]
        compiled = set(standalone_compile_artifacts.submodule_names())
        if all(name in compiled for name in graph_calls):
            return original_reconstruct(*args)

        # The IxFormer wrapper substitutes FX forwards for PiecewiseBackend.
        # The AOT serializer skips these forwards but retains their FX graphs.
        split_graph = caching.VllmSerializableFunction.deserialize_graph_module(
            state["graph_module"], fake_mode
        )
        restored = {}
        for index, name in enumerate(graph_calls):
            if name in compiled:
                continue
            subgraph = split_graph.get_submodule(name)
            # GraphPickler restores the FX graph without its generated forward.
            subgraph.recompile()
            restored[name] = wrap_cudagraph(
                subgraph.forward,
                vllm_config,
                vllm_config.compilation_config,
                index == 0,
                index == len(graph_calls) - 1,
            )
        token = restore.set(restored)
        try:
            return original_reconstruct(*args)
        finally:
            restore.reset(token)

    @wraps(original_compile)
    def compile_execution_fn(code, submod_callables, submod_names, consts=None):
        restored = restore.get()
        if restored is not None:
            submod_callables = restored | submod_callables
        return original_compile(code, submod_callables, submod_names, consts)

    caching.reconstruct_serializable_fn_from_mega_artifact = reconstruct
    caching.compile_execution_fn = compile_execution_fn
