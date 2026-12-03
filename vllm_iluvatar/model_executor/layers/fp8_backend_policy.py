# SPDX-License-Identifier: Apache-2.0
"""Keep worker projection backends stable across compilation and graph replay."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from functools import wraps
from threading import RLock

from vllm_iluvatar import envs

FP8_QUANT_OP = "fp8_per_token_dynamic_scaled"
FP8_GEMM_OP = "fp8_per_channel_mm"
FP8_GEMV_OP = "per_channel_gemv_bf16_fp8_bf16"
_BACKEND_POLICY_LOCK = RLock()


def selected_native_backend(op_name: str) -> bool:
    try:
        from ixformer.inference.backend_registry import registry
    except ImportError:
        return False

    try:
        reference = registry.reference_backend(op_name)
        available = registry.available_backends(op_name)
    except KeyError:
        return False

    if not any(backend not in ("torch", reference) for backend in available):
        # Validate explicit configuration even on a reference-only device,
        # without forcing resolve() to warn about the native default there.
        registry.has_backend_override(op_name)
        return False

    # ValueError denotes an invalid explicit backend, not a fallback.
    return registry.resolve(op_name) not in ("torch", reference)


def _projection_ops() -> set[str]:
    from vllm import envs as vllm_envs

    # Ordinary linear is also traced or captured when both FP8 options are off.
    ops = {"linear"}
    linear_fp8 = envs.VLLM_ILU_LINEAR_FP8
    if linear_fp8 or (envs.VLLM_ILU_LM_HEAD_FP8 and not vllm_envs.VLLM_BATCH_INVARIANT):
        ops.update((FP8_QUANT_OP, FP8_GEMM_OP))
    if linear_fp8:
        ops.add(FP8_GEMV_OP)
    return ops


def projection_runtime_overrides() -> tuple[tuple[str, str], ...]:
    """Cache factor for overrides set before the worker loads its model."""
    try:
        from ixformer.inference.backend_registry import registry
    except ImportError:
        return ()

    ops = _projection_ops()
    with _BACKEND_POLICY_LOCK:
        overrides = registry._user_override.copy()
    return tuple(sorted((op, name) for op, name in overrides.items() if op in ops))


@contextmanager
def worker_projection_backend_policy(vllm_config):
    """Validate projection backends and hold those used by this worker's graphs."""
    try:
        from ixformer.inference.backend_registry import registry
    except ImportError:
        registry = None

    if registry is None:
        yield
        return

    from vllm.config import CompilationMode, CUDAGraphMode

    ops = _projection_ops()
    compilation = vllm_config.compilation_config
    freeze = not vllm_config.model_config.enforce_eager and (
        compilation.mode != CompilationMode.NONE
        or compilation.cudagraph_mode != CUDAGraphMode.NONE
    )
    with _BACKEND_POLICY_LOCK:
        for op in sorted(ops):
            selected_native_backend(op)
        if freeze:
            frozen = getattr(registry, "_vllm_ilu_frozen_projection_ops", None)
            if frozen is None:
                frozen = _install_override_guards(registry)
            frozen.update(ops)

    try:
        yield
    finally:
        if freeze:
            with _BACKEND_POLICY_LOCK:
                for op in ops:
                    frozen[op] -= 1
                    if frozen[op] == 0:
                        del frozen[op]


def _install_override_guards(registry) -> Counter[str]:
    from ixformer.inference.backend_registry import BackendName

    # Keep one guard per registry. Empty counts leave the normal API mutable.
    frozen: Counter[str] = Counter()
    original_set = registry.set_backend
    original_reset = registry.reset_backend

    def reject(names):
        raise RuntimeError(
            f"Cannot change IxFormer projection backend policy for {', '.join(sorted(names))} "
            "while a vLLM worker is using it for compilation or CUDA Graphs. "
            "Set IXFORMER_KERNEL_BACKEND and restart the workers using this backend."
        )

    @wraps(original_set)
    def set_backend(op_name, backend):
        with _BACKEND_POLICY_LOCK:
            if op_name not in frozen:
                return original_set(op_name, backend)
            registry.get_impl(op_name, backend)
            name = backend.name if isinstance(backend, BackendName) else str(backend)
            if registry._user_override.get(op_name) != name:
                reject({op_name})

    @wraps(original_reset)
    def reset_backend(op_name=None):
        with _BACKEND_POLICY_LOCK:
            reset_ops = frozen.keys() & registry._user_override.keys()
            if op_name is not None:
                reset_ops.intersection_update({op_name})
            if reset_ops:
                reject(reset_ops)
            return original_reset(op_name)

    registry.set_backend = set_backend
    registry.reset_backend = reset_backend
    registry._vllm_ilu_frozen_projection_ops = frozen
    return frozen
