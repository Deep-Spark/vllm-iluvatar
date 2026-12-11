# SPDX-License-Identifier: Apache-2.0
"""Fix negative-sample sign inversion in V2 CUDA graph memory profiling.

Upstream ``vllm.v1.worker.gpu.cudagraph_utils.profile_cudagraph_memory`` computes
``max(measured - sum(mem_samples) + full_estimate, 0)``. When PyTorch's caching
allocator triggers GC during a sampled FULL graph capture (for example under
``PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.70``), ``free_before -
free_after`` is negative, so subtracting ``sum(mem_samples)`` inverts the sign
and inflates the CUDA graph memory estimate by the freed warmup size.

Target   : vllm.v1.worker.gpu.cudagraph_utils._extrapolate_full_graph_memory
Baseline : v0.31.0 (341bf7d4d1)
Scope    : general V2 CUDA graph memory profiling on CoreX / Iluvatar GPUs
Remove   : when upstream switches to remaining-graph extrapolation that cancels
           negative GC deltas.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="fix negative-sample sign inversion in _extrapolate_full_graph_memory",
    )


def _apply() -> None:
    from vllm.v1.worker.gpu import cudagraph_utils as cgu

    from vllm_iluvatar.v1.worker.gpu import cudagraph_profiling as impl

    if not hasattr(cgu, "_extrapolate_full_graph_memory"):
        return

    orig = cgu._extrapolate_full_graph_memory
    if getattr(orig, "_ilu_cg_extrapolate_patched", False):
        return

    # Signature guard against upstream parameter drift (no body copy / no
    # brittle fingerprint required).
    class _Shim:
        _extrapolate_full_graph_memory = staticmethod(
            impl.extrapolate_full_graph_memory
        )

    p.check_signatures(cgu, _Shim, ["_extrapolate_full_graph_memory"])

    patched = impl.extrapolate_full_graph_memory
    patched._ilu_cg_extrapolate_patched = True  # type: ignore[attr-defined]
    p.rebind_module_func(cgu, "_extrapolate_full_graph_memory", patched)
