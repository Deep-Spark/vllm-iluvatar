# SPDX-License-Identifier: Apache-2.0
"""Wire V2 CUDA graph capture, breakable FULL capture, and profiling hooks.

Corresponds to:
    vllm/v1/worker/gpu/cudagraph_utils.py
    vllm/v1/worker/gpu/model_runner.py

Target   : CudaGraphManager.capture;
           ModelCudaGraphManager.capture;
           GPUModelRunner.profile_cudagraph_memory
Baseline : v0.31.0 (341bf7d4d1)
Why      : (1) Publish DP decode-only state and flush warmup caches before
               FULL profiling samples ``free_before`` so caching-allocator GC
               cannot produce negative ``_capture_mem_samples``.
           (2) Support breakable FULL CUDA graph capture for multi-stage
               Looped-PP models (e.g., GLM-5.4 TP8xPP2).
           (3) Track profiling/capture scope so opt-in isolated multi-node
               graph communicators are created per captured graph and destroyed
               after profiling teardown.
How      : Delegate all three wrappers to
           ``vllm_iluvatar.v1.worker.gpu.cudagraph_utils`` via
           ``general_patch.register_once``.
Scope    : V2 GPU model runner graph capture and FULL memory profiling.
Remove   : retire each wrapper when upstream publishes DP decode state,
           flushes profiling warmup caches, supports breakable FULL graphs for
           looped-PP models, and CoreX fixes strongstream.cc multi-node reuse.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail=(
            "Publish decode-only state, flush FULL profiling warmup caches, "
            "support breakable FULL CG, and manage multi-node isolated graph comms"
        ),
    )


def _apply() -> None:
    from vllm.v1.worker.gpu.cudagraph_utils import (
        CudaGraphManager,
        ModelCudaGraphManager,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    import vllm_iluvatar.v1.worker.gpu.cudagraph_utils as impl

    if not getattr(CudaGraphManager, "_ilu_capture_patch", False):
        # [ILU override] Wrap CudaGraphManager.capture.
        CudaGraphManager.capture = impl.make_capture(CudaGraphManager.capture)
        CudaGraphManager._ilu_capture_patch = True

    if not getattr(ModelCudaGraphManager, "_ilu_breakable_full_capture_patch", False):
        # [ILU override] Wrap ModelCudaGraphManager.capture for breakable FULL CG.
        ModelCudaGraphManager.capture = impl.make_model_capture(
            ModelCudaGraphManager.capture
        )
        ModelCudaGraphManager._ilu_breakable_full_capture_patch = True

    if not getattr(GPUModelRunner, "_ilu_profile_cg_mem_patch", False):
        # [ILU override] Track profile_cudagraph_memory scope for throwaway graph comms.
        GPUModelRunner.profile_cudagraph_memory = impl.make_profile_cudagraph_memory(
            GPUModelRunner.profile_cudagraph_memory
        )
        GPUModelRunner._ilu_profile_cg_mem_patch = True
