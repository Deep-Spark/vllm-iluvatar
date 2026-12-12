# SPDX-License-Identifier: Apache-2.0
"""Wire FULL CUDA graph profiling cache flush onto ``CudaGraphManager.capture``.

Corresponds to: vllm/v1/worker/gpu/cudagraph_utils.py
Target        : CudaGraphManager.capture
Baseline      : v0.31.0 (341bf7d4d1)
Why           : Prevent caching-allocator GC from evicting leftover warmup
                segments inside ``[free_before, free_after]`` during
                ``profile_cudagraph_memory()``, which otherwise produces
                negative ``_capture_mem_samples`` and inflates the estimated
                CUDA graph memory budget.
How           : Wrap ``CudaGraphManager.capture`` with
                ``vllm_iluvatar.v1.worker.gpu.cudagraph_utils.make_capture`` via
                ``general_patch.register_once``. Composes commutatively with
                ``patch_gpu_dp_utils``.
Scope         : V2 GPU model runner FULL CUDA graph memory profiling.
Remove        : when community ``CudaGraphManager.capture`` flushes cached
                warmup blocks before sampling ``free_before``.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="Flush cached warmup blocks before FULL CUDA graph profiling samples",
    )


def _apply() -> None:
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    import vllm_iluvatar.v1.worker.gpu.cudagraph_utils as impl

    CudaGraphManager.capture = impl.make_capture(CudaGraphManager.capture)
