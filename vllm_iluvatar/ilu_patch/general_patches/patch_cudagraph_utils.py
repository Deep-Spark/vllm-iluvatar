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
                ``general_patch.register_once``. Publish the DP decode-only flag
                before building each warmup and capture forward.
Scope         : V2 GPU model runner graph capture and FULL memory profiling.
Remove        : when upstream publishes DP decode state and
                community ``CudaGraphManager.capture`` flushes cached
                warmup blocks before sampling ``free_before``.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="Publish decode-only state and flush FULL profiling warmup caches",
    )


def _apply() -> None:
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    import vllm_iluvatar.v1.worker.gpu.cudagraph_utils as impl

    CudaGraphManager.capture = impl.make_capture(CudaGraphManager.capture)
