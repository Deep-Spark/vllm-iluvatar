# SPDX-License-Identifier: Apache-2.0
"""Publish DP decode state and flush warmup blocks during FULL profiling.

Corresponds to: vllm/v1/worker/gpu/cudagraph_utils.py
Target        : CudaGraphManager.capture
Baseline      : v0.31.0 (341bf7d4d1)
Why           : During ``profile_cudagraph_memory()``, ``CudaGraphManager.capture``
                runs eager warmup on the default PyTorch caching pool and then
                samples ``free_before`` / ``free_after`` around each FULL graph
                capture. Under ``garbage_collection_threshold``, caching-allocator
                GC can evict cached warmup segments *inside* ``[free_before,
                free_after]``, turning ``free_before - free_after`` negative.
                ``profile_cudagraph_memory`` then computes
                ``measured - sum(mem_samples) + full_estimate``, inverting the
                negative GC delta into phantom positive graph-memory inflation.
How           : Wrap ``CudaGraphManager.capture`` with a thin delegation wrapper
                that, only when ``_capture_mem_samples is not None`` and
                ``desc.cg_mode == CUDAGraphMode.FULL``, releases warmup's
                closed-over metadata immediately after warmup and calls
                ``torch.accelerator.synchronize()`` +
                ``torch.accelerator.empty_cache()`` both after warmup and after
                ``create_forward_fn(desc, warmup=False)`` before upstream
                samples ``free_before``.
Scope         : V2 graph capture. Cache flushing only applies to FULL profiling.
Remove        : retire each part when upstream publishes DP decode state or
                flushes cached warmup blocks before sampling ``free_before``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_iluvatar.v1.worker.dp_utils import set_last_all_ranks_decode_only


# [ILU override] CudaGraphManager.capture — delta: release warmup metadata and
# flush PyTorch's caching allocator before upstream samples ``free_before`` for
# FULL graph memory profiling so caching-allocator GC cannot evict warmup
# segments inside ``[free_before, free_after]``.
def make_capture(original: Callable[..., None]) -> Callable[..., None]:
    """Publish DP decode state and flush warmup cache during FULL profiling."""

    @wraps(original)
    def capture(
        self: Any,
        create_forward_fn: Callable[..., Any],
        progress_bar_desc: str = "Capturing CUDA graphs",
    ) -> None:
        def create_forward_fn_for_desc(
            desc: BatchExecutionDescriptor,
            warmup: bool,
        ) -> Any:
            # Graph capture bypasses the V2 DP sync. Publish before building
            # each forward, including mixed batches following uniform decode.
            set_last_all_ranks_decode_only(
                desc.uniform_token_count == self.decode_query_len
            )
            fn = create_forward_fn(desc, warmup=warmup)
            if (
                getattr(self, "_capture_mem_samples", None) is not None
                and desc.cg_mode == CUDAGraphMode.FULL
            ):
                if warmup:
                    # Drop the warmup closure as soon as warmup finishes so
                    # empty_cache() can reclaim warmup segments before
                    # create_forward_fn(desc, warmup=False) allocates fresh
                    # capture metadata on the default pool.
                    holder = [fn]

                    def run_warmup_and_flush(cg_mode: CUDAGraphMode) -> Any:
                        warmup_fn = holder.pop()
                        try:
                            result = warmup_fn(cg_mode)
                        finally:
                            del warmup_fn
                        torch.accelerator.synchronize()
                        torch.accelerator.empty_cache()
                        return result

                    return run_warmup_and_flush

                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()
            return fn

        return original(self, create_forward_fn_for_desc, progress_bar_desc)

    return capture
