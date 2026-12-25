# SPDX-License-Identifier: Apache-2.0
"""V2 CUDA graph capture helpers: DP decode state, profiling flush, breakable FULL CG, and isolated multi-node comms.

Corresponds to: vllm/v1/worker/gpu/cudagraph_utils.py
Target        : CudaGraphManager.capture; ModelCudaGraphManager.capture; GPUModelRunner.profile_cudagraph_memory
Baseline      : v0.31.0 (341bf7d4d1)
Why           : (1) Publish DP decode-only state and flush warmup blocks before
                    FULL profiling samples ``free_before`` so caching-allocator
                    GC cannot evict warmup segments inside ``[free_before, free_after]``.
                (2) Multi-stage Looped-PP models (e.g., GLM-5.4 TP8xPP2) run
                    Cycle 0 -> P2P loopback send/recv -> Cycle 1 inside one
                    ``model.forward()`` call; breakable FULL capture keeps
                    attention and MoE inside the graph and breaks only on the
                    loopback exchange.
                (3) Opt-in isolated multi-node graph communicators need capture
                    and profiling lifecycle tracking.
How           : ``make_capture``, ``make_model_capture``, and
                ``make_profile_cudagraph_memory`` are wired once by
                ``general_patches/compilation/patch_cudagraph_utils.py``.
Scope         : V2 GPU model runner graph capture and FULL memory profiling.
Remove        : retire each part when upstream covers it natively.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
from typing import Any

import torch
from torch import nn
from tqdm import tqdm
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    is_breakable_cudagraph_enabled,
)
from vllm.compilation.counter import compilation_counter
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
from vllm.distributed.parallel_state import is_global_first_rank
from vllm.logger import init_logger
from vllm.model_executor.offloader.base import get_offloader
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    graph_capture,
)

from vllm_iluvatar.ilu_util.cudagraph_registry import register_cuda_graph_manager
from vllm_iluvatar.v1.worker.dp_utils import set_last_all_ranks_decode_only

logger = init_logger(__name__)

CreateForwardFn = Callable[
    [BatchExecutionDescriptor, bool], Callable[[CUDAGraphMode], None]
]

_IN_PROFILE_CUDAGRAPH_MEMORY = False
_IN_CUDAGRAPH_CAPTURE = False


def is_in_cudagraph_capture() -> bool:
    return _IN_CUDAGRAPH_CAPTURE or _IN_PROFILE_CUDAGRAPH_MEMORY


def make_profile_cudagraph_memory(original: Callable[..., int]) -> Callable[..., int]:
    """Track profiling scope so all throwaway graph comms are freed only after teardown."""

    @wraps(original)
    def profile_cudagraph_memory(self: Any) -> int:
        global _IN_PROFILE_CUDAGRAPH_MEMORY
        from vllm_iluvatar.distributed.device_communicators.ilu_communicator import (
            destroy_throwaway_multinode_graph_comms,
        )

        prev = _IN_PROFILE_CUDAGRAPH_MEMORY
        _IN_PROFILE_CUDAGRAPH_MEMORY = True
        try:
            return original(self)
        finally:
            _IN_PROFILE_CUDAGRAPH_MEMORY = prev
            if not prev:
                destroy_throwaway_multinode_graph_comms()

    return profile_cudagraph_memory


def model_uses_breakable_full_cudagraph(model: nn.Module) -> bool:
    """Return True if ``model`` (or its ``language_model``) needs breakable FULL CG."""
    for candidate in (model, getattr(model, "language_model", None)):
        if getattr(candidate, "uses_breakable_full_cudagraph", False):
            return True
    return False


# [ILU override] CudaGraphManager.capture — delta: publish DP decode state,
# flush warmup cache before FULL profiling free_before, support breakable FULL
# CG for Looped-PP models, and isolate multi-node graph comms when enabled.
def make_capture(original: Callable[..., None]) -> Callable[..., None]:
    """Publish DP decode state, flush FULL profiling warmup cache, and manage capture hooks."""

    @wraps(original)
    def capture(
        self: Any,
        create_forward_fn: Callable[..., Any],
        progress_bar_desc: str = "Capturing CUDA graphs",
    ) -> None:
        if isinstance(self, CudaGraphManager):
            register_cuda_graph_manager(self)

        from vllm_iluvatar.distributed.device_communicators.ilu_communicator import (
            begin_multinode_graph_capture,
            end_multinode_graph_capture,
            prepare_next_multinode_graph_comm,
        )

        throwaway = (
            _IN_PROFILE_CUDAGRAPH_MEMORY
            or getattr(self, "_capture_mem_samples", None) is not None
        )
        isolated = begin_multinode_graph_capture(throwaway=throwaway)

        capture_hook = getattr(self, "_ilu_cg_capture_hook", None)
        if callable(capture_hook):
            create_forward_fn = capture_hook(self, create_forward_fn)

        def create_forward_fn_for_desc(
            desc: BatchExecutionDescriptor,
            warmup: bool,
        ) -> Any:
            # Graph capture bypasses the V2 DP sync. Publish before building
            # each forward, including mixed batches following uniform decode.
            set_last_all_ranks_decode_only(
                desc.uniform_token_count == self.decode_query_len
            )
            if isolated:
                if warmup:
                    end_multinode_graph_capture()
                elif desc.cg_mode == CUDAGraphMode.FULL:
                    prepare_next_multinode_graph_comm(throwaway=throwaway)
            fn = create_forward_fn(desc, warmup=warmup)
            if (
                getattr(self, "_capture_mem_samples", None) is not None
                and desc.cg_mode == CUDAGraphMode.FULL
            ):
                if warmup:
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

        global _IN_CUDAGRAPH_CAPTURE
        prev_cap = _IN_CUDAGRAPH_CAPTURE
        _IN_CUDAGRAPH_CAPTURE = True
        try:
            if getattr(self, "_ilu_breakable_full_cg", False):
                return capture_with_breakable_full(
                    self, create_forward_fn_for_desc, progress_bar_desc
                )
            return original(self, create_forward_fn_for_desc, progress_bar_desc)
        finally:
            _IN_CUDAGRAPH_CAPTURE = prev_cap
            if isolated:
                end_multinode_graph_capture()

    return capture


@torch.inference_mode()
def capture_with_breakable_full(
    manager: CudaGraphManager,
    create_forward_fn: CreateForwardFn,
    progress_bar_desc: str = "Capturing CUDA graphs",
) -> None:
    """Mirror ``CudaGraphManager.capture`` using breakable capture for FULL mode."""
    with graph_capture(device=manager.device), ExitStack() as stack:
        if manager.ubatch_runner is not None:
            stack.callback(manager.ubatch_runner.abort_pending_run)

        for mode in [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL]:
            if mode not in manager._capture_descs:
                continue

            descs = manager._capture_descs[mode]
            if (
                mode == CUDAGraphMode.FULL
                and manager._max_full_descs_to_capture is not None
            ):
                descs = descs[: manager._max_full_descs_to_capture]
            if is_global_first_rank():
                descs = tqdm(descs, desc=f"{progress_bar_desc} ({mode.name})")

            for desc in descs:
                forward_fn = create_forward_fn(desc, warmup=True)
                # Warmup (allocates persistent output buffers before capture).
                forward_fn(CUDAGraphMode.NONE)

                logger.debug(
                    "CG Capture (breakable FULL): mode=%s, batch_desc=%s",
                    desc.cg_mode.name,
                    desc,
                )
                if (
                    desc.cg_mode == CUDAGraphMode.PIECEWISE
                    and not manager.use_breakable_cg
                ):
                    forward_fn(CUDAGraphMode.PIECEWISE)
                    continue

                forward_fn = create_forward_fn(desc, warmup=False)
                if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    forward_fn(CUDAGraphMode.PIECEWISE)
                    continue

                assert desc not in manager.graphs, f"Graph already captured for {desc}"
                get_offloader().sync_prev_onload()
                if manager.pool is not None:
                    set_graph_pool_id(manager.pool)
                else:
                    set_graph_pool_id(current_platform.graph_pool_handle())
                if manager._capture_mem_samples is not None:
                    torch.accelerator.synchronize()
                    free_before = torch.accelerator.get_memory_info()[0]

                capture_stream = manager._capture_stream(desc)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch._C._host_emptyCache()
                cap = BreakableCUDAGraphCapture(pool=manager.pool)
                cap._ilu_loop_break_only = True  # type: ignore[attr-defined]
                with torch.cuda.stream(capture_stream), cap:
                    forward_fn(CUDAGraphMode.NONE)
                    get_offloader().join_after_forward()

                if manager._capture_mem_samples is not None:
                    torch.accelerator.synchronize()
                    free_after = torch.accelerator.get_memory_info()[0]
                    manager._capture_mem_samples.append(free_before - free_after)

                manager.graphs[desc] = cap  # type: ignore[assignment]
                compilation_counter.num_cudagraph_captured += 1
                logger.info_once(
                    "ILU breakable FULL CUDA graph captured for %s: %s",
                    desc,
                    cap,
                )

    manager._graphs_captured = True


def make_model_capture(original: Callable[..., None]) -> Callable[..., None]:
    """Wrap ``ModelCudaGraphManager.capture`` to enable breakable FULL CG when needed."""
    from functools import wraps

    @wraps(original)
    def capture(self: Any, model: nn.Module, *args: Any, **kwargs: Any) -> None:
        needs_breakable_full = (
            model_uses_breakable_full_cudagraph(model)
            and self.cudagraph_mode.has_full_cudagraphs()
        )
        if needs_breakable_full and not is_breakable_cudagraph_enabled():
            raise RuntimeError(
                f"{type(model).__name__}: multi-stage Looped-PP with "
                f"cudagraph_mode={self.cudagraph_mode.name} requires "
                "VLLM_USE_BREAKABLE_CUDAGRAPH=1."
            )
        prev = getattr(self, "_ilu_breakable_full_cg", False)
        self._ilu_breakable_full_cg = needs_breakable_full
        try:
            return original(self, model, *args, **kwargs)
        finally:
            self._ilu_breakable_full_cg = prev

    return capture
