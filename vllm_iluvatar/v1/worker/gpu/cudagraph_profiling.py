# SPDX-License-Identifier: Apache-2.0
"""Corresponds to: vllm/v1/worker/gpu/cudagraph_utils.py

Accurate CUDA graph memory profiling on CoreX / Iluvatar GPUs:

1. ``extrapolate_full_graph_memory`` fixes an upstream sign-inversion bug in
   ``profile_cudagraph_memory`` where ``measured - sum(mem_samples) +
   full_estimate`` turns a negative caching-allocator GC delta (e.g. under
   ``PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.70``) into a
   phantom positive memory inflation.
2. ``cudagraph_memory_profiling_scope`` captures all FULL graphs directly when
   the active FULL descriptor count is small (<= 8), flushes transient
   default-pool warmup segments while throwaway graphs are still live, and
   separates persistent post-profile_run lazy allocations (such as NVSM EP
   comm buffers initialized on the first decode batch) from the throwaway
   CUDA graph pool estimate.
"""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from functools import wraps

_MISSING = object()
_FULL_GRAPH_EXACT_CAPTURE_THRESHOLD = 8
logger = logging.getLogger(__name__)


@contextmanager
def _override_attr(obj: object, name: str, value: object):
    previous = vars(obj).get(name, _MISSING)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if previous is _MISSING:
            delattr(obj, name)
        else:
            setattr(obj, name, previous)


def extrapolate_full_graph_memory(mem_samples: list[int], total_graphs: int) -> int:
    """Extrapolate FULL CUDA graph memory without inverting negative GC deltas.

    Upstream ``profile_cudagraph_memory`` returns::

        max(measured - sum(mem_samples) + full_estimate, 0)

    Because ``measured`` already includes the ``len(mem_samples)`` sampled FULL
    graphs, returning ``sum(mem_samples) + remaining * per_graph`` cancels
    ``- sum(mem_samples)`` algebraically and adds only the extrapolated cost
    for the uncaptured ``max(total_graphs - len(mem_samples), 0)`` graphs.
    When PyTorch's caching allocator triggers GC during a sampled capture and
    yields a negative ``free_before - free_after`` sample, this preserves the
    exact non-negative behavior of upstream while preventing sign inversion.
    """
    if not mem_samples or total_graphs <= 0:
        return 0
    captured = len(mem_samples)
    samples_sum = int(sum(mem_samples))
    if total_graphs <= captured:
        return samples_sum

    from vllm.v1.worker.gpu.cudagraph_utils import _MIN_PER_GRAPH_BYTES

    positive_later = [int(s) for s in mem_samples[1:] if s > 0]
    per_graph = max(max(positive_later, default=0), _MIN_PER_GRAPH_BYTES)
    return samples_sum + (total_graphs - captured) * per_graph


def _maybe_enable_exact_full_graph_capture(runner: object) -> None:
    """Capture all FULL graphs directly when the active FULL count is <= 8."""
    mgr = getattr(runner, "cudagraph_manager", None)
    capture_descs = getattr(mgr, "_capture_descs", None)
    if not isinstance(capture_descs, dict):
        return
    from vllm.config.compilation import CUDAGraphMode

    full_descs = capture_descs.get(CUDAGraphMode.FULL, ())
    if 0 < len(full_descs) <= _FULL_GRAPH_EXACT_CAPTURE_THRESHOLD:
        mgr._max_full_descs_to_capture = max(
            int(getattr(mgr, "_max_full_descs_to_capture", 0) or 0),
            len(full_descs),
        )


@contextmanager
def cudagraph_memory_profiling_scope(runner: object):
    """Calibrate ``runner.profile_cudagraph_memory`` and track persistent init.

    Must nest *outside* ``compressed_kv_profiling`` so the post-teardown
    ``mem_get_info`` measurement runs only after temporary profiling KV scales
    and workspaces have been released. Any remaining drop between entry and
    exit represents persistent lazy allocations (e.g. decode-only NVSM EP comm
    buffers) that stayed resident on the GPU and is recorded in
    ``runner._ilu_persistent_cg_init_bytes`` while the returned estimate
    represents only the throwaway CUDA graph pool.
    """
    runner._ilu_persistent_cg_init_bytes = 0  # type: ignore[attr-defined]
    inner_profile = getattr(runner, "profile_cudagraph_memory", None)
    if not callable(inner_profile):
        yield
        return
    if getattr(inner_profile, "_ilu_cg_profile_scope", False):
        yield
        return

    @wraps(inner_profile)
    def profiled():
        import torch

        device = getattr(runner, "device", None)
        is_cuda = getattr(device, "type", None) == "cuda"
        free_entry = 0
        res_entry = 0
        used_torch_bound = False
        runner._ilu_persistent_cg_init_bytes = 0  # type: ignore[attr-defined]

        if is_cuda:
            gc.collect()
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                free_entry, _ = torch.cuda.mem_get_info(device)
                res_entry = torch.cuda.memory_reserved(device)

        orig_capture_model = getattr(runner, "capture_model", None)

        def _make_measured_capture(orig_fn):
            @wraps(orig_fn)
            def measured_capture_model(*c_args, **c_kwargs):
                nonlocal used_torch_bound
                if c_kwargs.get("profile_only", False):
                    _maybe_enable_exact_full_graph_capture(runner)
                if is_cuda and c_kwargs.get("profile_only", False):
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                        f_s, tot_s = torch.cuda.mem_get_info(device)
                        r_s = torch.cuda.memory_reserved(device)
                    raw_drop = int(orig_fn(*c_args, **c_kwargs))
                    with torch.cuda.device(device):
                        torch.cuda.synchronize(device)
                        # Drop only unallocated default-pool warmup segments;
                        # live throwaway graphs and persistent init stay pinned.
                        torch.cuda.empty_cache()
                        f_e, tot_e = torch.cuda.mem_get_info(device)
                        r_e = torch.cuda.memory_reserved(device)
                    clean_free_drop = max(0, int(f_s - f_e))
                    retained_torch = max(0, int(r_e - r_s))
                    nt_s = int(tot_s - f_s - r_s)
                    nt_e = int(tot_e - f_e - r_e)
                    nt_delta = max(0, nt_e - nt_s)
                    torch_bound = retained_torch + nt_delta
                    used_torch_bound = torch_bound > clean_free_drop
                    effective = max(clean_free_drop, torch_bound)
                    logger.debug(
                        "ILU CUDAGraph profile capture: raw_drop=%.2f MiB, "
                        "clean_free_drop=%.2f MiB, retained_torch=%.2f MiB, "
                        "non_torch_delta=%.2f MiB -> effective=%.2f MiB",
                        raw_drop / (1024 * 1024),
                        clean_free_drop / (1024 * 1024),
                        retained_torch / (1024 * 1024),
                        nt_delta / (1024 * 1024),
                        effective / (1024 * 1024),
                    )
                    return effective
                return orig_fn(*c_args, **c_kwargs)

            return measured_capture_model

        if callable(orig_capture_model):
            with _override_attr(
                runner,
                "capture_model",
                _make_measured_capture(orig_capture_model),
            ):
                raw_estimate = int(inner_profile())
        else:
            raw_estimate = int(inner_profile())

        if is_cuda and free_entry > 0:
            gc.collect()
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                free_exit, _ = torch.cuda.mem_get_info(device)
                res_exit = torch.cuda.memory_reserved(device)
            persistent_free_drop = max(0, int(free_entry - free_exit))
            persistent_torch = max(0, int(res_exit - res_entry))
            runner._ilu_persistent_cg_init_bytes = (  # type: ignore[attr-defined]
                persistent_free_drop
            )
            # If the capture bound came from PyTorch reserved segments rather
            # than mem_get_info, subtract only the persistent PyTorch portion
            # so a CoreX driver buddy-rounding chunk in persistent_free_drop
            # does not artificially depress pure_cg_estimate.
            persistent_in_raw = (
                min(persistent_free_drop, persistent_torch)
                if used_torch_bound and persistent_torch > 0
                else persistent_free_drop
            )
            pure_cg_estimate = max(0, raw_estimate - persistent_in_raw)
            if persistent_free_drop > 0:
                logger.info(
                    "ILU CUDAGraph memory profile: raw_estimate=%.2f MiB, "
                    "persistent_init=%.2f MiB (torch=%.2f MiB), "
                    "pure_cudagraph_estimate=%.2f MiB",
                    raw_estimate / (1024 * 1024),
                    persistent_free_drop / (1024 * 1024),
                    persistent_torch / (1024 * 1024),
                    pure_cg_estimate / (1024 * 1024),
                )
            return pure_cg_estimate
        return raw_estimate

    profiled._ilu_cg_profile_scope = True  # type: ignore[attr-defined]
    with _override_attr(runner, "profile_cudagraph_memory", profiled):
        yield
