# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 ivcore11 Decode per-card KV cache & CUDAGraph memory calibration.

Converges all Decode KV profiling alignment, exact full-CUDAGraph sampling,
non-Torch capture-init accounting, [False, True] dual-pass profile_run, and
EP-wide transient peak equalization for the ivcore11 performance path, wrapping
the unmodified shared ``compressed_kv_profiling`` helper.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from contextlib import contextmanager
from functools import wraps

import torch
import torch.distributed as dist

from .config import (
    dsv41_decode_kvmem_cal_enabled,
    dsv41_p21_headroom_mib,
    dsv41_p21_min_kv_mib,
    is_decode_target_501_config,
)

_MISSING = object()
logger = logging.getLogger(__name__)


@contextmanager
def _override_attr(obj, name: str, value):
    previous = vars(obj).get(name, _MISSING)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if previous is _MISSING:
            delattr(obj, name)
        else:
            setattr(obj, name, previous)


@contextmanager
def _exact_full_cudagraph_sampling(enabled: bool):
    if not enabled:
        yield
        return
    import vllm.v1.worker.gpu.cudagraph_utils as cgu

    orig_samples = cgu._FULL_GRAPH_PROFILING_SAMPLES
    orig_extrapolate = cgu._extrapolate_full_graph_memory
    max_samples = max(int(orig_samples), 32)

    def _exact_or_extrapolate(mem_samples: list[int], total_graphs: int) -> int:
        if not mem_samples or total_graphs <= 0:
            return 0
        if len(mem_samples) >= total_graphs:
            return int(sum(mem_samples[:total_graphs]))
        return int(orig_extrapolate(mem_samples, total_graphs))

    cgu._FULL_GRAPH_PROFILING_SAMPLES = max_samples
    cgu._extrapolate_full_graph_memory = _exact_or_extrapolate
    try:
        yield
    finally:
        cgu._FULL_GRAPH_PROFILING_SAMPLES = orig_samples
        cgu._extrapolate_full_graph_memory = orig_extrapolate


def _align_decode_profiling_kv_config(runner, config, fmt, free_entry: int) -> None:
    """Size temporary profiling KV blocks above max captured TopK selection.

    Upstream ``_init_minimal_kv_cache_for_profiling`` allocates only
    ``min(max_num_reqs, max_cudagraph_capture_size)`` blocks (e.g. 4 on TP1,
    8 on TP2). That leaves ``compressed_capacity <= restore_tokens * topk``,
    flipping ``make_quantized_sparse_mla_restore_plan`` into ``mode=1``
    (non-affine ``RestorePlan`` -> BF16 reader fallback) during profiling while
    formal KV capture runs ``mode=0`` (``QuantizedSparseMlaAffineView`` ->
    grouped INT8 reader). Expanding temporary blocks just past the affine
    threshold (~4-8 MiB temporary payload/scales) aligns both captures on the
    exact same kernel and graph-pool allocation path.
    """
    if (
        fmt is None
        or getattr(config, "num_blocks", 0) <= 0
        or not getattr(config, "kv_cache_groups", None)
        or not getattr(config, "kv_cache_tensors", None)
    ):
        return
    from vllm_iluvatar.models.deepseek_v41.compressed_kv import plan_scale_layout

    base_layout = plan_scale_layout(config, fmt)
    if not base_layout.placements:
        return
    min_rows_per_block = min(
        p.blocks_per_page * p.rows for p in base_layout.placements.values()
    )
    if min_rows_per_block <= 0:
        return

    comp_cfg = runner.compilation_config
    max_cg_size = int(getattr(comp_cfg, "max_cudagraph_capture_size", 0) or 0)
    capture_sizes = getattr(comp_cfg, "cudagraph_capture_sizes", None) or ()
    max_cfg_capture = max((int(s) for s in capture_sizes), default=0)
    decode_q_len = max(1, int(getattr(runner, "decode_query_len", 1) or 1))
    max_num_reqs = max(1, int(getattr(runner, "max_num_reqs", 1) or 1))
    max_decode_tokens = max_num_reqs * decode_q_len
    if max_cg_size > 0:
        max_capture_tokens = min(max(max_decode_tokens, max_cfg_capture), max_cg_size)
    else:
        max_capture_tokens = max(max_decode_tokens, max_cfg_capture)
    max_capture_tokens = max(1, max_capture_tokens)

    model_cfg = getattr(runner.vllm_config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_text_config", getattr(model_cfg, "hf_config", None))
    index_topk = max(1, int(getattr(hf_cfg, "index_topk", 512) or 512))
    max_selected_rows = max_capture_tokens * index_topk
    required_blocks = (max_selected_rows // min_rows_per_block) + 2
    if config.num_blocks >= required_blocks:
        return

    per_block_bytes = (
        base_layout.payload_bytes + base_layout.scale_bytes
    ) // config.num_blocks
    if free_entry > 0 and required_blocks * max(per_block_bytes, 1) > free_entry // 4:
        return

    from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups

    saved_override = runner.cache_config.num_gpu_blocks_override
    runner.cache_config.num_gpu_blocks_override = required_blocks
    try:
        aligned = get_kv_cache_config_from_groups(
            runner.vllm_config, config.kv_cache_groups, available_memory=0
        )
    finally:
        runner.cache_config.num_gpu_blocks_override = saved_override
    config.num_blocks = aligned.num_blocks
    config.kv_cache_tensors = aligned.kv_cache_tensors


def should_calibrate_decode_kvmem(worker) -> bool:
    """Return True iff Decode per-rank KV & CUDAGraph calibration applies."""
    from vllm_iluvatar import envs as ilu_envs

    if not ilu_envs.VLLM_ILU_DSV41_PERF or not dsv41_decode_kvmem_cal_enabled():
        return False
    cache_cfg = getattr(worker, "cache_config", None)
    if cache_cfg is None:
        cache_cfg = getattr(worker.vllm_config, "cache_config", None)
    if getattr(cache_cfg, "kv_cache_memory_bytes", None) is not None:
        return False
    return is_decode_target_501_config(worker.vllm_config)


@contextmanager
def decode_profile_run_scope(worker, enabled: bool = True):
    """Force [False, True] dual-pass profile_run to capture EP0 skew + all-EP warmup."""
    if not enabled:
        yield
        return
    runner = worker.model_runner
    original = runner.profile_run
    had_override = "profile_run" in vars(runner)

    def calibrated_profile_run(*args, **kwargs):
        # Explicitly force the first pass to use zeroed dummy inputs even
        # when VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1 is set upstream, so EP0
        # always measures the worst-case skewed routed-expert peak before
        # the second randomized pass warms up all remaining EP ranks.
        if args:
            call_args = (False, *args[1:])
            call_kwargs = dict(kwargs)
            call_kwargs.pop("randomize_inputs", None)
        else:
            call_args = ()
            call_kwargs = {**kwargs, "randomize_inputs": False}
        result = original(*call_args, **call_kwargs)
        hidden, sample_hidden = runner._dummy_run(
            runner.max_num_tokens,
            skip_attn=True,
            is_profile=True,
            randomize_inputs=True,
        )
        runner.execute_model_state = None
        if getattr(worker.device, "type", None) == "cuda":
            torch.cuda.synchronize(worker.device)
        del hidden, sample_hidden
        return result

    runner.profile_run = calibrated_profile_run
    try:
        yield
    finally:
        if had_override:
            runner.profile_run = original
        else:
            vars(runner).pop("profile_run", None)


@contextmanager
def decode_cudagraph_calibration_scope(
    runner,
    fmt,
    *,
    prefill_producer: bool,
    enabled: bool = True,
):
    """Nest around ``compressed_kv_profiling`` to calibrate Decode CUDAGraph memory."""
    if not enabled:
        yield
        return

    import vllm.v1.worker.gpu.cudagraph_utils as cgu

    inner_profile = runner.profile_cudagraph_memory

    @wraps(inner_profile)
    def calibrated_profile():
        device = runner.device
        is_cuda = getattr(device, "type", None) == "cuda"
        free_entry = 0
        non_torch_in_capture = 0
        profile_blocks_used = 0

        runner._ilu_uncaptured_cg_init_bytes = 0
        runner._ilu_cg_profile_detail = None
        if is_cuda:
            gc.collect()
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                free_entry, _ = torch.cuda.mem_get_info(device)

        original_capture_model = runner.capture_model

        @wraps(original_capture_model)
        def measured_capture_model(*c_args, **c_kwargs):
            nonlocal non_torch_in_capture
            if is_cuda and c_kwargs.get("profile_only", False):
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
                    f_s, tot_s = torch.cuda.mem_get_info(device)
                    r_s = torch.cuda.memory_reserved(device)
                    a_s = torch.cuda.memory_allocated(device)
                raw_drop = int(original_capture_model(*c_args, **c_kwargs))
                with torch.cuda.device(device):
                    f_e, tot_e = torch.cuda.mem_get_info(device)
                    r_e = torch.cuda.memory_reserved(device)
                    a_e = torch.cuda.memory_allocated(device)
                    # Drop only unallocated default-pool warmup segments while
                    # throwaway_pool and all captured graphs are still live, so
                    # r_ret - r_s measures the persistent PyTorch segment
                    # footprint unmasked by post-profile_run driver free-cache
                    # blocks that formal KV allocation drains before formal capture.
                    torch.cuda.empty_cache()
                    r_ret = torch.cuda.memory_reserved(device)
                nt_s = tot_s - f_s - r_s
                nt_e = tot_e - f_e - r_e
                non_torch_in_capture = max(0, int(nt_e - nt_s))
                retained_torch = max(0, int(r_ret - r_s))
                effective_bytes = max(raw_drop, retained_torch + non_torch_in_capture)
                runner._ilu_cg_profile_detail = {
                    "profile_blocks": int(profile_blocks_used),
                    "raw_free_drop_bytes": int(raw_drop),
                    "effective_estimate_bytes": int(effective_bytes),
                    "torch_reserved_delta_bytes": max(0, int(r_e - r_s)),
                    "torch_retained_reserved_delta_bytes": int(retained_torch),
                    "torch_alloc_delta_bytes": max(0, int(a_e - a_s)),
                    "non_torch_delta_bytes": int(nt_e - nt_s),
                }
                return effective_bytes
            return original_capture_model(*c_args, **c_kwargs)

        orig_init_minimal = cgu._init_minimal_kv_cache_for_profiling

        @wraps(orig_init_minimal)
        def aligned_init_minimal(r):
            if r is runner and not prefill_producer and fmt is not None:
                inner_init = r.initialize_kv_cache

                @wraps(inner_init)
                def align_then_init(
                    config, is_profiling=False, kv_cache_allocation_context=None
                ):
                    nonlocal profile_blocks_used
                    if is_profiling:
                        _align_decode_profiling_kv_config(r, config, fmt, free_entry)
                        profile_blocks_used = int(getattr(config, "num_blocks", 0) or 0)
                    return inner_init(
                        config,
                        is_profiling=is_profiling,
                        kv_cache_allocation_context=kv_cache_allocation_context,
                    )

                with _override_attr(r, "initialize_kv_cache", align_then_init):
                    return orig_init_minimal(r)
            return orig_init_minimal(r)

        cgu._init_minimal_kv_cache_for_profiling = aligned_init_minimal
        failure = None
        try:
            with (
                _override_attr(runner, "capture_model", measured_capture_model),
                _exact_full_cudagraph_sampling(True),
            ):
                return inner_profile()
        except BaseException as exc:
            failure = exc
            raise
        finally:
            cgu._init_minimal_kv_cache_for_profiling = orig_init_minimal
            if failure is None and is_cuda and free_entry > 0:
                gc.collect()
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
                    free_exit, _ = torch.cuda.mem_get_info(device)
                retained = max(0, int(free_entry - free_exit) - non_torch_in_capture)
                runner._ilu_uncaptured_cg_init_bytes = retained

    with _override_attr(runner, "profile_cudagraph_memory", calibrated_profile):
        yield


def apply_decode_kvmem_calibration(worker, available: int) -> int:
    """Equalize transient activation peak across EP ranks and deduct uncaptured init."""
    import vllm.envs as vllm_envs
    from vllm.distributed import get_ep_group

    cg_est = int(getattr(worker, "cudagraph_memory_estimate", 0) or 0)
    cg_applied = cg_est if vllm_envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS else 0
    local_transient_peak = max(
        0, int(getattr(worker, "peak_activation_memory", 0) or 0) - cg_applied
    )
    ep = get_ep_group()
    gathered_peaks: list[int] = [0] * ep.world_size
    dist.all_gather_object(
        gathered_peaks, int(local_transient_peak), group=ep.cpu_group
    )
    ep_max_transient_peak = (
        max(gathered_peaks) if gathered_peaks else local_transient_peak
    )
    ep_peak_deficit = max(0, ep_max_transient_peak - local_transient_peak)
    uncaptured_cg_init = max(
        0,
        int(getattr(worker.model_runner, "_ilu_uncaptured_cg_init_bytes", 0) or 0),
    )
    deduction = ep_peak_deficit + uncaptured_cg_init
    base_calibrated = max(0, int(available) - deduction)
    p21_headroom_requested = 0
    p21_headroom_applied = 0
    p21_min_kv_floor = 0
    vllm_cfg = getattr(worker, "vllm_config", None)
    if vllm_cfg is not None:
        transfer = getattr(vllm_cfg, "kv_transfer_config", None)
        if getattr(transfer, "kv_role", None) == "kv_consumer":
            from vllm_iluvatar.v1.worker.prefill_state.configuration import (
                enabled as prefix_state_enabled,
            )

            if prefix_state_enabled(vllm_cfg):
                tp_size = int(
                    getattr(
                        getattr(vllm_cfg, "parallel_config", None),
                        "tensor_parallel_size",
                        1,
                    )
                    or 1
                )
                req_mib = dsv41_p21_headroom_mib(tp_size)
                if req_mib > 0:
                    p21_headroom_requested = req_mib * 1024 * 1024
                    p21_min_kv_floor = dsv41_p21_min_kv_mib() * 1024 * 1024
                    max_safe_headroom = max(0, base_calibrated - p21_min_kv_floor)
                    p21_headroom_applied = min(
                        p21_headroom_requested, max_safe_headroom
                    )
    total_deduction = deduction + p21_headroom_applied
    calibrated = max(0, int(available) - total_deduction)
    worker.available_kv_cache_memory_bytes = calibrated
    worker._ilu_kvmem_calibration_info = {
        "ep_rank": int(ep.rank_in_group),
        "raw_available_bytes": int(available),
        "calibrated_available_bytes": int(calibrated),
        "cudagraph_estimate_bytes": int(cg_est),
        "cudagraph_applied_bytes": int(cg_applied),
        "local_transient_peak_bytes": int(local_transient_peak),
        "ep_max_transient_peak_bytes": int(ep_max_transient_peak),
        "ep_peak_deficit_bytes": int(ep_peak_deficit),
        "uncaptured_cg_init_bytes": int(uncaptured_cg_init),
        "p21_headroom_requested_bytes": int(p21_headroom_requested),
        "p21_headroom_bytes": int(p21_headroom_applied),
        "p21_min_kv_floor_bytes": int(p21_min_kv_floor),
        "total_deduction_bytes": int(total_deduction),
        "cg_profile_detail": getattr(
            worker.model_runner, "_ilu_cg_profile_detail", None
        ),
    }
    logger.info(
        "DSV41 Decode KV memory calibration (EP rank %d/%d): "
        "raw_avail=%.2f MiB -> calibrated=%.2f MiB "
        "(local_peak=%.2f MiB, ep_max_peak=%.2f MiB, ep_deficit=%.2f MiB, "
        "cg_est=%.2f MiB, uncaptured_cg_init=%.2f MiB, p21_headroom=%.2f MiB)",
        ep.rank_in_group,
        ep.world_size,
        available / (1024 * 1024),
        calibrated / (1024 * 1024),
        local_transient_peak / (1024 * 1024),
        ep_max_transient_peak / (1024 * 1024),
        ep_peak_deficit / (1024 * 1024),
        cg_est / (1024 * 1024),
        uncaptured_cg_init / (1024 * 1024),
        p21_headroom_applied / (1024 * 1024),
    )
    return calibrated


def calibrate_decode_available_memory(
    worker,
    measure_fn: Callable[[], int],
    *,
    fmt,
    prefill_producer: bool,
) -> int:
    """Protocol entrypoint called from ``IluDeepseekV41ModelState``."""
    calibrate = should_calibrate_decode_kvmem(worker)
    worker.model_runner._ilu_uncaptured_cg_init_bytes = 0
    if not calibrate:
        return measure_fn()
    with (
        decode_cudagraph_calibration_scope(
            worker.model_runner,
            fmt,
            prefill_producer=prefill_producer,
            enabled=True,
        ),
        decode_profile_run_scope(worker, enabled=True),
    ):
        available = measure_fn()
    return apply_decode_kvmem_calibration(worker, available)
