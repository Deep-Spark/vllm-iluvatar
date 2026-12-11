# SPDX-License-Identifier: Apache-2.0
"""Pair the V2 profiler's throwaway KV cache with temporary scale storage."""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from functools import wraps

_MISSING = object()
logger = logging.getLogger(__name__)


@contextmanager
def _override_runner_attribute(runner, name, value):
    previous = vars(runner).get(name, _MISSING)
    setattr(runner, name, value)
    try:
        yield
    finally:
        if previous is _MISSING:
            delattr(runner, name)
        else:
            setattr(runner, name, previous)


def _align_profiling_kv_config(runner, config, fmt) -> None:
    """Expand temporary decode profiling blocks past the affine restore threshold.

    Upstream ``_init_minimal_kv_cache_for_profiling`` allocates only
    ``min(max_num_reqs, max_cudagraph_capture_size)`` blocks (e.g. 4 on TP1).
    When ``compressed_capacity <= max_capture_tokens * index_topk``,
    ``make_quantized_sparse_mla_restore_plan`` falls back to ``mode=1``
    (non-affine BF16 reader) during profiling while formal capture runs
    ``mode=0`` (affine INT8 reader). Expanding the temporary profiling config
    just past that threshold aligns both captures on the same kernel path.
    """
    if (
        fmt is None
        or getattr(config, "num_blocks", 0) <= 0
        or not getattr(config, "kv_cache_groups", None)
        or not getattr(config, "kv_cache_tensors", None)
    ):
        return
    vllm_config = getattr(runner, "vllm_config", None)
    cache_config = getattr(runner, "cache_config", None)
    comp_cfg = getattr(runner, "compilation_config", None)
    device = getattr(runner, "device", None)
    if (
        vllm_config is None
        or cache_config is None
        or comp_cfg is None
        or getattr(device, "type", None) != "cuda"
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

    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_text_config", getattr(model_cfg, "hf_config", None))
    index_topk = max(1, int(getattr(hf_cfg, "index_topk", 512) or 512))
    required_blocks = (max_capture_tokens * index_topk // min_rows_per_block) + 2
    if config.num_blocks >= required_blocks:
        return

    import torch

    free_bytes, _ = torch.cuda.mem_get_info(device)
    per_block_bytes = (
        base_layout.payload_bytes + base_layout.scale_bytes
    ) // config.num_blocks
    if free_bytes > 0 and required_blocks * max(per_block_bytes, 1) > free_bytes // 4:
        return

    from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups

    saved_override = getattr(cache_config, "num_gpu_blocks_override", None)
    cache_config.num_gpu_blocks_override = required_blocks
    try:
        aligned = get_kv_cache_config_from_groups(
            vllm_config, config.kv_cache_groups, available_memory=0
        )
    finally:
        cache_config.num_gpu_blocks_override = saved_override
    config.num_blocks = aligned.num_blocks
    config.kv_cache_tensors = aligned.kv_cache_tensors


@contextmanager
def compressed_kv_profiling(
    runner, fmt, *, workspace_bytes: int, prefill_producer: bool
):
    """Supply sidecars only while this runner profiles a minimal graph cache.

    The original profiler owns its throwaway graphs and payload teardown.
    Fixed storage is allocated after ordinary memory profiling and before
    capture's initial free-memory sample, so the normal CacheBudget reserves
    the formal sidecars/workspace once, independently of the graph delta.
    """
    original_profile = runner.profile_cudagraph_memory
    if getattr(original_profile, "_ilu_compressed_kv_profiling", False):
        raise RuntimeError("Compressed KV profiling is already active")

    @wraps(original_profile)
    def profile():
        from vllm.v1.worker.gpu.cudagraph_utils import _teardown_profiling_state

        from vllm_iluvatar.models.deepseek_v41.compressed_kv import (
            CompressedKVState,
            plan_scale_layout,
        )

        context = runner.compilation_config.static_forward_context
        original_initialize = runner.initialize_kv_cache
        if getattr(original_initialize, "_ilu_compressed_kv_profiling", False):
            raise RuntimeError("Compressed KV profiling is already active")
        state = None
        index_state = None
        owners = []

        @wraps(original_initialize)
        def initialize(config, is_profiling=False, kv_cache_allocation_context=None):
            nonlocal state, index_state
            if is_profiling:
                if owners:
                    raise RuntimeError("Profiling KV cache was initialized twice")
                if any(
                    getattr(layer, "compressed_kv_workspace", None) is not None
                    or getattr(layer, "kv_cache_scales", None) is not None
                    for layer in context.values()
                ):
                    raise RuntimeError(
                        "Profiling cannot replace a live compressed KV cache"
                    )
                if fmt is not None and not prefill_producer:
                    _align_profiling_kv_config(runner, config, fmt)
                from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
                    IndexerScaleState,
                    plan_indexer_scales,
                )

                index_layout = plan_indexer_scales(config)
                if index_layout.placements:
                    index_state = IndexerScaleState(
                        index_layout, runner.device, context
                    )
                    owners.append(index_state)
                if fmt is not None:
                    state = CompressedKVState(
                        plan_scale_layout(config, fmt),
                        fmt,
                        runner.device,
                        context,
                        workspace_bytes=workspace_bytes,
                        prefill_producer=prefill_producer,
                    )
                    owners.append(state)
            result = original_initialize(
                config,
                is_profiling=is_profiling,
                kv_cache_allocation_context=kv_cache_allocation_context,
            )
            if is_profiling:
                if state is not None:
                    runner.kv_caches.extend(state.scales.values())
                extra_planes = tuple(index_state.scales.values()) if index_state else ()
                runner.kv_caches.extend(extra_planes)
                runner._init_kv_zero_meta()
                if state is not None:
                    state.bind_zeroer(runner.kv_block_zeroer, extra_planes)
                elif index_state is not None:
                    from vllm_iluvatar.models.deepseek_v41.indexer_kv import (
                        extend_kv_zeroer,
                    )

                    extend_kv_zeroer(
                        runner.kv_block_zeroer, config.num_blocks, extra_planes
                    )
            return result

        initialize._ilu_compressed_kv_profiling = True
        # The upstream profiling teardown does not clear kv_block_zeroer.
        # Never leave its address table holding the temporary arena alive.
        with (
            _override_runner_attribute(runner, "initialize_kv_cache", initialize),
            _override_runner_attribute(runner, "kv_block_zeroer", None),
        ):
            failure = None
            try:
                return original_profile()
            except BaseException as error:
                failure = error
                if owners:
                    # Initialization can fail before the upstream profiler
                    # enters the try/finally that normally clears its cache.
                    try:
                        _teardown_profiling_state(runner)
                    except BaseException as cleanup_error:
                        if hasattr(error, "add_note"):
                            error.add_note(
                                f"Profiling teardown also failed: {cleanup_error!r}"
                            )
                        logger.exception("Failed to tear down profiling KV cache")
                raise
            finally:
                if owners:
                    import torch

                    device = runner.device
                    try:
                        try:
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                        finally:
                            runner.kv_block_zeroer = None
                            for owner in reversed(owners):
                                owner.release()
                            gc.collect()
                            if device.type == "cuda":
                                # Upstream empty_cache ran while we still held
                                # the sidecars/arena; release cached segments too.
                                with torch.cuda.device(device):
                                    torch.cuda.empty_cache()
                    except BaseException as cleanup_error:
                        if failure is None:
                            raise
                        if hasattr(failure, "add_note"):
                            failure.add_note(
                                f"Temporary compressed KV cleanup also failed: {cleanup_error!r}"
                            )
                        logger.exception(
                            "Failed to release temporary compressed KV storage"
                        )

    profile._ilu_compressed_kv_profiling = True
    with _override_runner_attribute(runner, "profile_cudagraph_memory", profile):
        yield
