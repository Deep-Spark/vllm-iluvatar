# SPDX-License-Identifier: Apache-2.0
"""Register prefill-only warmup for sparse-MLA KV producers.

Corresponds to: vllm/v1/worker/gpu_model_runner.py and
               vllm/v1/worker/gpu/model_runner.py
Target: deepseek_v4_sparse_mla_attention_warmup
Baseline: vLLM 0.31.0, 341bf7d4d1244424c94296ce4fc5626ad14b827a
Why: KV-only producers do not execute decode attention, so mixed warmup
     selects a path that cannot prepare their sparse prefill kernels.
How: register Iluvatar backends and issue one prefill request on every PP rank;
     retain the upstream mixed warmup on consumers.
Scope: sparse-MLA producers selected by their KV-transfer role.
Remove: when upstream warmup supports producer-only attention directly.
"""

from __future__ import annotations

import logging
from copy import copy
from typing import Any

from vllm_iluvatar.ilu_patch import general_patch as p

logger = logging.getLogger(__name__)

_ILU_SPARSE_MLA_BACKENDS = {
    "ILU_DEEPSEEK_SPARSE_SWA",
    "ILU_DEEPSEEK_SPARSE_SWA_FP8",
    "FLASHMLA_SPARSE_DSV4_FP8",
    "FLASHMLA_SPARSE_DSV41",
}

_SPARSE_MLA_PREFILL_WARMUP_TOKENS = 16


def _is_kv_producer(worker: Any) -> bool:
    vllm_config = getattr(worker, "vllm_config", None)
    if vllm_config is None:
        runner = getattr(worker, "model_runner", None)
        vllm_config = getattr(runner, "vllm_config", None)
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    return getattr(transfer, "kv_role", None) == "kv_producer"


def _uses_v2_model_runner(runner: Any) -> bool:
    vllm_config = getattr(runner, "vllm_config", None)
    return bool(getattr(vllm_config, "use_v2_model_runner", False))


def _clamp_warmup_tokens(num_tokens: int, max_tokens: int) -> int:
    return max(0, min(num_tokens, max_tokens))


def _run_v2_prefill_only_sparse_mla_warmup(worker: Any, num_tokens: int) -> bool:
    """One new prefill request, matching this branch's V2 mixed-warmup fields."""
    import torch
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.worker.gpu.warmup import _warmup_block_counter

    runner = worker.model_runner
    if runner.is_pooling_model or runner.max_num_reqs < 1:
        return False

    decode_query_len = int(getattr(runner, "decode_query_len", 1) or 1)
    max_tokens = int(worker.scheduler_config.max_num_batched_tokens)
    prefill_len = min(max(num_tokens, decode_query_len + 1), max_tokens)
    if prefill_len <= decode_query_len:
        return False

    kv_cache_groups = runner.kv_cache_config.kv_cache_groups
    num_kv_cache_groups = len(kv_cache_groups)
    block_count = _warmup_block_counter(runner)
    kv_cache_specs = [g.kv_cache_spec for g in kv_cache_groups]
    prefill_block_counts = [block_count(prefill_len, s) for s in kv_cache_specs]
    required_blocks = sum(prefill_block_counts)
    if runner.kv_cache_config.num_blocks <= required_blocks:
        logger.warning(
            "Skipping V2 prefill-only sparse MLA warmup because only %d KV "
            "blocks are available for %d required warmup blocks.",
            runner.kv_cache_config.num_blocks,
            required_blocks,
        )
        return False

    next_block_id = 1

    def _alloc_blocks(count: int) -> list[int]:
        nonlocal next_block_id
        ids = list(range(next_block_id, next_block_id + count))
        next_block_id += count
        return ids

    req_id = "_sparse_mla_v2_prefill_warmup_"
    token_ids = list(range(prefill_len))
    sampling_params = SamplingParams(max_tokens=2, temperature=0.0)

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=token_ids,
        )
    ]
    prefill_output.num_scheduled_tokens = {req_id: prefill_len}
    prefill_output.total_num_scheduled_tokens = prefill_len
    prefill_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {req_id}

    with torch.inference_mode():
        runner.kv_connector.set_disabled(True)
        try:
            worker.execute_model(prefill_output)
            worker.sample_tokens(None)
            worker.execute_model(cleanup_output)
        finally:
            runner.kv_connector.set_disabled(False)
    return True


def _run_prefill_only_sparse_mla_warmup(worker: Any) -> None:
    """Prefill sparse-MLA warmup with no decode request."""
    from vllm.model_executor.warmup.flashinfer_sparse_mla_warmup import (
        _has_deepseek_v4_sparse_mla_backend,
    )

    runner = worker.model_runner
    if runner.is_pooling_model or not _has_deepseek_v4_sparse_mla_backend(runner):
        return

    max_tokens = worker.scheduler_config.max_num_batched_tokens
    num_tokens = _clamp_warmup_tokens(_SPARSE_MLA_PREFILL_WARMUP_TOKENS, max_tokens)
    if num_tokens <= 0:
        return

    use_v2 = _uses_v2_model_runner(runner)
    logger.info(
        "Warming up DeepSeek V4 sparse MLA attention prefill-only "
        "(tokens=%s, v2=%s) on PD kv_producer.",
        num_tokens,
        use_v2,
    )
    if use_v2:
        if not _run_v2_prefill_only_sparse_mla_warmup(worker, num_tokens):
            logger.warning(
                "V2 prefill-only sparse MLA warmup did not run (tokens=%s).",
                num_tokens,
            )
    else:
        threshold = runner.uniform_decode_query_len
        num_tokens = min(max_tokens, max(num_tokens, threshold + 1))
        if num_tokens <= threshold:
            logger.warning("Token budget too small for a sparse MLA prefill warmup")
            return
        # V1 divides a dummy batch among up to max_num_seqs requests. Limit
        # this startup call without changing the engine's shared configuration.
        saved_config = runner.scheduler_config
        warmup_config = copy(saved_config)
        warmup_config.max_num_seqs = 1
        runner.scheduler_config = warmup_config
        try:
            runner._dummy_run(
                num_tokens=num_tokens,
                skip_eplb=True,
                is_profile=True,
                force_attention=True,
                create_mixed_batch=False,
            )
        finally:
            runner.scheduler_config = saved_config


def _apply() -> None:
    from vllm.model_executor.warmup import flashinfer_sparse_mla_warmup as warmup

    warmup._DEEPSEEK_V4_SPARSE_MLA_BACKENDS |= _ILU_SPARSE_MLA_BACKENDS

    original = warmup.deepseek_v4_sparse_mla_attention_warmup
    if getattr(original, "_ilu_pd_prefill_only_guard", False):
        return

    def deepseek_v4_sparse_mla_attention_warmup(worker: Any) -> None:
        if _is_kv_producer(worker):
            return _run_prefill_only_sparse_mla_warmup(worker)
        return original(worker)

    deepseek_v4_sparse_mla_attention_warmup._ilu_pd_prefill_only_guard = True  # type: ignore[attr-defined]
    deepseek_v4_sparse_mla_attention_warmup._ilu_pd_prefill_only_original = original  # type: ignore[attr-defined]
    warmup.deepseek_v4_sparse_mla_attention_warmup = (
        deepseek_v4_sparse_mla_attention_warmup
    )
    # kernel_warmup binds the function by name at import. If it is already
    # loaded, replacing the defining module does not update that binding.
    import sys

    kw = sys.modules.get("vllm.model_executor.warmup.kernel_warmup")
    if kw is not None and hasattr(kw, "deepseek_v4_sparse_mla_attention_warmup"):
        kw.deepseek_v4_sparse_mla_attention_warmup = (
            deepseek_v4_sparse_mla_attention_warmup
        )


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="register Iluvatar sparse MLA backends; PD producer prefill-only warmup",
    )
