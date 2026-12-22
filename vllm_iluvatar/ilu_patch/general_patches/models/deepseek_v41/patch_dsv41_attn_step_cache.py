# SPDX-License-Identifier: Apache-2.0
"""Scope a per-step metadata cache around ``build_attn_metadata`` and
publish host-side ``replay_start`` in ``DeepseekV41ModelState.prepare_attn``.

Corresponds to:
  - vllm/v1/worker/gpu/attn_utils.py
  - vllm/models/deepseek_v41/nvidia/model_state.py

Target   : build_attn_metadata, DeepseekV41ModelState.prepare_attn
Baseline : v0.31.0 (db9527a468)
Why      : Models with multiple KV-cache groups (e.g. DeepSeek-V4.1 indexer
           and SWA groups) invoke ``AttentionMetadataBuilder.build()``
           repeatedly with identical sequence geometry in the same step.
           A step-scoped dict lets Iluvatar builders share pure-function
           prefill metadata across groups, and publishing host-side
           ``replay_start`` lets SWA builders compute ``prefill_gather_lens``
           and ``prefill_max_seqlen_k`` on CPU without blocking ``.item()``
           D2H synchronizations.
How      : Wrap ``attn_utils.build_attn_metadata`` in
           ``attn_metadata_step_scope()`` via ``p.rebind_module_func``, and
           wrap ``DeepseekV41ModelState.prepare_attn`` in
           ``replay_start_cpu_scope(...)`` without copying either body.
Scope    : V2 GPU model runner attention metadata build.
Remove   : Once upstream vLLM exposes a step-scoped attention metadata cache
           and host-side ``replay_start`` in ``DeepseekV41ModelState``.
"""

from __future__ import annotations

import functools
from typing import Any

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    if not (
        ilu_envs.VLLM_ILU_V41_INDEXER_FAST_META or ilu_envs.VLLM_ILU_V41_SWA_FAST_META
    ):
        return
    p.register_once(
        __name__,
        _apply,
        detail=(
            "scope per-step attention metadata cache and host replay_start "
            "for DeepSeek-V4.1"
        ),
    )


def _apply() -> None:
    import numpy as np
    import torch
    from vllm.v1.worker.gpu import attn_utils

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.attn_step_cache import (
        attn_metadata_step_scope,
        replay_start_cpu_scope,
    )

    orig_build = attn_utils.build_attn_metadata

    @functools.wraps(orig_build)
    def build_attn_metadata(*args: Any, **kwargs: Any) -> Any:
        with attn_metadata_step_scope():
            return orig_build(*args, **kwargs)

    p.rebind_module_func(attn_utils, "build_attn_metadata", build_attn_metadata)

    if not ilu_envs.VLLM_ILU_V41_SWA_FAST_META:
        return
    try:
        from vllm.models.deepseek_v41.nvidia.model_state import (
            DeepseekV41ModelState,
        )
    except ImportError:
        return

    orig_prepare_attn = DeepseekV41ModelState.prepare_attn

    @functools.wraps(orig_prepare_attn)
    def prepare_attn(
        self: Any,
        input_batch: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        replay_start_cpu = None
        replay_info = getattr(self, "_replay", None)
        replay_start_np_table = getattr(self, "_replay_start_np", None)
        if replay_start_np_table is not None and not (
            replay_info is not None and replay_info[0] == 0
        ):
            num_reqs = input_batch.num_reqs
            is_prefilling = input_batch.is_prefilling_np[:num_reqs]
            if is_prefilling.any():
                replay_start_np = np.where(
                    is_prefilling,
                    replay_start_np_table[input_batch.idx_mapping_np[:num_reqs]],
                    0,
                ).astype(np.int32)
                replay_start_cpu = torch.from_numpy(replay_start_np)
        with replay_start_cpu_scope(replay_start_cpu):
            return orig_prepare_attn(self, input_batch, *args, **kwargs)

    DeepseekV41ModelState.prepare_attn = prepare_attn  # type: ignore[method-assign]
