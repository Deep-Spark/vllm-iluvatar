# SPDX-License-Identifier: Apache-2.0
"""Persistent UVA pools for staged writes and prefix-cached token tail slicing.

Corresponds to:
  - vllm/v1/worker/gpu/buffer_utils.py
  - vllm/v1/core/sched/output.py

Targets  : UvaBufferPool.copy_to_uva_chunks, StagedWriteTensor,
           FusedStagedWriter, NewRequestData.{from_request,prompt_len}
Baseline : v0.31.0 (db9527a468)
Why      : Under long-context prefix-cached prefill, StagedWriteTensor and
           FusedStagedWriter flatten staged chunks via Python list.extend()
           and call async_tensor_h2d() (transient pin_memory) on every step,
           while NewRequestData forwards all 131K prompt/prefill token ids
           even when ~127K tokens are already in the prefix cache.
How      : Keep implementations in ``vllm_iluvatar.v1.worker.gpu.staged_write_opt``
           and rebind onto the community classes here with strict signature
           checks.
Scope    : V1 GPU model runner (v2) staged writes and prefix-cached
           NewRequestData. Controlled by ``VLLM_ILU_V41_STAGED_WRITE_OPT``
           (default enabled).
"""

from __future__ import annotations

from types import SimpleNamespace

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail=(
            "persistent UVA pools for StagedWriteTensor/FusedStagedWriter "
            "and prefix-cached NewRequestData token tail slicing"
        ),
    )


def _apply() -> None:
    from vllm.v1.core.sched import output as sched_output
    from vllm.v1.worker.gpu import buffer_utils

    from vllm_iluvatar.v1.worker.gpu.staged_write_opt import (
        copy_to_uva_chunks,
        make_fused_staged_writer_overrides,
        make_new_request_data_overrides,
        make_staged_write_tensor_overrides,
    )

    buffer_utils.UvaBufferPool.copy_to_uva_chunks = copy_to_uva_chunks  # type: ignore[attr-defined]

    swt_overrides = make_staged_write_tensor_overrides(buffer_utils)
    p.check_signatures(
        buffer_utils.StagedWriteTensor,
        SimpleNamespace(**swt_overrides),
        list(swt_overrides.keys()),
        strict=True,
    )
    for name, fn in swt_overrides.items():
        setattr(buffer_utils.StagedWriteTensor, name, fn)

    fsw_overrides = make_fused_staged_writer_overrides(buffer_utils)
    p.check_signatures(
        buffer_utils.FusedStagedWriter,
        SimpleNamespace(**fsw_overrides),
        list(fsw_overrides.keys()),
        strict=True,
    )
    for name, fn in fsw_overrides.items():
        setattr(buffer_utils.FusedStagedWriter, name, fn)

    nrd_overrides = make_new_request_data_overrides(sched_output)
    p.check_signatures(
        sched_output.NewRequestData,
        SimpleNamespace(from_request=nrd_overrides["from_request"]),
        ["from_request"],
        strict=True,
    )
    sched_output.NewRequestData.from_request = nrd_overrides["from_request"]  # type: ignore[assignment]
    sched_output.NewRequestData.prompt_len = nrd_overrides["prompt_len"]  # type: ignore[assignment]
