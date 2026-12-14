# SPDX-License-Identifier: Apache-2.0
"""Persistent UVA pools for staged writes and prefix-cached token tail slicing.

Corresponds to:
  - vllm/v1/worker/gpu/buffer_utils.py
  - vllm/v1/core/sched/output.py
  - vllm/v1/core/sched/scheduler.py

Target   : UvaBufferPool.copy_to_uva_chunks, StagedWriteTensor,
           FusedStagedWriter, NewRequestData.prompt_len, Scheduler.schedule
Baseline : v0.31.0 (db9527a468)
Why      : Under long-context prefix-cached prefill, StagedWriteTensor and
           FusedStagedWriter flatten staged chunks via Python list.extend()
           and call async_tensor_h2d() (transient pin_memory) on every step,
           while Scheduler.schedule() forwards all 131K prompt/prefill token
           ids even when ~127K tokens are already in the prefix cache.
How      : Keep implementations in ``vllm_iluvatar.v1.worker.gpu.staged_write_opt``
           and rebind onto the community classes here with strict signature
           and source-fingerprint checks. Defer token tail slicing until after
           ``Scheduler.schedule()`` finishes ``build_connector_meta()``.
Scope    : V2 GPU model runner staged writes and prefix-cached
           NewRequestData. Controlled by ``VLLM_ILU_V41_STAGED_WRITE_OPT``
           (default enabled).
Remove   : Once upstream vLLM adopts persistent UVA pools for
           StagedWriteTensor/FusedStagedWriter and prefix-cached token tail
           slicing in V2 scheduler/worker.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

from vllm_iluvatar.ilu_patch import general_patch as p

_UVA_POOL_INIT_SHA = "c6d8be1ab210aa2cacbca5615b297dd9cb6c352f9fbcb2e1ea0588c0ea43a85c"
_SWT_STAGE_WRITE_SHA = (
    "dd6afc5cef5492a9f766f86ac8f536fb82cf36e8f276788adde0d01d9e485a9a"
)
_SWT_STAGE_WRITE_ELEM_SHA = (
    "09efe079eae824a797474c051d93224407867844a7b114734ac6c5a14317cafb"
)
_SWT_APPLY_WRITE_SHA = (
    "e8fc4184b8a457abfbf938ea6b9d83084aa71fdd7f23a5a37b0205740a499046"
)
_FSW_APPLY_SHA = "d87f80a9954973e05f22e4982d5d20d9d82b358595cfce3c16d8b9714f2a87a4"
_APPLY_WRITE_KERNEL_SHA = (
    "3576b0b2aa832fc2e9c21fa373277c3fd9cee59b80a8c2d461ab9889d53098f4"
)
_RESYNC_HINT = (
    "re-sync vllm_iluvatar/v1/worker/gpu/staged_write_opt.py against "
    "vllm/v1/worker/gpu/buffer_utils.py and update the baseline SHA in "
    "patch_staged_write_opt.py"
)


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail=(
            "persistent UVA pools for StagedWriteTensor/FusedStagedWriter "
            "and post-connector prefix-cached NewRequestData token tail slicing"
        ),
    )


def _apply() -> None:
    from vllm.v1.core.sched import output as sched_output
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu import buffer_utils

    from vllm_iluvatar.v1.worker.gpu.staged_write_opt import (
        copy_to_uva_chunks,
        make_fused_staged_writer_overrides,
        make_new_request_data_overrides,
        make_scheduler_schedule_override,
        make_staged_write_tensor_overrides,
    )

    for symbol, obj, expected_sha in (
        (
            "UvaBufferPool.__init__",
            buffer_utils.UvaBufferPool.__init__,
            _UVA_POOL_INIT_SHA,
        ),
        (
            "StagedWriteTensor.stage_write",
            buffer_utils.StagedWriteTensor.stage_write,
            _SWT_STAGE_WRITE_SHA,
        ),
        (
            "StagedWriteTensor.stage_write_elem",
            buffer_utils.StagedWriteTensor.stage_write_elem,
            _SWT_STAGE_WRITE_ELEM_SHA,
        ),
        (
            "StagedWriteTensor.apply_write",
            buffer_utils.StagedWriteTensor.apply_write,
            _SWT_APPLY_WRITE_SHA,
        ),
        (
            "FusedStagedWriter.apply",
            buffer_utils.FusedStagedWriter.apply,
            _FSW_APPLY_SHA,
        ),
        (
            "_apply_write_kernel",
            buffer_utils._apply_write_kernel.fn,
            _APPLY_WRITE_KERNEL_SHA,
        ),
    ):
        p.check_fingerprint(
            symbol,
            inspect.getsource(obj),
            expected_sha,
            resync_hint=_RESYNC_HINT,
            baseline_is_hash=True,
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
    sched_output.NewRequestData.prompt_len = nrd_overrides["prompt_len"]  # type: ignore[assignment]

    from vllm_iluvatar.ilu_patch.general_patches import (
        patch_pp_spec_schedule,
        patch_prefill_budget,
    )

    # Source-rewrite patches replace Scheduler.schedule wholesale. Register
    # them first so this wrapper stays outside the rewritten method even when
    # plugin discovery or an explicit caller registers this module first.
    patch_pp_spec_schedule.register()
    patch_prefill_budget.register()

    Scheduler.schedule = make_scheduler_schedule_override(Scheduler.schedule)  # type: ignore[method-assign]
