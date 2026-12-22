# SPDX-License-Identifier: Apache-2.0
"""Register DeepSeek-V4.1 DP8 runtime hooks before worker initialization.

Corresponds to:
  - vllm_iluvatar/v1/worker/gpu_worker.py

Target   : IluWorker.init_device, IluWorker.execute_model, IluWorker.shutdown
Baseline : v0.31.0
Why      : Staged-write model binding must happen before runner construction,
           and synchronized collection needs the existing DP vote.
How      : Register callbacks on the generic runtime extension points when
           the corresponding DeepSeek-V4.1 option is enabled.
Scope    : DeepSeek-V4.1 staged writes and DP8 garbage-collection alignment.
Remove   : Once these runtime behaviors move into the upstream implementation.
"""

from __future__ import annotations

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.models.deepseek_v41.dp8_options import dp8_getenv
from vllm_iluvatar.runtime_extensions import (
    register_dp_vote_hooks,
    register_ragged_extension,
    register_worker_init_hook,
)

_gc_installed = False


def register() -> None:
    staged = ilu_envs.VLLM_ILU_V41_STAGED_WRITE_OPT
    sync_gc = dp8_getenv("DP8_16K_SYNC_GC") == "hi"
    tiled = int(dp8_getenv("DP8_RAGGED_TILE_MB", "0")) > 0
    if not (staged or sync_gc or tiled):
        return
    p.register_once(__name__, _apply, detail="DeepSeek-V4.1 DP8 runtime hooks")


def _bind_staged_write(vllm_config) -> None:
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.staged_write_opt import (
        bind_staged_write_opt_model,
    )

    bind_staged_write_opt_model(vllm_config)


def _install_sync_gc(vllm_config) -> None:
    global _gc_installed
    if _gc_installed or dp8_getenv("DP8_16K_SYNC_GC") != "hi":
        return
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime import cq_gc_sync
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    _gc_installed = True
    register_dp_vote_hooks(cq_gc_sync.vote, cq_gc_sync.consume)
    cq_gc_sync.attach(IluWorker)


def _apply() -> None:
    if ilu_envs.VLLM_ILU_V41_STAGED_WRITE_OPT:
        register_worker_init_hook(_bind_staged_write)
    if dp8_getenv("DP8_16K_SYNC_GC") == "hi":
        register_worker_init_hook(_install_sync_gc)
    if int(dp8_getenv("DP8_RAGGED_TILE_MB", "0")) > 0:
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime import (
            tiled_ragged,
        )

        register_ragged_extension(tiled_ragged)
