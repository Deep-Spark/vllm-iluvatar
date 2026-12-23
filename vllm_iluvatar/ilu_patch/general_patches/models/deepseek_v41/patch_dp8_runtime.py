# SPDX-License-Identifier: Apache-2.0
"""Register DeepSeek-V4.1 DP8 runtime hooks before worker initialization.

Corresponds to:
  - vllm_iluvatar/v1/worker/gpu_worker.py

Target   : IluWorker.init_device, IluWorker.execute_model, IluWorker.shutdown
Baseline : vLLM 0.31.0 at db9527a468
Why      : Staged-write model binding must happen before runner construction,
           and synchronized collection needs the existing DP vote.
How      : Register callbacks on the generic runtime extension points when
           the corresponding DeepSeek-V4.1 option is enabled.
Scope    : DeepSeek-V4.1 staged writes and DP8 garbage-collection alignment.
Remove   : Once these runtime behaviors move into the upstream implementation.
"""

from __future__ import annotations

import os

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.runtime_extensions import (
    register_dp_vote_hooks,
    register_ragged_extension,
    register_worker_init_hook,
)

_gc_installed = False


def _dp8_getenv(name: str, default=None):
    from vllm_iluvatar.ilu_util import arch

    if not (arch.is_ivcore30() and bool(ilu_envs.VLLM_ILU_DSV41_PERF)):
        return default
    return os.environ.get(name, default)


def register() -> None:
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not (is_ivcore30() and bool(ilu_envs.VLLM_ILU_DSV41_PERF)):
        return
    staged = ilu_envs.VLLM_ILU_V41_STAGED_WRITE_OPT
    sync_gc = _dp8_getenv("DP8_16K_SYNC_GC") == "hi"
    tiled = int(_dp8_getenv("DP8_RAGGED_TILE_MB", "0")) > 0
    if not (staged or sync_gc or tiled):
        return
    p.register_once(__name__, _apply, detail="DeepSeek-V4.1 DP8 runtime hooks")


def _bind_staged_write(vllm_config) -> None:
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not (is_ivcore30() and is_ilu_dsv41_config(vllm_config)):
        return
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.staged_write_opt import (
        bind_staged_write_opt_model,
    )

    bind_staged_write_opt_model(vllm_config)


def _install_sync_gc(vllm_config) -> None:
    global _gc_installed
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if (
        _gc_installed
        or _dp8_getenv("DP8_16K_SYNC_GC") != "hi"
        or not (is_ivcore30() and is_ilu_dsv41_config(vllm_config))
    ):
        return
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime import cq_gc_sync
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    _gc_installed = True
    register_dp_vote_hooks(cq_gc_sync.vote, cq_gc_sync.consume)
    cq_gc_sync.attach(IluWorker)


def _apply() -> None:
    if ilu_envs.VLLM_ILU_V41_STAGED_WRITE_OPT:
        register_worker_init_hook(_bind_staged_write)
    if _dp8_getenv("DP8_16K_SYNC_GC") == "hi":
        register_worker_init_hook(_install_sync_gc)
    if int(_dp8_getenv("DP8_RAGGED_TILE_MB", "0")) > 0:
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime import (
            tiled_ragged,
        )

        register_ragged_extension(tiled_ragged)
