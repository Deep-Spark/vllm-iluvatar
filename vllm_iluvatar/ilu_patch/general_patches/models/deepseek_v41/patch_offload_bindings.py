# SPDX-License-Identifier: Apache-2.0
"""Verify DSV4.1 offload bindings in the processes that consume them.

Target: EngineCore._initialize_kv_caches and WorkerWrapperBase.init_device.
Baseline: vLLM 0.31.0 (341bf7d4d1). Both run after load_general_plugins.
The engine validates the target and both processes verify offload and planner bindings.
The config builder checks rank geometry when consuming the finished plan.
Remove with the DSV4.1 PP CPU offload adapters.
"""

from functools import wraps

from vllm_iluvatar import envs
from vllm_iluvatar.ilu_patch import general_patch as p
from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config


def register() -> None:
    if not envs.VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED:
        return
    p.register_once(__name__, _apply, detail="DSV4.1 offload startup checks")


def _check(vllm_config, *, engine=False) -> None:
    if envs.VLLM_ILU_PP_CPU_OFFLOAD_REQUIRED and is_ilu_dsv41_config(vllm_config):
        if engine:
            from vllm_iluvatar.models.deepseek_v41.offloading import (
                validate_offload_target,
            )

            validate_offload_target(vllm_config)
        from .patch_pp_cpu_offloading import attest_required_bindings

        attest_required_bindings()


def _apply() -> None:
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    initialize = EngineCore._initialize_kv_caches
    init_device = WorkerWrapperBase.init_device

    @wraps(initialize)
    def checked_initialize(self, vllm_config):
        _check(vllm_config, engine=True)
        return initialize(self, vllm_config)

    @wraps(init_device)
    def checked_init_device(self):
        _check(self.vllm_config)
        return init_device(self)

    EngineCore._initialize_kv_caches = checked_initialize
    WorkerWrapperBase.init_device = checked_init_device
