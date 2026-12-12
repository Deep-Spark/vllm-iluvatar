# SPDX-License-Identifier: Apache-2.0
"""VllmConfig wiring for PERF only, vLLM 0.31 (341bf7d4).

Platform worker selection has completed at this point. Model construction
would be too late both for worker spawning and for text-only MM validation.
Remove the text guard when upstream honors language_model_only for consumers.
"""

from functools import wraps

from vllm_iluvatar.ilu_patch.general_patch import register_once

from .prefill import eager_requested
from .text_consumer import make_resolve_mm_embedding_inputs


def select_worker(config):
    parallel = getattr(config, "parallel_config", None)
    default = "vllm_iluvatar.v1.worker.gpu_worker.IluWorker"
    if getattr(parallel, "worker_cls", None) == default and eager_requested(config):
        parallel.worker_cls = __package__ + ".producer.worker.ProducerWorker"


def _apply():
    from vllm.config import VllmConfig

    resolve = make_resolve_mm_embedding_inputs(VllmConfig._resolve_mm_embedding_inputs)

    @wraps(resolve)
    def configure(config):
        select_worker(config)
        return resolve(config)

    VllmConfig._resolve_mm_embedding_inputs = configure


def register_config():
    register_once(__name__, _apply, detail="V4.1 Push-PD worker and text-only config")
