# SPDX-License-Identifier: Apache-2.0
"""Select batched offload key creation for TG300 V4.1 DP8/EP8 producers.

Corresponds to:
  - vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
  - vllm/v1/kv_offload/cpu/manager.py
Target: EngineCore.preprocess_add_request through the shared request setup,
    and the offload scheduler key creation installed on the first request.
Baseline: vLLM 0.31.0 at db9527a468
Why: Long prompts create offload keys and token positions one at a time.
How: Register a first-request setup that installs batched key creation for
    matching TG300 V4.1 DP8/EP8 Offload producers.
Scope: Opt-in through VLLM_ILU_V41_OFFLOAD_BULK_KEYS, limited to the producer
    configuration checked by is_tg300_dp8_offload_producer.
Remove: When upstream offload scheduling creates keys in batches.
"""

from vllm_iluvatar import envs

from ...engine.patch_request_setup import register_request_setup


def configure(engine):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy import (
        is_tg300_dp8_offload_producer,
    )

    if is_tg300_dp8_offload_producer(engine.vllm_config):
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.runtime.offload_bulk_keys import (
            install_bulk_keys,
        )

        connector = getattr(engine.scheduler, "connector", None)
        install_bulk_keys(getattr(connector, "connector_scheduler", None))


def register():
    if envs.VLLM_ILU_V41_OFFLOAD_BULK_KEYS:
        register_request_setup(__name__, configure)
