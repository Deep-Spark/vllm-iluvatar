# SPDX-License-Identifier: Apache-2.0
"""Select batched offload key creation for TG300 V4.1 DP8/EP8 producers."""

from vllm_iluvatar import envs

from ...engine.patch_request_setup import register_request_setup


def configure(engine):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy import (
        is_tg300_dp8_offload_producer,
    )

    if is_tg300_dp8_offload_producer(engine.vllm_config):
        from vllm_iluvatar.distributed.kv_transfer.offload_bulk_keys import (
            install_bulk_keys,
        )

        connector = getattr(engine.scheduler, "connector", None)
        install_bulk_keys(getattr(connector, "connector_scheduler", None))


def register():
    if envs.VLLM_ILU_V41_OFFLOAD_BULK_KEYS:
        register_request_setup(__name__, configure)
