# SPDX-License-Identifier: Apache-2.0
"""Resolve Step5 PD once from the engine's ordinary deployment configuration."""

from typing import TYPE_CHECKING

from .policy import (
    ATTENTION_BLOCK,
    DRAFT_MODULES,
    EXTRA_RETAINED,
    PRODUCER_RETAINED,
    WINDOW,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_SCHEDULERS = {
    "kv_producer": "vllm_iluvatar.models.step5.ilu_pd.scheduler.IluStep5ProducerScheduler",
    "kv_consumer": "vllm_iluvatar.models.step5.ilu_pd.scheduler.IluStep5ConsumerScheduler",
}


def _step5_text_config(config: "VllmConfig"):
    model = getattr(config, "model_config", None)
    if model is None:
        return None
    hf = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
    hf = getattr(hf, "text_config", hf)
    return hf if getattr(hf, "model_type", "") in ("step5", "step5_vl") else None


def is_step5_pd(config: "VllmConfig") -> bool:
    transfer = getattr(config, "kv_transfer_config", None)
    return (
        transfer is not None
        and getattr(transfer, "kv_connector", None) == "OptNixlConnector"
        and _step5_text_config(config) is not None
    )


def initialize_config(config: "VllmConfig") -> None:
    hf = _step5_text_config(config)
    transfer = getattr(config, "kv_transfer_config", None)
    if (
        hf is not None
        and transfer is not None
        and transfer.kv_connector == "MultiConnector"
    ):
        from vllm_iluvatar.distributed.kv_transfer import (
            iter_configured_kv_connectors,
        )

        if any(
            name == "OptNixlConnector"
            for name, _, _ in iter_configured_kv_connectors(transfer)
        ):
            raise ValueError("Step5 PD requires a direct NIXL connector")
    if not is_step5_pd(config):
        return
    from vllm.logger import init_logger

    from vllm_iluvatar.ilu_patch.general_patches import patch_kv_cache_policy

    patch_kv_cache_policy.register()
    scheduler = config.scheduler_config
    speculative = config.speculative_config
    parallel = config.parallel_config
    if transfer.kv_role not in _SCHEDULERS:
        raise ValueError("Step5 PD requires a dedicated producer or consumer")
    if hf.sliding_window != WINDOW or hf.num_nextn_predict_layers != DRAFT_MODULES:
        raise ValueError("Step5 PD requires three 512-token SWA draft modules")
    if scheduler.async_scheduling:
        raise ValueError(
            "Step5 PD requires --no-async-scheduling for prefix publication"
        )
    if scheduler.disable_hybrid_kv_cache_manager:
        raise ValueError("Step5 PD requires the hybrid KV cache manager")
    if not config.cache_config.enable_prefix_caching:
        raise ValueError("Step5 PD requires --enable-prefix-caching")
    if config.cache_config.block_size != ATTENTION_BLOCK:
        raise ValueError("Step5 PD requires --block-size 16")
    if config.cache_config.cache_dtype != "fp8":
        raise ValueError("Step5 PD requires --kv-cache-dtype fp8")
    if parallel.decode_context_parallel_size != 1 or (
        parallel.prefill_context_parallel_size != 1
    ):
        raise ValueError("Step5 PD does not support context parallelism")
    if transfer.kv_buffer_device != "cuda":
        raise ValueError("Step5 PD requires direct CUDA KV transfer")
    if transfer.kv_role == "kv_consumer":
        if parallel.pipeline_parallel_size != 1:
            raise ValueError("Step5 PD consumer requires PP1")
        if speculative is None or (
            speculative.num_speculative_tokens != DRAFT_MODULES
            or speculative.method not in ("mtp", "step5_mtp")
        ):
            raise ValueError("Step5 PD consumer requires native MTP3")
        if not config.use_v2_model_runner:
            raise ValueError(
                "Step5 PD consumer requires Model Runner V2 for draft KV replay. "
                "Set VLLM_USE_V2_MODEL_RUNNER=1."
            )
    elif speculative is not None:
        raise ValueError("Step5 PD producer must not run speculative decoding")
    selected = _SCHEDULERS[transfer.kv_role]
    if scheduler.scheduler_cls not in (None, selected):
        raise ValueError("Step5 PD cannot compose with a different custom scheduler")
    scheduler.scheduler_cls = selected
    init_logger(__name__).info(
        "Step5 PD: role=%s, page=24KiB, alignment=768, retained_swa=%s",
        transfer.kv_role,
        PRODUCER_RETAINED if transfer.kv_role == "kv_producer" else EXTRA_RETAINED,
    )
