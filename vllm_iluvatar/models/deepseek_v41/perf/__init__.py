"""Explicitly selected CQ implementation for the V4.1 Flash text model."""

from __future__ import annotations

from typing import Any, Literal

from vllm import envs

from vllm_iluvatar import envs as ilu_envs


def is_tg300_push_pd_role(
    vllm_config: Any | None,
    *,
    role: Literal["producer", "consumer"],
) -> bool:
    """Return True iff ``vllm_config`` is a TG300 DeepSeek-V4.1 Push-PD worker.

    Uses :func:`iter_configured_kv_connectors` to inspect nested
    ``MultiConnector`` trees so unrelated connectors (for example pure
    ``IluMooncakeStoreConnector`` or ``OptNixlConnector``) are rejected.
    """
    if vllm_config is None or role not in ("producer", "consumer"):
        return False
    from vllm_iluvatar.distributed.kv_transfer import iter_configured_kv_connectors
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_model_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not is_ivcore30():
        return False
    if not is_ilu_dsv41_model_config(getattr(vllm_config, "model_config", None)):
        return False
    kv = getattr(vllm_config, "kv_transfer_config", None)
    if kv is None:
        return False
    is_prod = bool(getattr(kv, "is_kv_producer", False))
    is_cons = bool(getattr(kv, "is_kv_consumer", False))
    if role == "producer":
        if not (is_prod and not is_cons):
            return False
        expected_role = "kv_producer"
    else:
        if not (is_cons and not is_prod):
            return False
        expected_role = "kv_consumer"
    for conn_name, _extra, eff_role in iter_configured_kv_connectors(kv):
        if conn_name == "IluNixlPushConnector" and (
            eff_role is None or eff_role == expected_role
        ):
            return True
    return False


def cq_pd_consumer_dspark_flex_k_eligible(vllm_config: Any | None) -> bool:
    """Allow DSpark k in (4, 5) on TG300 Push-PD ``kv_consumer`` unless opted out."""
    if vllm_config is None or not bool(ilu_envs.VLLM_ILU_DSV41_PD_DSPARK_FLEX_K):
        return False
    return is_tg300_push_pd_role(vllm_config, role="consumer")


def cq_decoder_layer(vllm_config):
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    if not is_ivcore30():
        raise ValueError("VLLM_ILU_DSV41_PERF=1 requires an ivcore30 GPU")
    model = vllm_config.model_config
    if model.supports_multimodal_inputs:
        raise ValueError(
            "V4.1 CQ performance mode requires text inputs; use --language-model-only"
        )
    config = model.hf_text_config
    if (
        config.num_hidden_layers,
        config.hidden_size,
        config.hc_mult,
        config.hc_sinkhorn_iters,
        config.hc_eps,
    ) != (40, 5120, 4, 20, 1e-6):
        raise ValueError(
            "V4.1 CQ performance mode requires the 40-layer Flash checkpoint"
        )
    parallel = vllm_config.parallel_config
    if (
        parallel.tensor_parallel_size,
        parallel.pipeline_parallel_size,
        parallel.data_parallel_size,
        parallel.enable_expert_parallel,
    ) not in ((1, 1, 8, True), (1, 1, 16, True)):
        raise ValueError(
            "V4.1 CQ performance mode requires TP1, PP1, DP8 or DP16, and expert parallelism"
        )
    if (
        parallel.all2all_backend not in ("allgather_reducescatter", "ag-rs", "ag_rs")
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.enable_elastic_ep
        or parallel.enable_eplb
        or parallel.expert_placement_strategy != "linear"
        or envs.VLLM_ILU_DECODE_EP_BACKEND is not None
    ):
        raise ValueError(
            "V4.1 CQ requires fixed linear expert placement and AllGather/ReduceScatter"
        )
    spec = vllm_config.speculative_config
    flex_k = cq_pd_consumer_dspark_flex_k_eligible(vllm_config)
    allowed_k = (4, 5) if flex_k else (5,)
    if (
        spec is None
        or spec.method != "dspark"
        or spec.num_speculative_tokens not in allowed_k
    ):
        if flex_k:
            raise ValueError(
                "V4.1 CQ performance mode requires four- or five-token DSpark "
                "for TG300 Push-PD kv_consumer"
            )
        raise ValueError("V4.1 CQ performance mode requires five-token DSpark")
    if vllm_config.cache_config.cache_dtype != "fp8_e4m3":
        raise ValueError("V4.1 CQ performance mode requires FP8 E4M3 KV cache")
    try:
        from .layer import CQDecoderLayer
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        raise RuntimeError(
            "V4.1 CQ performance mode requires a loadable dsv41-kernels installation"
        ) from exc
    return CQDecoderLayer


def cq_online_eplb_eligible(vllm_config) -> bool:
    """Return True iff vllm_config matches the supported EP16 CQ online EPLB setup."""
    import os

    if (
        vllm_config is None
        or os.environ.get("VLLM_ILU_DSV41_ONLINE_EPLB", "1") == "0"
        or not getattr(envs, "VLLM_ILU_DSV41_PERF", False)
        or getattr(envs, "VLLM_ENABLE_STARTUP_PLAN", False)
    ):
        return False
    from vllm.config.compilation import CUDAGraphMode

    parallel = getattr(vllm_config, "parallel_config", None)
    comp = getattr(vllm_config, "compilation_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    cache_cfg = getattr(vllm_config, "cache_config", None)
    offload_cfg = getattr(vllm_config, "offload_config", None)
    if (
        parallel is None
        or comp is None
        or model_cfg is None
        or not getattr(vllm_config, "use_v2_model_runner", False)
        or getattr(parallel, "data_parallel_size", None) != 16
        or getattr(parallel, "tensor_parallel_size", None) != 1
        or getattr(parallel, "pipeline_parallel_size", None) != 1
        or not getattr(parallel, "enable_expert_parallel", False)
        or getattr(parallel, "enable_elastic_ep", False)
        or getattr(parallel, "enable_eplb", False)
        or getattr(parallel, "use_ubatching", False)
        or getattr(comp, "cudagraph_mode", None) != CUDAGraphMode.FULL_DECODE_ONLY
        or getattr(model_cfg, "enable_sleep_mode", False)
        or getattr(model_cfg, "enable_cumem_allocator", False)
        or getattr(vllm_config, "weight_transfer_config", None) is not None
        or (
            cache_cfg is not None
            and (
                getattr(cache_cfg, "cache_dtype", "fp8_e4m3") != "fp8_e4m3"
                or int(getattr(cache_cfg, "kv_cache_memory_bytes", 0) or 0) > 0
                or getattr(cache_cfg, "num_gpu_blocks_override", None) is not None
                or float(getattr(cache_cfg, "cpu_offload_gb", 0) or 0) > 0
            )
        )
        or (
            offload_cfg is not None
            and (
                int(
                    getattr(
                        getattr(offload_cfg, "prefetch", None), "offload_group_size", 0
                    )
                    or 0
                )
                > 0
                or float(
                    getattr(getattr(offload_cfg, "uva", None), "cpu_offload_gb", 0) or 0
                )
                > 0
            )
        )
    ):
        return False
    hf_cfg = getattr(model_cfg, "hf_text_config", getattr(model_cfg, "hf_config", None))
    return getattr(hf_cfg, "model_type", None) in (
        "deepseek_v41",
        "deepseek_v41_text",
    )


def register_model():
    from vllm import ModelRegistry

    for arch in (
        "DeepseekV41ForCausalLM",
        "IluDeepseekV41ForCausalLM",
        "IluDeepseekV41VLForCausalLM",
    ):
        ModelRegistry.register_model(arch, __name__ + ".target:CQForCausalLM")
    for arch in ("DSparkV41DraftModel", "IluDSparkV41DraftModel"):
        ModelRegistry.register_model(arch, __name__ + ".dspark:CQDraftModel")
