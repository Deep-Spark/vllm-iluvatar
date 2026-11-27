"""Explicitly selected CQ implementation for the V4.1 Flash text model."""

from vllm import envs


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
    if spec is None or (spec.method, spec.num_speculative_tokens) != ("dspark", 5):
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
