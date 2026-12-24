# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 OOT architecture registration.

Quant implementations stay in ``w4a8/`` and ``mxfp8/``. This
module is the package-level ``register_model()`` hook so
``vllm_iluvatar.models.minimax_m3`` can be listed in ``_OOT_MODEL_PACKAGES``
like the other OOT models.
"""

import torch

_MINIMAX_M3_MODEL_TYPES = ("minimax_m3_vl", "minimax_m3", "minimax_m3_text")


def is_minimax_m3_model_config(model_config) -> bool:
    """Return True when ``model_config`` describes a MiniMax-M3 model."""
    hf_cfg = getattr(model_config, "hf_config", None)
    text_cfg = getattr(model_config, "hf_text_config", None)
    for cfg in (hf_cfg, text_cfg):
        if getattr(cfg, "model_type", None) in _MINIMAX_M3_MODEL_TYPES:
            return True
    architectures = (
        *(getattr(model_config, "architectures", None) or ()),
        *(getattr(hf_cfg, "architectures", None) or ()),
        *(getattr(text_cfg, "architectures", None) or ()),
    )
    return any("MiniMaxM3" in str(arch) for arch in architectures)


def maybe_enable_ixmm_ll_decode(moe, vllm_config, prefix, config) -> None:
    """Attach IXMM LL decode capacities to an M3 target-backbone MoE layer."""
    if vllm_config is None:
        return
    from vllm_iluvatar import envs as ilu_envs

    if not ilu_envs.VLLM_ILU_MINIMAX_M3_IXMM_LL_DECODE:
        return
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_fused_moe_ep import (
        _DECODE_EP_BACKEND,
        decode_graph_token_capacities,
    )
    from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
        enable_ixmm_ll_decode,
        is_target_backbone_moe_layer,
    )

    routed_experts = getattr(getattr(moe, "experts", None), "routed_experts", None)
    if routed_experts is None:
        return
    moe_cfg = moe.experts.moe_config
    parallel = vllm_config.parallel_config
    all2all_backend = moe_cfg.moe_parallel_config.all2all_backend
    if not (
        parallel.data_parallel_size > 1
        and moe._should_use_forward_dp_ep()
        and ilu_envs.VLLM_ILU_DISABLE_DEEPEP
        and (_DECODE_EP_BACKEND or all2all_backend) == "deepep_low_latency"
        and parallel.enable_expert_parallel
        and moe_cfg.ep_size in (2, 4, 8, 16)
        and moe_cfg.pcp_size == 1
        and parallel.expert_placement_strategy == "linear"
        and not parallel.use_ubatching
        and not parallel.enable_eplb
        and is_target_backbone_moe_layer(prefix, config)
        and moe.shared_experts is not None
        and moe_cfg.in_dtype == torch.bfloat16
    ):
        return
    enable_ixmm_ll_decode(
        routed_experts,
        decode_graph_token_capacities(vllm_config, moe.tp_size),
    )


def register_model() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "IluMiniMaxM3SparseForCausalLM",
        "vllm_iluvatar.models.minimax_m3.w4a8.model:IluMiniMaxM3SparseForCausalLM",
    )
    ModelRegistry.register_model(
        "IluMiniMaxM3SparseForConditionalGeneration",
        "vllm_iluvatar.models.minimax_m3.w4a8.model:"
        "IluMiniMaxM3SparseForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "MiniMaxM3SparseForCausalLM",
        "vllm_iluvatar.models.minimax_m3.mxfp8.model:MiniMaxM3SparseForCausalLM",
    )
    ModelRegistry.register_model(
        "MiniMaxM3SparseForConditionalGeneration",
        "vllm_iluvatar.models.minimax_m3.mxfp8.model:"
        "MiniMaxM3SparseForConditionalGeneration",
    )
