# SPDX-License-Identifier: Apache-2.0
"""Scoped env var allowlist owned by ``models/deepseek_v41/perf/ivcore11/bs2``.

Parsed statically by ``vllm_iluvatar.envs.load_model_scoped_env_vars()`` before
``IluPlatform.validate_environ()`` runs, without importing ``perf`` or ``torch``.
"""

SCOPED_ENV_VARS: tuple[str, ...] = (
    "VLLM_ILU_V41_IXMM_LL_DECODE_DSPARK",
    "VLLM_ILU_DSV41_IVCORE11_BS2",
    "VLLM_ILU_DSV41_IVCORE11_DIRECT_WOB_POST",
    "VLLM_ILU_DSV41_IVCORE11_SMEM_TOPP",
    "VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN",
    "VLLM_ILU_DSV41_ROUTER_CORE_MIN_K",
    "VLLM_ILU_DSV41_ROUTER_CORE_THRESH",
    "VLLM_ILU_DSV41_ROUTER_CORE_LO",
    "VLLM_ILU_DSV41_ROUTER_CORE_HI",
    "VLLM_ILU_DSV41_ROUTER_DEEP_MIN_K",
    "VLLM_ILU_DSV41_ROUTER_DEEP_THRESH",
    "VLLM_ILU_DSV41_ROUTER_DEEP_LO",
    "VLLM_ILU_DSV41_ROUTER_DEEP_HI",
    "VLLM_ILU_DSV41_ROUTER_MID_MIN_K",
    "VLLM_ILU_DSV41_ROUTER_MID_THRESH",
    "VLLM_ILU_DSV41_ROUTER_MID_LO",
    "VLLM_ILU_DSV41_ROUTER_MID_HI",
)
