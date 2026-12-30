# SPDX-License-Identifier: Apache-2.0
"""GLM-only controls, registered before platform environment validation."""

from vllm_iluvatar import envs
from vllm_iluvatar.ilu_util.arch import is_ivcore30

_SCOPED = (
    "VLLM_ILU_GLM_DSA_PERF",
    "VLLM_ILU_GLM_MTP_W4A8_LM_HEAD",
    "VLLM_ILU_GLM_MTP_W4A8_LM_HEAD_GROUP_SIZE",
    "VLLM_ILU_GLM_DENSE_W4A8_TARGETS",
    "VLLM_ILU_GLM_DENSE_W4A8_GROUP_SIZE",
    "VLLM_ILU_GLM_DENSE_W4A8_PANEL4D",
    "VLLM_ILU_GLM_TARGET_W4A8_LM_HEAD",
    "VLLM_ILU_GLM_TARGET_W4A8_LM_HEAD_GROUP_SIZE",
    "VLLM_ILU_GLM_DSA_HY4_KV_UP_FP8",
    "VLLM_ILU_GLM_DSA_FP8_SHARED_LOGITS_BUF",
    "VLLM_ILU_GLM_TARGET_W8A8_LM_HEAD",
)


def register_scoped_envs() -> None:
    envs.register_scoped_envs(_SCOPED)


_requested = envs._bool_reader("VLLM_ILU_GLM_DSA_PERF")
draft_w4 = envs._bool_reader("VLLM_ILU_GLM_MTP_W4A8_LM_HEAD", "0")
draft_group = envs._int_reader(
    "VLLM_ILU_GLM_MTP_W4A8_LM_HEAD_GROUP_SIZE", 128, minimum=0
)
dense_targets = envs._str_reader("VLLM_ILU_GLM_DENSE_W4A8_TARGETS")
dense_group = envs._int_reader(
    "VLLM_ILU_GLM_DENSE_W4A8_GROUP_SIZE", 128, raise_error=True
)
dense_panel = envs._bool_reader("VLLM_ILU_GLM_DENSE_W4A8_PANEL4D", "1")
target_w4 = envs._bool_reader("VLLM_ILU_GLM_TARGET_W4A8_LM_HEAD", "0")
target_group = envs._int_reader(
    "VLLM_ILU_GLM_TARGET_W4A8_LM_HEAD_GROUP_SIZE", 128, raise_error=True
)
hy4_kv = envs._bool_reader("VLLM_ILU_GLM_DSA_HY4_KV_UP_FP8", "0")
shared_logits = envs._bool_reader("VLLM_ILU_GLM_DSA_FP8_SHARED_LOGITS_BUF", "0")
target_w8 = envs._bool_reader("VLLM_ILU_GLM_TARGET_W8A8_LM_HEAD", "0")


def enabled() -> bool:
    return bool(_requested() and is_ivcore30())
