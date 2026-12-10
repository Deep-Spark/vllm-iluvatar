# SPDX-License-Identifier: Apache-2.0
"""Iluvatar DeepSeek-V4.1-Flash model package (raw FP8 + MXFP4 experts)."""


def use_perf_150_model() -> bool:
    from vllm_iluvatar.envs import dsv41_perf_150_enabled

    if not dsv41_perf_150_enabled():
        return False
    from vllm_iluvatar.ilu_util.arch import is_ivcore11

    return is_ivcore11()
