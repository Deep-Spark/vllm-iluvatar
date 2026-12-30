# SPDX-License-Identifier: Apache-2.0
"""Scope the archived replay settings to full-depth DP8 Offload producers."""

from vllm_iluvatar import envs as ilu_envs


def offload_replay_enabled(config) -> bool:
    if not (
        ilu_envs.VLLM_ILU_V41_DECODER_REPLAY
        and ilu_envs.VLLM_ILU_PD_PREFILL_FULL_DEPTH
        and getattr(config, "use_v2_model_runner", False)
        and getattr(config.cache_config, "swa_bounded_replay", False)
    ):
        return False
    from .perf.ivcore30.policy import is_tg300_dp8_offload_producer

    return is_tg300_dp8_offload_producer(config)


def compact_replay_moe_enabled(config) -> bool:
    if not offload_replay_enabled(config):
        return False
    from .perf.ivcore30.dp8_options import dp8_getenv

    return dp8_getenv("DP8_REPLAY_COMPACT_MOE") == "1"
