# SPDX-License-Identifier: Apache-2.0
"""Connect the per-engine hash memo for opt-in TG300 DP8/EP8 Offload producers.

Target: EngineCore.preprocess_add_request and its instance reset_prefix_cache
on vLLM 0.31. Contextual requests and new suffixes use the stock block hasher.
"""

from functools import wraps
from inspect import getclosurevars, isfunction

from vllm_iluvatar import envs

from ...engine.patch_request_setup import register_request_setup


def configure(engine):
    from vllm.v1.core import kv_cache_utils

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.policy import (
        is_tg300_dp8_offload_producer,
    )
    from vllm_iluvatar.v1.core.prefix_hash_memo import memoize_plain_prefix

    compute = engine.request_block_hasher
    if (
        not isfunction(compute)
        or not is_tg300_dp8_offload_producer(engine.vllm_config)
        or compute.__module__ != kv_cache_utils.__name__
        or compute.__qualname__
        != "get_request_block_hasher.<locals>.request_block_hasher"
    ):
        return
    block_size = getclosurevars(compute).nonlocals.get("hash_block_size")
    if type(block_size) is not int or block_size <= 0:
        return
    memo = memoize_plain_prefix(block_size, compute)
    reset = engine.reset_prefix_cache

    @wraps(reset)
    def reset_prefix_cache(*args, **kwargs):
        cleared = reset(*args, **kwargs)
        if cleared:
            memo.clear()
        return cleared

    engine.request_block_hasher = memo
    engine.reset_prefix_cache = reset_prefix_cache


def register():
    if envs.VLLM_ILU_V41_PREFIX_HASH_MEMO:
        register_request_setup(__name__, configure)
