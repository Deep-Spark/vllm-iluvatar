# SPDX-License-Identifier: Apache-2.0
"""Per-engine reuse of exact token prefixes for the stock plain-text block hasher."""

import pickle
from copy import copy
from types import SimpleNamespace

from vllm.v1.core import kv_cache_utils
from vllm.v1.request import Request


def memoize_plain_prefix(block_size, compute):
    stride = max(1, 2048 // block_size) * block_size
    max_tokens = 262144 // stride * stride
    cache = SimpleNamespace(entry=(None, (), ()))

    def hash_request(request: Request):
        generation = cache
        if (
            type(request) is not Request
            or request.block_hashes
            or request.mm_features
            or request.lora_request is not None
            or request.cache_salt
            or request.prompt_embeds is not None
            or request.get_skip_reading_prefix_cache()
            or request.num_tokens < stride
            or not max_tokens
        ):
            return compute(request)

        seed = kv_cache_utils.NONE_HASH
        old_seed, previous, hashes = generation.entry
        if seed != old_seed:
            previous, hashes = (), ()
        keys = []
        matched = 0
        for start in range(
            0, min(request.num_tokens // stride * stride, max_tokens), stride
        ):
            key = pickle.dumps(
                request.all_token_ids[start : start + stride], protocol=5
            )
            keys.append(key)
            if len(keys) <= len(previous):
                if key != previous[matched]:
                    break
                matched += 1
            elif not previous:
                break

        # Upstream computes from len(request.block_hashes). A shallow view
        # keeps the request itself untouched even if the stock hasher raises.
        prefix = hashes[: matched * (stride // block_size)]
        if prefix:
            view = copy(request)
            view.block_hashes = list(prefix)
            result = view.block_hashes + compute(view)
        else:
            result = compute(request)
        if seed != kv_cache_utils.NONE_HASH:
            return compute(request)
        generation.entry = (
            seed,
            tuple(keys),
            tuple(result[: len(keys) * (stride // block_size)]),
        )
        return result

    def clear():
        nonlocal cache
        cache = SimpleNamespace(entry=(None, (), ()))

    hash_request.clear = clear
    return hash_request
