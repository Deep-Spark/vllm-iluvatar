# SPDX-License-Identifier: Apache-2.0
"""Fast batch full-prefix lookup for FullAttentionManager when DP8_KV_PREFIX_SCAN=1.

Corresponds to: vllm/v1/core/single_type_kv_cache_manager.py
Target: FullAttentionManager.find_longest_cache_hit
Baseline: vLLM 0.31.0 at db9527a468
Why: Long prefix-cached prompts repeat block-hash lookups one block at a time.
How: Scan complete prefixes in batches while preserving the upstream hit
    length, alignment, and computed-block results. Unsupported layouts use the
    original lookup.
Scope: FullAttentionManager prefix lookup when DP8_KV_PREFIX_SCAN=1.
Remove: When upstream prefix lookup batches full-prefix block checks.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Sequence


def dp8_getenv(name: str, default=None):
    from vllm_iluvatar import envs as ilu_envs
    from vllm_iluvatar.ilu_util import arch

    if not (arch.is_ivcore30() and bool(ilu_envs.VLLM_ILU_DSV41_PERF)):
        return default
    return os.environ.get(name, default)


def _cq_read_full_prefix(hashes, limit, groups, block_pool, computed) -> bool:
    from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
    from vllm.v1.core.kv_cache_utils import BlockHashListWithBlockSize

    if type(hashes) is list:
        raw, stride = hashes, 1
    elif (
        type(hashes) is BlockHashListWithBlockSize and type(hashes.block_hashes) is list
    ):
        raw, stride = hashes.block_hashes, hashes.scale_factor
    else:
        return False
    if (
        type(block_pool) is not BlockPool
        or "get_cached_block" in vars(block_pool)
        or type(block_pool.cached_block_hash_to_block) is not BlockHashToBlockMap
        or "get_one_block" in vars(block_pool.cached_block_hash_to_block)
        or not groups
        or limit < 0
    ):
        return False
    total = min(limit, len(raw) // stride)
    if total <= 0:
        return True
    if total < 8:
        return False
    first = block_pool.get_cached_block(raw[stride - 1], groups)
    if not first:
        return True
    for output, block in zip(computed, first):
        output.append(block)
    get_block = block_pool.cached_block_hash_to_block.get_one_block
    suffixes = [group.to_bytes(4, "big", signed=False) for group in groups]
    if len(groups) == 1:
        append = computed[0].append
        suffix = suffixes[0]
        for digest in itertools.islice(raw, 2 * stride - 1, total * stride, stride):
            block = get_block(digest + suffix)
            if not block:
                break
            append(block)
        return True
    for start in range(1, total, 32):
        end = min(start + 32, total)
        batch = raw[(start + 1) * stride - 1 : end * stride : stride]
        valid = len(batch)
        for suffix, output in zip(suffixes, computed):
            append = output.append
            for i in range(valid):
                block = get_block(batch[i] + suffix)
                if not block:
                    valid = i
                    break
                append(block)
        if valid < len(batch):
            for output in computed:
                del output[start + valid :]
            break
    return True


def register() -> None:
    if dp8_getenv("DP8_KV_PREFIX_SCAN") != "1":
        return
    from vllm_iluvatar.ilu_patch import general_patch as p

    p.register_once(__name__, _apply, detail="batch full-prefix lookup")


def _apply() -> None:
    from vllm.utils.math_utils import cdiv
    from vllm.v1.core import single_type_kv_cache_manager as mod
    from vllm.v1.core.kv_cache_utils import BlockHashListWithBlockSize

    cls = mod.FullAttentionManager
    orig_fn = cls.find_longest_cache_hit.__func__

    @classmethod
    def _patched_find_longest_cache_hit(
        klass,
        block_hashes,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool,
        kv_cache_spec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ):
        block_size = kv_cache_spec.block_size
        if dcp_world_size > 1:
            block_size *= dcp_world_size
        resolved = mod.resolve_block_hashes(
            block_hashes,
            block_pool.hash_block_size,
            block_size,
            supports_fine_grained_hash_lookup=klass.supports_fine_grained_hash_lookup,
            alignment_tokens=alignment_tokens,
        )
        fine_grained = (
            alignment_tokens < block_size and block_size % alignment_tokens == 0
        )
        if fine_grained:
            assert isinstance(resolved, Sequence)
            full_block_hashes = BlockHashListWithBlockSize(
                resolved, alignment_tokens, block_size
            )
        else:
            full_block_hashes = resolved

        computed_blocks = tuple([] for _ in range(len(kv_cache_group_ids)))
        if not _cq_read_full_prefix(
            full_block_hashes,
            max_length // block_size,
            kv_cache_group_ids,
            block_pool,
            computed_blocks,
        ):
            return orig_fn(
                klass,
                block_hashes,
                max_length,
                kv_cache_group_ids,
                block_pool,
                kv_cache_spec,
                drop_eagle_block,
                alignment_tokens,
                dcp_world_size=dcp_world_size,
                pcp_world_size=pcp_world_size,
            )

        hit_length = len(computed_blocks[0]) * block_size
        if fine_grained:
            assert isinstance(resolved, Sequence)
            scale_factor = block_size // alignment_tokens
            first_partial_idx = len(computed_blocks[0]) * scale_factor
            max_partial_idx = min(
                first_partial_idx + scale_factor - 1,
                max_length // alignment_tokens,
                len(resolved),
            )
            for fine_idx in range(max_partial_idx - 1, first_partial_idx - 1, -1):
                cached_tail = block_pool.get_cached_block(
                    resolved[fine_idx], kv_cache_group_ids
                )
                if not cached_tail:
                    continue
                for computed, cached in zip(computed_blocks, cached_tail):
                    computed.append(cached)
                hit_length = (fine_idx + 1) * alignment_tokens
                break

        if drop_eagle_block and hit_length > 0:
            hit_length -= min(alignment_tokens, block_size)
        hit_length -= hit_length % alignment_tokens
        num_blocks = cdiv(hit_length, block_size)
        for computed in computed_blocks:
            del computed[num_blocks:]
        return computed_blocks, hit_length

    cls.find_longest_cache_hit = _patched_find_longest_cache_hit
