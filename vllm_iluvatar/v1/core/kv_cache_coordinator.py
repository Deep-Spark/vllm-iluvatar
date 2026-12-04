# SPDX-License-Identifier: Apache-2.0
"""GLM MTP publication and ownership of dense attention pages on resume."""

from functools import wraps

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager


def contiguous_draft_kv(request, frontier):
    gap = getattr(request, "_ilu_draft_kv_gap", None)
    if gap is not None and gap[0] == request.num_preemptions:
        return min(frontier, gap[1])
    return frontier


def dense_stream_groups(coordinator, hash_block_size):
    """Only dense, whole-hash pages can be detached without group-specific state."""
    groups = coordinator.single_type_managers
    if coordinator.num_reprefillable_tokens or not all(
        type(group) is FullAttentionManager and group.block_size == hash_block_size
        for group in groups
    ):
        return ()
    return groups


def make_cache_blocks(coordinator, hash_block_size, dense_groups):
    original = coordinator.cache_blocks
    # num_cached_block is the allocator's own frontier. Preemption, reacquisition
    # and tail detachment update it, so no per-request shadow state is needed.
    one_group = dense_groups[0] if len(dense_groups) == 1 else None

    @wraps(original)
    def cache_blocks(request, num_computed_tokens):
        ready = min(
            num_computed_tokens,
            request.num_computed_tokens - request.num_in_flight_tokens,
            len(request.block_hashes) * hash_block_size,
        )
        if ready < hash_block_size:
            return
        next_page = hash_block_size
        if one_group is not None:
            next_page *= 1 + one_group.num_cached_block.get(request.request_id, 0)
        elif dense_groups:
            next_page *= 1 + min(
                group.num_cached_block.get(request.request_id, 0)
                for group in dense_groups
            )
        if ready < next_page:
            return
        # Most decode steps cannot publish a page. Check the worker's write
        # boundary only when there is a new page to publish.
        ready = contiguous_draft_kv(request, ready)
        # Keep native partial-hash and hybrid checkpoint semantics for other layouts.
        if ready >= next_page:
            return original(request, ready)

    return cache_blocks


def retain_stream_pages(groups, request_id, frontier, page_size):
    """Detach the writable suffix. The caller has checked the worker free fence."""
    if not frontier or not groups:
        return 0
    tables = [group.req_to_blocks.get(request_id) for group in groups]
    last_page, offset = divmod(frontier, page_size)
    keep = last_page + bool(offset)
    if any(table is None or len(table) < keep for table in tables):
        return 0
    if offset and any(
        table[last_page].ref_cnt != 1 or table[last_page].block_hash is not None
        for table in tables
    ):
        # A future append inside this page must never modify a peer's KV.
        keep = last_page
        frontier -= offset
    if not keep:
        return 0

    for group, table in zip(groups, tables):
        if len(table) > keep:
            suffix = table[keep:]
            del table[keep:]
            group.block_pool.free_blocks(reversed(suffix))
        if group.num_cached_block.get(request_id, 0) > keep:
            group.num_cached_block[request_id] = keep
    return frontier
