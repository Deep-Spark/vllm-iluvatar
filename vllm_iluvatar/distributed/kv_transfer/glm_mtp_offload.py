# SPDX-License-Identifier: Apache-2.0
"""Bound native CPU offload by GLM successor keys and V1 draft writes.

SWAPP/vllm 341bf7d4 builds connector metadata before the worker runs. V2
enqueues native stores after drafting. Legacy V1 can skip the draft forward.
"""

from copy import copy
from functools import wraps

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

from vllm_iluvatar.v1.core.kv_cache_coordinator import contiguous_draft_kv


class _LookupRequest:
    """Expose the length covered by successor keys to the native lookup."""

    def __init__(self, request, num_tokens):
        self.request = request
        self.num_tokens = num_tokens
        self.num_prompt_tokens = min(request.num_prompt_tokens, num_tokens)

    def __getattr__(self, name):
        return getattr(self.request, name)


def install_offload_fence(
    connector, hash_block_size, *, require_draft_confirmation=True
):
    if isinstance(connector, MultiConnector):
        return [
            reset
            for child in connector.sub_connectors
            for reset in install_offload_fence(
                child,
                hash_block_size,
                require_draft_confirmation=require_draft_confirmation,
            )
        ]
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.connector import (
        IluMooncakeStoreConnector,
    )

    if isinstance(connector, IluMooncakeStoreConnector):
        mooncake = connector.connector_scheduler
        if mooncake is None:
            return []
        return [mooncake.release_streaming_turn]
    if not isinstance(connector, OffloadingConnector):
        return []
    offload = connector.connector_scheduler
    limit = offload._calc_num_offloadable_tokens
    partial = offload._build_partial_tail_store_jobs
    lookup = offload._lookup

    @wraps(lookup)
    def lookup_keyed(state, max_num_new_tokens=None):
        req = state.req
        num_keys = len(req.block_hashes)
        if req.num_tokens // hash_block_size <= num_keys:
            return lookup(state, max_num_new_tokens)
        # An exactly aligned prompt lacks a successor for its last full page.
        # Native lookup asserts every complete chunk of the supplied length
        # has a key. Retain all earlier hits, including its Eagle/SWA rules.
        keyed = num_keys * hash_block_size
        if keyed <= state.num_locally_computed_tokens:
            state.partial_tail_boundary = None
            return 0
        view = copy(state)
        view.req = _LookupRequest(req, keyed + hash_block_size - 1)
        # Native lookup bounds each group by its keys and applies its own
        # EAGLE/SWA rules and client cap. Partial-tail lookup uses prompt length.
        hit = lookup(view, max_num_new_tokens)
        state.partial_tail_boundary = view.partial_tail_boundary
        return hit

    def store_frontier(req):
        keyed = len(req.block_hashes) * hash_block_size
        if not require_draft_confirmation:
            return keyed
        pending = max(req.num_in_flight_tokens, req.num_output_placeholders)
        completed = max(0, req.num_computed_tokens - pending)
        return min(keyed, contiguous_draft_kv(req, completed))

    @wraps(limit)
    def store_limit(state, target_end):
        return limit(state, min(target_end, store_frontier(state.req)))

    @wraps(partial)
    def partial_jobs(step):
        block_state = step.kv_connector_block_state
        handoffs = block_state.boundary_state_offloads if block_state else None
        if not handoffs:
            return partial(step)
        # The native partial-tail path bypasses _calc_num_offloadable_tokens.
        # Filter a local view; other connectors still own their native handoffs.
        safe = {}
        for req_id, entries in handoffs.items():
            state = offload._req_status.get(req_id)
            if state is not None:
                end = store_frontier(state.req)
                valid = [entry for entry in entries if entry[2] <= end]
                if valid:
                    safe[req_id] = valid
        if not safe:
            return {}
        view = copy(step)
        view.kv_connector_block_state = copy(block_state)
        view.kv_connector_block_state.boundary_state_offloads = safe
        return partial(view)

    # [ILU override] OffloadingConnectorScheduler._lookup — query only successor-keyed pages.
    offload._lookup = lookup_keyed
    # [ILU override] OffloadingConnectorScheduler — gate before allocating a store job.
    # Normal V2 stores already use native storable_chunks, which checks the
    # actual keys. COW handoffs form their keys directly on both runners.
    if require_draft_confirmation:
        offload._calc_num_offloadable_tokens = store_limit
    if offload.config.supports_partial_tail or offload._cow_source_groups:
        offload._build_partial_tail_store_jobs = partial_jobs

    def release_turn(req_id, valid):
        state = offload._req_status.get(req_id)
        if state is None:
            return
        # A streaming readmission returns its physical pages without ending
        # the request. Fence its pending stores just as native preemption does,
        # before any worker can reuse the source pages for the next batch.
        offload._current_batch_jobs_to_flush.update(state.transfer_jobs)
        for group, stored in zip(offload.config.kv_group_configs, state.group_states):
            # The native offload index normally only appends. A turn can
            # replace the right neighbour of the last previously keyed page.
            keep = valid // group.tokens_per_chunk
            del stored.offload_keys[keep:]
            stored.next_stored_chunk_idx = min(stored.next_stored_chunk_idx, keep)

    return [release_turn]
