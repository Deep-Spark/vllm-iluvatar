# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side component for IluMooncakeStoreConnector."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.logger import init_logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash, resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.outputs import KVConnectorOutput

from .config import (
    ConnectorRolePolicy,
    resolve_kv_load_failure_policy,
    resolve_package_identity,
)
from .coordinator import (
    compute_hit_alignment,
    partial_hash_hits_enabled,
    unwrap_kv_cache_spec,
)
from .layout import (
    LoadSpec,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    ReqMeta,
    RequestTracker,
)
from .lookup_rpc import LookupKeyClient

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)

_MAX_TRACKED_REQUEST_REFS = 4096


def _store_request_ref(
    mapping: dict[str, object],
    req_id: str,
    request: Request,
    *,
    max_entries: int | None = None,
) -> list[str]:
    """Store a weakref (or bounded FIFO strong ref fallback) and return pruned ids."""
    limit = _MAX_TRACKED_REQUEST_REFS if max_entries is None else max_entries
    mapping.pop(req_id, None)
    try:
        ref: object = weakref.ref(request)
    except TypeError:
        ref = request
    pruned: list[str] = []
    if len(mapping) >= limit:
        dead = [
            k
            for k, v in mapping.items()
            if isinstance(v, weakref.ReferenceType) and v() is None
        ]
        for k in dead:
            mapping.pop(k, None)
            pruned.append(k)
        while len(mapping) >= limit:
            oldest = next(iter(mapping))
            mapping.pop(oldest, None)
            pruned.append(oldest)
    mapping[req_id] = ref
    return pruned


def _load_request_ref(
    mapping: dict[str, object] | None, req_id: str
) -> tuple[bool, Request | None]:
    """Return ``(had_entry, live_request)``; auto-prunes dead weakrefs."""
    if not isinstance(mapping, dict) or req_id not in mapping:
        return False, None
    entry = mapping[req_id]
    if isinstance(entry, weakref.ReferenceType):
        obj = entry()
        if obj is None:
            mapping.pop(req_id, None)
            return True, None
        return True, obj
    return True, entry


def _new_req_prefill_tokens(request: NewRequestData) -> list[int]:
    if request.prefill_token_ids is not None:
        return request.prefill_token_ids
    assert request.prompt_token_ids is not None
    return request.prompt_token_ids


class IluMooncakeStoreScheduler:
    """Scheduler-side component for cross-Prefill Mooncake DRAM KV offloading."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        policy = ConnectorRolePolicy.from_vllm_config(vllm_config)
        self.vllm_config = vllm_config
        self.kv_role = policy.kv_role
        self.load_async = policy.load_async
        self.lookup_async = policy.lookup_async
        self.enable_lookup = policy.enable_lookup
        self._logical_reader = (
            policy.logical_store_id is not None and self.enable_lookup
        )
        self._reader_allocations: set[str] = set()
        self.consumer_is_to_put = policy.consumer_is_to_put
        self.save_decode_cache = policy.save_decode_cache
        self.can_put = policy.can_put
        self.decode_writer = policy.decode_writer
        self.preoutput_recovery = policy.preoutput_recovery
        self._writeback_cursor: dict[str, int] = {}
        self._writeback_final: list[ReqMeta] = []
        if self.decode_writer:
            extra = vllm_config.kv_transfer_config.kv_connector_extra_config
            self._writeback_jobs = int(extra.get("max_writeback_jobs", 16))
            self._writeback_pages = int(extra.get("max_writeback_pages", 256))
            if min(self._writeback_jobs, self._writeback_pages) < 1:
                raise ValueError("writeback limits must be positive")

        kv_event_config = getattr(vllm_config, "kv_events_config", None)
        self.enable_kv_events = bool(
            kv_event_config and kv_event_config.enable_kv_cache_events
        )

        self.client: LookupKeyClient | None = (
            LookupKeyClient(vllm_config)
            if not self.decode_writer and (self.enable_lookup or self.can_put)
            else None
        )
        self.kv_cache_config = kv_cache_config
        self._store_group_ids = kv_cache_config.prefix_cacheable_group_ids
        self._store_group_id_by_kv_cache_group_id = {
            group_id: store_group_id
            for store_group_id, group_id in enumerate(self._store_group_ids)
        }
        store_groups = kv_cache_config.prefix_cacheable_groups

        self._block_size, self._hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self.enable_partial_hash_hits = partial_hash_hits_enabled(
            store_groups,
            self._hash_block_size,
            getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1),
        )
        self._hit_alignment = compute_hit_alignment(
            store_groups,
            self._hash_block_size,
            self._block_size,
            self.enable_partial_hash_hits,
        )
        self._closed = False

        mamba_groups = {
            group_id: unwrap_kv_cache_spec(group.kv_cache_spec)
            for group_id, group in enumerate(store_groups)
            if isinstance(unwrap_kv_cache_spec(group.kv_cache_spec), MambaSpec)
        }
        assert all(
            spec.mamba_cache_mode == "align" for spec in mamba_groups.values()
        ), "IluMooncakeStoreScheduler requires mamba_cache_mode='align'"
        self._boundary_state_group_ids = frozenset(mamba_groups)

        self._gpu_block_pool: BlockPool | None = None
        self._num_workers = int(vllm_config.parallel_config.world_size)
        self._next_store_job_id = 0
        self._pinned_saves: dict[int, tuple[list[int], int]] = {}
        self._pinned_reporters: dict[int, set[str]] = {}

        self.load_specs: dict[str, LoadSpec] = {}
        self._shared_prefix_boundaries: dict[str, int] = {}
        self._request_trackers: dict[str, RequestTracker] = {}
        self._unfinished_requests: dict[str, tuple[Request, tuple[list[int], ...]]] = {}
        self._unfinished_request_ids: set[str] = set()
        self._finished_partial_tail_metas: dict[str, ReqMeta] = {}
        self._pending_worker_resets: set[str] = set()
        self._pending_async_loads: dict[str, dict[str, object]] = {}
        self._failed_external_hit_reqs: set[str] = set()
        self._failed_external_hit_requests: dict[str, object] = {}
        self._seen_lookup_requests: dict[str, object] = {}

        identity, package_file = resolve_package_identity()
        failure_policy = resolve_kv_load_failure_policy(vllm_config)
        logger.info(
            "IluMooncakeStoreScheduler startup: version=%s path=%s kv_role=%s "
            "load_async=%s lookup_async=%s enable_preoutput_recovery=%s "
            "connector_kv_load_failure_policy=%s num_store_groups=%d",
            identity,
            package_file,
            self.kv_role,
            self.load_async,
            self.lookup_async,
            self.preoutput_recovery,
            failure_policy,
            len(self._store_group_ids),
        )

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_block_pool = gpu_block_pool

    def pending_async_load(self, req_id: str) -> dict[str, object] | None:
        pending = getattr(self, "_pending_async_loads", None)
        if not isinstance(pending, dict):
            return None
        entry = pending.get(req_id)
        return entry if isinstance(entry, dict) else None

    def is_async_load_pending(self, req_id: str) -> bool:
        return self.pending_async_load(req_id) is not None

    def mark_async_load_recovery_pending(self, req_id: str) -> None:
        entry = self.pending_async_load(req_id)
        if entry is not None:
            entry["recovery_pending"] = True

    def clear_store_recovery_state(self, req_id: str) -> None:
        self._pending_async_loads.pop(req_id, None)
        self.load_specs.pop(req_id, None)

    def is_failed_external_hit(
        self, req_id: str, *, request: Request | None = None
    ) -> bool:
        failed = getattr(self, "_failed_external_hit_reqs", None)
        if not isinstance(failed, set) or req_id not in failed:
            return False
        failed_reqs = getattr(self, "_failed_external_hit_requests", None)
        had_entry, failed_req = _load_request_ref(failed_reqs, req_id)
        if had_entry and failed_req is None:
            # The retired Request was already GC'd; prune stale failure marker.
            failed.discard(req_id)
            return False
        if request is None:
            return True
        if had_entry:
            return failed_req is request
        return True

    def _is_prefill_store_request(self, request: Request) -> bool:
        params = getattr(request, "kv_transfer_params", None)
        if not isinstance(params, dict):
            return False
        return bool(params.get("do_remote_decode")) and not bool(
            params.get("do_remote_prefill")
        )

    def suppress_or_short_circuit(
        self, req_id: str, *, request: Request | None = None
    ) -> bool:
        """Skip Store relookup for a request whose external hit just failed."""
        failed = getattr(self, "_failed_external_hit_reqs", None)
        failed_reqs = getattr(self, "_failed_external_hit_requests", None)
        if request is not None and isinstance(failed, set) and req_id in failed:
            had_entry, failed_req = _load_request_ref(failed_reqs, req_id)
            if had_entry and failed_req is not request:
                # A new Request object is reusing req_id before finished_req_ids
                # ran (or the retired Request was GC'd). Drop stale failure and
                # pending state so this first lookup can query the Store.
                failed.discard(req_id)
                if isinstance(failed_reqs, dict):
                    failed_reqs.pop(req_id, None)
                pending = getattr(self, "_pending_async_loads", None)
                if isinstance(pending, dict):
                    pending.pop(req_id, None)
                self.load_specs.pop(req_id, None)
                shared = getattr(self, "_shared_prefix_boundaries", None)
                if isinstance(shared, dict):
                    shared.pop(req_id, None)
                return False
        if not self.is_failed_external_hit(req_id, request=request):
            return False
        self.load_specs.pop(req_id, None)
        shared = getattr(self, "_shared_prefix_boundaries", None)
        if isinstance(shared, dict):
            shared.pop(req_id, None)
        if self.client is not None:
            self.client.discard(req_id)
        return True

    def mark_failed_external_hit(
        self, req_id: str, *, request: Request | None = None
    ) -> None:
        failed = getattr(self, "_failed_external_hit_reqs", None)
        if not isinstance(failed, set):
            failed = set()
            self._failed_external_hit_reqs = failed
        if request is None:
            current = getattr(self, "_unfinished_requests", {}).get(req_id)
            if current is not None:
                request = current[0]
            else:
                tracker = getattr(self, "_request_trackers", {}).get(req_id)
                if tracker is not None:
                    request = getattr(tracker, "failed_logical_request", None)
            if request is None:
                _, request = _load_request_ref(
                    getattr(self, "_seen_lookup_requests", None), req_id
                )
        failed_reqs = getattr(self, "_failed_external_hit_requests", None)
        if not isinstance(failed_reqs, dict):
            failed_reqs = {}
            self._failed_external_hit_requests = failed_reqs
        if request is not None:
            for evicted in _store_request_ref(failed_reqs, req_id, request):
                failed.discard(evicted)
        else:
            failed_reqs.pop(req_id, None)
        if len(failed) >= _MAX_TRACKED_REQUEST_REFS:
            dead = [
                k
                for k, v in list(failed_reqs.items())
                if isinstance(v, weakref.ReferenceType) and v() is None
            ]
            for k in dead:
                failed_reqs.pop(k, None)
                failed.discard(k)
            unfinished = getattr(self, "_unfinished_requests", {})
            if len(failed) >= _MAX_TRACKED_REQUEST_REFS:
                for k in list(failed):
                    if k not in unfinished and k != req_id:
                        failed.discard(k)
                        failed_reqs.pop(k, None)
                        if len(failed) < _MAX_TRACKED_REQUEST_REFS:
                            break
        failed.add(req_id)
        self.load_specs.pop(req_id, None)
        self._shared_prefix_boundaries.pop(req_id, None)
        pending = getattr(self, "_pending_async_loads", None)
        if isinstance(pending, dict):
            pending.pop(req_id, None)
        if self.client is not None:
            self.client.discard(req_id)
        logger.warning(
            "Mooncake external hit failed req_id=%s action=suppress_relookup",
            req_id,
        )

    def close(self) -> None:
        self._closed = True
        for attr in (
            "_seen_lookup_requests",
            "_failed_external_hit_requests",
            "_failed_external_hit_reqs",
            "_shared_prefix_boundaries",
        ):
            table = getattr(self, attr, None)
            if isinstance(table, (dict, set)):
                table.clear()
        if self.client is not None:
            self.client.close()
            self.client = None

    def shutdown(self) -> None:
        self.close()

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
        *,
        max_num_new_tokens: int | None = None,
    ) -> tuple[int | None, bool]:
        """Query Mooncake DRAM pool for reusable prefix tokens."""
        if self.suppress_or_short_circuit(request.request_id, request=request):
            return 0, False
        self.load_specs.pop(request.request_id, None)
        self._shared_prefix_boundaries.pop(request.request_id, None)
        if not self.enable_lookup or self.client is None:
            return 0, False
        seen = getattr(self, "_seen_lookup_requests", None)
        if not isinstance(seen, dict):
            seen = {}
            self._seen_lookup_requests = seen
        _store_request_ref(seen, request.request_id, request)
        if self._logical_reader:
            # HMA recompute re-enters lookup with zero computed tokens (even
            # after preemption removes `_unfinished_requests`). A partial object
            # may still exist after a failed GET; skip Store for that exact
            # Request object while allowing any new admission with the same id.
            tracker = self._request_trackers.get(request.request_id)
            current = self._unfinished_requests.get(request.request_id)
            same_request = tracker is not None and (
                tracker.failed_logical_request is request
                or (
                    tracker.failed_logical_request is None
                    and current is not None
                    and current[0] is request
                )
            )
            if tracker and tracker.failed_logical_load and same_request:
                self.client.discard(request.request_id)
                return 0, False
        if max_num_new_tokens is not None and max_num_new_tokens <= 0:
            self.client.discard(request.request_id)
            return 0, False

        align = self._hit_alignment
        keyed_tokens = len(request.block_hashes) * self._hash_block_size
        if keyed_tokens <= num_computed_tokens:
            self.client.discard(request.request_id)
            return 0, False
        max_total_tokens = min(
            request.num_tokens,
            keyed_tokens + self._hash_block_size - 1,
        )
        if max_num_new_tokens is not None:
            max_total_tokens = min(
                max_total_tokens, num_computed_tokens + max_num_new_tokens + 1
            )
        if max_total_tokens < align:
            self.client.discard(request.request_id)
            return 0, False

        lookup_result = self.client.lookup(
            request.request_id,
            max_total_tokens,
            request.block_hashes,
            non_block=self.lookup_async,
        )
        if lookup_result is None:
            return None, False

        num_external_hit_tokens = lookup_result.hit_length
        if num_external_hit_tokens >= request.num_tokens:
            num_external_hit_tokens = (request.num_tokens - 1) // align * align
        if max_num_new_tokens is not None:
            capped = (num_computed_tokens + max_num_new_tokens) // align * align
            num_external_hit_tokens = min(num_external_hit_tokens, capped)

        ext_junction = int(getattr(lookup_result, "shared_prefix_boundary", 0) or 0)
        if ext_junction >= request.num_tokens:
            ext_junction = (request.num_tokens - 1) // align * align
        if max_num_new_tokens is not None:
            capped_junction = (
                (num_computed_tokens + max_num_new_tokens) // align * align
            )
            ext_junction = min(ext_junction, capped_junction)
        if ext_junction > num_external_hit_tokens:
            local_junction = int(getattr(request, "shared_prefix_boundary", 0) or 0)
            merged_junction = max(local_junction, ext_junction)
            self._shared_prefix_boundaries[request.request_id] = merged_junction
            if hasattr(request, "shared_prefix_boundary") and (
                merged_junction > local_junction
            ):
                request.shared_prefix_boundary = merged_junction

        if num_external_hit_tokens <= num_computed_tokens:
            return 0, False

        preoutput_recovery = self.preoutput_recovery and self._is_prefill_store_request(
            request
        )
        preload_gate = preoutput_recovery and not self.load_async
        need_to_allocate = num_external_hit_tokens - num_computed_tokens
        logger.debug(
            "Mooncake lookup req=%s total_tokens=%d local_cached=%d "
            "pool_hit=%d need_to_load=%d preload_gate=%s preoutput_recovery=%s",
            request.request_id,
            request.num_tokens,
            num_computed_tokens,
            num_external_hit_tokens,
            need_to_allocate,
            preload_gate,
            preoutput_recovery,
        )

        tail_key_boundaries = (
            lookup_result.tail_key_boundaries
            if num_external_hit_tokens == lookup_result.hit_length
            else ()
        )
        self.load_specs[request.request_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            kvpool_cached_tokens=num_external_hit_tokens,
            can_load=False,
            tail_key_boundaries=tail_key_boundaries,
            preload_gate=preload_gate,
            preoutput_recovery=preoutput_recovery,
        )
        return need_to_allocate, (self.load_async or preload_gate)

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        local_block_ids: tuple[list[int], ...] = ()
        if num_external_tokens > 0:
            local_block_ids = blocks.get_block_ids(group_ids=self._store_group_ids)

        if self._logical_reader:
            self._reader_allocations.add(request.request_id)
        if self.decode_writer:
            previous = self._unfinished_requests.get(request.request_id)
            if previous is None or previous[0] is not request:
                self._writeback_cursor.pop(request.request_id, None)
            # A history builder can know that its next prompt will discard or
            # rewrite the generated prefix. Never infer this from model mode.
            sampling = request.sampling_params
            params = sampling.extra_args if sampling is not None else None
            skip = (
                params is not None
                and params.get("ilu_mooncake_decode_writeback") == "skip"
            )
            # Resumable requests can receive a larger budget on continuation.
            # Keep exact fits: the materialization check remains authoritative.
            if not request.resumable and (
                skip
                or request.num_prompt_tokens % self._block_size + request.max_tokens
                < self._block_size
            ):
                self._unfinished_requests.pop(request.request_id, None)
                self._unfinished_request_ids.discard(request.request_id)
                self._writeback_cursor.pop(request.request_id, None)
                # Leave already queued jobs pinned until their normal ACK.
                logger.debug(
                    "Mooncake decode skip req=%s reason=%s",
                    request.request_id,
                    "request" if skip else "short_budget",
                )
                return
        self._unfinished_requests[request.request_id] = (request, local_block_ids)
        self._unfinished_request_ids.add(request.request_id)

        load_spec = self.load_specs.get(request.request_id)
        if load_spec is None:
            return

        if num_external_tokens == 0:
            load_spec.can_load = False
            return

        # Note: Scheduler.schedule may align ext_tokens down (e.g. SWA bounded
        # replay rounding to scheduler.block_size). Adjust kvpool_cached_tokens
        # to match the scheduler-allocated external prefix cleanly.
        expected_max = load_spec.kvpool_cached_tokens - load_spec.vllm_cached_tokens
        if num_external_tokens > expected_max:
            raise AssertionError(
                f"Allocated external tokens ({num_external_tokens}) exceed "
                f"matched Mooncake tokens ({expected_max}) for {request.request_id}"
            )
        if num_external_tokens < expected_max:
            load_spec.kvpool_cached_tokens = (
                load_spec.vllm_cached_tokens + num_external_tokens
            )
            load_spec.tail_key_boundaries = ()
        load_spec.can_load = True

    def _resolve_initial_saved(self, req_id: str, load_spec: LoadSpec | None) -> int:
        if load_spec is not None and load_spec.can_load:
            return load_spec.kvpool_cached_tokens
        prev_tracker = self._request_trackers.get(req_id)
        return prev_tracker.num_saved_tokens if prev_tracker is not None else 0

    def _resolve_shared_prefix_boundary(self, req_id: str, request: Request) -> int:
        local_junction = int(getattr(request, "shared_prefix_boundary", 0) or 0)
        ext_junction = self._shared_prefix_boundaries.get(req_id, 0)
        return max(local_junction, ext_junction)

    def _track_and_add_meta(
        self,
        meta: MooncakeStoreConnectorMetadata,
        *,
        req_id: str,
        token_len: int,
        allocated_block_ids: tuple[list[int], ...],
        num_saved_tokens: int,
        prefill_end_tokens: int,
        block_hashes: Sequence[BlockHash],
        load_spec: LoadSpec | None,
        skip_save: bool,
        token_ids: list[int] | None = None,
        shared_prefix_boundary: int = 0,
    ) -> None:
        request_tracker = RequestTracker(
            req_id=req_id,
            token_len=token_len,
            allocated_block_ids=allocated_block_ids,
            num_saved_tokens=num_saved_tokens,
            token_ids=token_ids,
            prefill_end_tokens=prefill_end_tokens,
            shared_prefix_boundary=shared_prefix_boundary,
        )
        self._request_trackers[req_id] = request_tracker
        req_meta = ReqMeta.from_request_tracker(
            request_tracker,
            self._block_size,
            load_spec=load_spec,
            skip_save=skip_save,
            block_hashes=block_hashes,
            hash_block_size=self._hash_block_size,
        )
        if req_meta is not None:
            meta.add_request(req_meta)

    def _writeback_block(
        self,
        request: Request,
        get_blocks: Callable[[str], tuple[list[int], ...] | None],
    ) -> ReqMeta | None:
        """Pin at most one newly confirmed interval. Never include the scheduled step."""
        req_id = request.request_id
        if (
            self._gpu_block_pool is None
            or request.drop_stale_output
            or request.num_stale_output_tokens
        ):
            return None
        width = self._block_size
        hbs = self._hash_block_size
        start = self._writeback_cursor.get(
            req_id, request.num_prompt_tokens // width * width
        )
        end = start + width
        # request.num_tokens excludes drafts. The scheduler optimistically counts
        # in-flight work, including output placeholders, before target verification.
        confirmed = min(
            request.num_computed_tokens
            - max(request.num_in_flight_tokens, request.num_output_placeholders),
            request.num_tokens,
            len(request.block_hashes) * hbs,
        )
        if end > confirmed or len(self._pinned_saves) >= self._writeback_jobs:
            return None
        table = get_blocks(req_id)
        if table is None:
            return None
        slices = []
        for gid in self._store_group_ids:
            bs = self.kv_cache_config.kv_cache_groups[gid].kv_cache_spec.block_size
            pages = table[gid][start // bs : end // bs]
            if len(pages) != width // bs or NULL_BLOCK_ID in pages:
                return None
            slices.append(pages)
        pending = sum(len(bids) for bids, _ in self._pinned_saves.values())
        if pending + sum(map(len, slices)) > self._writeback_pages:
            return None
        job = ReqMeta(
            req_id=req_id,
            token_len_chunk=width,
            block_ids=tuple(slices),
            block_hashes=list(request.block_hashes[start // hbs : end // hbs]),
            can_save=True,
            writeback_start=start,
        )
        # Pin before returning, including for request_finished_all_groups where
        # the request's own reference may disappear before the next schedule.
        batch = MooncakeStoreConnectorMetadata(set(), set())
        batch.add_request(job)
        self._reference_save_blocks(batch)
        self._writeback_cursor[req_id] = end
        logger.debug(
            "Mooncake decode enqueue job=%s start=%d end=%d jobs=%d pages=%d",
            job.store_job_id,
            start,
            end,
            len(self._pinned_saves),
            pending + sum(map(len, slices)),
        )
        return job

    def finish_writeback(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> None:
        from vllm.v1.request import RequestStatus

        current = self._unfinished_requests.get(request.request_id)
        if current is None or current[0] is not request:
            return
        if request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ):
            job = self._writeback_block(request, lambda _: block_ids)
            if job is not None:
                self._writeback_final.append(job)
        self._writeback_cursor.pop(request.request_id, None)
        self._unfinished_requests.pop(request.request_id, None)
        self._unfinished_request_ids.discard(request.request_id)

    def discard_pending_lookup(self, req_id: str) -> None:
        seen = getattr(self, "_seen_lookup_requests", None)
        if isinstance(seen, dict):
            seen.pop(req_id, None)
        if self._logical_reader and self.lookup_async and self.client is not None:
            # A request may be cancelled before receiving any blocks. Do not
            # hand its in-flight RPC result to a new request with the same id.
            self.client.discard(req_id)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        is_consumer = self.kv_role == "kv_consumer"
        skip_prefill_save = not self.can_put or (
            is_consumer and not self.consumer_is_to_put
        )
        can_process_cached = self.can_put

        for finished_req_id in scheduler_output.finished_req_ids:
            # finish_writeback already detached the old Request. If this id
            # was allocated again in the same schedule, keep the new object.
            if self.decode_writer and finished_req_id in self._unfinished_requests:
                continue
            if finished_req_id in self._reader_allocations:
                # This step has already allocated the new admission. Keep its
                # load spec and blocks, but drop the retired save cursor on
                # both scheduler and worker. Pinned jobs still need their ACK.
                self._request_trackers.pop(finished_req_id, None)
                pending_loads = getattr(self, "_pending_async_loads", None)
                if isinstance(pending_loads, dict):
                    pending_loads.pop(finished_req_id, None)
                failed_hits = getattr(self, "_failed_external_hit_reqs", None)
                if isinstance(failed_hits, set):
                    failed_hits.discard(finished_req_id)
                failed_reqs = getattr(self, "_failed_external_hit_requests", None)
                if isinstance(failed_reqs, dict):
                    failed_reqs.pop(finished_req_id, None)
                self._pending_worker_resets.add(finished_req_id)
                continue
            self._writeback_cursor.pop(finished_req_id, None)
            if self.client is not None:
                self.client.discard(finished_req_id)
            self.load_specs.pop(finished_req_id, None)
            self._shared_prefix_boundaries.pop(finished_req_id, None)
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self._unfinished_request_ids.discard(finished_req_id)
            pending_loads = getattr(self, "_pending_async_loads", None)
            if isinstance(pending_loads, dict):
                pending_loads.pop(finished_req_id, None)
            failed_hits = getattr(self, "_failed_external_hit_reqs", None)
            if isinstance(failed_hits, set):
                failed_hits.discard(finished_req_id)
            failed_reqs = getattr(self, "_failed_external_hit_requests", None)
            if isinstance(failed_reqs, dict):
                failed_reqs.pop(finished_req_id, None)
            seen = getattr(self, "_seen_lookup_requests", None)
            if isinstance(seen, dict):
                seen.pop(finished_req_id, None)

        self._reader_allocations.clear()
        preempted_ids = set(scheduler_output.preempted_req_ids or ())
        for req_id in preempted_ids:
            self._writeback_cursor.pop(req_id, None)
            if self.client is not None:
                self.client.discard(req_id)
            self.load_specs.pop(req_id, None)
            self._shared_prefix_boundaries.pop(req_id, None)
            pending_loads = getattr(self, "_pending_async_loads", None)
            if isinstance(pending_loads, dict):
                pending_loads.pop(req_id, None)
            if request_tracker := self._request_trackers.get(req_id):
                failed_logical = request_tracker.failed_logical_load
                failed_req = request_tracker.failed_logical_request
                if failed_logical and failed_req is None:
                    cur = self._unfinished_requests.get(req_id)
                    if cur is not None:
                        failed_req = cur[0]
                request_tracker.reset()
                request_tracker.failed_logical_load = failed_logical
                request_tracker.failed_logical_request = failed_req
            self._unfinished_requests.pop(req_id, None)
            self._unfinished_request_ids.discard(req_id)

        worker_resets = self._pending_worker_resets
        if worker_resets:
            self._pending_worker_resets = set()
            meta_preempted_ids = preempted_ids | worker_resets
        else:
            meta_preempted_ids = preempted_ids

        meta = MooncakeStoreConnectorMetadata(
            self._unfinished_request_ids,
            meta_preempted_ids,
        )
        if self.decode_writer:
            meta.requests.extend(self._writeback_final)
            self._writeback_final.clear()
            state = scheduler_output.kv_connector_block_state
            if state is not None:
                for req_id in scheduler_output.num_scheduled_tokens:
                    current = self._unfinished_requests.get(req_id)
                    if current is not None:
                        job = self._writeback_block(current[0], state.get_block_ids)
                        if job is not None:
                            meta.add_request(job)
            return meta

        # 1. Newly scheduled (or MRV2 resumed) requests
        for request in scheduler_output.scheduled_new_reqs:
            load_spec = self.load_specs.pop(request.req_id, None)
            num_tokens_to_compute = (
                request.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[request.req_id]
            )
            request_tuple = self._unfinished_requests.get(request.req_id)
            assert request_tuple is not None, (
                f"Request {request.req_id} missing from _unfinished_requests"
            )
            request_real = request_tuple[0]
            prefill_tokens = _new_req_prefill_tokens(request)
            self._track_and_add_meta(
                meta,
                req_id=request.req_id,
                token_len=num_tokens_to_compute,
                allocated_block_ids=tuple(
                    request.block_ids[group_id].copy()
                    for group_id in self._store_group_ids
                ),
                num_saved_tokens=self._resolve_initial_saved(request.req_id, load_spec),
                token_ids=(
                    prefill_tokens[:num_tokens_to_compute]
                    if self.enable_kv_events
                    else None
                ),
                prefill_end_tokens=len(prefill_tokens),
                block_hashes=request_real.block_hashes,
                load_spec=load_spec,
                skip_save=skip_prefill_save,
                shared_prefix_boundary=self._resolve_shared_prefix_boundary(
                    request.req_id, request_real
                ),
            )

        # 2. Cached (chunked prefill / decode / MRV1 resumed) requests
        cached_reqs = scheduler_output.scheduled_cached_reqs
        resumed_ids = getattr(cached_reqs, "resumed_req_ids", set()) or set()
        if can_process_cached or resumed_ids:
            for i, req_id in enumerate(cached_reqs.req_ids):
                is_resumed = req_id in resumed_ids
                if not is_resumed and not can_process_cached:
                    continue
                raw_new_blocks = cached_reqs.new_block_ids[i]
                new_block_ids: tuple[list[int], ...] | None = None
                if raw_new_blocks:
                    new_block_ids = tuple(
                        raw_new_blocks[group_id] for group_id in self._store_group_ids
                    )

                if is_resumed:
                    if not new_block_ids:
                        continue
                    load_spec = self.load_specs.pop(req_id, None)
                    request_tuple = self._unfinished_requests.get(req_id)
                    assert request_tuple is not None
                    request_real = request_tuple[0]
                    num_tokens_to_compute = (
                        request_real.num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[req_id]
                    )
                    prefill_tokens = list(request_real.all_token_ids)
                    self._track_and_add_meta(
                        meta,
                        req_id=req_id,
                        token_len=num_tokens_to_compute,
                        allocated_block_ids=tuple(b.copy() for b in new_block_ids),
                        num_saved_tokens=self._resolve_initial_saved(req_id, load_spec),
                        token_ids=(
                            prefill_tokens[:num_tokens_to_compute]
                            if self.enable_kv_events
                            else None
                        ),
                        prefill_end_tokens=len(prefill_tokens),
                        block_hashes=request_real.block_hashes,
                        load_spec=load_spec,
                        skip_save=skip_prefill_save,
                        shared_prefix_boundary=self._resolve_shared_prefix_boundary(
                            req_id, request_real
                        ),
                    )
                else:
                    request_tracker = self._request_trackers.get(req_id)
                    if request_tracker is None:
                        continue
                    num_computed_token = cached_reqs.num_computed_tokens[i]
                    prefill_end = request_tracker.prefill_end_tokens
                    is_decode = num_computed_token >= prefill_end
                    has_unsaved_prompt = (
                        not skip_prefill_save
                        and request_tracker.num_saved_tokens
                        < prefill_end // self._block_size * self._block_size
                    )
                    if (
                        is_decode
                        and not self.save_decode_cache
                        and not has_unsaved_prompt
                    ):
                        continue

                    num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
                    req_tuple = self._unfinished_requests.get(req_id)
                    if req_tuple is None:
                        raise ValueError(
                            f"Request {req_id} is not in _unfinished_requests"
                        )
                    unfinished_req = req_tuple[0]
                    num_current_tokens = request_tracker.token_len
                    new_token_ids = unfinished_req.all_token_ids[
                        num_current_tokens : num_current_tokens + num_new_tokens
                    ]
                    request_tracker.token_len += len(new_token_ids)
                    if request_tracker.token_ids is not None:
                        request_tracker.token_ids.extend(new_token_ids)
                    if new_block_ids:
                        request_tracker.update(new_block_ids)
                    if (
                        is_consumer
                        and (not is_decode or not self.save_decode_cache)
                        and not self.consumer_is_to_put
                    ):
                        continue

                    req_meta = ReqMeta.from_request_tracker(
                        request_tracker,
                        self._block_size,
                        load_spec=None,
                        skip_save=False,
                        block_hashes=unfinished_req.block_hashes,
                        hash_block_size=self._hash_block_size,
                        max_tokens_to_save=(
                            prefill_end
                            if (is_decode and not self.save_decode_cache)
                            else None
                        ),
                    )
                    if req_meta is not None:
                        meta.add_request(req_meta)

        # 3. Unscheduled async-load requests waiting for KV transfer before prefill
        scheduled_new_ids = {req.req_id for req in scheduler_output.scheduled_new_reqs}
        cached_id_set = set(cached_reqs.req_ids)
        for request_id, (
            unfinished_req,
            block_ids,
        ) in self._unfinished_requests.items():
            if request_id not in scheduled_new_ids and request_id not in cached_id_set:
                load_spec = self.load_specs.pop(request_id, None)
                if load_spec is None or not load_spec.can_load:
                    continue
                num_tokens_to_compute = load_spec.kvpool_cached_tokens
                self._track_and_add_meta(
                    meta,
                    req_id=request_id,
                    token_len=num_tokens_to_compute,
                    allocated_block_ids=block_ids,
                    num_saved_tokens=num_tokens_to_compute,
                    prefill_end_tokens=len(unfinished_req.prompt_token_ids),
                    block_hashes=unfinished_req.block_hashes,
                    load_spec=load_spec,
                    skip_save=True,
                    shared_prefix_boundary=self._resolve_shared_prefix_boundary(
                        request_id, unfinished_req
                    ),
                )
                pending_loads = getattr(self, "_pending_async_loads", None)
                if not isinstance(pending_loads, dict):
                    pending_loads = {}
                    self._pending_async_loads = pending_loads
                pending_loads[request_id] = {
                    "kvpool_cached_tokens": num_tokens_to_compute,
                    "vllm_cached_tokens": load_spec.vllm_cached_tokens,
                    "allocated_block_ids": tuple(tuple(group) for group in block_ids),
                    "preload_gate": bool(getattr(load_spec, "preload_gate", False)),
                }

        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        if (
            block_state is not None
            and getattr(block_state, "boundary_state_offloads", None)
            and self.can_put
        ):
            self._handle_boundary_state_offloads(
                block_state.boundary_state_offloads, meta
            )

        self._apply_current_save_block_ids(meta, scheduler_output)

        for req_meta in self._finished_partial_tail_metas.values():
            meta.add_request(req_meta)
        self._finished_partial_tail_metas.clear()

        self._reference_save_blocks(meta)
        return meta

    def _apply_current_save_block_ids(
        self,
        meta: MooncakeStoreConnectorMetadata,
        scheduler_output: SchedulerOutput,
    ) -> None:
        save_metas = [req_meta for req_meta in meta.requests if req_meta.can_save]
        if not save_metas:
            return
        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        if block_state is None:
            return
        for req_meta in save_metas:
            block_ids = block_state.get_block_ids(req_meta.req_id)
            if block_ids is not None:
                req_meta.block_ids = tuple(
                    block_ids[group_id] for group_id in self._store_group_ids
                )

    def _reference_save_blocks(self, meta: MooncakeStoreConnectorMetadata) -> None:
        pool = self._gpu_block_pool
        for req_meta in meta.requests:
            if not req_meta.can_save:
                continue
            if req_meta.store_job_id is not None:
                continue
            req_meta.store_job_id = store_job_id = self._next_store_job_id
            self._next_store_job_id += 1

            if pool is None:
                continue

            block_ids: list[int] = []
            if req_meta.boundary_state_offloads:
                block_ids.extend(
                    block_id
                    for _, block_id, _ in req_meta.boundary_state_offloads
                    if block_id != NULL_BLOCK_ID
                )
            block_ids.extend(
                block_id
                for group_id, group in enumerate(req_meta.block_ids)
                if group_id not in self._boundary_state_group_ids
                for block_id in group
                if block_id != NULL_BLOCK_ID
            )
            block_ids = list(dict.fromkeys(block_ids))
            if not block_ids:
                continue
            self._pinned_saves[store_job_id] = (block_ids, self._num_workers)
            pool.touch([pool.blocks[block_id] for block_id in block_ids])

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        if not self.can_put or not partial_tail_offloads:
            return False
        tracker = self._request_trackers.get(request.request_id)
        if tracker is None or not any(block_ids):
            return False
        boundaries = {boundary for _, _, boundary in partial_tail_offloads}
        if len(boundaries) != 1:
            raise ValueError(
                "Partial-tail offloads for one request must share a boundary"
            )
        boundary_tokens = next(iter(boundaries))
        keyed_tokens = len(request.block_hashes) * self._hash_block_size
        if boundary_tokens > min(tracker.prefill_end_tokens, keyed_tokens):
            return False

        pinned_block_ids: list[int] = []
        remapped_offloads: list[tuple[int, int, int]] = []
        for group_id, block_id, boundary in partial_tail_offloads:
            store_group_id = self._store_group_id_by_kv_cache_group_id.get(group_id)
            if store_group_id not in self._boundary_state_group_ids:
                return False
            if block_id == NULL_BLOCK_ID:
                return False
            pinned_block_ids.append(block_id)
            remapped_offloads.append((store_group_id, block_id, boundary))
        pinned_block_ids = list(dict.fromkeys(pinned_block_ids))

        store_job_id = self._next_store_job_id
        self._next_store_job_id += 1
        pool = self._gpu_block_pool
        if pool is not None and pinned_block_ids:
            self._pinned_saves[store_job_id] = (pinned_block_ids, self._num_workers)
            pool.touch([pool.blocks[block_id] for block_id in pinned_block_ids])

        self._finished_partial_tail_metas[request.request_id] = ReqMeta(
            req_id=request.request_id,
            token_len_chunk=0,
            block_ids=tuple(
                block_ids[group_id].copy() for group_id in self._store_group_ids
            ),
            block_hashes=list(request.block_hashes),
            can_save=True,
            num_prompt_tokens=tracker.prefill_end_tokens,
            store_job_id=store_job_id,
            boundary_state_offloads=remapped_offloads,
        )
        tracker.has_pending_offload = True
        return False

    def _handle_boundary_state_offloads(
        self,
        offloads: dict[str, list[tuple[int, int, int]]],
        meta: MooncakeStoreConnectorMetadata,
    ) -> None:
        save_metas = {m.req_id: m for m in meta.requests if m.can_save}
        for req_id, entries in offloads.items():
            tracker = self._request_trackers.get(req_id)
            req_tuple = self._unfinished_requests.get(req_id)
            if tracker is None or req_tuple is None:
                continue
            accepted: list[tuple[int, int, int]] = []
            keyed_tokens = len(req_tuple[0].block_hashes) * self._hash_block_size
            max_boundary = min(tracker.prefill_end_tokens, keyed_tokens)
            for group_id, block_id, boundary_tokens in entries:
                if boundary_tokens > max_boundary:
                    continue
                if block_id == NULL_BLOCK_ID:
                    continue
                store_group_id = self._store_group_id_by_kv_cache_group_id.get(group_id)
                if store_group_id not in self._boundary_state_group_ids:
                    continue
                accepted.append((store_group_id, block_id, boundary_tokens))
            if not accepted:
                continue
            tracker.has_pending_offload = True
            if (req_meta := save_metas.get(req_id)) is not None:
                req_meta.boundary_state_offloads = accepted
                continue
            meta.add_request(
                ReqMeta(
                    req_id=req_id,
                    token_len_chunk=0,
                    block_ids=tuple(list(b) for b in tracker.allocated_block_ids),
                    block_hashes=list(req_tuple[0].block_hashes),
                    can_save=True,
                    num_prompt_tokens=tracker.prefill_end_tokens,
                    boundary_state_offloads=accepted,
                )
            )

    def _reset_failed_load_trackers(self, connector_output: KVConnectorOutput) -> None:
        for req_id in connector_output.failed_recving or ():
            self.load_specs.pop(req_id, None)
            if tracker := self._request_trackers.get(req_id):
                tracker.reset()
                # MultiConnector broadcasts failures to every child. Only its
                # selected reader received a nonempty destination block table.
                current = self._unfinished_requests.get(req_id)
                if self._logical_reader and current and current[1]:
                    tracker.failed_logical_load = True
                    tracker.failed_logical_request = current[0]

        invalid_blocks = set(connector_output.invalid_block_ids or ())
        if not invalid_blocks:
            return
        for req_id, tracker in self._request_trackers.items():
            if not tracker.allocated_block_ids:
                continue
            first_invalid_idx: int | None = None
            for group_bids in tracker.allocated_block_ids:
                for idx, bid in enumerate(group_bids):
                    if bid in invalid_blocks:
                        if first_invalid_idx is None or idx < first_invalid_idx:
                            first_invalid_idx = idx
                        break
            if first_invalid_idx is None:
                continue
            req_tuple = self._unfinished_requests.get(req_id)
            req_computed = (
                getattr(req_tuple[0], "num_computed_tokens", None)
                if req_tuple is not None
                else None
            )
            valid_tokens = (
                max(0, int(req_computed))
                if req_computed is not None
                else first_invalid_idx * self._block_size
            )
            if valid_tokens >= tracker.token_len:
                continue
            self.load_specs.pop(req_id, None)
            tracker.token_len = valid_tokens
            tracker.num_saved_tokens = min(tracker.num_saved_tokens, valid_tokens)
            if tracker.token_ids is not None:
                del tracker.token_ids[tracker.token_len :]

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        self._reset_failed_load_trackers(connector_output)
        pending_loads = getattr(self, "_pending_async_loads", None)
        if isinstance(pending_loads, dict):
            for req_id in connector_output.failed_recving or ():
                entry = pending_loads.get(req_id)
                if isinstance(entry, dict) and entry.get("recovery_pending"):
                    continue
                pending_loads.pop(req_id, None)
            for req_id in connector_output.finished_recving or ():
                entry = pending_loads.get(req_id)
                if isinstance(entry, dict) and entry.get("recovery_pending"):
                    continue
                pending_loads.pop(req_id, None)
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, MooncakeStoreWorkerMetadata):
            return
        pool = self._gpu_block_pool
        if pool is None:
            return
        for store_job_id, worker_ids in meta.completed_by.items():
            pinned = self._pinned_saves.get(store_job_id)
            if pinned is None:
                continue
            block_ids, remaining = pinned
            seen = self._pinned_reporters.setdefault(store_job_id, set())
            if remaining != self._num_workers - len(seen):
                raise RuntimeError("mixed legacy and named Store acknowledgements")
            new_ids = set(worker_ids).difference(seen)
            if any(not isinstance(uid, str) or not uid for uid in new_ids):
                raise ValueError("invalid Store completion identity")
            if not new_ids:
                continue
            seen.update(new_ids)
            remaining -= len(new_ids)
            if remaining > 0:
                self._pinned_saves[store_job_id] = (block_ids, remaining)
                continue
            assert remaining == 0, (
                f"store job {store_job_id} reported by too many ranks"
            )
            del self._pinned_saves[store_job_id]
            self._pinned_reporters.pop(store_job_id, None)
            pool.free_blocks(pool.blocks[bid] for bid in reversed(block_ids))
        for store_job_id, count in meta.completed_saves.items():
            if store_job_id in meta.completed_by:
                continue
            pinned = self._pinned_saves.get(store_job_id)
            if pinned is None:
                continue
            if self._pinned_reporters.get(store_job_id):
                raise RuntimeError("mixed named and legacy Store acknowledgements")
            block_ids, remaining = pinned
            remaining -= count
            if remaining > 0:
                self._pinned_saves[store_job_id] = (block_ids, remaining)
                continue
            assert remaining == 0, (
                f"store job {store_job_id} reported by too many ranks"
            )
            del self._pinned_saves[store_job_id]
            self._pinned_reporters.pop(store_job_id, None)
            pool.free_blocks(pool.blocks[bid] for bid in reversed(block_ids))

    def release_streaming_turn(self, req_id: str, valid: int = 0) -> None:
        """Reset per-turn scheduler/worker state on streaming readmission.

        A streaming turn can replace the right neighbour of the last previously
        keyed page and frees the session's local blocks without going through
        finished/preempted lists. Already-running async saves keep their GPU
        blocks pinned in ``BlockPool`` via ``_pinned_saves`` until workers
        finish reading them, while ``_pending_worker_resets`` clears worker-side
        tracking (cancelling unstarted queued Turn-1 saves and resetting
        ``_saved_offset``) before the next turn saves.
        """
        del valid
        self._writeback_cursor.pop(req_id, None)
        if self.client is not None:
            self.client.discard(req_id)
        self.load_specs.pop(req_id, None)
        self._shared_prefix_boundaries.pop(req_id, None)
        pending_loads = getattr(self, "_pending_async_loads", None)
        if isinstance(pending_loads, dict):
            pending_loads.pop(req_id, None)
        failed_hits = getattr(self, "_failed_external_hit_reqs", None)
        if isinstance(failed_hits, set):
            failed_hits.discard(req_id)
        failed_reqs = getattr(self, "_failed_external_hit_requests", None)
        if isinstance(failed_reqs, dict):
            failed_reqs.pop(req_id, None)
        seen = getattr(self, "_seen_lookup_requests", None)
        if isinstance(seen, dict):
            seen.pop(req_id, None)
        self._request_trackers.pop(req_id, None)
        self._unfinished_requests.pop(req_id, None)
        self._unfinished_request_ids.discard(req_id)
        stale_tail = self._finished_partial_tail_metas.pop(req_id, None)
        if stale_tail is not None and stale_tail.store_job_id is not None:
            pinned = self._pinned_saves.pop(stale_tail.store_job_id, None)
            self._pinned_reporters.pop(stale_tail.store_job_id, None)
            if pinned is not None and self._gpu_block_pool is not None:
                block_ids, _ = pinned
                self._gpu_block_pool.free_blocks(
                    self._gpu_block_pool.blocks[bid] for bid in reversed(block_ids)
                )
        self._pending_worker_resets.add(req_id)

    def has_pending_push_work(self) -> bool:
        return bool(self._pinned_saves)

    def reset_store(self) -> bool | None:
        if self._pinned_saves or self._writeback_final:
            logger.error(
                "Mooncake store reset refused while %d save job(s) hold pinned "
                "blocks and %d final writeback(s) are queued",
                len(self._pinned_saves),
                len(self._writeback_final),
            )
            return False
        if self._closed:
            logger.warning("Mooncake store reset skipped: scheduler already closed")
            return False
        if self.decode_writer and self.client is None:
            for req_id in list(self._writeback_cursor):
                if req_id not in self._unfinished_requests:
                    self._writeback_cursor.pop(req_id, None)
            logger.info(
                "Mooncake decode writer reset no-op: no pending writebacks; "
                "shared Store cleanup is owned by Prefill instances"
            )
            return None
        if self.client is None:
            logger.warning(
                "Mooncake store reset skipped: scheduler lookup client unavailable"
            )
            return False
        try:
            ok = self.client.reset()
            if ok:
                logger.info("Mooncake store reset via remove_all succeeded.")
            else:
                logger.warning("Mooncake store reset returned NACK from worker.")
            return ok
        except Exception as e:
            logger.error("Mooncake reset_store RPC failed: %s", e)
            return False
