# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push scheduler with PP topology, Write-Once chunked-bulk, and hybrid Mamba split-cadence push."""

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import (
    KpoolTailSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
    get_kv_cache_spec_sliding_window,
)

import vllm_iluvatar
from vllm_iluvatar.version import format_identity

from ..ilu_nixl_common.dsv41 import tp_sizes_compatible
from ..ilu_nixl_common.fp8_hetero.wire_layout import (
    HeteroDtypeConfig,
    _unwrap_push_connector,
    group_page_ratios,
    use_host_staging_wire,
)
from ..ilu_nixl_common.pool_directory import PoolDirectory
from ..ilu_nixl_common.pp_topology import resolve_pp_split
from ..logical_kv_capability import resolve_logical_kv_capability
from .base_scheduler import IluNixlPushBaseConnectorScheduler
from .chunk_tracker import get_base_request_id
from .metadata import (
    ChunkPushReqMeta,
    resolve_push_registration_timeout,
    staging_state_severity,
)
from .proxy_registration import ProxyRegistrationMixin
from .recovery import recovery_config
from .write_recovery import (
    FailureLegEvidence,
    RecoveryLeg,
    RecoveryLegState,
    RouterRecoveryAuthorizer,
    WriteFailure,
    WriteFailureReason,
    normalize_authorizer,
    parse_recovery_scope,
    recovery_router_url,
    redact_router_url,
    write_recovery_enabled,
    write_recovery_topology_supported,
)

logger = init_logger(__name__)


def _encode_wire_page_ids(
    compute_block_ids: list[int],
    page_ratio: int,
    start_page: int,
    end_page: int,
) -> list[int]:
    """Encode ``(P block id, subpage)`` as a region-local descriptor page id."""
    return [
        compute_block_ids[target_page // page_ratio] * page_ratio
        + target_page % page_ratio
        for target_page in range(start_page, end_page)
    ]


def _retained_d_pages(num_tokens: int, sliding_window: int, block_size: int) -> int:
    """D manager remaining pages: skip the prefix whose tokens are all outside the window."""
    total = (num_tokens + block_size - 1) // block_size
    skipped = max(0, num_tokens - sliding_window + 1) // block_size
    return total - skipped


def _union_block_groups(
    previous: tuple[tuple[int, ...], ...] | None,
    incoming: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    """Per-group union, keeping ``previous`` order and dropping duplicates."""
    if not previous:
        return incoming
    merged: list[tuple[int, ...]] = []
    for idx in range(max(len(previous), len(incoming))):
        old = previous[idx] if idx < len(previous) else ()
        new = incoming[idx] if idx < len(incoming) else ()
        if not old:
            merged.append(new)
            continue
        seen = set(old)
        merged.append(old + tuple(b for b in new if b not in seen))
    return tuple(merged)


def _drop_blocks_in_fresh_range(
    requantize: tuple[tuple[int, ...], ...],
    quant_block_ids: list[tuple[int, ...]],
) -> tuple[tuple[int, ...], ...]:
    """Per group: drop the re-quantizations the fresh range already rebuilds."""
    if not requantize:
        return ()
    out: list[tuple[int, ...]] = []
    for group_idx, stale in enumerate(requantize):
        if not stale or group_idx >= len(quant_block_ids):
            out.append(stale)
            continue
        fresh = frozenset(quant_block_ids[group_idx])
        if not fresh:
            out.append(stale)
            continue
        out.append(tuple(block for block in stale if block not in fresh))
    return tuple(out)


def _infer_pp_split(vllm_config) -> str:
    """Return canonical PP stage split string for metadata & pairing."""
    return resolve_pp_split(vllm_config)


def _group_contains_kpool_tail(spec) -> bool:
    if isinstance(spec, KpoolTailSpec):
        return True
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return any(isinstance(s, KpoolTailSpec) for s in spec.kv_cache_specs.values())
    return False


_STAGING_STATES = frozenset({"safe", "drained", "isolated", "pending", "blocked"})
_DRAIN_EVIDENCE_RANK = {"unproven": 0, "isolated": 1, "terminated": 2}


def _normalize_staging_state(value: Any) -> str:
    state = str(value or "blocked").strip().lower()
    return state if state in _STAGING_STATES else "blocked"


def _normalize_drain_state(value: Any) -> str:
    state = str(value or "unproven").strip().lower()
    return state if state in _DRAIN_EVIDENCE_RANK else "unproven"


class IluNixlPushConnectorScheduler(
    ProxyRegistrationMixin,
    NixlPushConnectorScheduler,
    IluNixlPushBaseConnectorScheduler,
):
    """Push scheduler with Write-Once chunked-bulk and hybrid Mamba split-cadence push."""

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._hetero_cfg = HeteroDtypeConfig.from_vllm_config(
            vllm_config, kv_cache_config
        )
        self._pp_split = resolve_pp_split(vllm_config)
        self._host_staging_producer = use_host_staging_wire(vllm_config)

        # P side: producer requests sent chunk-by-chunk, keyed by request id.
        self._chunk_candidates: dict[str, dict] = {}
        self._chunk_blocks: dict[str, list[list[int]]] = {}
        self._chunk_block_sizes = [
            int(group.kv_cache_spec.block_size)
            for group in kv_cache_config.kv_cache_groups
        ]
        self._transfer_group_ids: tuple[int, ...] = tuple(
            getattr(
                kv_cache_config,
                "transfer_group_ids",
                range(len(kv_cache_config.kv_cache_groups)),
            )
        )
        self._group_idx_to_xfer_idx: dict[int, int] = {
            gid: xfer_idx for xfer_idx, gid in enumerate(self._transfer_group_ids)
        }
        self._kpool_tail_xfer_groups: tuple[bool, ...] = tuple(
            _group_contains_kpool_tail(group.kv_cache_spec)
            for group in getattr(
                kv_cache_config,
                "transfer_groups",
                kv_cache_config.kv_cache_groups,
            )
        )
        self._mamba_xfer_groups: tuple[bool, ...] = tuple(
            isinstance(group.kv_cache_spec, MambaSpec)
            for group in getattr(
                kv_cache_config,
                "transfer_groups",
                kv_cache_config.kv_cache_groups,
            )
        )
        is_consumer = (
            getattr(
                _unwrap_push_connector(
                    getattr(vllm_config, "kv_transfer_config", None)
                ),
                "kv_role",
                None,
            )
            == "kv_consumer"
        )
        target_config = getattr(kv_cache_config, "wire_kv_cache_config", None)
        if self._hetero_cfg.enabled and not is_consumer and target_config is None:
            raise ValueError("hetero_kv_dtype scheduler requires wire_kv_cache_config")
        self._wire_page_ratios = (
            group_page_ratios(
                kv_cache_config.kv_cache_groups,
                target_config.kv_cache_groups,
            )
            if self._hetero_cfg.enabled and not is_consumer
            else (1,) * len(self._chunk_block_sizes)
        )
        self._wire_sliding_windows = tuple(
            int(sw)
            if (sw := get_kv_cache_spec_sliding_window(group.kv_cache_spec))
            else 0
            for group in kv_cache_config.kv_cache_groups
        )
        self._chunk_committed: set[str] = set()

        if self._hetero_cfg.enabled and not is_consumer and not self.use_host_buffer:
            raise ValueError(
                "hetero_kv_dtype requires kv_buffer_device=cpu: "
                "PD hardware heterogeneity must transfer through a host buffer"
            )
        self._pool_dir = PoolDirectory() if self._host_staging_producer else None
        # Override upstream NixlPushConnectorScheduler's fallback to
        # decoder_kv_blocks_ttl so only push_registration_timeout (default 480s)
        # controls D-side registration timeout.
        transfer_cfg = getattr(vllm_config, "kv_transfer_config", None)
        self._push_registration_timeout = resolve_push_registration_timeout(
            transfer_cfg
        )

        self._reg_retries, _ = recovery_config(transfer_cfg)
        self._reg_seq = 0
        self._reg_allocations = {}
        self._reg_allocations_by_epoch: dict[tuple[str, str], tuple] = {}
        self._reg_registration_templates: dict[str, dict] = {}
        self._write_recovery_enabled = write_recovery_enabled(
            transfer_cfg
        ) and write_recovery_topology_supported(vllm_config)
        self._write_retry_used: set[str] = set()
        self._write_retry_rejections: list[tuple[str, str, str]] = []
        self._write_retry_pending: dict[tuple[str, str], set[int]] = {}
        self._write_recv_settled: dict[tuple[str, str], set[int]] = {}
        self._write_retry_sync_pending: list[tuple[str, str]] = []
        self._write_retry_sync_sent: set[tuple[str, str]] = set()
        self._write_recv_commit_pending: list[tuple[str, str]] = []
        self._write_generation_results: dict[
            str, dict[tuple[str, int], dict[int, bool]]
        ] = {}
        self._write_generation_released: dict[str, tuple[str, int]] = {}
        self._write_recovery_release_pending: list[str] = []
        self._write_recovery_scopes: dict[str, dict] = {}
        self._write_recovery_scope_pending: dict[str, dict] = {}
        self._write_recovery_failures: dict[str, str] = {}
        self._write_recovery_failure_epochs: dict[str, str] = {}
        self._recovery_report_scopes: dict[str, dict] = {}
        self._recovery_inflight_sends: dict[str, float] = {}
        self._recovery_report_reasons: dict[str, tuple[str, str]] = {}
        self._recovery_report_evidence: dict[tuple[str, str], dict[int, str]] = {}
        self._recovery_evidence_lock = threading.Lock()
        self._recovery_evidence_reported: dict[
            tuple[str, str], tuple[str, str, tuple[str, ...]]
        ] = {}
        self._recovery_evidence_inflight: dict[
            tuple[str, str], tuple[str, str, tuple[str, ...]]
        ] = {}
        self._recovery_evidence_retries: dict[
            tuple[str, str], tuple[str, int, float, str]
        ] = {}
        self._recovery_evidence_permanent: dict[tuple[str, str], str] = {}
        self._recovery_evidence_expired: dict[tuple[str, str], str] = {}
        self._recovery_evidence_probe_cursor: int = 0
        self._recovery_evidence_deadlines: dict[str, float] = {}
        self._recovery_evidence_epochs: dict[str, str] = {}
        self._write_recovery_authorizer = None
        self._write_recovery_executor: ThreadPoolExecutor | None = None
        self._store_recovery_probe_fence_seq = 0
        self._store_recovery_probe_fences: dict[str, int] = {}
        self._store_recovery_fenced: set[str] = set()
        self._store_recovery_gate_states: dict[str, str] = {}
        self._store_recovery_probe_reqs: set[str] = set()
        self._store_recovery_blocked_workers: set[str] = set()
        self._store_recovery_reset_reqs: list[str] = []
        self._store_recovery_generation: dict[str, int] = {}
        self._store_recovery_had_chunks_reqs: set[str] = set()
        self._store_recovery_finished_reqs: set[str] = set()
        self._store_recovery_pending_cleanup: set[str] = set()
        self._producer_peers = {}
        self._reg_isolated = {}
        self._requantize_pending: dict[str, tuple[tuple[int, ...], ...]] = {}
        self._hit_prefix: dict[str, tuple[int, ...]] = {}
        self._immediate_failed_recv_reqs: set[str] = set()
        self._aborted_recv_reqs: set[str] = set()
        self._aborted_chunk_send_reqs: set[str] = set()
        self._aborted_chunk_send_inflight: set[str] = set()
        self._producer_admitted_at: dict[str, float] = {}
        self._store_recovery_blocked_reqs: set[str] = set()
        self._store_recovered_reqs: set[str] = set()
        self._store_recovery_no_write_ranks: dict[str, set[int]] = {}
        self._init_proxy_registration()
        recovery_cfg_enabled = write_recovery_enabled(transfer_cfg)
        topology_supported = write_recovery_topology_supported(vllm_config)
        kv_role = getattr(transfer_cfg, "kv_role", None)
        if kv_role is None:
            kv_role = getattr(_unwrap_push_connector(transfer_cfg), "kv_role", "")
        logger.info(
            "ilu_nixl_push scheduler startup version=%s path=%s kv_role=%s "
            "enable_preoutput_recovery_cfg=%s write_recovery_enabled=%s "
            "topology_supported=%s recovery_router_url=%s "
            "push_registration_max_retries=%s host_staging_producer=%s",
            format_identity(),
            vllm_iluvatar.__file__,
            kv_role,
            recovery_cfg_enabled,
            self._write_recovery_enabled,
            topology_supported,
            redact_router_url(recovery_router_url(transfer_cfg)),
            self._reg_retries,
            self._host_staging_producer,
        )
        if recovery_cfg_enabled and not topology_supported:
            logger.warning(
                "WRITE recovery disabled by topology (PCP/DCP > 1) "
                "kv_role=%s enable_preoutput_recovery_cfg=%s "
                "write_recovery_enabled=%s topology_supported=%s",
                kv_role,
                recovery_cfg_enabled,
                self._write_recovery_enabled,
                topology_supported,
            )

    def on_new_request(self, request) -> None:
        # Fill the producer topology *before* the upstream hooks inspect the
        # request: the base scheduler keys heartbeat/lease tracking off
        # ``remote_request_id`` and the push scheduler indexes ``tp_size``.
        self.on_proxy_new_request(request)
        super().on_new_request(request)

    def set_xfer_handshake_metadata(self, metadata) -> None:
        # The keepalive publishes ``physical_block_size``, which only becomes
        # known once the workers have registered their KV caches, so start (or
        # restart) the registration here rather than in ``__init__``.
        super().set_xfer_handshake_metadata(metadata)
        self.start_proxy_registration()

    def shutdown(self) -> None:
        executor = getattr(self, "_write_recovery_executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            self._write_recovery_executor = None
        self._stop_proxy_registration()
        super().shutdown()

    def _remember_recovery_scope(self, rid: str, scope) -> None:
        wire = scope.to_wire()
        previous = (getattr(self, "_recovery_report_scopes", None) or {}).get(rid)
        if isinstance(previous, dict) and previous.get("route_attempt_id") != wire.get(
            "route_attempt_id"
        ):
            reasons = getattr(self, "_recovery_report_reasons", None)
            if isinstance(reasons, dict):
                reasons.pop(rid, None)
            evidence = getattr(self, "_recovery_report_evidence", None)
            if isinstance(evidence, dict):
                for key in [k for k in evidence if k[0] == rid]:
                    evidence.pop(key, None)
            with self._get_recovery_evidence_lock():
                for attr in (
                    "_recovery_evidence_reported",
                    "_recovery_evidence_inflight",
                    "_recovery_evidence_retries",
                    "_recovery_evidence_permanent",
                    "_recovery_evidence_expired",
                ):
                    mapping = getattr(self, attr, None)
                    if isinstance(mapping, dict):
                        for key in [k for k in mapping if k[0] == rid]:
                            mapping.pop(key, None)
            deadlines = getattr(self, "_recovery_evidence_deadlines", None)
            if isinstance(deadlines, dict):
                deadlines.pop(rid, None)
            epochs = getattr(self, "_recovery_evidence_epochs", None)
            if isinstance(epochs, dict):
                epochs.pop(rid, None)
            for attr in (
                "_write_recovery_failures",
                "_write_recovery_failure_epochs",
            ):
                mapping = getattr(self, attr, None)
                if isinstance(mapping, dict):
                    mapping.pop(rid, None)
        existing_scopes = getattr(self, "_write_recovery_scopes", None)
        previous_wire = (
            existing_scopes.get(rid) if isinstance(existing_scopes, dict) else None
        )
        active_scopes = getattr(self, "_write_recovery_scopes", None)
        if not isinstance(active_scopes, dict):
            active_scopes = {}
            self._write_recovery_scopes = active_scopes
        if len(active_scopes) >= 4096 and rid not in active_scopes:
            active_scopes.pop(next(iter(active_scopes)))
        active_scopes[rid] = wire
        report_scopes = getattr(self, "_recovery_report_scopes", None)
        if not isinstance(report_scopes, dict):
            report_scopes = {}
            self._recovery_report_scopes = report_scopes
        if len(report_scopes) >= 4096 and rid not in report_scopes:
            now = time.perf_counter()
            evict_key = None
            for candidate in report_scopes:
                if not self._recovery_scope_is_protected(candidate, now):
                    evict_key = candidate
                    break
            if evict_key is None:
                evict_key = next(iter(report_scopes))
            report_scopes.pop(evict_key, None)
        report_scopes[rid] = wire
        pending_scopes = getattr(self, "_write_recovery_scope_pending", None)
        if not isinstance(pending_scopes, dict):
            pending_scopes = {}
            self._write_recovery_scope_pending = pending_scopes
        if previous_wire != wire:
            if len(pending_scopes) >= 4096 and rid not in pending_scopes:
                pending_scopes.pop(next(iter(pending_scopes)))
            pending_scopes[rid] = wire

    def _recovery_scope_is_active_request(
        self, rid: str, now: float | None = None
    ) -> bool:
        for attr in (
            "_write_recovery_scopes",
            "_reqs_need_send",
            "_aborted_chunk_send_inflight",
            "_aborted_chunk_send_reqs",
            "_chunk_committed",
            "_chunk_candidates",
            "_newly_finished_push_blocks",
            "_finished_request_blocks",
            "_push_registration_deadlines",
            "_reg_allocations",
            "_push_pending_registrations",
        ):
            container = getattr(self, attr, None)
            if isinstance(container, (dict, set)) and rid in container:
                return True
        inflight_sends = getattr(self, "_recovery_inflight_sends", None)
        if isinstance(inflight_sends, dict) and rid in inflight_sends:
            if now is None:
                now = time.perf_counter()
            if now < inflight_sends[rid]:
                return True
            inflight_sends.pop(rid, None)
        return False

    def _recovery_scope_is_protected(self, rid: str, now: float) -> bool:
        if self._recovery_scope_is_active_request(rid, now):
            return True
        reasons = getattr(self, "_recovery_report_reasons", None)
        if not isinstance(reasons, dict) or rid not in reasons:
            return False
        deadlines = getattr(self, "_recovery_evidence_deadlines", None)
        deadline = deadlines.get(rid) if isinstance(deadlines, dict) else None
        if deadline is not None and now >= deadline:
            return False
        _raw_reason, epoch = reasons[rid]
        return not self._is_recovery_evidence_finalized(rid, str(epoch or ""))

    def _is_recovery_evidence_finalized(
        self, rid: str, epoch: str, *, lock_held: bool = False
    ) -> bool:
        ep = str(epoch or "")
        leg = self._recovery_report_leg().value
        key = (rid, leg)

        def _check() -> bool:
            expired = getattr(self, "_recovery_evidence_expired", None)
            if (
                isinstance(expired, dict)
                and key in expired
                and (not ep or expired[key] == ep)
            ):
                return True
            permanent = getattr(self, "_recovery_evidence_permanent", None)
            if (
                isinstance(permanent, dict)
                and key in permanent
                and (not ep or permanent[key] == ep)
            ):
                return True
            reported = getattr(self, "_recovery_evidence_reported", None)
            if isinstance(reported, dict):
                prev = reported.get(key)
                if (
                    prev is not None
                    and prev[1] == "terminated"
                    and (not ep or prev[0] == ep)
                ):
                    return True
            return False

        if lock_held:
            return _check()
        with self._get_recovery_evidence_lock():
            return _check()

    def _retire_recovery_evidence_entry(
        self,
        rid: str,
        leg: str,
        epoch: str,
        *,
        mark_expired: bool,
        lock_held: bool = False,
    ) -> None:
        ep = str(epoch or "")
        reasons = getattr(self, "_recovery_report_reasons", None)
        if isinstance(reasons, dict):
            current = reasons.get(rid)
            if current is not None and str(current[1] or "") == ep:
                reasons.pop(rid, None)
        deadlines = getattr(self, "_recovery_evidence_deadlines", None)
        if isinstance(deadlines, dict) and (
            not isinstance(reasons, dict) or rid not in reasons
        ):
            deadlines.pop(rid, None)
        epochs = getattr(self, "_recovery_evidence_epochs", None)
        if isinstance(epochs, dict) and epochs.get(rid) == ep:
            epochs.pop(rid, None)
        evidence = getattr(self, "_recovery_report_evidence", None)
        if isinstance(evidence, dict):
            evidence.pop((rid, ep), None)
        scopes = getattr(self, "_recovery_report_scopes", None)
        if (
            isinstance(scopes, dict)
            and rid in scopes
            and (not isinstance(reasons, dict) or rid not in reasons)
            and not self._recovery_scope_is_active_request(rid)
        ):
            scopes.pop(rid, None)
        key = (rid, leg)

        def _update_locked() -> None:
            retries = getattr(self, "_recovery_evidence_retries", None)
            if isinstance(retries, dict):
                retry_info = retries.get(key)
                if retry_info is not None and retry_info[0] == ep:
                    retries.pop(key, None)
            if mark_expired:
                expired = getattr(self, "_recovery_evidence_expired", None)
                if not isinstance(expired, dict):
                    expired = {}
                    self._recovery_evidence_expired = expired
                if len(expired) >= 4096 and key not in expired:
                    expired.pop(next(iter(expired)))
                expired[key] = ep

        if lock_held:
            _update_locked()
        else:
            with self._get_recovery_evidence_lock():
                _update_locked()

    def _resolve_producer_request_id(
        self, request_id: str, params: dict[str, Any]
    ) -> str | None:
        """Return exact remote_request_id if provided, else base ID if derived on D."""
        remote_req_id = params.get("remote_request_id")
        if not remote_req_id:
            return None
        derived = getattr(self, "_derived_remote_request_ids", None)
        if isinstance(derived, set) and request_id in derived:
            return get_base_request_id(str(remote_req_id))
        return str(remote_req_id)

    def _stage_release_only_registration(
        self,
        request_id: str,
        params: dict | None,
        *,
        cancel_active_recv: bool = False,
    ) -> None:
        """Stage a release-only or cancel PUSH_REG to P."""
        if not params:
            return
        remote_engine_id = params.get("remote_engine_id")
        remote_host = params.get("remote_host")
        remote_port = params.get("remote_port")
        remote_tp_size = params.get("tp_size")
        if (
            remote_engine_id is None
            or remote_host is None
            or remote_port is None
            or remote_tp_size is None
        ):
            return
        decode_pp_size = self.vllm_config.parallel_config.pipeline_parallel_size
        reg: dict[str, Any] = {
            "request_id": request_id,
            "decode_engine_id": self.engine_id,
            "decode_host": self.side_channel_host,
            "decode_port": self.side_channel_port,
            "decode_tp_size": (self.vllm_config.parallel_config.tensor_parallel_size),
            "decode_dcp_size": (
                self.vllm_config.parallel_config.decode_context_parallel_size
            ),
            "decode_pp_size": params.get("decode_pp_size", decode_pp_size),
            "decode_pp_split": params.get("decode_pp_split") or self._pp_split,
            "local_block_ids": (),
            "notify_release_only": True,
            "remote_engine_id": remote_engine_id,
            "remote_host": remote_host,
            "remote_port": int(remote_port),
            "remote_tp_size": int(remote_tp_size),
            "remote_dcp_size": int(params.get("dcp_size", 1)),
            "remote_pp_size": int(params.get("pp_size", 1)),
            "remote_pp_split": params.get("pp_split", "") or "",
        }
        if cancel_active_recv:
            reg["cancel_active_recv"] = True
            active = getattr(self, "_reg_allocations", {}).get(request_id)
            if active:
                reg["allocation_epoch"] = active[0]
                reg["producer_request_id"] = self._resolve_producer_request_id(
                    request_id, params
                )
        self._push_pending_registrations[request_id] = reg
        staged_map = getattr(self, "_pending_reg_staged_at", None)
        if not isinstance(staged_map, dict):
            staged_map = {}
            self._pending_reg_staged_at = staged_map
        staged_map[request_id] = time.monotonic()

    def _stage_failed_decode_recv(
        self,
        request,
        blocks,
        params: dict,
        missing_fields: list[str],
        prefix_state,
    ) -> None:
        """Fail a decode recv immediately when remote P topology is unavailable.

        This avoids crashing ``EngineCore`` with ``KeyError`` in upstream
        ``NixlPushConnectorScheduler.update_state_after_alloc`` when an
        in-flight decode request races with a producer disconnect that evicted
        ``_proxy_meta_cache`` and removed the node from the PD proxy.
        """
        req_id = request.request_id
        if prefix_state is not None:
            prefix_state.requests.pop(req_id, None)
        self._stop_heartbeat(req_id)

        local_block_ids = blocks.get_unhashed_block_ids_all_groups()
        local_block_ids = self.get_exchange_clipped_blocks(local_block_ids)

        # Ensure ``add_new_req_to_recv`` can build ``RemoteMeta`` safely so the
        # worker registers ``_recving_metadata[req_id]`` and reports
        # ``failed_recving`` on the next step without stalling the request in
        # ``WAITING_FOR_REMOTE_KVS``.
        params["remote_block_ids"] = ()
        params["remote_engine_id"] = str(params.get("remote_engine_id") or "")
        params["remote_request_id"] = str(params.get("remote_request_id") or req_id)
        params["remote_host"] = str(params.get("remote_host") or "")
        raw_port = params.get("remote_port")
        try:
            params["remote_port"] = int(raw_port) if raw_port else 0
        except (TypeError, ValueError):
            params["remote_port"] = 0
        if not params.get("tp_size"):
            params.pop("tp_size", None)

        # Mark ``awaiting_kvs=True`` so ``push_worker.start_load_kv`` never
        # drops the request from ``reqs_to_recv`` (even if ``local_block_ids``
        # is empty after clipping) before ``failed_recv_reqs`` settles it.
        self._reqs_need_recv[req_id] = (request, local_block_ids, (), True)
        params["do_remote_prefill"] = False

        failed_reqs = getattr(self, "_immediate_failed_recv_reqs", None)
        if not isinstance(failed_reqs, set):
            failed_reqs = set()
            self._immediate_failed_recv_reqs = failed_reqs
        failed_reqs.add(req_id)

        logger.warning(
            "[push] D failing request %s immediately: missing remote producer "
            "topology field(s) %s (remote_engine_id=%s); peer likely "
            "disconnected before request reached scheduler.",
            req_id,
            missing_fields,
            params.get("remote_engine_id"),
        )

    @cached_property
    def _sequenced_pp_layout(self):
        """Only models declaring shared-group PP capability support PP writers."""
        config = self.vllm_config
        if getattr(config.kv_transfer_config, "kv_role", None) != "kv_consumer":
            return None
        capability = resolve_logical_kv_capability(config)
        if capability is None:
            return None
        layout = capability.layout
        if not (
            layout
            and getattr(layout, "swa_bounded_replay", False)
            and getattr(layout, "kv_source_layers", ())
        ):
            return None
        capability.validate_decode_pp_split(config, pp_split=self._pp_split)
        return layout

    def _can_sequence_registration(self, pending):
        if not getattr(self, "_reg_retries", 0) or not tp_sizes_compatible(
            int(pending["decode_tp_size"]), int(pending["remote_tp_size"])
        ):
            return False
        pp_size = self.vllm_config.parallel_config.pipeline_parallel_size
        if pp_size == 1:
            return True
        layout = self._sequenced_pp_layout
        if layout is None or pending["decode_pp_split"] != self._pp_split:
            return False
        try:
            counts = [int(n) for n in pending["remote_pp_split"].split(",")]
            return (
                int(pending["decode_pp_size"]) == pp_size
                and len(counts) == int(pending["remote_pp_size"])
                and all(n > 0 for n in counts)
                and sum(counts)
                in (layout.num_hidden_layers, max(layout.kv_source_layers) + 1)
            )
        except (AttributeError, TypeError, ValueError):
            return False

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int):
        self._record_remote_decode(request)
        prefix_state = getattr(self, "prefix_state", None)
        if prefix_state is not None:
            prefix_state.allocated(request, blocks, num_external_tokens)
        params = request.kv_transfer_params
        if params and getattr(self, "_write_recovery_enabled", False):
            scope = parse_recovery_scope(
                params,
                router_url=recovery_router_url(
                    getattr(
                        getattr(self, "vllm_config", None), "kv_transfer_config", None
                    )
                ),
            )
            if scope is not None:
                self._remember_recovery_scope(request.request_id, scope)
        if params and params.get("do_remote_decode"):
            admitted = getattr(self, "_producer_admitted_at", None)
            if not isinstance(admitted, dict):
                admitted = {}
                self._producer_admitted_at = admitted
            admitted.setdefault(request.request_id, time.perf_counter())
        if params and params.get("do_remote_decode") and params.get("remote_engine_id"):
            if not hasattr(self, "_producer_peers"):
                self._producer_peers = {}
            self._producer_peers[request.request_id] = params["remote_engine_id"]
        is_decode_registration = params is not None and params.get("do_remote_prefill")
        if is_decode_registration and num_external_tokens > 0:
            missing_fields = [
                key
                for key in (
                    "remote_engine_id",
                    "remote_host",
                    "remote_port",
                    "tp_size",
                )
                if not params.get(key)
            ]
            if missing_fields:
                self._stage_failed_decode_recv(
                    request, blocks, params, missing_fields, prefix_state
                )
                return
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if (
            self._host_staging_producer
            and params is not None
            and params.get("do_remote_decode")
        ):
            self._reqs_need_save.pop(request.request_id, None)

        self._maybe_note_chunk_candidate(request)
        self._maybe_note_stale_pool_blocks(request, blocks)
        if not is_decode_registration:
            return
        pending = self._push_pending_registrations.get(request.request_id)
        if pending is None:
            if num_external_tokens <= 0 and params is not None:
                self._stage_release_only_registration(request.request_id, params)
                self._stop_heartbeat(request.request_id)
                self.note_store_recovery_blocked((request.request_id,))
                params["do_remote_prefill"] = False
                logger.info(
                    "[push] D full prefix-cache hit for %s: staged release-only PUSH_REG",
                    request.request_id,
                )
                return
            if (
                prefix_state is not None
                and request.request_id not in self._reqs_need_recv
            ):
                prefix_state.requests.pop(request.request_id, None)
            logger.warning(
                "[push] D skip PUSH_REG %s: external_tokens=%d "
                "(stock did not stage registration)",
                request.request_id,
                num_external_tokens,
            )
            return
        block_starts = self.compute_remote_block_starts(blocks)
        self._remote_block_starts[request.request_id] = block_starts
        pending["remote_block_starts"] = block_starts
        allocation_epoch = uuid.uuid4().hex
        pending["allocation_epoch"] = allocation_epoch
        # Legacy receives use the same local safety accounting. The allocation
        # token goes on the wire only when the negotiated protocol supports it.
        self._reg_allocations[request.request_id] = (
            allocation_epoch,
            tuple(
                b
                for group in blocks.blocks
                for b in group
                if not b.is_null and b.block_hash is None
            ),
        )
        by_epoch = getattr(self, "_reg_allocations_by_epoch", None)
        if not isinstance(by_epoch, dict):
            by_epoch = {}
            self._reg_allocations_by_epoch = by_epoch
        by_epoch[(request.request_id, allocation_epoch)] = self._reg_allocations[
            request.request_id
        ][1]
        staged_map = getattr(self, "_pending_reg_staged_at", None)
        if not isinstance(staged_map, dict):
            staged_map = {}
            self._pending_reg_staged_at = staged_map
        staged_map[request.request_id] = time.monotonic()
        logger.info(
            "[push] D staged PUSH_REG %s: external_tokens=%d "
            "local_block_groups=%s remote_block_starts=%s",
            request.request_id,
            num_external_tokens,
            [len(group) for group in pending.get("local_block_ids", ())],
            block_starts,
        )
        pending["remote_dcp_size"] = int(params.get("dcp_size", 1))
        pending["remote_pp_size"] = int(params.get("pp_size", 1))
        pending["remote_pp_split"] = params.get("pp_split", "") or ""
        decode_pp_size = self.vllm_config.parallel_config.pipeline_parallel_size
        pending["decode_dcp_size"] = (
            self.vllm_config.parallel_config.decode_context_parallel_size
        )
        pending["decode_pp_size"] = decode_pp_size
        pending["decode_pp_split"] = self._pp_split
        params_decode_pp_size = params.get("decode_pp_size")
        params_decode_pp_split = params.get("decode_pp_split")
        if params_decode_pp_size is not None:
            pending["decode_pp_size"] = params_decode_pp_size
        if params_decode_pp_split:
            pending["decode_pp_split"] = params_decode_pp_split
        # Every PP/TP worker in this decoder receives the same allocation
        # epoch. Only the elected publisher can retransmit each registration.
        if self._can_sequence_registration(pending):
            self._reg_seq += 1
            pending["reg_seq"] = self._reg_seq
            pending["reg_epoch"] = allocation_epoch
            pending["producer_request_id"] = self._resolve_producer_request_id(
                request.request_id, params
            )
        if getattr(self, "_write_recovery_enabled", False):
            scope = parse_recovery_scope(
                params,
                router_url=recovery_router_url(
                    getattr(
                        getattr(self, "vllm_config", None), "kv_transfer_config", None
                    )
                ),
            )
            if scope is not None:
                self._remember_recovery_scope(request.request_id, scope)
            if pending.get("reg_epoch"):
                templates = getattr(self, "_reg_registration_templates", None)
                if not isinstance(templates, dict):
                    templates = {}
                    self._reg_registration_templates = templates
                if len(templates) >= 4096:
                    templates.pop(next(iter(templates)))
                templates[request.request_id] = dict(pending)

    # --- Chunked-bulk (P side, including Hybrid Split-Cadence Mamba) --- #

    def _maybe_note_chunk_candidate(self, request) -> None:
        """Record a P-side chunked-bulk candidate (both pure-Attention and Hybrid Mamba)."""
        if request.request_id in self._chunk_candidates:
            return
        params = request.kv_transfer_params
        if params is None or not params.get("do_remote_decode"):
            return
        if self.use_host_buffer and not self._host_staging_producer:
            return
        token_ids = request.prompt_token_ids or []
        if params.get("_p_side_truncated"):
            prefill_tokens = len(token_ids)
        else:
            prefill_tokens = self._get_remote_prefill_token_count(len(token_ids))
        num_compute_groups = len(self._chunk_block_sizes)
        self._chunk_candidates[request.request_id] = {
            "prefill_tokens": prefill_tokens,
            "remote_engine_id": params.get("remote_engine_id"),
            "next_chunk_index": 0,
            "emitted_tokens": 0,
            "emitted_target_blocks": [0] * num_compute_groups,
            "emitted_quant_blocks": [0] * num_compute_groups,
        }

    def _maybe_note_stale_pool_blocks(self, request, blocks) -> None:
        if self._pool_dir is None:
            return
        params = request.kv_transfer_params
        if params is None or not params.get("do_remote_decode"):
            return
        request_id = request.request_id
        self._hit_prefix.setdefault(request_id, self._pool_dir.hit_prefix(blocks))
        stale = self._pool_dir.stale_hits(blocks)
        if any(stale):
            self._requantize_pending[request_id] = _union_block_groups(
                self._requantize_pending.get(request_id), stale
            )
        recorded = getattr(self, "_pool_recorded_blocks", None)
        if not isinstance(recorded, dict):
            recorded = {}
            self._pool_recorded_blocks = recorded
        if len(recorded) >= 4096 and request_id not in recorded:
            recorded.pop(next(iter(recorded)))
        per_group: list[tuple[int, tuple[int, ...]]] = []
        for g_idx, group in enumerate(getattr(blocks, "blocks", ())):
            ids = tuple(
                int(block.block_id)
                for block in group
                if not getattr(block, "is_null", False)
                and getattr(block, "block_hash", None) is not None
            )
            if ids:
                per_group.append((g_idx, ids))
        recorded[request_id] = tuple(per_group)
        self._pool_dir.record(blocks)

    def _invalidate_pool_claims(self, req_id: str) -> None:
        recorded = getattr(self, "_pool_recorded_blocks", None)
        if not isinstance(recorded, dict):
            return
        entries = recorded.pop(req_id, None)
        if self._pool_dir is None or not entries:
            return
        for g_idx, ids in entries:
            self._pool_dir.invalidate_blocks(g_idx, ids)

    # --- Scoped Store load recovery (AILFP-76) --- #

    def note_store_recovery_blocked(self, req_ids) -> None:
        values = {rid for rid in req_ids or () if isinstance(rid, str) and rid}
        if not values:
            return
        blocked = getattr(self, "_store_recovery_blocked_reqs", None)
        if not isinstance(blocked, set):
            blocked = set()
            self._store_recovery_blocked_reqs = blocked
        blocked.update(values)

    def note_store_recovery_no_write(self, ranks_by_req) -> None:
        """Record worker-rank proofs that a recovered request never wrote."""
        target = getattr(self, "_store_recovery_no_write_ranks", None)
        if not isinstance(target, dict):
            target = {}
            self._store_recovery_no_write_ranks = target
        for rid, ranks in (ranks_by_req or {}).items():
            if not isinstance(rid, str) or not rid:
                continue
            if not isinstance(ranks, (set, frozenset, list, tuple)):
                continue
            valid = {
                int(rank)
                for rank in ranks
                if isinstance(rank, int) and not isinstance(rank, bool)
            }
            if valid:
                target.setdefault(rid, set()).update(valid)

    def _store_recovery_expected_ranks(self) -> int:
        vllm_config = getattr(self, "vllm_config", None)
        parallel = getattr(vllm_config, "parallel_config", None)
        tp = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
        pp = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
        pcp = int(getattr(parallel, "prefill_context_parallel_size", 1) or 1)
        dcp = int(getattr(parallel, "decode_context_parallel_size", 1) or 1)
        # A non-sharded producer ignores all PCP replicas except rank zero.
        return max(1, tp * pp * (pcp if dcp > 1 else 1))

    def _write_recovery_expected_ranks(self) -> int:
        if not write_recovery_topology_supported(getattr(self, "vllm_config", None)):
            return 0
        parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        tp = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
        pp = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
        return max(1, tp * pp)

    def _store_recovery_no_write_confirmed(self, req_id: str) -> bool:
        ranks_map = getattr(self, "_store_recovery_no_write_ranks", None)
        if not isinstance(ranks_map, dict):
            return False
        ranks = ranks_map.get(req_id)
        if not isinstance(ranks, set):
            return False
        return all(
            rank in ranks for rank in range(self._store_recovery_expected_ranks())
        )

    def _store_recovery_budget_ok(self, req_id: str) -> bool:
        admitted = getattr(self, "_producer_admitted_at", None)
        if not isinstance(admitted, dict) or req_id not in admitted:
            return False
        timeout = float(getattr(self, "_push_registration_timeout", 480.0))
        lease = float(getattr(self, "_kv_lease_duration", 30))
        margin = max(lease, 60.0)
        elapsed = time.perf_counter() - float(admitted[req_id])
        return elapsed + margin < timeout

    def can_recover_store_load(self, req_id: str) -> bool:
        # Host-wire staging uses source GPU blocks and host-pool rows
        # asynchronously, even before an RDMA WRITE starts. The recovery
        # guard's no-WRITE confirmation cannot prove staging has drained.
        # Preserve the default failure policy for this producer mode.
        if self._host_staging_producer:
            return False
        blocked = getattr(self, "_store_recovery_blocked_reqs", None)
        if isinstance(blocked, set) and req_id in blocked:
            return False
        candidates = getattr(self, "_chunk_candidates", None)
        if not isinstance(candidates, dict):
            return False
        candidate = candidates.get(req_id)
        if not isinstance(candidate, dict):
            return False
        committed = getattr(self, "_chunk_committed", None)
        if isinstance(committed, set) and req_id in committed:
            return False
        for attr in (
            "_reqs_need_send",
            "_finished_request_blocks",
            "_newly_finished_push_blocks",
            "_chunk_blocks",
        ):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict) and req_id in mapping:
                return False
        for attr in ("_aborted_chunk_send_reqs", "_reqs_not_processed"):
            pending = getattr(self, attr, None)
            if isinstance(pending, set) and req_id in pending:
                return False
        if candidate.get("next_chunk_index", 0) != 0:
            return False
        if candidate.get("emitted_tokens", 0) != 0:
            return False
        if any(candidate.get("emitted_target_blocks") or ()):
            return False
        if any(candidate.get("emitted_quant_blocks") or ()):
            return False
        return self._store_recovery_budget_ok(req_id)

    def on_store_load_recovered(self, req_id: str) -> None:
        recovered = getattr(self, "_store_recovered_reqs", None)
        if not isinstance(recovered, set):
            recovered = set()
            self._store_recovered_reqs = recovered
        recovered.add(req_id)
        no_write_ranks = getattr(self, "_store_recovery_no_write_ranks", None)
        if isinstance(no_write_ranks, dict):
            no_write_ranks.pop(req_id, None)
        for attr in ("_hit_prefix", "_requantize_pending", "_chunk_blocks"):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict):
                mapping.pop(req_id, None)
        blocked = getattr(self, "_store_recovery_blocked_reqs", None)
        if isinstance(blocked, set):
            blocked.discard(req_id)
        fenced = getattr(self, "_store_recovery_fenced", None)
        if isinstance(fenced, set):
            fenced.discard(req_id)
        probes = getattr(self, "_store_recovery_probe_reqs", None)
        if isinstance(probes, set):
            probes.discard(req_id)
        fences = getattr(self, "_store_recovery_probe_fences", None)
        if isinstance(fences, dict):
            fences.pop(req_id, None)
        gate_states = getattr(self, "_store_recovery_gate_states", None)
        if isinstance(gate_states, dict):
            gate_states.pop(req_id, None)
        for attr in (
            "_store_recovery_had_chunks_reqs",
            "_store_recovery_finished_reqs",
            "_store_recovery_pending_cleanup",
        ):
            pending = getattr(self, attr, None)
            if isinstance(pending, set):
                pending.discard(req_id)
        generations = getattr(self, "_store_recovery_generation", None)
        if isinstance(generations, dict):
            generations[req_id] = int(generations.get(req_id, 0) or 0) + 1
        resets = getattr(self, "_store_recovery_reset_reqs", None)
        if isinstance(resets, list) and req_id not in resets:
            resets.append(req_id)
        self._invalidate_pool_claims(req_id)
        committed = getattr(self, "_chunk_committed", None)
        if isinstance(committed, set):
            committed.discard(req_id)
        candidates = getattr(self, "_chunk_candidates", None)
        if not isinstance(candidates, dict):
            return
        candidate = candidates.get(req_id)
        if not isinstance(candidate, dict):
            return
        num_groups = len(getattr(self, "_chunk_block_sizes", ()) or ())
        if num_groups <= 0:
            num_groups = len(candidate.get("emitted_target_blocks") or ())
        candidate["next_chunk_index"] = 0
        candidate["emitted_tokens"] = 0
        candidate["emitted_target_blocks"] = [0] * num_groups
        candidate["emitted_quant_blocks"] = [0] * num_groups

    def _store_recovery_gate_active_for_eviction(self, req_id: str) -> bool:
        probes = getattr(self, "_store_recovery_probe_reqs", None)
        if isinstance(probes, set) and req_id in probes:
            return True
        fences = getattr(self, "_store_recovery_probe_fences", None)
        if isinstance(fences, dict) and req_id in fences:
            return True
        fenced = getattr(self, "_store_recovery_fenced", None)
        if isinstance(fenced, set) and req_id in fenced:
            return True
        pending_cleanup = getattr(self, "_store_recovery_pending_cleanup", None)
        return isinstance(pending_cleanup, set) and req_id in pending_cleanup

    def _evict_store_recovery_inactive(self, container: set[str]) -> bool:
        for stale in list(container):
            if not self._store_recovery_gate_active_for_eviction(stale):
                container.discard(stale)
                return True
        return False

    def _store_recovery_had_chunks(
        self, req_id: str, *, include_fenced: bool = True
    ) -> bool:
        had_chunks = getattr(self, "_store_recovery_had_chunks_reqs", None)
        if isinstance(had_chunks, set) and req_id in had_chunks:
            return True
        for attr in (
            "_store_recovery_probe_reqs",
            "_store_recovery_fenced",
        ):
            if attr == "_store_recovery_fenced" and not include_fenced:
                continue
            container = getattr(self, attr, None)
            if isinstance(container, set) and req_id in container:
                return True
        fences = getattr(self, "_store_recovery_probe_fences", None)
        if isinstance(fences, dict) and req_id in fences:
            return True
        committed = getattr(self, "_chunk_committed", None)
        if isinstance(committed, set) and req_id in committed:
            return True
        for attr in (
            "_reqs_need_send",
            "_finished_request_blocks",
            "_newly_finished_push_blocks",
            "_chunk_blocks",
        ):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict) and req_id in mapping:
                return True
        candidate = getattr(self, "_chunk_candidates", {}).get(req_id)
        return isinstance(candidate, dict) and (
            candidate.get("next_chunk_index", 0) != 0
            or candidate.get("emitted_tokens", 0) != 0
            or any(candidate.get("emitted_target_blocks") or ())
            or any(candidate.get("emitted_quant_blocks") or ())
        )

    def store_load_recovery_gate(self, req_id: str) -> str:
        """Atomically fence new chunk arming and report Host Staging safety.

        Returns ``safe`` / ``drained`` / ``isolated`` / ``pending`` / ``blocked``.
        ``pending`` is polled on later scheduler steps; ``isolated`` is returned
        only when an injected isolation provider proves the old target/source is
        quarantined; otherwise unsafe unproven drains report ``blocked``.
        """
        if not getattr(self, "_write_recovery_enabled", False):
            return "safe" if self.can_recover_store_load(req_id) else "blocked"
        fenced = getattr(self, "_store_recovery_fenced", None)
        if not isinstance(fenced, set):
            fenced = set()
            self._store_recovery_fenced = fenced
        was_fenced = req_id in fenced
        fenced.add(req_id)
        if not was_fenced:
            logger.warning(
                "PUSH_REG store recovery gate fence req_id=%s state=fenced",
                req_id,
            )
        gate_states = getattr(self, "_store_recovery_gate_states", None)
        if not isinstance(gate_states, dict):
            gate_states = {}
            self._store_recovery_gate_states = gate_states
        cached = gate_states.get(req_id)
        if cached == "blocked":
            return "blocked"
        deadline = (getattr(self, "_push_registration_deadlines", None) or {}).get(
            req_id
        )
        if deadline is not None and time.perf_counter() >= deadline:
            gate_states[req_id] = "blocked"
            logger.warning(
                "PUSH_REG store recovery gate blocked req_id=%s state=blocked "
                "reason=deadline",
                req_id,
            )
            return "blocked"
        admitted = getattr(self, "_producer_admitted_at", None)
        if (
            isinstance(admitted, dict)
            and req_id in admitted
            and not self._store_recovery_budget_ok(req_id)
        ):
            gate_states[req_id] = "blocked"
            logger.warning(
                "PUSH_REG store recovery gate blocked req_id=%s state=blocked "
                "reason=budget",
                req_id,
            )
            return "blocked"
        had_chunks = self._store_recovery_had_chunks(req_id, include_fenced=was_fenced)
        if had_chunks:
            had_reqs = getattr(self, "_store_recovery_had_chunks_reqs", None)
            if isinstance(had_reqs, set):
                if len(had_reqs) >= 4096 and req_id not in had_reqs:
                    self._evict_store_recovery_inactive(had_reqs)
                had_reqs.add(req_id)
        candidates = getattr(self, "_chunk_candidates", None)
        if isinstance(candidates, dict):
            candidates.pop(req_id, None)
        blocks = getattr(self, "_chunk_blocks", None)
        if isinstance(blocks, dict):
            blocks.pop(req_id, None)
        if not had_chunks:
            return "safe"
        if cached in ("drained", "isolated", "safe"):
            return cached
        provider = getattr(self, "_store_recovery_isolation_provider", None)
        if callable(provider):
            try:
                if provider(req_id):
                    gate_states[req_id] = "isolated"
                    return "isolated"
            except Exception:
                gate_states[req_id] = "blocked"
                logger.warning(
                    "PUSH_REG store recovery gate blocked req_id=%s state=blocked "
                    "reason=provider_error",
                    req_id,
                )
                return "blocked"
        probes = getattr(self, "_store_recovery_probe_reqs", None)
        if not isinstance(probes, set):
            probes = set()
            self._store_recovery_probe_reqs = probes
        fences = getattr(self, "_store_recovery_probe_fences", None)
        if not isinstance(fences, dict):
            fences = {}
            self._store_recovery_probe_fences = fences
        if req_id not in fences:
            seq = int(getattr(self, "_store_recovery_probe_fence_seq", 0) or 0) + 1
            self._store_recovery_probe_fence_seq = seq
            if len(fences) >= 4096:
                for stale_rid in list(fences):
                    if stale_rid not in probes:
                        fences.pop(stale_rid, None)
                        break
            fences[req_id] = seq
            logger.warning(
                "PUSH_REG store recovery gate probe req_id=%s fence=%s state=%s",
                req_id,
                seq,
                cached or "pending",
            )
        probes.add(req_id)
        return cached or "pending"

    def on_store_load_recovery_blocked(self, req_id: str) -> None:
        self.note_store_recovery_blocked([req_id])
        fenced = getattr(self, "_store_recovery_fenced", None)
        if not isinstance(fenced, set):
            fenced = set()
            self._store_recovery_fenced = fenced
        fenced.add(req_id)
        gate_states = getattr(self, "_store_recovery_gate_states", None)
        if not isinstance(gate_states, dict):
            gate_states = {}
            self._store_recovery_gate_states = gate_states
        previous = gate_states.get(req_id)
        gate_states[req_id] = "blocked"
        if previous != "blocked":
            logger.warning(
                "PUSH_REG store recovery blocked req_id=%s state=blocked reason=worker",
                req_id,
            )
        probes = getattr(self, "_store_recovery_probe_reqs", None)
        if isinstance(probes, set):
            probes.discard(req_id)
        fences = getattr(self, "_store_recovery_probe_fences", None)
        if isinstance(fences, dict):
            fences.pop(req_id, None)
        blocked_workers = getattr(self, "_store_recovery_blocked_workers", None)
        if not isinstance(blocked_workers, set):
            blocked_workers = set()
            self._store_recovery_blocked_workers = blocked_workers
        blocked_workers.add(req_id)
        pending_cleanup = getattr(self, "_store_recovery_pending_cleanup", None)
        if isinstance(pending_cleanup, set):
            pending_cleanup.add(req_id)
        self._invalidate_pool_claims(req_id)
        candidates = getattr(self, "_chunk_candidates", None)
        if isinstance(candidates, dict):
            candidates.pop(req_id, None)
        blocks = getattr(self, "_chunk_blocks", None)
        if isinstance(blocks, dict):
            blocks.pop(req_id, None)

    def _accumulate_chunk_blocks(self, request_id: str, new_block_ids) -> None:
        if new_block_ids is None:
            return
        acc = self._chunk_blocks.get(request_id)
        if acc is None:
            acc = [list(grp) for grp in new_block_ids]
            self._chunk_blocks[request_id] = acc
            return
        for group_idx, group_new in enumerate(new_block_ids):
            if group_idx < len(acc):
                acc[group_idx].extend(group_new)

    def _is_tail_only_xfer_group(self, xfer_idx: int) -> bool:
        """Return True for running-state / circular scratch groups piggybacked on final chunk."""
        ssm_blocks = getattr(self, "_ssm_spec_blocks", ())
        if xfer_idx < len(ssm_blocks) and ssm_blocks[xfer_idx] is not None:
            return True
        mamba_groups = getattr(self, "_mamba_xfer_groups", ())
        if xfer_idx < len(mamba_groups) and mamba_groups[xfer_idx]:
            return True
        kpool_groups = getattr(self, "_kpool_tail_xfer_groups", ())
        if xfer_idx < len(kpool_groups) and kpool_groups[xfer_idx]:
            return True
        ilu_clips = getattr(self, "_ilu_group_clips", ())
        return xfer_idx < len(ilu_clips) and ilu_clips[xfer_idx] == slice(0, 1)

    def _clip_tail_only_group_blocks(
        self, xfer_idx: int, group_blocks: list[int], page_ratio: int
    ) -> list[int]:
        """Clip running-state Mamba / KpoolTail / CircularBuffer blocks for final-chunk emission."""
        if not group_blocks:
            return []
        ilu_clips = getattr(self, "_ilu_group_clips", ())
        if xfer_idx < len(ilu_clips) and ilu_clips[xfer_idx] == slice(0, 1):
            return _encode_wire_page_ids(group_blocks, page_ratio, 0, page_ratio)

        kpool_groups = getattr(self, "_kpool_tail_xfer_groups", ())
        blocks_per_sw = getattr(self, "blocks_per_sw", ())
        if xfer_idx < len(kpool_groups) and kpool_groups[xfer_idx]:
            n_sw = (
                blocks_per_sw[xfer_idx]
                if xfer_idx < len(blocks_per_sw) and blocks_per_sw[xfer_idx] > 0
                else 1
            )
            return list(group_blocks[-n_sw:])

        ssm_blocks = getattr(self, "_ssm_spec_blocks", ())
        clipped = list(group_blocks)
        if xfer_idx < len(ssm_blocks) and ssm_blocks[xfer_idx] is not None:
            n_spec_cfg = ssm_blocks[xfer_idx]
            if n_spec_cfg:
                n_spec = min(n_spec_cfg, len(clipped) - 1)
                if n_spec > 0:
                    clipped = clipped[:-n_spec]
            if not getattr(self, "_ssm_state_slots_are_positional", False):
                clipped = clipped[-1:]
            return clipped

        return list(group_blocks[-1:])

    def _xfer_group_allows_empty_chunk(
        self, xfer_idx: int, *, is_last_chunk: bool
    ) -> bool:
        ilu_clips = getattr(self, "_ilu_group_clips", ())
        if xfer_idx < len(ilu_clips) and ilu_clips[xfer_idx] == slice(0, 0):
            return True
        if not is_last_chunk and self._is_tail_only_xfer_group(xfer_idx):
            return True
        if xfer_idx < len(self._transfer_group_ids):
            gid = self._transfer_group_ids[xfer_idx]
            if (
                gid < len(self._wire_sliding_windows)
                and self._wire_sliding_windows[gid] > 0
            ):
                return True
        # Under Write-Once sealed blocks, a group with larger block_size may
        # seal 0 blocks on an intermediate chunk while a smaller-block group seals >=1.
        return not is_last_chunk

    def _maybe_emit_chunk(
        self,
        meta,
        request_id: str,
        num_scheduled_tokens: int,
        num_computed_tokens: int,
        new_block_ids,
    ) -> None:
        candidate = self._chunk_candidates.get(request_id)
        if candidate is None or num_scheduled_tokens <= 0:
            return
        if request_id in getattr(self, "_store_recovery_fenced", ()):
            return
        recovered = getattr(self, "_store_recovered_reqs", None)
        if isinstance(recovered, set) and request_id in recovered:
            blocked = getattr(self, "_store_recovery_blocked_reqs", None)
            if (isinstance(blocked, set) and request_id in blocked) or (
                not self._store_recovery_budget_ok(request_id)
            ):
                return

        chunk_end = min(
            num_computed_tokens + num_scheduled_tokens,
            candidate["prefill_tokens"],
        )
        chunk_start = candidate.get("emitted_tokens", 0)
        if chunk_end <= chunk_start:
            return
        is_last_chunk = chunk_end >= candidate["prefill_tokens"]

        # P0-3 Short-request single-step fast path: skip _chunk_blocks dict
        # allocation & list copying when the entire prompt finishes in one step.
        single_step_fast_path = (
            is_last_chunk
            and candidate.get("next_chunk_index", 0) == 0
            and request_id not in self._chunk_blocks
            and new_block_ids is not None
        )
        if single_step_fast_path:
            full_block_ids = [list(grp) for grp in new_block_ids]
        else:
            self._accumulate_chunk_blocks(request_id, new_block_ids)
            full_block_ids = self._chunk_blocks.get(request_id)
        if not full_block_ids:
            return

        block_sizes = getattr(self, "_chunk_block_sizes", None)
        if not block_sizes:
            block_sizes = [getattr(self, "block_size", 16)] * len(full_block_ids)
        ilu_clips = getattr(self, "_ilu_group_clips", ())
        group_to_xfer = getattr(self, "_group_idx_to_xfer_idx", None)
        if group_to_xfer is None:
            group_to_xfer = {
                gid: idx for idx, gid in enumerate(self._transfer_group_ids)
            }

        prev_target_blocks: list[int] = candidate.get("emitted_target_blocks") or (
            [0] * len(full_block_ids)
        )
        prev_quant_blocks: list[int] = candidate.get("emitted_quant_blocks") or (
            [0] * len(full_block_ids)
        )
        if len(prev_target_blocks) < len(full_block_ids):
            prev_target_blocks.extend(
                [0] * (len(full_block_ids) - len(prev_target_blocks))
            )
        if len(prev_quant_blocks) < len(full_block_ids):
            prev_quant_blocks.extend(
                [0] * (len(full_block_ids) - len(prev_quant_blocks))
            )

        next_target_blocks = list(prev_target_blocks)
        next_quant_blocks = list(prev_quant_blocks)
        block_offsets: list[int] = []
        chunk_block_ids: list[list[int]] = []
        quant_block_ids: list[tuple[int, ...]] = []
        quant_first_pages: list[int] = []
        hit_run = self._hit_prefix.get(request_id, ())

        for group_idx, group_blocks in enumerate(full_block_ids):
            block_size = block_sizes[min(group_idx, len(block_sizes) - 1)]
            page_ratio = self._wire_page_ratios[
                min(group_idx, len(self._wire_page_ratios) - 1)
            ]
            target_block_size = block_size // page_ratio

            # P0-3 Write-Once: intermediate chunks only quantize/emit fully sealed blocks;
            # partial blocks wait until sealed by a subsequent chunk or is_last_chunk.
            start_quant_block = prev_quant_blocks[group_idx]
            if is_last_chunk:
                end_quant_block = (chunk_end + block_size - 1) // block_size
            else:
                end_quant_block = chunk_end // block_size
            end_quant_block = max(start_quant_block, end_quant_block)

            computed_block = num_computed_tokens // block_size
            quant_start_block = start_quant_block
            if group_idx < len(hit_run):
                quant_start_block = min(
                    max(
                        start_quant_block,
                        min(hit_run[group_idx], computed_block),
                    ),
                    end_quant_block,
                )
            quant_block_ids.append(
                tuple(group_blocks[quant_start_block:end_quant_block])
            )
            quant_first_pages.append(quant_start_block)
            next_quant_blocks[group_idx] = end_quant_block

            xfer_idx = group_to_xfer.get(group_idx)
            if xfer_idx is None:
                continue

            ilu_clip = ilu_clips[xfer_idx] if xfer_idx < len(ilu_clips) else None
            if ilu_clip == slice(0, 0):
                block_offsets.append(0)
                chunk_block_ids.append([])
                continue

            if self._is_tail_only_xfer_group(xfer_idx):
                # P1-1 Hybrid Split-Cadence: running-state Mamba / KpoolTail /
                # single-slot ring groups stay empty on intermediate chunks and
                # piggyback their final state slot on is_last_chunk (offset = -1).
                block_offsets.append(-1)
                if is_last_chunk:
                    chunk_block_ids.append(
                        self._clip_tail_only_group_blocks(
                            xfer_idx, group_blocks, page_ratio
                        )
                    )
                else:
                    chunk_block_ids.append([])
                continue

            sw = (
                self._wire_sliding_windows[group_idx]
                if group_idx < len(self._wire_sliding_windows)
                else 0
            )
            target_start_block = prev_target_blocks[group_idx]
            if is_last_chunk:
                target_end_block = (
                    chunk_end + target_block_size - 1
                ) // target_block_size
            else:
                target_end_block = chunk_end // target_block_size
            target_end_block = max(target_start_block, target_end_block)
            next_target_blocks[group_idx] = target_end_block

            total_blocks = (
                candidate["prefill_tokens"] + target_block_size - 1
            ) // target_block_size
            retained = (
                _retained_d_pages(candidate["prefill_tokens"], sw, target_block_size)
                if sw
                else 0
            )
            remote_base = max(0, total_blocks - retained) if retained > 0 else 0
            selected_start = max(target_start_block, remote_base)
            selected_end = max(selected_start, target_end_block)
            block_offsets.append(selected_start - remote_base)
            chunk_block_ids.append(
                _encode_wire_page_ids(
                    group_blocks,
                    page_ratio,
                    selected_start,
                    selected_end,
                )
            )

        if not chunk_block_ids or not any(chunk_block_ids):
            if is_last_chunk and (request_id in self._chunk_committed):
                # Check if every non-clipped group already emitted all its blocks earlier.
                all_complete = all(
                    self._xfer_group_allows_empty_chunk(xfer_idx, is_last_chunk=True)
                    or next_target_blocks[self._transfer_group_ids[xfer_idx]] > 0
                    for xfer_idx in range(len(chunk_block_ids))
                )
                if not all_complete:
                    raise RuntimeError(
                        "final prefill chunk has incomplete block mapping for "
                        f"{request_id}: {[len(g) for g in chunk_block_ids]}"
                    )
            else:
                return

        if is_last_chunk and any(
            not group
            and next_target_blocks[self._transfer_group_ids[xfer_idx]] == 0
            and not self._xfer_group_allows_empty_chunk(xfer_idx, is_last_chunk=True)
            for xfer_idx, group in enumerate(chunk_block_ids)
        ):
            if request_id in self._chunk_committed:
                raise RuntimeError(
                    "final prefill chunk has incomplete block mapping for "
                    f"{request_id}: {[len(g) for g in chunk_block_ids]}"
                )
            return

        chunk_index = candidate.get("next_chunk_index", 0)
        candidate["next_chunk_index"] = chunk_index + 1
        candidate["emitted_tokens"] = chunk_end
        candidate["emitted_target_blocks"] = next_target_blocks
        candidate["emitted_quant_blocks"] = next_quant_blocks
        requantize_block_ids = _drop_blocks_in_fresh_range(
            self._requantize_pending.pop(request_id, ()),
            quant_block_ids,
        )
        meta.add_chunk_req(
            request_id,
            ChunkPushReqMeta(
                local_block_ids=tuple(chunk_block_ids),
                decode_engine_id=candidate["remote_engine_id"],
                prefill_tokens=candidate["prefill_tokens"],
                block_offsets=tuple(block_offsets),
                chunk_index=chunk_index,
                is_last_chunk=is_last_chunk,
                quant_block_ids=tuple(quant_block_ids),
                quant_first_pages=tuple(quant_first_pages),
                num_valid_tokens=chunk_end,
                requantize_block_ids=requantize_block_ids,
                protocol_version=1,
            ),
        )
        self._chunk_committed.add(request_id)
        if is_last_chunk:
            self._chunk_candidates.pop(request_id, None)
            self._chunk_blocks.pop(request_id, None)

    def has_pending_push_work(self) -> bool:
        return bool(
            super().has_pending_push_work()
            or getattr(self, "_aborted_chunk_send_reqs", None)
            or getattr(self, "_aborted_chunk_send_inflight", None)
            or getattr(self, "_aborted_recv_reqs", None)
            or getattr(self, "_store_recovery_probe_reqs", None)
            or getattr(self, "_store_recovery_blocked_workers", None)
            or getattr(self, "_store_recovery_pending_cleanup", None)
            or getattr(self, "_store_recovery_reset_reqs", None)
            or getattr(self, "_write_recovery_release_pending", None)
            or getattr(self, "_write_retry_sync_pending", None)
            or getattr(self, "_write_recv_commit_pending", None)
            or getattr(self, "_write_retry_rejections", None)
            or self._pending_recovery_evidence_probes()
        )

    def _reject_write_retry(self, rid: str, old_epoch: str, reason: str) -> None:
        rejections = getattr(self, "_write_retry_rejections", None)
        if not isinstance(rejections, list):
            rejections = []
            self._write_retry_rejections = rejections
        rejections.append((rid, old_epoch, reason))
        failures = getattr(self, "_write_recovery_failures", None)
        if not isinstance(failures, dict):
            failures = {}
            self._write_recovery_failures = failures
        failures[rid] = reason
        logger.warning(
            "PUSH_REG reject write retry req=%s epoch=%s reason=%s",
            rid,
            old_epoch,
            reason,
        )

    def _maybe_mint_write_retry(self, rid: str, old_epoch: str) -> bool:
        if not getattr(self, "_write_recovery_enabled", False):
            return False
        if self._write_recovery_expected_ranks() <= 0:
            self._reject_write_retry(
                rid, old_epoch, WriteFailureReason.RELIABLE_UNSUPPORTED.value
            )
            return False
        now = time.perf_counter()
        allocations = getattr(self, "_reg_allocations", None) or {}
        templates = getattr(self, "_reg_registration_templates", None)
        if not isinstance(templates, dict):
            templates = {}
            self._reg_registration_templates = templates
        used = getattr(self, "_write_retry_used", None)
        if not isinstance(used, set):
            used = set()
            self._write_retry_used = used
        deadlines = getattr(self, "_push_registration_deadlines", None) or {}
        deadline = deadlines.get(rid)
        template = templates.get(rid)
        alloc = allocations.get(rid)
        reason = None
        if (
            template is None
            or not template.get("reg_epoch")
            or getattr(self, "_reg_retries", 0) <= 0
        ):
            reason = WriteFailureReason.RELIABLE_UNSUPPORTED.value
        elif (
            alloc is None
            or alloc[0] != old_epoch
            or rid in used
            or deadline is None
            or now >= deadline
        ):
            reason = WriteFailureReason.RETRY_EXHAUSTED.value
        if reason is not None:
            self._reject_write_retry(rid, old_epoch, reason)
            return False
        blocks = alloc[1]
        new_epoch = uuid.uuid4().hex
        self._reg_seq += 1
        new_reg = dict(template)
        new_reg["allocation_epoch"] = new_epoch
        new_reg["reg_epoch"] = new_epoch
        new_reg["reg_seq"] = self._reg_seq
        new_reg["write_generation"] = int(template.get("write_generation", 0) or 0) + 1
        new_reg.pop("cancel_active_recv", None)
        new_reg.pop("notify_release_only", None)
        by_epoch = getattr(self, "_reg_allocations_by_epoch", None)
        if not isinstance(by_epoch, dict):
            by_epoch = {}
            self._reg_allocations_by_epoch = by_epoch
        by_epoch[(rid, old_epoch)] = blocks
        by_epoch[(rid, new_epoch)] = blocks
        allocations[rid] = (new_epoch, blocks)
        used.add(rid)
        pending_regs = getattr(self, "_push_pending_registrations", None)
        if not isinstance(pending_regs, dict):
            pending_regs = {}
            self._push_pending_registrations = pending_regs
        pending_regs[rid] = new_reg
        staged = getattr(self, "_pending_reg_staged_at", None)
        if not isinstance(staged, dict):
            staged = {}
            self._pending_reg_staged_at = staged
        staged[rid] = time.monotonic()
        logger.warning(
            "PUSH_REG mint retry generation req=%s epoch=%s->%s seq=%s",
            rid,
            old_epoch,
            new_epoch,
            new_reg["reg_seq"],
        )
        return True

    def _cleanup_store_recovery_gate(self, rid: str) -> None:
        for attr in (
            "_store_recovery_gate_states",
            "_store_recovery_generation",
            "_store_recovery_probe_fences",
            "_pool_recorded_blocks",
            "_store_recovery_no_write_ranks",
            "_store_recovery_had_chunks_reqs",
            "_store_recovery_finished_reqs",
            "_store_recovery_pending_cleanup",
        ):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict):
                mapping.pop(rid, None)
            elif isinstance(mapping, set):
                mapping.discard(rid)
        for attr in (
            "_store_recovery_fenced",
            "_store_recovery_probe_reqs",
            "_store_recovery_blocked_workers",
            "_store_recovery_blocked_reqs",
        ):
            pending = getattr(self, attr, None)
            if isinstance(pending, set):
                pending.discard(rid)
        resets = getattr(self, "_store_recovery_reset_reqs", None)
        if isinstance(resets, list) and rid in resets:
            resets[:] = [value for value in resets if value != rid]

    def _store_recovery_gate_active(self, rid: str) -> bool:
        for attr in (
            "_store_recovery_probe_reqs",
            "_store_recovery_pending_cleanup",
            "_store_recovery_blocked_workers",
        ):
            pending = getattr(self, attr, None)
            if isinstance(pending, set) and rid in pending:
                return True
        fenced = getattr(self, "_store_recovery_fenced", None)
        if not (isinstance(fenced, set) and rid in fenced):
            return False
        gate_states = getattr(self, "_store_recovery_gate_states", None)
        state = gate_states.get(rid) if isinstance(gate_states, dict) else None
        blocked = getattr(self, "_store_recovery_blocked_reqs", None)
        return not (state == "blocked" or (isinstance(blocked, set) and rid in blocked))

    def _cleanup_write_recovery_request(
        self, rid: str, *, preserve_gate: bool = False
    ) -> None:
        for attr in (
            "_reg_registration_templates",
            "_write_recovery_scopes",
            "_write_recovery_scope_pending",
            "_write_recovery_failures",
            "_write_recovery_failure_epochs",
            "_recovery_evidence_epochs",
        ):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict):
                mapping.pop(rid, None)
        used = getattr(self, "_write_retry_used", None)
        if isinstance(used, set):
            used.discard(rid)
        by_epoch = getattr(self, "_reg_allocations_by_epoch", None)
        if isinstance(by_epoch, dict):
            isolated = getattr(self, "_reg_isolated", None) or {}
            for key in [k for k in by_epoch if k[0] == rid and k not in isolated]:
                by_epoch.pop(key, None)
        for attr in ("_write_generation_results", "_write_generation_released"):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict):
                mapping.pop(rid, None)
        for attr in ("_write_retry_pending", "_write_recv_settled"):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict):
                for key in [k for k in mapping if k[0] == rid]:
                    mapping.pop(key, None)
        sync_sent = getattr(self, "_write_retry_sync_sent", None)
        if isinstance(sync_sent, set):
            for key in [k for k in sync_sent if k[0] == rid]:
                sync_sent.discard(key)
        for attr in ("_write_retry_sync_pending", "_write_recv_commit_pending"):
            pending_list = getattr(self, attr, None)
            if isinstance(pending_list, list):
                pending_list[:] = [item for item in pending_list if item[0] != rid]
        if preserve_gate:
            finished = getattr(self, "_store_recovery_finished_reqs", None)
            if isinstance(finished, set):
                if len(finished) >= 4096 and rid not in finished:
                    self._evict_store_recovery_inactive(finished)
                finished.add(rid)
            return
        self._cleanup_store_recovery_gate(rid)

    def _record_recovery_failure_context(self, meta) -> None:
        failures = getattr(meta, "write_failure_reasons", None)
        failure_epochs = getattr(meta, "write_failure_epochs", None)
        if not isinstance(failures, dict):
            failures = {}
        if not isinstance(failure_epochs, dict):
            failure_epochs = {}
        if not failures and not failure_epochs:
            return
        reasons = getattr(self, "_recovery_report_reasons", None)
        if not isinstance(reasons, dict):
            reasons = {}
            self._recovery_report_reasons = reasons
        known_failures = getattr(self, "_write_recovery_failures", None)
        if not isinstance(known_failures, dict):
            known_failures = {}
        known_epochs = getattr(self, "_write_recovery_failure_epochs", None)
        if not isinstance(known_epochs, dict):
            known_epochs = {}
        for rid in set(failures) | set(failure_epochs):
            if not isinstance(rid, str) or not rid:
                continue
            incoming_reason = failures.get(rid)
            if not incoming_reason and rid in reasons:
                # Probe-only metadata from a non-failing rank must not replace
                # the failing rank's authoritative reason/epoch pair.
                continue
            reason = incoming_reason or known_failures.get(rid) or ""
            if not reason:
                continue
            epoch = failure_epochs.get(rid) or known_epochs.get(rid) or ""
            if not epoch:
                evidence = getattr(self, "_recovery_report_evidence", None)
                if isinstance(evidence, dict):
                    epochs = {key[1] for key in evidence if key[0] == rid and key[1]}
                    if len(epochs) == 1:
                        epoch = next(iter(epochs))
            if self._is_recovery_evidence_finalized(rid, str(epoch or "")):
                continue
            if len(reasons) >= 4096 and rid not in reasons:
                reasons.pop(next(iter(reasons)))
            reasons[rid] = (str(reason), str(epoch))
            deadlines = getattr(self, "_recovery_evidence_deadlines", None)
            if not isinstance(deadlines, dict):
                deadlines = {}
                self._recovery_evidence_deadlines = deadlines
            epochs = getattr(self, "_recovery_evidence_epochs", None)
            if not isinstance(epochs, dict):
                epochs = {}
                self._recovery_evidence_epochs = epochs
            if rid not in deadlines or (epoch and epochs.get(rid) != str(epoch)):
                if len(deadlines) >= 4096 and rid not in deadlines:
                    deadlines.pop(next(iter(deadlines)))
                deadlines[rid] = time.perf_counter() + self._recovery_evidence_window()
            if len(epochs) >= 4096 and rid not in epochs:
                epochs.pop(next(iter(epochs)))
            epochs[rid] = str(epoch)

    def _get_recovery_evidence_lock(self) -> threading.Lock:
        lock = getattr(self, "_recovery_evidence_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._recovery_evidence_lock = lock
        return lock

    def _recovery_evidence_window(self) -> float:
        lease = float(getattr(self, "_kv_lease_duration", 30) or 30)
        timeout = float(getattr(self, "_push_registration_timeout", 480.0) or 480.0)
        return min(timeout, max(lease, 60.0))

    def _pending_recovery_evidence_probes(
        self, *, advance: bool = False
    ) -> tuple[tuple[str, str], ...]:
        reasons = getattr(self, "_recovery_report_reasons", None)
        if not isinstance(reasons, dict) or not reasons:
            return ()
        scopes = getattr(self, "_recovery_report_scopes", None)
        if not isinstance(scopes, dict):
            scopes = {}
        leg = self._recovery_report_leg().value
        max_retries = int(getattr(self, "_recovery_evidence_max_retries", 4) or 4)
        deadlines = getattr(self, "_recovery_evidence_deadlines", None)
        if not isinstance(deadlines, dict):
            deadlines = {}
            self._recovery_evidence_deadlines = deadlines
        now = time.perf_counter()
        probes: list[tuple[str, str]] = []
        with self._get_recovery_evidence_lock():
            items = list(reasons.items())
            if not items:
                if advance:
                    self._recovery_evidence_probe_cursor = 0
                return ()
            total = len(items)
            cursor = int(getattr(self, "_recovery_evidence_probe_cursor", 0) or 0)
            start = cursor % total
            reported = getattr(self, "_recovery_evidence_reported", None)
            retries = getattr(self, "_recovery_evidence_retries", None)
            permanent = getattr(self, "_recovery_evidence_permanent", None)
            last_idx = start
            stale: list[tuple[int, str, str, bool]] = []
            for offset in range(total):
                idx = (start + offset) % total
                rid, (reason, epoch) = items[idx]
                ep_str = str(epoch or "")
                deadline = deadlines.get(rid)
                if deadline is not None and now >= deadline:
                    stale.append((idx, rid, ep_str, True))
                    continue
                if not reason or not ep_str:
                    continue
                if deadline is None:
                    deadline = now + self._recovery_evidence_window()
                    deadlines[rid] = deadline
                key = (rid, leg)
                if isinstance(permanent, dict) and permanent.get(key) == ep_str:
                    stale.append((idx, rid, ep_str, False))
                    continue
                if isinstance(reported, dict):
                    previous = reported.get(key)
                    if previous is not None and previous[0] == ep_str:
                        if previous[1] == "terminated":
                            stale.append((idx, rid, ep_str, False))
                            continue
                        if previous[1] == "isolated":
                            continue
                if isinstance(retries, dict):
                    retry_info = retries.get(key)
                    if (
                        retry_info is not None
                        and retry_info[0] == ep_str
                        and retry_info[1] >= max_retries
                        and len(retry_info) >= 4
                        and retry_info[3] in ("terminated", "isolated")
                    ):
                        continue
                if rid not in scopes:
                    continue
                probes.append((rid, ep_str))
                last_idx = idx
                if len(probes) >= 256:
                    break
            removed_indices: list[int] = []
            for s_idx, s_rid, s_ep, mark_exp in stale:
                before = len(reasons)
                self._retire_recovery_evidence_entry(
                    s_rid, leg, s_ep, mark_expired=mark_exp, lock_held=True
                )
                if len(reasons) < before:
                    removed_indices.append(s_idx)
            new_total = total - len(removed_indices)
            if advance:
                if probes and new_total > 0:
                    shift = sum(1 for r_idx in removed_indices if r_idx < last_idx)
                    self._recovery_evidence_probe_cursor = (
                        last_idx - shift + 1
                    ) % new_total
                else:
                    self._recovery_evidence_probe_cursor = 0
            elif removed_indices:
                if new_total <= 0:
                    if hasattr(self, "_recovery_evidence_probe_cursor"):
                        self._recovery_evidence_probe_cursor = 0
                elif hasattr(self, "_recovery_evidence_probe_cursor"):
                    shift = sum(1 for r_idx in removed_indices if r_idx < start)
                    self._recovery_evidence_probe_cursor = (start - shift) % new_total
        return tuple(probes)

    def _record_recovery_drain_evidence(self, meta) -> None:
        evidence = getattr(meta, "write_drain_evidence", None)
        if not isinstance(evidence, (set, frozenset, list, tuple)) or not evidence:
            return
        table = getattr(self, "_recovery_report_evidence", None)
        if not isinstance(table, dict):
            table = {}
            self._recovery_report_evidence = table
        for item in evidence:
            if not (isinstance(item, tuple) and len(item) == 4):
                continue
            rid, epoch, rank, state = item
            if not isinstance(rid, str) or not rid:
                continue
            if not isinstance(rank, int) or isinstance(rank, bool):
                continue
            ep_str = str(epoch or "")
            if self._is_recovery_evidence_finalized(rid, ep_str):
                continue
            state = _normalize_drain_state(state)
            key = (rid, ep_str)
            ranks_map = table.get(key)
            if ranks_map is None:
                if len(table) >= 4096:
                    table.pop(next(iter(table)))
                ranks_map = {}
                table[key] = ranks_map
            old = ranks_map.get(rank)
            if old is None or _DRAIN_EVIDENCE_RANK[state] >= _DRAIN_EVIDENCE_RANK[old]:
                ranks_map[rank] = state

    def _recovery_report_leg(self) -> RecoveryLeg:
        role = getattr(
            getattr(getattr(self, "vllm_config", None), "kv_transfer_config", None),
            "kv_role",
            None,
        )
        if role == "kv_consumer":
            return RecoveryLeg.DECODE
        return RecoveryLeg.PREFILL

    def _prefill_leg_evidence(
        self, valid: dict[int, str], expected: set[int]
    ) -> tuple[RecoveryLegState, set[int]]:
        if expected and expected <= valid.keys():
            states = {valid[rank] for rank in expected}
            if states == {"terminated"}:
                return RecoveryLegState.TERMINATED, set(expected)
            if states <= {"terminated", "isolated"} and "isolated" in states:
                return RecoveryLegState.ISOLATED, set(expected)
        confirmed = {
            rank for rank, state in valid.items() if state in ("terminated", "isolated")
        }
        return RecoveryLegState.UNPROVEN, confirmed

    def _decode_leg_evidence(
        self, rid: str, epoch: str, valid: dict[int, str], expected: set[int]
    ) -> tuple[RecoveryLegState, set[int]]:
        isolated = getattr(self, "_reg_isolated", None) or {}
        entry = isolated.get((rid, epoch)) if isinstance(isolated, dict) else None
        waiting = (
            entry[1]
            if isinstance(entry, tuple)
            and len(entry) >= 2
            and isinstance(entry[1], set)
            else set()
        )
        normalized: dict[int, str] = {}
        for rank, state in valid.items():
            if state == "isolated" and rank not in waiting:
                state = "unproven"
            normalized[rank] = state
        if expected and expected <= normalized.keys():
            states = {normalized[rank] for rank in expected}
            if states == {"terminated"}:
                return RecoveryLegState.TERMINATED, set(expected)
            if states <= {"terminated", "isolated"} and "isolated" in states:
                return RecoveryLegState.ISOLATED, set(expected)
        confirmed = {
            rank
            for rank, state in normalized.items()
            if state in ("terminated", "isolated")
        }
        return RecoveryLegState.UNPROVEN, confirmed

    def _complete_recovery_report_delivery(
        self,
        key: tuple[str, str],
        report_tuple: tuple[str, str, tuple[str, ...]],
        outcome: str,
    ) -> None:
        backoffs = getattr(self, "_recovery_evidence_retry_backoffs", (0.1, 0.2, 0.4))
        with self._get_recovery_evidence_lock():
            inflight = getattr(self, "_recovery_evidence_inflight", None)
            if isinstance(inflight, dict) and inflight.get(key) == report_tuple:
                inflight.pop(key, None)
            reported = getattr(self, "_recovery_evidence_reported", None)
            if not isinstance(reported, dict):
                reported = {}
                self._recovery_evidence_reported = reported
            retries = getattr(self, "_recovery_evidence_retries", None)
            if not isinstance(retries, dict):
                retries = {}
                self._recovery_evidence_retries = retries
            if outcome in ("delivered", "permanent"):
                if outcome == "permanent":
                    permanent = getattr(self, "_recovery_evidence_permanent", None)
                    if not isinstance(permanent, dict):
                        permanent = {}
                        self._recovery_evidence_permanent = permanent
                    if len(permanent) >= 4096 and key not in permanent:
                        permanent.pop(next(iter(permanent)))
                    permanent[key] = str(report_tuple[0])
                prev = reported.get(key)
                keep_prev = (
                    prev is not None
                    and prev[0] == report_tuple[0]
                    and (
                        prev[1] == "terminated"
                        or (prev[1] == "isolated" and report_tuple[1] != "terminated")
                    )
                )
                if not keep_prev:
                    if len(reported) >= 4096 and key not in reported:
                        reported.pop(next(iter(reported)))
                    reported[key] = report_tuple
                retries.pop(key, None)
                return
            prev_retry = retries.get(key)
            same_bucket = (
                prev_retry is not None
                and prev_retry[0] == report_tuple[0]
                and (len(prev_retry) < 4 or prev_retry[3] == report_tuple[1])
            )
            attempts = prev_retry[1] + 1 if same_bucket else 1
            delay = backoffs[min(attempts - 1, len(backoffs) - 1)] if backoffs else 0.0
            if len(retries) >= 4096 and key not in retries:
                retries.pop(next(iter(retries)))
            retries[key] = (
                report_tuple[0],
                attempts,
                time.perf_counter() + delay,
                report_tuple[1],
            )

    def _dispatch_recovery_report(
        self,
        scope,
        failure: WriteFailure,
        leg: RecoveryLeg,
        evidence,
        *,
        report_key: tuple[str, str] | None = None,
        report_tuple: tuple[str, str, tuple[str, ...]] | None = None,
    ) -> None:
        authorizer = getattr(self, "_write_recovery_authorizer", None)
        if authorizer is None:
            authorizer = RouterRecoveryAuthorizer()
            self._write_recovery_authorizer = authorizer
        normalized = normalize_authorizer(authorizer)
        if normalized is None:
            logger.warning(
                "PUSH_REG recovery failure report skipped logical_request_id=%s "
                "route_attempt_id=%s leg=%s state=%s error=invalid_authorizer",
                scope.logical_request_id,
                scope.route_attempt_id,
                leg.value if isinstance(leg, RecoveryLeg) else str(leg),
                getattr(getattr(evidence, "state", None), "value", ""),
            )
            if report_key is not None and report_tuple is not None:
                self._complete_recovery_report_delivery(
                    report_key, report_tuple, "permanent"
                )
            return

        def report():
            outcome = "delivered"
            try:
                res = normalized.report_failure(
                    scope, failure, leg=leg, evidence=evidence
                )
                if res == "permanent":
                    outcome = "permanent"
                elif res is False or res == "retryable":
                    outcome = "retryable"
                else:
                    outcome = "delivered"
            except Exception as exc:
                outcome = "retryable"
                error_text = f"{type(exc).__name__}: {exc}"
                if scope.credential:
                    error_text = error_text.replace(scope.credential, "***")
                logger.warning(
                    "PUSH_REG recovery failure report failed logical_request_id=%s "
                    "route_attempt_id=%s leg=%s state=%s error=%s",
                    scope.logical_request_id,
                    scope.route_attempt_id,
                    leg.value if isinstance(leg, RecoveryLeg) else str(leg),
                    getattr(getattr(evidence, "state", None), "value", ""),
                    error_text[:256],
                )
            if report_key is not None and report_tuple is not None:
                self._complete_recovery_report_delivery(
                    report_key, report_tuple, outcome
                )

        executor = getattr(self, "_write_recovery_executor", None)
        if executor is None:
            if isinstance(authorizer, RouterRecoveryAuthorizer) and getattr(
                self, "_write_recovery_enabled", False
            ):
                executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="nixl-recovery-report"
                )
                self._write_recovery_executor = executor
            else:
                report()
                return
        try:
            executor.submit(report)
        except RuntimeError as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            if scope.credential:
                error_text = error_text.replace(scope.credential, "***")
            logger.warning(
                "PUSH_REG recovery failure report submit failed "
                "logical_request_id=%s route_attempt_id=%s leg=%s state=%s "
                "error=%s",
                scope.logical_request_id,
                scope.route_attempt_id,
                leg.value if isinstance(leg, RecoveryLeg) else str(leg),
                getattr(getattr(evidence, "state", None), "value", ""),
                error_text[:256],
            )
            if report_key is not None and report_tuple is not None:
                self._complete_recovery_report_delivery(
                    report_key, report_tuple, "retryable"
                )
            return

    def _maybe_report_recovery_evidence(self) -> None:
        if not getattr(self, "_write_recovery_enabled", False):
            return
        reasons = getattr(self, "_recovery_report_reasons", None)
        if not isinstance(reasons, dict) or not reasons:
            return
        scopes = getattr(self, "_recovery_report_scopes", None)
        if not isinstance(scopes, dict):
            scopes = {}
        leg = self._recovery_report_leg()
        expected_ranks = self._write_recovery_expected_ranks()
        expected_set = set(range(expected_ranks)) if expected_ranks > 0 else set()
        table = getattr(self, "_recovery_report_evidence", None)
        if not isinstance(table, dict):
            table = {}
            self._recovery_report_evidence = table
        deadlines = getattr(self, "_recovery_evidence_deadlines", None)
        if not isinstance(deadlines, dict):
            deadlines = {}
            self._recovery_evidence_deadlines = deadlines
        max_retries = int(getattr(self, "_recovery_evidence_max_retries", 4) or 4)
        router_url = recovery_router_url(
            getattr(getattr(self, "vllm_config", None), "kv_transfer_config", None)
        )
        now = time.perf_counter()
        state_rank = {"unproven": 0, "isolated": 1, "terminated": 2}
        for rid, (raw_reason, epoch) in list(reasons.items()):
            ep_str = str(epoch or "")
            deadline = deadlines.get(rid)
            if deadline is not None and now >= deadline:
                self._retire_recovery_evidence_entry(
                    rid, leg.value, ep_str, mark_expired=True
                )
                continue
            key = (rid, leg.value)
            ranks_map = table.get((rid, ep_str)) or {}
            valid = {
                rank: state
                for rank, state in ranks_map.items()
                if isinstance(rank, int)
                and not isinstance(rank, bool)
                and rank in expected_set
            }
            if leg is RecoveryLeg.PREFILL:
                state, confirmed = self._prefill_leg_evidence(valid, expected_set)
            else:
                state, confirmed = self._decode_leg_evidence(
                    rid, ep_str, valid, expected_set
                )
            confirmed_tuple = tuple(str(rank) for rank in sorted(confirmed))
            if state.is_safe_proof() and (
                expected_ranks <= 0 or len(confirmed_tuple) != expected_ranks
            ):
                state = RecoveryLegState.UNPROVEN
                confirmed_tuple = tuple(
                    str(rank)
                    for rank, value in valid.items()
                    if value in ("terminated", "isolated")
                )
            report_tuple = (ep_str, state.value, confirmed_tuple)
            should_dispatch = False
            with self._get_recovery_evidence_lock():
                reported = getattr(self, "_recovery_evidence_reported", None)
                if not isinstance(reported, dict):
                    reported = {}
                    self._recovery_evidence_reported = reported
                inflight = getattr(self, "_recovery_evidence_inflight", None)
                if not isinstance(inflight, dict):
                    inflight = {}
                    self._recovery_evidence_inflight = inflight
                retries = getattr(self, "_recovery_evidence_retries", None)
                if not isinstance(retries, dict):
                    retries = {}
                    self._recovery_evidence_retries = retries
                permanent = getattr(self, "_recovery_evidence_permanent", None)
                if isinstance(permanent, dict) and permanent.get(key) == ep_str:
                    self._retire_recovery_evidence_entry(
                        rid, leg.value, ep_str, mark_expired=False, lock_held=True
                    )
                    continue
                previous = reported.get(key)
                if previous is not None:
                    prev_epoch, prev_state, prev_confirmed = previous
                    if prev_epoch == ep_str:
                        if prev_state == "terminated":
                            self._retire_recovery_evidence_entry(
                                rid,
                                leg.value,
                                ep_str,
                                mark_expired=False,
                                lock_held=True,
                            )
                            continue
                        if prev_state == "isolated" and state.value != "terminated":
                            continue
                        if (
                            prev_state == state.value
                            and prev_confirmed == confirmed_tuple
                        ):
                            continue
                active = inflight.get(key)
                if active is not None:
                    act_epoch, act_state, act_confirmed = active
                    if act_epoch == ep_str:
                        if act_state == "terminated":
                            continue
                        if act_state == "isolated" and state.value != "terminated":
                            continue
                        if (
                            act_state == state.value
                            and act_confirmed == confirmed_tuple
                        ):
                            continue
                retry_info = retries.get(key)
                if retry_info is not None and retry_info[0] == ep_str:
                    prev_retry_state = retry_info[3] if len(retry_info) >= 4 else ""
                    if state_rank.get(state.value, 0) > state_rank.get(
                        prev_retry_state, 0
                    ):
                        retries.pop(key, None)
                    elif retry_info[1] >= max_retries or now < retry_info[2]:
                        continue
                should_dispatch = True
            if not should_dispatch:
                continue
            raw_scope = scopes.get(rid)
            if not raw_scope:
                continue
            scope = parse_recovery_scope(raw_scope, router_url=router_url)
            if scope is None:
                continue
            with self._get_recovery_evidence_lock():
                permanent = getattr(self, "_recovery_evidence_permanent", None)
                if isinstance(permanent, dict) and permanent.get(key) == ep_str:
                    self._retire_recovery_evidence_entry(
                        rid, leg.value, ep_str, mark_expired=False, lock_held=True
                    )
                    continue
                previous = reported.get(key)
                if previous is not None and previous[0] == ep_str:
                    if previous[1] == "terminated":
                        self._retire_recovery_evidence_entry(
                            rid, leg.value, ep_str, mark_expired=False, lock_held=True
                        )
                        continue
                    if previous[1] == "isolated" and state.value != "terminated":
                        continue
                    if previous[1] == state.value and previous[2] == confirmed_tuple:
                        continue
                active = inflight.get(key)
                if active is not None and active[0] == ep_str:
                    if active[1] == "terminated":
                        continue
                    if active[1] == "isolated" and state.value != "terminated":
                        continue
                    if active[1] == state.value and active[2] == confirmed_tuple:
                        continue
                if len(inflight) >= 4096 and key not in inflight:
                    inflight.pop(next(iter(inflight)))
                inflight[key] = report_tuple
            try:
                failure_reason = WriteFailureReason(str(raw_reason or ""))
            except ValueError:
                failure_reason = WriteFailureReason.WRITE_FAILED
            detail = (f"{leg.value} ranks {','.join(confirmed_tuple)} {state.value}")[
                :512
            ]
            evidence = FailureLegEvidence(
                state=state,
                ranks_total=max(0, expected_ranks),
                ranks_confirmed=confirmed_tuple,
                detail=detail,
            )
            failure = WriteFailure(
                reason=failure_reason,
                request_id=rid,
                epoch=ep_str,
                rank=(min(confirmed) if confirmed else -1),
                detail=f"leg={leg.value}",
            )
            log_ok = state.is_safe_proof()
            log_message = (
                "PUSH_REG recovery evidence report req_id=%s "
                "logical_request_id=%s route_attempt_id=%s write_epoch=%s "
                "leg=%s failure_kind=%s state=%s ranks_confirmed=%d "
                "ranks_total=%d"
            )
            log_args = (
                rid,
                scope.logical_request_id,
                scope.route_attempt_id,
                ep_str,
                leg.value,
                failure_reason.value,
                state.value,
                len(confirmed_tuple),
                max(0, expected_ranks),
            )
            if log_ok:
                logger.info(log_message, *log_args)
            else:
                logger.warning(log_message, *log_args)
            self._dispatch_recovery_report(
                scope,
                failure,
                leg,
                evidence,
                report_key=key,
                report_tuple=report_tuple,
            )
            with self._get_recovery_evidence_lock():
                permanent = getattr(self, "_recovery_evidence_permanent", None)
                prev_after = reported.get(key)
                if (isinstance(permanent, dict) and permanent.get(key) == ep_str) or (
                    prev_after is not None
                    and prev_after[0] == ep_str
                    and prev_after[1] == "terminated"
                ):
                    self._retire_recovery_evidence_entry(
                        rid, leg.value, ep_str, mark_expired=False, lock_held=True
                    )

    def _apply_registration_safety(self, output):
        meta = getattr(output, "kv_connector_worker_meta", None)
        # If drain and timeout crossed on the same step, process drain last.
        for rid, epoch, rank, safe in sorted(
            getattr(meta, "events", ()), key=lambda event: event[3]
        ):
            key = (rid, epoch)
            if safe:
                if key in self._reg_isolated:
                    blocks, waiting = self._reg_isolated[key]
                    waiting.discard(rank)
                    if not waiting:
                        self._reg_block_pool.free_blocks(blocks)
                        self._reg_isolated.pop(key)
                        by_epoch = getattr(self, "_reg_allocations_by_epoch", None)
                        if isinstance(by_epoch, dict):
                            by_epoch.pop(key, None)
                        logger.info(
                            "PUSH_REG released isolated KV req=%s epoch=%s", rid, epoch
                        )
                continue
            if key not in self._reg_isolated:
                allocations = getattr(self, "_reg_allocations", {}) or {}
                alloc = allocations.get(rid)
                if alloc is not None and alloc[0] == epoch:
                    blocks = alloc[1]
                else:
                    by_epoch = getattr(self, "_reg_allocations_by_epoch", None)
                    blocks = by_epoch.get(key) if isinstance(by_epoch, dict) else None
                    if blocks is None:
                        raise RuntimeError("PUSH_REG stale isolation event")
                # Hold one additional reference before the scheduler can free
                # or reuse the failed request's destination pages.
                self._reg_block_pool.touch(blocks)
                self._reg_isolated[key] = (blocks, set())
            self._reg_isolated[key][1].add(rank)
        finished = set(getattr(output, "finished_recving", None) or ())
        retry_pending = getattr(self, "_write_retry_pending", None)
        if not isinstance(retry_pending, dict):
            retry_pending = {}
            self._write_retry_pending = retry_pending
        recv_settled = getattr(self, "_write_recv_settled", None)
        if not isinstance(recv_settled, dict):
            recv_settled = {}
            self._write_recv_settled = recv_settled
        sync_sent = getattr(self, "_write_retry_sync_sent", None)
        if not isinstance(sync_sent, set):
            sync_sent = set()
            self._write_retry_sync_sent = sync_sent
        sync_pending = getattr(self, "_write_retry_sync_pending", None)
        if not isinstance(sync_pending, list):
            sync_pending = []
            self._write_retry_sync_pending = sync_pending
        commit_pending = getattr(self, "_write_recv_commit_pending", None)
        if not isinstance(commit_pending, list):
            commit_pending = []
            self._write_recv_commit_pending = commit_pending
        meta_failure_reasons = getattr(meta, "write_failure_reasons", None) or {}
        failed_recv_keys: set[tuple[str, str]] = set()
        for item in getattr(meta, "write_recv_failed", ()) or ():
            if len(item) >= 2:
                f_rid, f_epoch = str(item[0]), str(item[1])
                if f_rid and f_epoch and f_rid not in finished:
                    failed_recv_keys.add((f_rid, f_epoch))
        for f_rid, f_epoch in failed_recv_keys:
            retry_pending.pop((f_rid, f_epoch), None)
            recv_settled.pop((f_rid, f_epoch), None)
            sync_sent.discard((f_rid, f_epoch))
            reason = str(
                meta_failure_reasons.get(f_rid) or WriteFailureReason.WRITE_FAILED.value
            )
            self._reject_write_retry(f_rid, f_epoch, reason)
        for item in getattr(meta, "write_retry_requests", ()) or ():
            if len(item) >= 3:
                rid, old_epoch, rank = item[0], item[1], int(item[2])
            else:
                rid, old_epoch, rank = item[0], item[1], 0
            if rid in finished or (rid, old_epoch) in failed_recv_keys:
                continue
            retry_pending.setdefault((rid, old_epoch), set()).add(rank)
        for item in getattr(meta, "write_recv_settled", ()) or ():
            if len(item) >= 3:
                s_rid, s_epoch, s_rank = str(item[0]), str(item[1]), int(item[2])
                if (
                    s_rid
                    and s_epoch
                    and s_rid not in finished
                    and (s_rid, s_epoch) not in failed_recv_keys
                ):
                    recv_settled.setdefault((s_rid, s_epoch), set()).add(s_rank)
                    if (
                        (s_rid, s_epoch) in retry_pending
                        and (s_rid, s_epoch) in sync_sent
                        and s_rank not in retry_pending[(s_rid, s_epoch)]
                        and (s_rid, s_epoch) not in sync_pending
                    ):
                        # Sibling D rank finished handshaking and settled gen=0
                        # after the initial write_retry_sync_reqs broadcast.
                        sync_pending.append((s_rid, s_epoch))
        expected_d_ranks = self._write_recovery_expected_ranks()
        expected_d_set = set(range(expected_d_ranks)) if expected_d_ranks > 0 else set()
        deadlines = getattr(self, "_push_registration_deadlines", None) or {}
        for (rid, old_epoch), ranks in list(retry_pending.items()):
            if rid in finished:
                retry_pending.pop((rid, old_epoch), None)
                sync_sent.discard((rid, old_epoch))
                continue
            if not expected_d_set:
                retry_pending.pop((rid, old_epoch), None)
                sync_sent.discard((rid, old_epoch))
                self._reject_write_retry(
                    rid, old_epoch, WriteFailureReason.RELIABLE_UNSUPPORTED.value
                )
                continue
            if not expected_d_set <= ranks:
                deadline = deadlines.get(rid)
                if deadline is not None and time.perf_counter() >= deadline:
                    retry_pending.pop((rid, old_epoch), None)
                    recv_settled.pop((rid, old_epoch), None)
                    sync_sent.discard((rid, old_epoch))
                    self._reject_write_retry(
                        rid, old_epoch, WriteFailureReason.RETRY_EXHAUSTED.value
                    )
                    continue
                # Broadcast retry sync so peer D ranks that already settled OK
                # or remain in flight drain and join this retry generation.
                if (rid, old_epoch) not in sync_sent:
                    sync_sent.add((rid, old_epoch))
                    sync_pending.append((rid, old_epoch))
                continue
            retry_pending.pop((rid, old_epoch), None)
            recv_settled.pop((rid, old_epoch), None)
            sync_sent.discard((rid, old_epoch))
            self._maybe_mint_write_retry(rid, old_epoch)
        for (rid, epoch), settled_ranks in list(recv_settled.items()):
            if rid in finished:
                recv_settled.pop((rid, epoch), None)
                continue
            if (rid, epoch) in retry_pending or (rid, epoch) in sync_sent:
                continue
            if expected_d_set and expected_d_set <= settled_ranks:
                recv_settled.pop((rid, epoch), None)
                commit_pending.append((rid, epoch))
        generation_results = getattr(meta, "write_generation_results", None)
        if generation_results:
            finished_gate = (
                getattr(self, "_store_recovery_finished_reqs", None) or set()
            )
            released = getattr(self, "_write_generation_released", None)
            if not isinstance(released, dict):
                released = {}
                self._write_generation_released = released
            table = getattr(self, "_write_generation_results", None)
            if not isinstance(table, dict):
                table = {}
                self._write_generation_results = table
            for rid, epoch, reg_seq, rank, success in generation_results:
                rid_str = str(rid)
                if rid_str in finished_gate or rid_str in released:
                    continue
                if len(table) >= 4096 and rid_str not in table:
                    table.pop(next(iter(table)))
                entry = table.setdefault(rid_str, {})
                key = (str(epoch), int(reg_seq))
                entry.setdefault(key, {})[int(rank)] = bool(success)
            expected_p_ranks = self._write_recovery_expected_ranks()
            expected_p_set = (
                set(range(expected_p_ranks)) if expected_p_ranks > 0 else set()
            )
            for rid, entry in list(table.items()):
                if rid in released or not entry or rid in finished_gate:
                    continue
                if not expected_p_set:
                    continue
                max_seq = max(seq for _epoch, seq in entry)
                for epoch, seq in [k for k in entry if k[1] == max_seq]:
                    ranks_map = entry[(epoch, seq)]
                    if ranks_map.keys() >= expected_p_set and all(
                        ranks_map[rank] for rank in expected_p_set
                    ):
                        if len(released) >= 4096 and rid not in released:
                            released.pop(next(iter(released)))
                        released[rid] = (epoch, seq)
                        table.pop(rid, None)
                        release_pending = getattr(
                            self, "_write_recovery_release_pending", None
                        )
                        if not isinstance(release_pending, list):
                            release_pending = []
                            self._write_recovery_release_pending = release_pending
                        if rid not in release_pending:
                            release_pending.append(rid)
                        logger.info(
                            "PUSH_REG final generation complete req=%s epoch=%s seq=%s",
                            rid,
                            epoch,
                            seq,
                        )
                        break
        failures = getattr(meta, "write_failure_reasons", None)
        failure_epochs = getattr(meta, "write_failure_epochs", None)
        if isinstance(failures, dict) and failures:
            target = getattr(self, "_write_recovery_failures", None)
            if not isinstance(target, dict):
                target = {}
                self._write_recovery_failures = target
            for rid, reason in failures.items():
                if not isinstance(rid, str) or not rid:
                    continue
                ep_hint = (
                    str(failure_epochs.get(rid) or "")
                    if isinstance(failure_epochs, dict)
                    else ""
                )
                if self._is_recovery_evidence_finalized(rid, ep_hint):
                    continue
                if len(target) >= 4096 and rid not in target:
                    target.pop(next(iter(target)))
                target[rid] = reason
        if isinstance(failure_epochs, dict) and failure_epochs:
            target = getattr(self, "_write_recovery_failure_epochs", None)
            if not isinstance(target, dict):
                target = {}
                self._write_recovery_failure_epochs = target
            for rid, epoch in failure_epochs.items():
                if not isinstance(rid, str) or not rid:
                    continue
                ep_str = str(epoch or "")
                if self._is_recovery_evidence_finalized(rid, ep_str):
                    continue
                if len(target) >= 4096 and rid not in target:
                    target.pop(next(iter(target)))
                if rid not in target or (
                    isinstance(failures, dict) and rid in failures
                ):
                    target[rid] = ep_str
        self._record_recovery_failure_context(meta)
        self._record_recovery_drain_evidence(meta)
        staging_states = getattr(meta, "staging_states", None)
        staging_entries = getattr(meta, "staging_state_entries", None)
        if (isinstance(staging_states, dict) and staging_states) or staging_entries:
            gate_states = getattr(self, "_store_recovery_gate_states", None)
            if not isinstance(gate_states, dict):
                gate_states = {}
                self._store_recovery_gate_states = gate_states
            probes = getattr(self, "_store_recovery_probe_reqs", None)
            fences = getattr(self, "_store_recovery_probe_fences", None) or {}
            expected_p_ranks = self._write_recovery_expected_ranks()
            expected_p_set = (
                set(range(expected_p_ranks)) if expected_p_ranks > 0 else set()
            )
            for rid in set(staging_states or ()) | {
                item[0]
                for item in (staging_entries or ())
                if isinstance(item, tuple)
                and len(item) == 4
                and isinstance(item[0], str)
            }:
                if not (isinstance(probes, set) and rid in probes):
                    # Unsolicited or stale report for a request that is not
                    # under an active probe fence cannot converge anything.
                    continue
                current_fence = fences.get(rid) if isinstance(fences, dict) else None
                if current_fence is None:
                    continue
                current_entries: dict[int, str] = {}
                if isinstance(staging_entries, (set, frozenset, list, tuple)):
                    for item in staging_entries:
                        if not (isinstance(item, tuple) and len(item) == 4):
                            continue
                        e_rid, e_rank, e_fence, e_state = item
                        if e_rid != rid or e_fence != current_fence:
                            continue
                        if not isinstance(e_rank, int) or isinstance(e_rank, bool):
                            continue
                        state = _normalize_staging_state(e_state)
                        old = current_entries.get(e_rank)
                        if old is None or staging_state_severity(
                            state
                        ) > staging_state_severity(old):
                            current_entries[e_rank] = state
                if not current_entries:
                    continue
                # Require every expected writer rank to report for the active
                # fence in this aggregated step; a missing rank stays pending.
                valid = (
                    {
                        rank: state
                        for rank, state in current_entries.items()
                        if rank in expected_p_set
                    }
                    if expected_p_set
                    else {}
                )
                if any(state == "blocked" for state in valid.values()):
                    normalized = "blocked"
                elif (
                    expected_p_set
                    and expected_p_set <= valid.keys()
                    and all(
                        state in ("safe", "drained", "isolated")
                        for state in valid.values()
                    )
                ):
                    normalized = max(valid.values(), key=staging_state_severity)
                else:
                    normalized = "pending"
                gate_states[rid] = normalized
                if normalized != "pending":
                    gate_message = (
                        "PUSH_REG store recovery gate converged req_id=%s "
                        "fence=%s ranks_reported=%d ranks_expected=%d state=%s"
                    )
                    gate_args = (
                        rid,
                        current_fence,
                        len(valid),
                        len(expected_p_set),
                        normalized,
                    )
                    if normalized == "blocked":
                        logger.warning(gate_message, *gate_args)
                    else:
                        logger.info(gate_message, *gate_args)
                if normalized != "pending" and isinstance(probes, set):
                    probes.discard(rid)
        self._maybe_report_recovery_evidence()
        for rid in finished:
            self._reg_allocations.pop(rid, None)
            self._cleanup_write_recovery_request(rid)

    def update_connector_output(self, connector_output) -> None:
        if hasattr(self, "_reg_allocations"):
            self._apply_registration_safety(connector_output)
        super().update_connector_output(connector_output)
        deadlines = getattr(self, "_push_registration_deadlines", None)
        pending_regs = getattr(self, "_push_pending_registrations", None)
        staged_map = getattr(self, "_pending_reg_staged_at", None)
        for req_id in getattr(connector_output, "failed_recving", None) or ():
            is_d_side = (
                (isinstance(deadlines, dict) and req_id in deadlines)
                or (isinstance(pending_regs, dict) and req_id in pending_regs)
                or (isinstance(staged_map, dict) and req_id in staged_map)
            )
            if not is_d_side:
                continue
            if isinstance(deadlines, dict):
                deadlines.pop(req_id, None)
            if isinstance(pending_regs, dict):
                pending_regs.pop(req_id, None)
            if isinstance(staged_map, dict):
                staged_map.pop(req_id, None)
        inflight_chunks = getattr(self, "_aborted_chunk_send_inflight", None)
        gen_results_tbl = getattr(self, "_write_generation_results", None)
        report_scopes = getattr(self, "_recovery_report_scopes", None)
        report_reasons = getattr(self, "_recovery_report_reasons", None)
        write_failures = getattr(self, "_write_recovery_failures", None)
        evidence_deadlines = getattr(self, "_recovery_evidence_deadlines", None)
        evidence_epochs = getattr(self, "_recovery_evidence_epochs", None)
        failed_recving_set = set(
            getattr(connector_output, "failed_recving", None) or ()
        )
        finished_sending_set = set(
            getattr(connector_output, "finished_sending", None) or ()
        )
        finished_recving_set = set(
            getattr(connector_output, "finished_recving", None) or ()
        )
        inflight_sends = getattr(self, "_recovery_inflight_sends", None)
        for req_id in finished_sending_set:
            if isinstance(inflight_chunks, set):
                inflight_chunks.discard(req_id)
            if isinstance(gen_results_tbl, dict):
                gen_results_tbl.pop(req_id, None)
            if isinstance(inflight_sends, dict):
                inflight_sends.pop(req_id, None)
        active_scopes = getattr(self, "_write_recovery_scopes", None)
        for req_id in finished_sending_set | finished_recving_set:
            if (
                req_id in failed_recving_set
                or (isinstance(report_reasons, dict) and req_id in report_reasons)
                or (isinstance(write_failures, dict) and req_id in write_failures)
                or (isinstance(active_scopes, dict) and req_id in active_scopes)
            ):
                continue
            if isinstance(report_scopes, dict):
                report_scopes.pop(req_id, None)
            if isinstance(evidence_deadlines, dict):
                evidence_deadlines.pop(req_id, None)
            if isinstance(evidence_epochs, dict):
                evidence_epochs.pop(req_id, None)

    def build_connector_meta(self, scheduler_output):
        prev_deadlines = set(self._push_registration_deadlines)
        meta = super().build_connector_meta(scheduler_output)
        reqs_to_send = getattr(meta, "reqs_to_send", None)
        report_scopes = getattr(self, "_recovery_report_scopes", None)
        if (
            isinstance(reqs_to_send, dict)
            and reqs_to_send
            and isinstance(report_scopes, dict)
        ):
            inflight_sends = getattr(self, "_recovery_inflight_sends", None)
            if not isinstance(inflight_sends, dict):
                inflight_sends = {}
                self._recovery_inflight_sends = inflight_sends
            now = time.perf_counter()
            for send_rid, lease_dl in reqs_to_send.items():
                if send_rid not in report_scopes:
                    continue
                if len(inflight_sends) >= 4096 and send_rid not in inflight_sends:
                    expired_k = next(
                        (k for k, dl in inflight_sends.items() if now >= dl), None
                    )
                    inflight_sends.pop(
                        expired_k
                        if expired_k is not None
                        else next(iter(inflight_sends)),
                        None,
                    )
                inflight_sends[send_rid] = float(lease_dl)
        recovered_reqs = getattr(self, "_store_recovered_reqs", None)
        if isinstance(recovered_reqs, set) and recovered_reqs:
            meta.store_recovered_reqs = tuple(sorted(recovered_reqs))
        scopes = getattr(self, "_write_recovery_scopes", None)
        pending_scopes = getattr(self, "_write_recovery_scope_pending", None)
        if isinstance(scopes, dict) and scopes:
            if isinstance(pending_scopes, dict) and pending_scopes:
                meta.write_recovery_scopes = dict(pending_scopes)
                pending_scopes.clear()
            elif not isinstance(pending_scopes, dict):
                # Legacy test doubles may pre-populate scopes without deltas.
                meta.write_recovery_scopes = dict(scopes)
        rejections = getattr(self, "_write_retry_rejections", None)
        if isinstance(rejections, list) and rejections:
            meta.write_retry_rejections = tuple(rejections)
            rejections.clear()
        syncs = getattr(self, "_write_retry_sync_pending", None)
        if isinstance(syncs, list) and syncs:
            meta.write_retry_sync_reqs = tuple(dict.fromkeys(syncs))
            syncs.clear()
        commits = getattr(self, "_write_recv_commit_pending", None)
        if isinstance(commits, list) and commits:
            meta.write_recv_commit_reqs = tuple(dict.fromkeys(commits))
            commits.clear()
        probes = getattr(self, "_store_recovery_probe_reqs", None)
        if isinstance(probes, set) and probes:
            meta.store_recovery_probes = tuple(sorted(probes))
            fences = getattr(self, "_store_recovery_probe_fences", None) or {}
            meta.store_recovery_probe_fences = {
                rid: int(fences[rid]) for rid in sorted(probes) if rid in fences
            }
        evidence_probes = self._pending_recovery_evidence_probes(advance=True)
        if evidence_probes:
            meta.write_recovery_evidence_probes = evidence_probes
        blocked_workers = getattr(self, "_store_recovery_blocked_workers", None)
        if isinstance(blocked_workers, set) and blocked_workers:
            meta.store_recovery_blocked_reqs = tuple(sorted(blocked_workers))
            blocked_workers.clear()
        pending_cleanup = getattr(self, "_store_recovery_pending_cleanup", None)
        if isinstance(pending_cleanup, set) and pending_cleanup:
            for rid in list(pending_cleanup):
                self._cleanup_store_recovery_gate(rid)
            pending_cleanup.clear()
        resets = getattr(self, "_store_recovery_reset_reqs", None)
        if isinstance(resets, list) and resets:
            meta.store_recovery_reset_reqs = tuple(dict.fromkeys(resets))
            resets.clear()
        releases = getattr(self, "_write_recovery_release_pending", None)
        if isinstance(releases, list) and releases:
            meta.write_recovery_release_reqs = tuple(dict.fromkeys(releases))
            releases.clear()
        producer_peers = getattr(self, "_producer_peers", None)
        if producer_peers:
            meta.producer_peers.update(producer_peers)
            producer_peers.clear()
        staged_map = getattr(self, "_pending_reg_staged_at", None)
        if isinstance(staged_map, dict) and staged_map:
            pending_regs = getattr(self, "_push_pending_registrations", None)
            if isinstance(pending_regs, dict):
                for req_id in list(staged_map):
                    if req_id not in pending_regs:
                        staged_map.pop(req_id, None)
            else:
                staged_map.clear()
        expired_regs = prev_deadlines - set(self._push_registration_deadlines)
        if expired_regs and hasattr(meta, "expired_recv_reqs"):
            meta.expired_recv_reqs = tuple(sorted(expired_regs))
        immediate_failed = getattr(self, "_immediate_failed_recv_reqs", None)
        if isinstance(immediate_failed, set) and immediate_failed:
            if hasattr(meta, "failed_recv_reqs"):
                meta.failed_recv_reqs = tuple(sorted(immediate_failed))
            immediate_failed.clear()
        aborted_recv = getattr(self, "_aborted_recv_reqs", None)
        if isinstance(aborted_recv, set) and aborted_recv:
            if hasattr(meta, "aborted_recv_reqs"):
                meta.aborted_recv_reqs = tuple(sorted(aborted_recv))
            aborted_recv.clear()
        aborted_chunks = getattr(self, "_aborted_chunk_send_reqs", None)
        if isinstance(aborted_chunks, set) and aborted_chunks:
            if hasattr(meta, "aborted_chunk_send_reqs"):
                meta.aborted_chunk_send_reqs = tuple(sorted(aborted_chunks))
            aborted_chunks.clear()
        if not self._chunk_candidates:
            return meta

        for new_req in scheduler_output.scheduled_new_reqs:
            self._maybe_emit_chunk(
                meta,
                new_req.req_id,
                scheduler_output.num_scheduled_tokens.get(new_req.req_id, 0),
                new_req.num_computed_tokens,
                new_req.block_ids,
            )

        cached = scheduler_output.scheduled_cached_reqs
        resumed = getattr(cached, "resumed_req_ids", set()) or set()
        block_table_updates = (
            getattr(scheduler_output, "block_table_updates", None) or {}
        )
        for idx, request_id in enumerate(cached.req_ids):
            new_blocks = cached.new_block_ids[idx]
            if request_id in resumed:
                self._chunk_blocks.pop(request_id, None)
                if cand := self._chunk_candidates.get(request_id):
                    cand["emitted_tokens"] = 0
                    cand["emitted_target_blocks"] = [0] * len(self._chunk_block_sizes)
                    cand["emitted_quant_blocks"] = [0] * len(self._chunk_block_sizes)
            if request_id in block_table_updates:
                self._chunk_blocks.pop(request_id, None)
                new_blocks = block_table_updates[request_id]
            self._maybe_emit_chunk(
                meta,
                request_id,
                scheduler_output.num_scheduled_tokens.get(request_id, 0),
                cached.num_computed_tokens[idx],
                new_blocks,
            )

        return meta

    def request_finished(self, request, block_ids):
        from vllm.v1.request import RequestStatus

        self._discard_remote_decode(request)
        req_params = request.kv_transfer_params
        is_p_node = bool(req_params and req_params.get("do_remote_decode"))
        was_unallocated_remote_prefill = bool(
            req_params and req_params.get("do_remote_prefill")
        )
        was_awaiting_remote_kv = (
            not is_p_node and request.request_id in self._push_registration_deadlines
        )
        was_chunk_committed = request.request_id in self._chunk_committed
        delay_free_blocks, params = super().request_finished(request, block_ids)
        if was_unallocated_remote_prefill:
            self._reqs_need_recv.pop(request.request_id, None)
            self._stage_release_only_registration(request.request_id, req_params)
        elif was_awaiting_remote_kv and request.status not in (
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_STOPPED,
        ):
            aborted_recv = getattr(self, "_aborted_recv_reqs", None)
            if not isinstance(aborted_recv, set):
                aborted_recv = set()
                self._aborted_recv_reqs = aborted_recv
            aborted_recv.add(request.request_id)
            self._stage_release_only_registration(
                request.request_id, req_params, cancel_active_recv=True
            )
        recovered = getattr(self, "_store_recovered_reqs", None)
        blocked = getattr(self, "_store_recovery_blocked_reqs", None)
        is_recovered = (
            is_p_node and isinstance(recovered, set) and request.request_id in recovered
        )
        no_write_confirmed = (
            isinstance(blocked, set)
            and request.request_id in blocked
            and self._store_recovery_no_write_confirmed(request.request_id)
        )
        fast_recovered_abort = is_recovered and (
            not was_chunk_committed or no_write_confirmed
        )
        interrupted_recovery = is_recovered and (
            request.request_id in self._chunk_candidates
            or (isinstance(blocked, set) and request.request_id in blocked)
        )
        if (
            is_p_node
            and (not delay_free_blocks or interrupted_recovery)
            and was_chunk_committed
            and not fast_recovered_abort
            and any(len(group) > 0 for group in block_ids)
        ):
            # At least one prefill chunk was already handed to workers and may
            # have an in-flight RDMA WRITE reading these source blocks. Hold
            # block reclamation until workers confirm all active handles left
            # the NIC/UCX layer (mirrors opt_nixl commit c0558773).
            self._reqs_not_processed.discard(request.request_id)
            self._reqs_need_send[request.request_id] = (
                time.perf_counter() + self._kv_lease_duration
            )
            aborted_chunks = getattr(self, "_aborted_chunk_send_reqs", None)
            if not isinstance(aborted_chunks, set):
                aborted_chunks = set()
                self._aborted_chunk_send_reqs = aborted_chunks
            aborted_chunks.add(request.request_id)
            inflight_chunks = getattr(self, "_aborted_chunk_send_inflight", None)
            if not isinstance(inflight_chunks, set):
                inflight_chunks = set()
                self._aborted_chunk_send_inflight = inflight_chunks
            inflight_chunks.add(request.request_id)
            delay_free_blocks = True
        if fast_recovered_abort:
            # Either no chunk was ever handed to workers for this recovered
            # request, or every producer rank proved the guard fenced the
            # request before any WRITE was submitted. Notify D through the
            # existing no-send abort path (worker :ERR or tombstone) and drop
            # the finished-block / lease state so P blocks release immediately.
            self._newly_finished_push_blocks.pop(request.request_id, None)
            self._finished_request_blocks.pop(request.request_id, None)
            self._reqs_need_send.pop(request.request_id, None)
            aborted_chunks = getattr(self, "_aborted_chunk_send_reqs", None)
            if isinstance(aborted_chunks, set):
                aborted_chunks.discard(request.request_id)
            inflight_chunks = getattr(self, "_aborted_chunk_send_inflight", None)
            if isinstance(inflight_chunks, set):
                inflight_chunks.discard(request.request_id)
            self._reqs_not_processed.add(request.request_id)
            delay_free_blocks = False
        if params is not None:
            params["pp_size"] = self.vllm_config.parallel_config.pipeline_parallel_size
            params["pp_split"] = self._pp_split

        if request.request_id in self._chunk_committed:
            self._newly_finished_push_blocks.pop(request.request_id, None)
            self._chunk_committed.discard(request.request_id)

        self._chunk_candidates.pop(request.request_id, None)
        self._chunk_blocks.pop(request.request_id, None)
        self._requantize_pending.pop(request.request_id, None)
        self._hit_prefix.pop(request.request_id, None)
        self._cleanup_write_recovery_request(
            request.request_id,
            preserve_gate=self._store_recovery_gate_active(request.request_id),
        )
        self._remote_block_starts.pop(request.request_id, None)
        admitted = getattr(self, "_producer_admitted_at", None)
        if isinstance(admitted, dict):
            admitted.pop(request.request_id, None)
        blocked = getattr(self, "_store_recovery_blocked_reqs", None)
        if isinstance(blocked, set):
            blocked.discard(request.request_id)
        recovered = getattr(self, "_store_recovered_reqs", None)
        if isinstance(recovered, set):
            recovered.discard(request.request_id)
        no_write_ranks = getattr(self, "_store_recovery_no_write_ranks", None)
        if isinstance(no_write_ranks, dict):
            no_write_ranks.pop(request.request_id, None)
        immediate_failed = getattr(self, "_immediate_failed_recv_reqs", None)
        if isinstance(immediate_failed, set):
            immediate_failed.discard(request.request_id)
        derived_ids = getattr(self, "_derived_remote_request_ids", None)
        if isinstance(derived_ids, set):
            derived_ids.discard(request.request_id)
        return delay_free_blocks, params
