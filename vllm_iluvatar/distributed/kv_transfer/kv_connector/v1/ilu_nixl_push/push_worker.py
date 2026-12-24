# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push worker for IluNixlPushConnector (Single-Owner Actor, Write-Once, CompiledXferPlan)."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import msgspec
import numpy as np
import torch
import zmq
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
    NixlConnectorMetadata,
    RemoteMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
    _is_ssm_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    get_base_request_id,
)
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.kv_cache_interface import FullAttentionSpec

import vllm_iluvatar
from vllm_iluvatar.version import format_identity

from ..ilu_nixl_common.dsv41 import (
    evaluate_pre_quorum,
    expected_producer_coordinates,
    resolve_dsv41_layout,
    validate_decode_pp_split,
)
from ..ilu_nixl_common.fp8_hetero.wire_layout import (
    HeteroDtypeConfig,
    WirePlan,
    _unwrap_push_connector,
    use_host_staging_wire,
)
from ..ilu_nixl_common.fp8_hetero.xfer_trace import ENABLED as TRACE
from ..ilu_nixl_common.fp8_hetero.xfer_trace import trace
from ..ilu_nixl_common.kernel_sync import (
    has_mixed_transfer_attention_manager_blocks,
)
from ..ilu_nixl_common.pp_topology import (
    is_mtp_layer_name,
    parse_pp_stage_layer_sets,
    pp_num_stages,
    pp_total_layers,
    resolve_pp_split,
)
from ..ilu_nixl_common.types import (
    format_push_notif,
    parse_push_notif,
)
from .base_scheduler import _parse_disconnect_payload
from .base_worker import IluNixlPushWorkerMixin
from .chunk_tracker import (
    _CHUNK_PROGRESS_PREFIX,
    ChunkTrackerMixin,
    RegistrationKey,
    _ChunkBulkTask,
    canonical_base_req_id,
    registration_key,
    request_id_match_keys,
)
from .handshake import (
    HandshakeMixin,
    _HandshakeInstallTask,
    is_nixl_peer_invalid_error,
)
from .lifecycle import (
    MAX_OBSERVED_TEARDOWN_IDS,
    PEER_ROUTE_TABLES,
    RemoteEngineSession,
    RemoteSessionState,
    WorkerRole,
)
from .metadata import (
    DISCONNECT_ALL_ENGINE_ID,
    TEARDOWN_COMPLETE_MSG,
    WORKER_CTRL_REGISTER_MSG,
    WORKER_CTRL_REGISTERED_REPLY,
    ChunkPushPlan,
    ChunkPushReqMeta,
    HmaTransferRoute,
    IluNixlPushTransferRegion,
    PushObservabilityStats,
    RegionPairing,
    ReqMeta,
    resolve_push_registration_timeout,
)
from .progress import PushWriterWake, ucx_progress
from .recovery import REG_RELAY, RegistrationRecovery
from .registration import RegistrationMixin
from .write_recovery import (
    WRITE_RETRY_STATUS,
    PermitDecision,
    RecoveryScope,
    RouterRecoveryAuthorizer,
    WriteFailure,
    WriteFailureReason,
    normalize_authorizer,
    recovery_router_url,
    redact_router_url,
    typed_error_status,
    write_recovery_enabled,
    write_recovery_topology_supported,
)
from .xfer_plan import (
    CompiledXferPlan,
    align_push_group_blocks,
    concat_descriptor_arrays,
    expand_logical_group,
    nixl_block_size_ratio,
    pair_kernel_pages,
)

logger = init_logger(__name__)


@dataclass
class DecodeCancellation:
    registration: dict[str, Any]
    received_at: float
    drained: bool = False
    draining: bool = False
    fenced_pending: bool = False
    retry_generation: bool = False
    producer: str | None = None


def _infer_pp_split(vllm_config) -> str:
    """Return canonical PP stage split string for metadata & pairing."""
    return resolve_pp_split(vllm_config)


def _parse_superseded_tids(raw: object, *, exclude_tid: int = 0) -> tuple[int, ...]:
    """Extract bounded positive superseded teardown IDs from control payload."""
    if not isinstance(raw, (list, tuple)) or not raw:
        return ()
    seen: dict[int, None] = {}
    for item in raw:
        if isinstance(item, bool):
            continue
        try:
            tid = int(item)
        except (TypeError, ValueError):
            continue
        if tid > 0 and tid != exclude_tid:
            seen.pop(tid, None)
            seen[tid] = None
            if len(seen) > MAX_OBSERVED_TEARDOWN_IDS:
                seen.pop(next(iter(seen)))
    return tuple(seen)


class IluNixlPushConnectorWorkerMixin(
    ChunkTrackerMixin,
    HandshakeMixin,
    RegistrationMixin,
    IluNixlPushWorkerMixin,
):
    """Single-Owner Push PD worker mixin with Write-Once & CompiledXferPlan."""

    _hetero_cfg = HeteroDtypeConfig()
    _wire_plan: WirePlan | None = None
    _pool = None
    _pipeline = None
    _stager = None
    _host_staging_producer = False
    _cuda_device_id: int | None = None
    _supports_pp_hma = False
    _explicit_ucx_progress = False

    def __init__(self, *args, **kwargs):
        vllm_config = args[0] if args else kwargs.get("vllm_config")
        kv_cache_config = args[2] if len(args) > 2 else kwargs.get("kv_cache_config")
        self.dsv41_layout = resolve_dsv41_layout(vllm_config)
        validate_decode_pp_split(vllm_config, self.dsv41_layout)
        self._virtual_packed_regions = False
        self._empty_producer_rank = False
        self._skipped_layers: list[str] = []
        self._local_desc_cumsum: np.ndarray | None = None
        self._remote_desc_cumsum: dict[str, dict[int, np.ndarray]] = {}
        self.region_pairings: dict[str, dict[int, list[RegionPairing]]] = {}
        self._mamba_hma_routes: dict[str, dict[int, list[HmaTransferRoute]]] = {}
        self._remote_fa_num_regions: dict[str, dict[int, int]] = {}
        self._selected_ssm_remote_region_ids: dict[str, dict[int, list[int]]] = {}
        self._inactive_remote_keys: dict[str, set[int]] = {}
        self._remote_kv_layer_end_by_engine: dict[str, int | None] = {}
        self._remote_supports_block_starts: dict[str, bool] = {}
        self._remote_group_is_ssm_by_engine: dict[str, list[bool] | None] = {}
        self._compiled_xfer_plans: dict[str, dict[int, CompiledXferPlan]] = {}
        self._push_engine_by_address: dict[tuple[str, int, bool], str] = {}
        self._inflight_send_engines: dict[str, str] = {}
        self._inflight_send_targets: dict[str, tuple[str, str, list[int]]] = {}
        self._obs_stats = PushObservabilityStats()
        self._nixl_lifecycle_lock = threading.RLock()
        self._nixl_shutting_down = False

        # Single-Owner NIXL Actor inboxes (main/initiator -> nixl-push-writer)
        self._handshake_install_inbox: queue.Queue[_HandshakeInstallTask] = (
            queue.Queue()
        )
        self._pending_handshake_install_lock = threading.Lock()
        self._pending_handshake_install_futures: set[Future[dict[int, str]]] = set()
        self._hb_send_inbox: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._raw_notif_send_inbox: queue.Queue[tuple[str, bytes]] = queue.Queue()
        self._evict_engine_inbox: queue.Queue[tuple[str, bool]] = queue.Queue()
        self._pending_engine_evictions: set[str] = set()

        # V2 bitset notification state on D
        self._recv_notif_bitsets: dict[str, set[tuple[int, int]]] = defaultdict(set)
        self._recv_cancel_bitsets: dict[str, set[tuple[int, int]]] = defaultdict(set)
        self._recv_cancel_anonymous_counts_by_req: dict[str, int] = defaultdict(int)
        self._failed_pre_recvs: set[str] = set()

        parallel_config = getattr(vllm_config, "parallel_config", None)
        original_pp_size = getattr(parallel_config, "pipeline_parallel_size", 1)
        unwrapped_transfer_cfg = _unwrap_push_connector(
            getattr(vllm_config, "kv_transfer_config", None)
        )
        is_consumer = (
            unwrapped_transfer_cfg is not None
            and getattr(unwrapped_transfer_cfg, "kv_role", None) == "kv_consumer"
        )
        hetero_cfg = (
            HeteroDtypeConfig.from_vllm_config(vllm_config, kv_cache_config)
            if vllm_config is not None
            else HeteroDtypeConfig()
        )
        requires_hma = (
            vllm_config is not None
            and kv_cache_config is not None
            and not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(
                not isinstance(group.kv_cache_spec, FullAttentionSpec)
                for group in getattr(
                    kv_cache_config,
                    "transfer_groups",
                    kv_cache_config.kv_cache_groups,
                )
            )
        )
        should_bypass_upstream_pp_guard = original_pp_size > 1 and (
            is_consumer or requires_hma
        )
        self._bypass_upstream_pp_hma_guard = should_bypass_upstream_pp_guard
        if should_bypass_upstream_pp_guard:
            try:
                parallel_config.pipeline_parallel_size = 1
            except Exception:
                object.__setattr__(parallel_config, "pipeline_parallel_size", 1)
        native_wake = PushWriterWake()
        try:
            with ucx_progress(vllm_config.kv_transfer_config, native_wake) as explicit:
                self._explicit_ucx_progress = explicit
                super().__init__(*args, **kwargs)
        except BaseException:
            native_wake.close()
            raise
        finally:
            if should_bypass_upstream_pp_guard:
                try:
                    parallel_config.pipeline_parallel_size = original_pp_size
                except Exception:
                    object.__setattr__(
                        parallel_config,
                        "pipeline_parallel_size",
                        original_pp_size,
                    )

        if native_wake.enabled:
            self._push_writer_wake = native_wake

        if should_bypass_upstream_pp_guard:
            self.pp_size = original_pp_size

        # Disable unilateral idle-TTL peer eviction by default on push workers.
        # Unilateral remove_remote_agent + notif_agents_only re-handshake leaves
        # UCX 1.21 endpoints without indirect ep_id, causing multi-fragment AM
        # (>8,246 B) PUSH_REG messages to be silently dropped by ucp_am_long_*_handler.
        # Dead/restarted peers are handled by peer-replacement tracking and symmetric
        # disconnect/teardown. If explicitly enabling engine_ttl > 0, pair it with
        # push_registration_max_retries > 0 so dropped notifications retry via relay.
        raw_engine_ttl = self.kv_transfer_config.get_from_extra_config(
            "engine_ttl", 0.0
        )
        self._engine_ttl = float(raw_engine_ttl) if raw_engine_ttl is not None else 0.0

        # Upstream NixlBaseConnectorWorker unwraps UniformTypeKVCacheSpecs into
        # per-layer specs; when every unwrapped layer subclasses
        # FullAttentionSpec (e.g. GLM-5.3 / DeepSeek-V3.2 main MLA + indexer
        # MLAAttentionSpec with different page sizes), upstream clears
        # _is_hma_required even though the scheduler keeps it True and P/D
        # region orders diverge. Restore HMA semantic pairing on both P and D.
        if requires_hma and not self._is_hma_required:
            self._is_hma_required = True

        self._stock_pop_done_transfers_supports_kind = (
            "kind" in inspect.signature(super()._pop_done_transfers).parameters
        )
        parent_handshake = getattr(super(), "_nixl_handshake", None)
        self._handshake_uses_pp_tuple_protocol = bool(
            parent_handshake is not None
            and "notif_agents_only" in inspect.signature(parent_handshake).parameters
        )
        self._hetero_cfg = (
            hetero_cfg
            if vllm_config is not None
            else HeteroDtypeConfig.from_vllm_config(
                self.vllm_config, getattr(self, "kv_cache_config", None)
            )
        )
        self._host_staging_producer = use_host_staging_wire(self.vllm_config)
        if self._hetero_cfg.enabled and not is_consumer:
            if not self.use_host_buffer:
                raise ValueError(
                    "hetero_kv_dtype requires kv_buffer_device=cpu: "
                    "PD hardware heterogeneity must transfer through a host buffer"
                )
            if self.vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
                raise ValueError(
                    "hetero_kv_dtype requires the hybrid KV cache manager; "
                    "do not pass --disable-hybrid-kv-cache-manager"
                )

        self._stage_inbox: queue.Queue[Any] = queue.Queue()
        self._chunk_meta: dict[tuple[str, int], ChunkPushReqMeta] = {}

        self.pp_rank = get_pp_group().rank_in_group
        self.pp_world_size = get_pp_group().world_size
        self.pp_split = resolve_pp_split(self.vllm_config)
        assert pp_num_stages(self.pp_split) == self.pp_world_size, (
            "PP split count must equal pp_size"
        )
        self.layer_region_ids: dict[str, list[int]] = {}
        self.region_ids_by_group: list[np.ndarray] = []
        self.transfer_regions: list[IluNixlPushTransferRegion] = []
        self.packed_block_stride = 0
        self._region_page_ratios: list[int] = []
        self._region_desc_offsets: list[int] = []
        self.local_region_ids_by_group: dict[str, dict[int, list[np.ndarray]]] = {}
        self.remote_region_ids_by_group: dict[str, dict[int, list[np.ndarray]]] = {}
        self._remote_pp_size_by_engine: dict[str, int] = {}
        self._remote_pp_split_by_engine: dict[str, str] = {}

        self._writer_done_sending: queue.Queue[tuple[str, bool]] = queue.Queue()
        self.pre_recvs: set[str] = set()

        # Completions whose NIXL WRITE is DONE but which cannot be reported yet:
        # the scheduler has not registered the request's lease (``chunk 0`` can
        # complete several prefill steps before ``request_finished``), or later
        # chunks still need those blocks pinned. ``req_id -> buffered_at``
        # mirrors Opt's ``_sends_completed_early``; dropping these (the previous
        # behaviour) stranded every block on ``kv_lease_duration``.
        self._send_done_pending: dict[str, float] = {}
        self._send_done_pending_lock = threading.Lock()
        # Per-request absolute hard deadline for P-side KV leases, so a decoder
        # that keeps heartbeating cannot pin producer blocks forever, while
        # defaulting safely above ``push_registration_timeout + kv_lease_duration``.
        self._kv_lease_duration_cfg = int(
            self.kv_transfer_config.get_from_extra_config("kv_lease_duration", 30)
        )
        self._push_registration_timeout = resolve_push_registration_timeout(
            self.kv_transfer_config
        )
        raw_max_lease_dur = self.kv_transfer_config.get_from_extra_config(
            "push_max_lease_duration", None
        )
        if raw_max_lease_dur is not None:
            configured_max_lease = float(raw_max_lease_dur)
            if configured_max_lease <= 0:
                raise ValueError(
                    f"push_max_lease_duration must be > 0, got {configured_max_lease}"
                )
            self._max_lease_duration = max(
                configured_max_lease, float(self._kv_lease_duration_cfg)
            )
        else:
            self._max_lease_duration = self._push_registration_timeout + float(
                self._kv_lease_duration_cfg
            )
        self._recovery = RegistrationRecovery(self)
        self._lease_hard_deadlines: dict[str, float] = {}
        self._lease_capped_reqs: set[str] = set()
        self._lease_err_notified_reqs: set[str] = set()
        self._source_retire_inbox: queue.Queue[tuple[str, bool]] = queue.Queue()
        self._source_retirement_requested: set[str] = set()
        self._source_draining: dict[str, bool] = {}
        self._abort_err_inbox: queue.Queue[tuple[str, bool]] = queue.Queue()
        self._deferred_abort_err_inbox: queue.Queue[
            tuple[str, str] | tuple[str, str, str]
        ] = queue.Queue()
        self._deferred_cancel_ack_inbox: queue.Queue[
            tuple[str, str] | tuple[str, str, str]
        ] = queue.Queue()
        self._aborted_req_tombstones: dict[str, tuple[float, bool, bool]] = {}
        self._cancelled_d_regs: dict[RegistrationKey, DecodeCancellation] = {}
        self._aborted_inflight_sends: set[str] = set()
        self._cancel_ack_inflight_sends: set[str] = set()
        self._draining_d_cancels: dict[str, DecodeCancellation] = {}
        self._aborted_recv_reqs: set[str] = set()
        self._settled_recv_bases: dict[str, float] = {}
        self._req_peer_targets: dict[str, tuple[str, str]] = {}
        self._recv_deadlines: dict[str, float] = {}
        self._scheduler_expired_recv_reqs: set[str] = set()

        # Disconnect / teardown lifecycle state (aligned with opt_nixl params).
        self._is_consumer_role = bool(is_consumer)
        self._session_role: WorkerRole = (
            "consumer" if self._is_consumer_role else "producer"
        )
        self._consumer_disconnect_grace = float(
            self.kv_transfer_config.get_from_extra_config(
                "consumer_disconnect_grace", 30.0
            )
        )
        self._producer_disconnect_drain_timeout = float(
            self.kv_transfer_config.get_from_extra_config(
                "producer_disconnect_drain_timeout", 300.0
            )
        )
        dp_index = int(
            getattr(
                getattr(self.vllm_config, "parallel_config", None),
                "data_parallel_index",
                0,
            )
            or 0
        )
        side_host = envs.VLLM_NIXL_SIDE_CHANNEL_HOST
        if side_host in ("0.0.0.0", "::", ""):
            side_host = "127.0.0.1"
        side_port = int(envs.VLLM_NIXL_SIDE_CHANNEL_PORT) + dp_index
        self._scheduler_side_channel_addr = make_zmq_path("tcp", side_host, side_port)
        self._worker_global_rank = self.pp_rank * self.world_size + self.tp_rank

        self._session_lock = threading.Lock()
        self._remote_sessions: dict[str, RemoteEngineSession] = {}
        self._engine_generations: dict[str, int] = {}
        self._handshake_future_gens: dict[str, int] = {}
        self._disconnect_inbox: queue.Queue[
            tuple[str, int] | tuple[str, int, tuple[int, ...]]
        ] = queue.Queue()
        self._acked_teardown_ids: dict[int, str] = {}
        self._acked_teardown_reports: dict[int, tuple[str, int, int, int, str]] = {}
        self._pending_bulk_teardowns: dict[int, set[str]] = {}
        self._pending_bulk_unmapped_agents: dict[int, set[str]] = {}
        self._pending_invalidated_eids: set[str] = set()
        self._known_inbound_agents: set[str] = set()
        self._agent_engine_history: dict[str, str] = {}
        self._unmapped_inbound_agents: set[str] = set()
        self._teardown_report_outbox: queue.Queue[tuple[str, int, int, int, str]] = (
            queue.Queue()
        )
        self._ctrl_listener_stop = threading.Event()
        self._ctrl_listener_thread: threading.Thread | None = None
        self._recv_state_lock = threading.Lock()
        self._recving_engine_by_req: dict[str, str] = {}
        self._disconnect_failed_recv_reqs: set[str] = set()

        # Chunked-bulk push state + O(1) request indices
        self._chunk_lock = threading.Lock()
        self._chunk_plans: dict[tuple[str, int], ChunkPushPlan] = {}
        self._chunk_pending: dict[tuple[str, int], ChunkPushReqMeta] = {}
        self._chunk_expected_layers: dict[tuple[str, int], tuple[str, ...]] = {}
        self._chunk_current: set[tuple[str, int]] = set()
        self._chunk_inbox: queue.Queue[_ChunkBulkTask] = queue.Queue()
        self._chunk_deferred: list[_ChunkBulkTask] = []
        self._chunk_draining_reqs: set[str] = set()
        self._chunk_open: set[str] = set()
        self._chunk_registrations: dict[str, dict[str, Any]] = {}
        self._store_recovery_cancelled_producers: set[str] = set()
        self._store_recovery_expired_registrations: set[str] = set()
        self._store_recovery_no_write_signals: set[str] = set()
        self._store_recovery_fenced_producers: dict[str, bool] = {}
        self._store_recovery_reqs: set[str] = set()
        self._write_submitted_reqs: set[str] = set()
        self._store_recovery_signals_lock = threading.Lock()
        self._write_recovery_enabled = write_recovery_enabled(
            self.kv_transfer_config
        ) and write_recovery_topology_supported(
            getattr(self, "vllm_config", vllm_config)
        )
        self._write_recovery_authorizer = None
        self._write_recovery_executor = None
        self._wr_inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._wr_results: queue.SimpleQueue = queue.SimpleQueue()
        self._wr_scopes: dict[str, dict[str, Any]] = {}
        self._wr_pending: dict[str, dict[str, Any]] = {}
        self._wr_active: set[str] = set()
        self._wr_retry_used: set[str] = set()
        self._wr_unproven: set[tuple[str, str]] = set()
        self._wr_unproven_expiry: dict[tuple[str, str], float] = {}
        self._wr_unproven_overflow_until: float = 0.0
        self._wr_proven_handles: set[int] = set()
        self._wr_handle_owner: dict[int, tuple[str, str]] = {}
        self._wr_generation_plans: dict[str, list[ChunkPushPlan]] = {}
        self._wr_generation_info: dict[str, dict[str, Any]] = {}
        self._wr_replay: dict[str, list[ChunkPushPlan]] = {}
        self._wr_replay_active: set[str] = set()
        self._wr_retry_drain: dict[str, DecodeCancellation] = {}
        self._wr_retry_drained: set[tuple[str, str]] = set()
        self._wr_failed_epochs: dict[str, dict[str, Any]] = {}
        self._wr_failed_epochs_lock = threading.Lock()
        self._wr_fenced_epochs: dict[tuple[str, str], float] = {}
        self._wr_probe_fence: dict[str, int] = {}
        self._wr_suppressed_report: set[str] = set()
        self._wr_started_reqs: set[str] = set()
        self._wr_fenced_stage_reqs: set[str] = set()
        self._wr_any_write_submitted: set[str] = set()
        self._wr_blocked_reqs: set[str] = set()
        self._wr_stage_generation: dict[str, int] = {}
        self._wr_latest_reg: dict[str, tuple[str, int]] = {}
        self._wr_alias_to_rid: dict[str, str] = {}
        self._wr_done_pending_epoch: dict[str, bool] = {}
        self._wr_legacy_regs: set[str] = set()
        self._stage_active: dict[str, int] = {}
        self._chunk_queued: dict[str, int] = {}
        self._staging_counts_lock = threading.Lock()
        # Lock order: _chunk_lock -> _wr_state_lock -> _sending_transfers_lock.
        # _wr_state_lock guards only flat container access and never nests.
        self._wr_state_lock = threading.Lock()
        self._wr_initialized = True
        self._ensure_req_indices()

        topology_supported = write_recovery_topology_supported(
            getattr(self, "vllm_config", vllm_config)
        )
        recovery_cfg_enabled = write_recovery_enabled(self.kv_transfer_config)
        kv_role = getattr(self.kv_transfer_config, "kv_role", None) or (
            "kv_consumer" if self._is_consumer_role else "kv_producer"
        )
        logger.info(
            "ilu_nixl_push worker startup version=%s path=%s kv_role=%s "
            "enable_preoutput_recovery_cfg=%s write_recovery_enabled=%s "
            "topology_supported=%s recovery_router_url=%s "
            "push_registration_max_retries=%s host_staging_producer=%s",
            format_identity(),
            vllm_iluvatar.__file__,
            kv_role,
            recovery_cfg_enabled,
            self._write_recovery_enabled,
            topology_supported,
            redact_router_url(recovery_router_url(self.kv_transfer_config)),
            int(getattr(self._recovery, "limit", 0) or 0),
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

    def _record_store_recovery_cancelled(self, *req_ids: str | None) -> None:
        self._record_store_recovery_signal(
            "_store_recovery_cancelled_producers", req_ids
        )

    def _record_store_recovery_expired(self, *req_ids: str | None) -> None:
        self._record_store_recovery_signal(
            "_store_recovery_expired_registrations", req_ids
        )

    def _record_store_recovery_no_write(self, req_id: str) -> None:
        self._record_store_recovery_signal(
            "_store_recovery_no_write_signals", (req_id,)
        )

    def _fence_store_recovery_producer_locked(
        self, req_id: str, *, no_write: bool
    ) -> None:
        # The fence grants one terminal action to a writer that was already
        # stopped by the recovery guard. The scheduler notification drains separately.
        if not hasattr(self, "_store_recovery_fenced_producers"):
            self._store_recovery_fenced_producers = {}
        self._store_recovery_fenced_producers[req_id] = no_write
        if no_write:
            self._record_store_recovery_no_write(req_id)

    def _record_store_recovery_signal(self, attr: str, req_ids) -> None:
        values = {rid for rid in req_ids if isinstance(rid, str) and rid}
        if not values:
            return
        lock = getattr(self, "_store_recovery_signals_lock", None)
        if lock is None:
            target = getattr(self, attr, None)
            if not isinstance(target, set):
                target = set()
                setattr(self, attr, target)
            target.update(values)
            return
        with lock:
            target = getattr(self, attr, None)
            if not isinstance(target, set):
                target = set()
                setattr(self, attr, target)
            target.update(values)

    def _set_store_recovery_reqs(self, req_ids) -> None:
        raw = req_ids or ()
        if not raw:
            return
        values = {rid for rid in raw if isinstance(rid, str) and rid}
        if not values:
            return
        chunk_lock = getattr(self, "_chunk_lock", None)
        if chunk_lock is not None:
            with chunk_lock:
                self._add_store_recovery_reqs_locked(values)
        else:
            self._add_store_recovery_reqs_locked(values)

    def _add_store_recovery_reqs_locked(self, values: set[str]) -> None:
        current = getattr(self, "_store_recovery_reqs", None)
        if not isinstance(current, set):
            current = set()
            self._store_recovery_reqs = current
        stopped = getattr(self, "_stopped_producers", ())
        current.update(req_id for req_id in values if req_id not in stopped)

    def _mark_write_submitted(self, req_id: str) -> None:
        if not isinstance(req_id, str) or not req_id:
            return
        recovered = getattr(self, "_store_recovery_reqs", None)
        if not isinstance(recovered, (set, frozenset)) or req_id not in recovered:
            return
        self._record_store_recovery_signal("_write_submitted_reqs", (req_id,))

    def _forget_store_recovery_request_state(self, req_id: str) -> None:
        chunk_lock = getattr(self, "_chunk_lock", None)
        if chunk_lock is not None:
            with chunk_lock:
                recovered = getattr(self, "_store_recovery_reqs", None)
                if isinstance(recovered, set):
                    recovered.discard(req_id)
                self._discard_store_recovery_fence_locked(req_id)
        lock = getattr(self, "_store_recovery_signals_lock", None)
        if lock is not None:
            with lock:
                self._forget_store_recovery_request_state_locked(req_id)
        else:
            self._forget_store_recovery_request_state_locked(req_id)

    def _forget_store_recovery_request_state_locked(self, req_id: str) -> None:
        submitted = getattr(self, "_write_submitted_reqs", None)
        if submitted is not None:
            submitted.discard(req_id)

    def _discard_store_recovery_fence_locked(self, req_id: str) -> None:
        fenced = getattr(self, "_store_recovery_fenced_producers", None)
        if fenced is not None:
            fenced.pop(req_id, None)

    def _consume_store_recovery_fence_locked(
        self, req_id: str, *, is_chunk_aborted: bool
    ) -> bool:
        fenced = getattr(self, "_store_recovery_fenced_producers", None)
        if fenced is None or req_id not in fenced:
            return False
        if not is_chunk_aborted and not fenced[req_id]:
            return False
        fenced.pop(req_id)
        return True

    def _drain_store_recovery_signals(self) -> tuple[set[str], set[str], set[str]]:
        lock = getattr(self, "_store_recovery_signals_lock", None)
        if lock is not None:
            with lock:
                return self._drain_store_recovery_signals_locked()
        return self._drain_store_recovery_signals_locked()

    def _drain_store_recovery_signals_locked(
        self,
    ) -> tuple[set[str], set[str], set[str]]:
        cancelled = getattr(self, "_store_recovery_cancelled_producers", None)
        expired = getattr(self, "_store_recovery_expired_registrations", None)
        unsubmitted = getattr(self, "_store_recovery_no_write_signals", None)
        if not cancelled and not expired and not unsubmitted:
            return set(), set(), set()
        out_cancelled = set(cancelled) if isinstance(cancelled, set) else set()
        out_expired = set(expired) if isinstance(expired, set) else set()
        out_unsubmitted = set(unsubmitted) if isinstance(unsubmitted, set) else set()
        if isinstance(cancelled, set):
            cancelled.clear()
        if isinstance(expired, set):
            expired.clear()
        if isinstance(unsubmitted, set):
            unsubmitted.clear()
        return out_cancelled, out_expired, out_unsubmitted

    # --- Bounded pre-output WRITE recovery (shared permit with Router) --- #

    def _wr_ensure(self):
        if getattr(self, "_wr_initialized", False):
            return self
        if not hasattr(self, "_wr_inbox"):
            self._wr_inbox = queue.SimpleQueue()
        if not hasattr(self, "_wr_results"):
            self._wr_results = queue.SimpleQueue()
        for name, factory in (
            ("_wr_scopes", dict),
            ("_wr_pending", dict),
            ("_wr_active", set),
            ("_wr_retry_used", set),
            ("_wr_unproven", set),
            ("_wr_unproven_expiry", dict),
            ("_wr_unproven_overflow_until", lambda: 0.0),
            ("_wr_proven_handles", set),
            ("_wr_handle_owner", dict),
            ("_wr_generation_plans", dict),
            ("_wr_generation_info", dict),
            ("_wr_replay", dict),
            ("_wr_replay_active", set),
            ("_wr_retry_drain", dict),
            ("_wr_retry_drained", set),
            ("_wr_suppressed_report", set),
            ("_wr_started_reqs", set),
            ("_wr_fenced_stage_reqs", set),
            ("_wr_any_write_submitted", set),
            ("_wr_blocked_reqs", set),
            ("_wr_stage_generation", dict),
            ("_stage_active", dict),
            ("_chunk_queued", dict),
            ("_wr_latest_reg", dict),
            ("_wr_alias_to_rid", dict),
            ("_wr_done_pending_epoch", dict),
            ("_wr_legacy_regs", set),
            ("_wr_failed_epochs", dict),
            ("_wr_failed_epochs_lock", threading.Lock),
            ("_wr_fenced_epochs", dict),
            ("_wr_probe_fence", dict),
            ("_staging_counts_lock", threading.Lock),
            ("_wr_state_lock", threading.Lock),
            ("_chunk_draining_reqs", set),
        ):
            if not hasattr(self, name):
                setattr(self, name, factory())
        if not hasattr(self, "_write_recovery_enabled"):
            self._write_recovery_enabled = False
        if not hasattr(self, "_write_recovery_authorizer"):
            self._write_recovery_authorizer = None
        if not hasattr(self, "_write_recovery_executor"):
            self._write_recovery_executor = None
        self._wr_initialized = True
        return self

    def _wr_remember_scopes(self, scopes):
        self._wr_ensure()
        target = self._wr_scopes
        for rid, raw in scopes.items():
            if not isinstance(rid, str) or not rid or not isinstance(raw, dict):
                continue
            if len(target) >= 4096 and rid not in target:
                target.pop(next(iter(target)))
            target[rid] = dict(raw)

    def _wr_scope(self, rid):
        self._wr_ensure()
        raw = self._wr_scopes.get(rid)
        if not isinstance(raw, dict):
            return None
        authorizer_url = recovery_router_url(getattr(self, "kv_transfer_config", None))
        try:
            return RecoveryScope(
                logical_request_id=str(raw.get("logical_request_id") or ""),
                route_attempt_id=str(raw.get("route_attempt_id") or ""),
                action_id=str(raw.get("action_id") or "nixl_write_retry"),
                authorizer_url=authorizer_url,
                credential=str(
                    raw.get("recovery_credential") or raw.get("credential") or ""
                ),
            )
        except ValueError:
            return None

    def _wr_authorizer(self):
        self._wr_ensure()
        authorizer = self._write_recovery_authorizer
        if authorizer is None:
            authorizer = RouterRecoveryAuthorizer()
            self._write_recovery_authorizer = authorizer
        return normalize_authorizer(authorizer)

    def _wr_capable(self, rid, reg_data):
        if not getattr(self, "_write_recovery_enabled", False):
            return False
        if not isinstance(reg_data, dict) or not reg_data.get("reg_epoch"):
            return False
        if int(reg_data.get("write_generation", 0) or 0) != 0:
            return False
        engine = reg_data.get("decode_engine_id") or reg_data.get("remote_engine_id")
        recovery = getattr(self, "_recovery", None)
        peer_check = getattr(recovery, "peer_supports_write_recovery", None)
        if not callable(peer_check) or not peer_check(str(engine)):
            return False
        return self._wr_scope(rid) is not None

    def _wr_source_available(self, rid, *, allow_pending_tail: bool = False):
        self._wr_ensure()
        with self._wr_state_lock:
            plans = list(self._wr_generation_plans.get(rid) or ())
        if not plans:
            return False
        has_tail = any(getattr(plan, "is_last_chunk", False) for plan in plans)
        if not has_tail and not allow_pending_tail:
            return False
        tombstone = getattr(self, "_is_aborted_req_tombstone", None)
        if callable(tombstone) and tombstone(rid):
            return False
        if rid in getattr(self, "_source_draining", {}):
            return False
        if rid in getattr(self, "_source_retirement_requested", ()):
            return False
        planned_chunks = {
            int(getattr(plan, "prefill_chunk_index", 0) or 0) for plan in plans
        }
        if not has_tail and planned_chunks != set(range(len(plans))):
            return False
        next_chunk_idx = len(plans)
        self._ensure_req_indices()
        with self._chunk_lock:
            for key in (
                set(self._chunk_pending)
                | set(self._chunk_plans)
                | set(self._chunk_expected_layers)
                | set(getattr(self, "_chunk_current", ()))
            ):
                if key[0] != rid:
                    continue
                if has_tail:
                    if key[1] not in planned_chunks:
                        return False
                elif key[1] not in planned_chunks and key[1] < next_chunk_idx:
                    return False
            for task in getattr(self, "_chunk_deferred", ()):
                if getattr(task, "request_id", None) != rid:
                    continue
                chunk_idx = int(getattr(task, "chunk_index", 0) or 0)
                if has_tail:
                    if chunk_idx not in planned_chunks:
                        return False
                elif chunk_idx not in planned_chunks and chunk_idx < next_chunk_idx:
                    return False
        return True

    def _wr_holds_request(self, rid):
        lock = getattr(self, "_wr_state_lock", None)
        with lock or contextlib.nullcontext():
            in_replay = rid in getattr(self, "_wr_replay", {})
        return bool(
            rid in getattr(self, "_wr_pending", {})
            or rid in getattr(self, "_wr_active", ())
            or in_replay
        )

    def _wr_record_plan(self, request_id, local_block_ids, registration_data):
        if not getattr(self, "_write_recovery_enabled", False):
            return
        self._wr_ensure()
        if not isinstance(registration_data, dict) or not registration_data.get(
            "reg_epoch"
        ):
            return
        generation = int(registration_data.get("write_generation", 0) or 0)
        remote_request_id = str(registration_data.get("request_id") or "")
        grouped = self._as_grouped_block_ids(local_block_ids) if generation == 0 else ()
        with self._wr_state_lock:
            if request_id in self._wr_replay_active:
                return
            if generation == 0:
                plans = self._wr_generation_plans.setdefault(request_id, [])
                if not any(
                    plan.remote_request_id == remote_request_id for plan in plans
                ):
                    plans.append(
                        ChunkPushPlan(
                            request_id=request_id,
                            local_block_ids=[list(group) for group in grouped],
                            decode_engine_id=str(
                                registration_data.get("decode_engine_id") or ""
                            ),
                            remote_request_id=remote_request_id,
                            prefill_tokens=0,
                            layer_start=0,
                            layer_end=0,
                            prefill_chunk_index=len(plans),
                            is_last_chunk=not remote_request_id.startswith(
                                _CHUNK_PROGRESS_PREFIX
                            ),
                            block_offsets=tuple(
                                registration_data.get("chunk_block_offsets") or ()
                            ),
                            registration=dict(registration_data),
                            ordered_layers=[],
                            armed_at=0.0,
                        )
                    )
            self._wr_generation_info.setdefault(
                request_id,
                {
                    "epoch": str(registration_data.get("reg_epoch") or ""),
                    "reg_seq": registration_data.get("reg_seq"),
                    "engine": str(registration_data.get("decode_engine_id") or ""),
                    "remote_request_id": remote_request_id,
                    "generation": generation,
                    "submitted": False,
                    "submit_ambiguous": False,
                    "registration": dict(registration_data),
                },
            )

    def _wr_record_registration(self, rid: str, reg_data: dict[str, Any]) -> None:
        self._wr_ensure()
        epoch = reg_data.get("reg_epoch")
        if not isinstance(epoch, str) or not epoch:
            return
        reg_seq = int(reg_data.get("reg_seq") or 0)
        known_no_write = self._known_no_write_rank()
        pending_rid = rid
        is_base_alias = get_base_request_id(rid) == rid
        alias_rid = None
        with self._wr_state_lock:
            if len(self._wr_latest_reg) >= 4096 and rid not in self._wr_latest_reg:
                self._wr_latest_reg.pop(next(iter(self._wr_latest_reg)))
            self._wr_latest_reg[rid] = (epoch, reg_seq)
            pending = (
                self._wr_done_pending_epoch.pop(rid, None) if known_no_write else None
            )
            if (
                pending is None
                and known_no_write
                and is_base_alias
                and self._wr_done_pending_epoch
            ):
                alias_matches = [
                    cand
                    for cand in self._wr_done_pending_epoch
                    if get_base_request_id(cand) == rid
                ]
                if len(alias_matches) == 1:
                    pending_rid = alias_matches[0]
                    pending = self._wr_done_pending_epoch.pop(pending_rid, None)
                    if (
                        len(self._wr_alias_to_rid) >= 4096
                        and rid not in self._wr_alias_to_rid
                    ):
                        self._wr_alias_to_rid.pop(next(iter(self._wr_alias_to_rid)))
                    self._wr_alias_to_rid[rid] = pending_rid
            if known_no_write and is_base_alias:
                alias_rid = self._wr_alias_to_rid.get(rid)
        if pending is not None:
            self._wr_emit_result(pending_rid, epoch, reg_seq, bool(pending))
        elif known_no_write and int(reg_data.get("write_generation", 0) or 0) > 0:
            emit_rid = alias_rid or rid
            if emit_rid == rid and is_base_alias:
                decode_eid = reg_data.get("decode_engine_id")
                self._ensure_req_indices()
                with self._chunk_lock:
                    candidates = self._producer_peer_index.match_all(rid)
                    matched = [
                        cand
                        for cand in candidates
                        if not decode_eid
                        or self._producer_peers.get(cand) == decode_eid
                    ]
                if len(matched) == 1:
                    emit_rid = matched[0]
            self._wr_emit_result(emit_rid, epoch, reg_seq, True)

    def _wr_emit_result(
        self, rid: str, epoch: str, reg_seq: int, success: bool
    ) -> None:
        self._wr_ensure()
        rank = int(getattr(self, "_worker_global_rank", 0) or 0)
        self._wr_results.put((rid, epoch, reg_seq, rank, bool(success)))

    def _wr_track_result(self, rid: str, success: bool) -> bool:
        if not getattr(self, "_write_recovery_enabled", False):
            return False
        self._wr_ensure()
        base_rid = get_base_request_id(rid)
        with self._wr_state_lock:
            raw_info = self._wr_generation_info.get(rid)
            info = dict(raw_info) if isinstance(raw_info, dict) else None
            latest = self._wr_latest_reg.get(rid)
            if latest is None and base_rid != rid:
                latest = self._wr_latest_reg.get(base_rid)
            if base_rid != rid and (latest is not None or self._known_no_write_rank()):
                if (
                    len(self._wr_alias_to_rid) >= 4096
                    and base_rid not in self._wr_alias_to_rid
                ):
                    self._wr_alias_to_rid.pop(next(iter(self._wr_alias_to_rid)))
                self._wr_alias_to_rid[base_rid] = rid
        if info is not None:
            epoch = str(info.get("epoch") or "")
            reg_seq = int(info.get("reg_seq") or 0)
            if epoch:
                self._wr_emit_result(rid, epoch, reg_seq, success)
                return True
        if latest is not None:
            self._wr_emit_result(rid, latest[0], int(latest[1]), success)
            return True
        if (
            self._known_no_write_rank()
            and int(getattr(getattr(self, "_recovery", None), "limit", 0) or 0) > 0
        ):
            with self._wr_state_lock:
                legacy = rid in self._wr_legacy_regs
                if not legacy:
                    self._wr_done_pending_epoch[rid] = bool(success)
            if not legacy:
                return True
        return False

    def _wr_note_submit(self, request_id, handle):
        if not getattr(self, "_write_recovery_enabled", False):
            return
        self._wr_ensure()
        with self._wr_state_lock:
            info = self._wr_generation_info.get(request_id)
            if info is None:
                return
            info["submitted"] = True
            self._wr_started_reqs.add(request_id)
            self._wr_any_write_submitted.add(request_id)
            if handle is not None:
                self._wr_handle_owner[id(handle)] = (
                    handle,
                    request_id,
                    info["epoch"],
                )

    def _wr_unproven_window(self) -> float:
        return max(
            float(getattr(self, "_kv_lease_duration_cfg", 0) or 0),
            float(getattr(self, "_max_lease_duration", 0) or 0),
            float(getattr(self, "_push_registration_timeout", 480.0) or 480.0),
            480.0,
        )

    def _wr_mark_unproven(self, rid: str, epoch: str) -> None:
        self._wr_ensure()
        key = (str(rid), str(epoch or ""))
        now = time.perf_counter()
        window = self._wr_unproven_window()
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            expiry = getattr(self, "_wr_unproven_expiry", None)
            if not isinstance(expiry, dict):
                expiry = {}
                self._wr_unproven_expiry = expiry
            # Prune expired entries first so historical records cannot trigger
            # spurious overflow.
            for stale, exp in list(expiry.items()):
                if exp <= now:
                    self._wr_unproven.discard(stale)
                    expiry.pop(stale, None)
            self._wr_unproven.add(key)
            expiry[key] = now + window
            # Only if unexpired entries must still be evicted to enforce the
            # 4096 memory cap, advance a bounded fail-closed watermark up to
            # the evicted entry's expiry so probes stay fail-closed during the
            # overlap window and recover automatically once it expires.
            prev_until = float(getattr(self, "_wr_unproven_overflow_until", 0.0) or 0.0)
            overflow_until = prev_until
            while len(self._wr_unproven) > 4096 and expiry:
                stale = min(expiry, key=expiry.get)
                stale_exp = float(expiry.pop(stale, 0.0) or 0.0)
                self._wr_unproven.discard(stale)
                if stale_exp > now and stale_exp > overflow_until:
                    overflow_until = stale_exp
            if overflow_until > prev_until:
                self._wr_unproven_overflow_until = overflow_until
                if prev_until <= now:
                    logger.error(
                        "WRITE recovery unproven table overflow (cap=4096); "
                        "failing closed on drain/terminated proofs for %.1fs",
                        max(0.0, overflow_until - now),
                    )

    def _wr_is_unproven(
        self, rid: str, epoch: str | None = None, *, any_epoch: bool = False
    ) -> bool:
        self._wr_ensure()
        now = time.perf_counter()
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            if now < float(getattr(self, "_wr_unproven_overflow_until", 0.0) or 0.0):
                return True
            expiry = getattr(self, "_wr_unproven_expiry", None)
            if not isinstance(expiry, dict):
                expiry = {}
            if any_epoch:
                found = False
                for key in list(self._wr_unproven):
                    if key[0] != rid:
                        continue
                    exp = expiry.get(key)
                    if exp is not None and exp <= now:
                        self._wr_unproven.discard(key)
                        expiry.pop(key, None)
                        continue
                    found = True
                return found
            target = (str(rid), str(epoch or ""))
            if target not in self._wr_unproven:
                return False
            exp = expiry.get(target)
            if exp is not None and exp <= now:
                self._wr_unproven.discard(target)
                expiry.pop(target, None)
                return False
            return True

    def _wr_note_unproven(self, request_id, handle=None):
        self._wr_ensure()
        with self._wr_state_lock:
            info = self._wr_generation_info.get(request_id)
            if info is None:
                return
            info["submit_ambiguous"] = True
            epoch = info["epoch"]
        self._wr_mark_unproven(request_id, epoch)
        if handle is not None:
            with self._wr_state_lock:
                self._wr_handle_owner.setdefault(
                    id(handle), (handle, request_id, epoch)
                )

    def _wr_note_handle_terminal(self, handle, proven):
        self._wr_ensure()
        with self._wr_state_lock:
            owner = self._wr_handle_owner.get(id(handle))
            if owner is None:
                return
            _, rid, epoch = owner
            if proven:
                self._wr_proven_handles.add(id(handle))
        if not proven:
            self._wr_mark_unproven(rid, epoch)

    def _wr_handle_drain_proven(self, rid, epoch):
        self._wr_ensure()
        if self._wr_is_unproven(rid, epoch):
            return False
        with self._sending_transfers_lock:
            if self._sending_transfers.get(rid):
                return False
        with self._wr_state_lock:
            for key, owner in self._wr_handle_owner.items():
                if owner[1:] == (rid, epoch) and key not in self._wr_proven_handles:
                    return False
        return True

    @staticmethod
    def _wr_call_authorize(authorizer, scope, failure):
        if authorizer is None:
            return PermitDecision.DENY
        try:
            decision = authorizer.authorize(scope, failure)
        except Exception:
            return PermitDecision.DENY
        if isinstance(decision, PermitDecision):
            return decision
        if isinstance(decision, bool):
            return PermitDecision.GRANT_RETRY if decision else PermitDecision.DENY
        try:
            return PermitDecision(str(decision))
        except ValueError:
            return PermitDecision.DENY

    def _wr_record_fenced_epoch(self, rid: str, epoch: str) -> None:
        self._wr_ensure()
        if not rid or not epoch:
            return
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            table = getattr(self, "_wr_fenced_epochs", None)
            if not isinstance(table, dict):
                table = {}
                self._wr_fenced_epochs = table
            key = (str(rid), str(epoch))
            table.pop(key, None)
            table[key] = time.perf_counter()
            while len(table) > 4096:
                table.pop(next(iter(table)))

    def _wr_is_fenced_epoch(self, rid: str, epoch: str) -> bool:
        self._wr_ensure()
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            table = getattr(self, "_wr_fenced_epochs", None)
            return isinstance(table, dict) and (str(rid), str(epoch)) in table

    def _wr_fence_failed_request(self, rid: str, epoch: str) -> None:
        """Fence this rank so a probed request cannot arm or submit later."""
        self._wr_ensure()
        if not isinstance(rid, str) or not rid:
            return
        self._ensure_req_indices()
        already_fenced = bool(epoch and self._wr_is_fenced_epoch(rid, epoch))
        base_rid = get_base_request_id(rid)
        with self._chunk_lock:
            self._stop_producer_locked(rid)
            pending = getattr(self, "_pending_d_registrations", None)
            if isinstance(pending, dict):
                stale_keys: list[str] = []
                for key, reg in pending.items():
                    if key == rid or (
                        isinstance(reg, dict)
                        and (
                            reg.get("request_id") == rid
                            or reg.get("producer_request_id") == rid
                        )
                    ):
                        stale_keys.append(key)
                        continue
                    if base_rid != rid and isinstance(reg, dict):
                        hint = reg.get("producer_request_id")
                        if key == base_rid or hint == base_rid:
                            reg_epoch = str(
                                reg.get("reg_epoch")
                                or reg.get("allocation_epoch")
                                or ""
                            )
                            if epoch and reg_epoch:
                                if reg_epoch == epoch:
                                    stale_keys.append(key)
                            else:
                                decode_eid = reg.get("decode_engine_id")
                                other_live = {
                                    cand
                                    for cand in (
                                        (
                                            self._producer_peer_index.match_all(
                                                base_rid
                                            )
                                            - self._stopped_producers.keys()
                                        )
                                        | self._chunk_live_index.match_all(base_rid)
                                        | self._finished_blocks_index.match_all(
                                            base_rid
                                        )
                                    )
                                    if cand != rid
                                    and (
                                        not decode_eid
                                        or self._producer_peers.get(cand) == decode_eid
                                    )
                                }
                                if not other_live:
                                    stale_keys.append(key)
                for key in stale_keys:
                    pending.pop(key, None)
                    self._pending_reg_index.discard(key)
                    self._forget_pending_reg_received_at(key)
            chunk_meta_map = getattr(self, "_chunk_meta", None)
            armed_map = getattr(self, "_chunk_armed_at", None)
            plan_keys = [
                key
                for key in (
                    set(self._chunk_pending)
                    | set(self._chunk_plans)
                    | set(self._chunk_expected_layers)
                )
                if key[0] == rid
            ]
            for plan_key in plan_keys:
                if self._chunk_pending.pop(plan_key, None) is not None:
                    self._chunk_dec_pending_locked(rid)
                if self._chunk_plans.pop(plan_key, None) is not None:
                    self._chunk_dec_live_locked(rid)
                self._chunk_expected_layers.pop(plan_key, None)
                if isinstance(chunk_meta_map, dict):
                    chunk_meta_map.pop(plan_key, None)
                if isinstance(armed_map, dict):
                    armed_map.pop(plan_key, None)
            self._chunk_current = {
                key for key in getattr(self, "_chunk_current", ()) if key[0] != rid
            }
            self._chunk_registrations.pop(rid, None)
            self._forget_chunk_reg_received_at(rid)
            self._chunk_deferred = [
                task
                for task in getattr(self, "_chunk_deferred", [])
                if getattr(task, "request_id", None) != rid
            ]
            with self._sending_transfers_lock:
                self._unmark_chunk_open_locked(rid)
            self._wr_blocked_reqs.add(rid)
        if epoch:
            self._wr_record_fenced_epoch(rid, epoch)
        if not already_fenced:
            rank = int(getattr(self, "_worker_global_rank", 0) or 0)
            logger.info(
                "WRITE recovery fence request req_id=%s write_epoch=%s rank=%s",
                rid,
                epoch,
                rank,
            )

    def _wr_mark_failed_epoch_converged(self, rid: str, epoch: str) -> None:
        self._wr_ensure()
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            entry = self._wr_failed_epochs.get(rid)
            if isinstance(entry, dict) and str(entry.get("epoch") or "") == str(
                epoch or ""
            ):
                entry.setdefault("converged_at", time.perf_counter())

    def _wr_note_failed_epoch(self, rid: str, epoch: str, reason: str) -> None:
        self._wr_ensure()
        if not isinstance(rid, str) or not rid:
            return
        epoch = str(epoch or "")
        if not getattr(self, "_is_consumer_role", False):
            self._wr_fence_failed_request(rid, epoch)
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            table = self._wr_failed_epochs
            if len(table) >= 4096 and rid not in table:
                table.pop(next(iter(table)))
            table[rid] = {
                "epoch": epoch,
                "reason": str(reason or ""),
                "rank": int(getattr(self, "_worker_global_rank", 0) or 0),
                "expires": time.perf_counter() + self._wr_unproven_window(),
            }

    def _wr_report_failure(self, rid, info, reason):
        # Record the typed failure in worker metadata; the scheduler reports it
        # at the normal convergence point with all-rank evidence attached.
        self._wr_ensure()
        reason_value = (
            reason.value if isinstance(reason, WriteFailureReason) else str(reason)
        )
        self._wr_note_failed_epoch(rid, str(info.get("epoch") or ""), reason_value)

    def _wr_probe_failed_epoch(self, rid: str, epoch: str) -> None:
        """Ask this rank to report its local drain proof for a failed epoch."""
        self._wr_ensure()
        if not isinstance(rid, str) or not rid:
            return
        epoch = str(epoch or "")
        if not epoch:
            return
        if not getattr(self, "_is_consumer_role", False):
            self._wr_fence_failed_request(rid, epoch)
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            table = self._wr_failed_epochs
            existing = table.get(rid)
            if existing is None:
                if len(table) >= 4096:
                    table.pop(next(iter(table)))
                table[rid] = {
                    "epoch": epoch,
                    "reason": "",
                    "rank": int(getattr(self, "_worker_global_rank", 0) or 0),
                    "expires": time.perf_counter() + self._wr_unproven_window(),
                }
                return
            if isinstance(existing, dict):
                if str(existing.get("epoch") or "") != epoch:
                    existing["reason"] = ""
                existing["epoch"] = epoch
                existing["expires"] = time.perf_counter() + self._wr_unproven_window()
                existing.pop("converged_at", None)

    def _wr_failed_epochs_snapshot(self) -> list[tuple[str, str, str]]:
        """Thread-safe copy of pending failed epochs; prunes converged/expired."""
        self._wr_ensure()
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            now = time.perf_counter()
            table = self._wr_failed_epochs
            for rid in list(table):
                entry = table[rid]
                if not isinstance(entry, dict):
                    continue
                if entry.get("converged_at") is not None:
                    table.pop(rid, None)
                    continue
                expires = entry.get("expires")
                if isinstance(expires, (int, float)) and expires <= now:
                    table.pop(rid, None)
            return [
                (
                    rid,
                    str(entry.get("epoch") or ""),
                    str(entry.get("reason") or ""),
                )
                for rid, entry in table.items()
                if isinstance(entry, dict)
            ]

    def _wr_failed_epoch_state(self, rid: str, epoch: str) -> str:
        """Per-rank local proof state for a failed WRITE generation."""
        self._wr_ensure()
        epoch = str(epoch or "")
        if not epoch:
            return "unproven"
        if getattr(self, "_is_consumer_role", False):
            recovery = getattr(self, "_recovery", None)
            checker = getattr(recovery, "write_drain_state", None)
            if callable(checker):
                state = str(checker(rid, epoch))
                if state in ("terminated", "isolated"):
                    self._wr_mark_failed_epoch_converged(rid, epoch)
                return state
            return "unproven"
        if self._wr_is_unproven(rid, epoch, any_epoch=True):
            return "unproven"
        if not self._wr_handle_drain_proven(rid, epoch):
            return "unproven"
        if not self._wr_is_fenced_epoch(rid, epoch):
            return "unproven"
        with self._wr_state_lock:
            if any(
                owner[1] == rid and key not in self._wr_proven_handles
                for key, owner in self._wr_handle_owner.items()
            ):
                return "unproven"
            info = self._wr_generation_info.get(rid)
            current_epoch = str((info or {}).get("epoch") or "")
        if current_epoch and current_epoch != epoch:
            return "unproven"
        state = self.request_staging_safe_state(rid)
        if state["unproven"] or not state["safe"]:
            return "unproven"
        self._wr_mark_failed_epoch_converged(rid, epoch)
        return "terminated"

    def _wr_get_executor(self, authorizer):
        self._wr_ensure()
        if not getattr(self, "_write_recovery_enabled", False):
            return None
        executor = getattr(self, "_write_recovery_executor", None)
        if executor is not None:
            return executor
        if isinstance(authorizer, RouterRecoveryAuthorizer):
            executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="nixl-write-recovery"
            )
            self._write_recovery_executor = executor
        return executor

    def _wr_authorize(self, rid, info, reason, target):
        self._wr_ensure()
        scope = self._wr_scope(rid)
        failure = WriteFailure(
            reason=reason,
            request_id=rid,
            epoch=str(info.get("epoch") or ""),
            rank=int(getattr(self, "_worker_global_rank", 0) or 0),
        )
        if scope is None:
            self._wr_apply_decision(rid, info, reason, target, PermitDecision.DENY)
            return
        authorizer = self._wr_authorizer()
        executor = self._wr_get_executor(authorizer)
        if authorizer is None or executor is None:
            decision = self._wr_call_authorize(authorizer, scope, failure)
            self._wr_apply_decision(rid, info, reason, target, decision)
            return
        try:
            fut = executor.submit(self._wr_call_authorize, authorizer, scope, failure)
        except RuntimeError:
            self._wr_apply_decision(rid, info, reason, target, PermitDecision.DENY)
            return

        def _on_decision(f):
            try:
                decision = (
                    f.result()
                    if not f.cancelled() and f.exception() is None
                    else PermitDecision.DENY
                )
            except Exception:
                decision = PermitDecision.DENY
            self._wr_inbox.put((rid, info, reason, target, decision))
            wake = getattr(self, "_push_writer_wake", None)
            if wake is not None:
                wake.set()

        fut.add_done_callback(_on_decision)

    def _wr_emit_typed_error(self, rid, info, target, reason):
        if target is not None:
            engine, remote_req, rkeys = target
        else:
            engine = str(info.get("engine") or "")
            remote_req = str(info.get("remote_request_id") or rid)
            rkeys = sorted(getattr(self, "_remote_agents", {}).get(engine, ()))
        for rkey in rkeys:
            self._emit_registration_error(
                rid,
                remote_req,
                engine,
                rkey,
                reason=reason,
                epoch=info.get("epoch"),
            )

    def _wr_apply_decision(self, rid, info, reason, target, decision):
        self._wr_ensure()
        epoch = str(info.get("epoch") or "")
        rank = int(getattr(self, "_worker_global_rank", 0) or 0)
        reason_value = (
            reason.value if isinstance(reason, WriteFailureReason) else str(reason)
        )
        decision_value = (
            decision.value if isinstance(decision, PermitDecision) else str(decision)
        )
        with self._wr_state_lock:
            current = self._wr_generation_info.get(rid)
            same_epoch = current is not None and current.get("epoch") == info.get(
                "epoch"
            )
        if not same_epoch:
            self._wr_pending.pop(rid, None)
            logger.info(
                "WRITE recovery decision req_id=%s epoch=%s rank=%s reason=%s "
                "decision=%s emitted_status=%s",
                rid,
                epoch,
                rank,
                reason_value,
                decision_value,
                "",
            )
            return
        self._wr_pending.pop(rid, None)
        if (
            decision is PermitDecision.GRANT_RETRY
            and reason is WriteFailureReason.WRITE_FAILED
        ):
            self._wr_active.add(rid)
            self._wr_retry_used.add(rid)
            self._wr_emit_typed_error(rid, info, target, WRITE_RETRY_STATUS)
            logger.info(
                "WRITE recovery decision req_id=%s epoch=%s rank=%s reason=%s "
                "decision=%s emitted_status=%s",
                rid,
                epoch,
                rank,
                reason_value,
                decision_value,
                WRITE_RETRY_STATUS,
            )
            return
        if decision is PermitDecision.RERUN_PREFILL:
            final = (
                reason
                if reason is not WriteFailureReason.WRITE_FAILED
                else WriteFailureReason.SOURCE_KV_UNAVAILABLE
            )
            self._wr_report_failure(rid, info, final)
            self._wr_emit_typed_error(rid, info, target, final)
        else:
            final = (
                reason
                if reason is not WriteFailureReason.WRITE_FAILED
                else WriteFailureReason.BUDGET_DENIED
            )
            self._wr_report_failure(rid, info, final)
            self._wr_emit_typed_error(rid, info, target, final)
        confirmed = decision is PermitDecision.RERUN_PREFILL
        emitted_status = typed_error_status(final)
        if confirmed:
            logger.info(
                "WRITE recovery decision req_id=%s epoch=%s rank=%s reason=%s "
                "decision=%s emitted_status=%s",
                rid,
                epoch,
                rank,
                reason_value,
                decision_value,
                emitted_status,
            )
        else:
            logger.warning(
                "WRITE recovery decision req_id=%s epoch=%s rank=%s reason=%s "
                "decision=%s emitted_status=%s",
                rid,
                epoch,
                rank,
                reason_value,
                decision_value,
                emitted_status,
            )
        self._wr_active.discard(rid)
        if rid in self._wr_suppressed_report:
            with self._sending_transfers_lock:
                inflight = bool(self._sending_transfers.get(rid))
            if not inflight:
                self._wr_suppressed_report.discard(rid)
                self._report_source_write(rid, True)

    def _wr_drain_inbox(self):
        self._wr_ensure()
        while True:
            try:
                rid, info, reason, target, decision = self._wr_inbox.get_nowait()
            except queue.Empty:
                break
            self._wr_apply_decision(rid, info, reason, target, decision)

    def _wr_handle_write_failure(self, rid, target):
        if not getattr(self, "_write_recovery_enabled", False):
            return False
        self._wr_ensure()
        with self._wr_state_lock:
            raw_info = self._wr_generation_info.get(rid)
            info = dict(raw_info) if isinstance(raw_info, dict) else None
        if info is None or not (info.get("submitted") or info.get("submit_ambiguous")):
            return False
        scope = self._wr_scope(rid)
        logical_id = scope.logical_request_id if scope is not None else ""
        attempt_id = scope.route_attempt_id if scope is not None else ""
        rank = int(getattr(self, "_worker_global_rank", 0) or 0)
        generation = int(info.get("generation", 0) or 0)
        epoch = str(info.get("epoch") or "")

        def _log_failure(reason, decision):
            logger.warning(
                "WRITE recovery failure req_id=%s logical_request_id=%s "
                "route_attempt_id=%s epoch=%s generation=%s rank=%s "
                "reason=%s decision=%s",
                rid,
                logical_id,
                attempt_id,
                epoch,
                generation,
                rank,
                reason.value if isinstance(reason, WriteFailureReason) else str(reason),
                decision,
            )

        if rid in self._wr_retry_used or generation > 0:
            reason = (
                WriteFailureReason.DRAIN_UNPROVEN
                if self._wr_is_unproven(rid, info["epoch"])
                else WriteFailureReason.WRITE_FAILED
            )
            _log_failure(reason, "fail_no_more_retry")
            self._wr_report_failure(rid, info, reason)
            self._wr_emit_typed_error(rid, info, target, reason)
            self._wr_active.discard(rid)
            self._wr_pending.pop(rid, None)
            self._wr_finalize_local_failure(rid)
            return True
        if rid in self._wr_pending or rid in self._wr_active:
            _log_failure(WriteFailureReason.WRITE_FAILED, "already_pending")
            return True
        reg = info.get("registration") or {}
        if not self._wr_capable(rid, reg):
            _log_failure(WriteFailureReason.RELIABLE_UNSUPPORTED, "not_capable")
            return False
        if not self._wr_source_available(rid):
            reason = WriteFailureReason.SOURCE_KV_UNAVAILABLE
        elif self._wr_is_unproven(rid, info["epoch"]):
            reason = WriteFailureReason.DRAIN_UNPROVEN
        else:
            reason = WriteFailureReason.WRITE_FAILED
        if reason is not WriteFailureReason.WRITE_FAILED:
            # Local non-retryable failures never burn the Router's single
            # shared reroute budget; report typed evidence and fail locally.
            _log_failure(reason, "fail_local")
            self._wr_report_failure(rid, info, reason)
            self._wr_emit_typed_error(rid, info, target, reason)
            self._wr_active.discard(rid)
            self._wr_pending.pop(rid, None)
            self._wr_finalize_local_failure(rid)
            return True
        _log_failure(reason, "authorize")
        self._wr_pending[rid] = {"info": info, "reason": reason, "target": target}
        self._wr_authorize(rid, info, reason, target)
        return True

    def _wr_old_generation_retired(self, info, old_epoch):
        old_reg = info.get("registration") or {}
        if not old_reg:
            return False
        retired = getattr(self, "_retired_regs", None)
        if not isinstance(retired, dict):
            return False
        return registration_key(old_reg) in retired

    def _wr_retire_producer_locked(self, rid, old_epoch):
        current = self._producer_regs.get(rid)
        if current is None:
            return
        key = registration_key(current)
        if key[2] is not None and old_epoch and key[2] != old_epoch:
            return
        self._producer_regs.pop(rid, None)
        self._producer_ids.pop(key, None)
        self._retired_regs[key] = time.perf_counter()
        self._retired_regs.move_to_end(key)
        self._drop_pending_registration_locked(current)

    def _wr_finalize_local_failure(self, rid):
        self._wr_ensure()
        self._wr_active.discard(rid)
        self._wr_pending.pop(rid, None)
        with self._wr_state_lock:
            info = self._wr_generation_info.pop(rid, None) or {}
            epoch = str(info.get("epoch") or "")
            self._wr_replay.pop(rid, None)
            self._wr_replay_active.discard(rid)
            self._wr_generation_plans.pop(rid, None)
        self._wr_blocked_reqs.add(rid)
        if epoch and not getattr(self, "_is_consumer_role", False):
            self._wr_record_fenced_epoch(rid, epoch)
        with self._chunk_lock:
            self._stop_producer_locked(rid)
            with self._sending_transfers_lock:
                self._unmark_chunk_open_locked(rid)
                has_inflight = bool(self._sending_transfers.get(rid))
        self._wr_suppressed_report.discard(rid)
        if not has_inflight:
            self._report_source_write(rid, True)

    def _wr_progress_replay(self, rid=None):
        self._wr_ensure()
        with self._wr_state_lock:
            rids = [rid] if rid is not None else list(self._wr_replay)
        for req_id in rids:
            while True:
                with self._wr_state_lock:
                    plans = self._wr_replay.get(req_id)
                    if not plans:
                        self._wr_replay.pop(req_id, None)
                        self._wr_replay_active.discard(req_id)
                        break
                    plan = plans[0]
                if plan.is_last_chunk and plan.prefill_chunk_index > 0:
                    with self._sending_transfers_lock:
                        earlier = bool(self._sending_transfers.get(req_id))
                    if earlier:
                        break
                with self._wr_state_lock:
                    plans = self._wr_replay.get(req_id)
                    if not plans or plans[0] is not plan:
                        if not plans:
                            self._wr_replay.pop(req_id, None)
                            self._wr_replay_active.discard(req_id)
                        break
                    plans.pop(0)
                try:
                    self._do_start_push_kv(
                        req_id, plan.local_block_ids, plan.registration
                    )
                except Exception:
                    logger.exception("write recovery replay failed req=%s", req_id)
                    with self._wr_state_lock:
                        self._wr_replay.pop(req_id, None)
                        self._wr_replay_active.discard(req_id)
                    self._wr_finalize_local_failure(req_id)
                    break
                if plan.is_last_chunk:
                    with self._sending_transfers_lock:
                        self._unmark_chunk_open_locked(req_id)
            with self._wr_state_lock:
                if not self._wr_replay.get(req_id):
                    self._wr_replay.pop(req_id, None)
                    self._wr_replay_active.discard(req_id)

    def _wr_handle_new_generation(self, rid, reg_data, recovery):
        if not getattr(self, "_write_recovery_enabled", False):
            return False
        self._wr_ensure()
        if int(reg_data.get("write_generation", 0) or 0) <= 0:
            return False
        new_epoch = str(reg_data.get("reg_epoch") or "")
        with self._wr_state_lock:
            info = self._wr_generation_info.get(rid)
            if info is None and new_epoch and get_base_request_id(rid) == rid:
                decode_eid = reg_data.get("decode_engine_id")
                matches = [
                    cand
                    for cand, cand_info in self._wr_generation_info.items()
                    if isinstance(cand_info, dict)
                    and get_base_request_id(cand) == rid
                    and (not decode_eid or cand_info.get("engine") == decode_eid)
                ]
                if len(matches) == 1:
                    rid = matches[0]
                    info = self._wr_generation_info.get(rid)
            if info is None or not new_epoch:
                return False
            new_info = dict(info, epoch=new_epoch)
            old_epoch = str(info.get("epoch") or "")
            current_generation = int(info.get("generation", 0) or 0)
            retry_drained = (rid, old_epoch) in self._wr_retry_drained
            plans = list(self._wr_generation_plans.get(rid, ()) or ())
        rank = int(getattr(self, "_worker_global_rank", 0) or 0)

        def _log_new_generation(ok, generation, num_plans, reject_reason):
            message = (
                "WRITE recovery new generation req_id=%s epoch=%s->%s "
                "reg_seq=%s generation=%s num_plans=%d reject_reason=%s rank=%s"
            )
            args = (
                rid,
                old_epoch,
                new_epoch,
                reg_data.get("reg_seq"),
                generation,
                num_plans,
                reject_reason,
                rank,
            )
            if ok:
                logger.info(message, *args)
            else:
                logger.warning(message, *args)

        if not self._wr_source_available(rid, allow_pending_tail=True):
            reason = WriteFailureReason.SOURCE_KV_UNAVAILABLE
            _log_new_generation(False, current_generation, len(plans), reason.value)
            self._wr_report_failure(rid, new_info, reason)
            self._wr_emit_typed_error(rid, new_info, None, reason)
            self._wr_finalize_local_failure(rid)
            return True
        if (
            not retry_drained and not self._wr_old_generation_retired(info, old_epoch)
        ) or not self._wr_handle_drain_proven(rid, old_epoch):
            reason = WriteFailureReason.DRAIN_UNPROVEN
            _log_new_generation(False, current_generation, len(plans), reason.value)
            self._wr_report_failure(rid, new_info, reason)
            self._wr_emit_typed_error(rid, new_info, None, reason)
            self._wr_finalize_local_failure(rid)
            return True
        with self._chunk_lock:
            self._wr_retire_producer_locked(rid, old_epoch)
            self._wr_demote_unstarted_chunk_plans_locked(rid)
            if rid in self._stopped_producers:
                self._stopped_producers.pop(rid, None)
                self._stopped_producer_index.discard(rid)
            bound = self._bind_producer_locked(rid, reg_data)
        if not bound:
            reason = WriteFailureReason.SOURCE_KV_UNAVAILABLE
            _log_new_generation(False, current_generation, len(plans), reason.value)
            self._wr_report_failure(rid, new_info, reason)
            self._wr_emit_typed_error(rid, new_info, None, reason)
            self._wr_finalize_local_failure(rid)
            return True
        with self._chunk_lock:
            new_reg = dict(reg_data)
            new_reg["local_block_ids"] = self._normalize_immutable_remote_groups(
                reg_data.get("local_block_ids", ())
            )
            self._chunk_registrations[rid] = new_reg
            self._producer_regs[rid] = new_reg
            with self._wr_state_lock:
                self._wr_replay_active.add(rid)
                replayed: list[ChunkPushPlan] = []
                for plan in self._wr_generation_plans.get(rid, ()):
                    reg_copy = dict(plan.registration)
                    reg_copy.update(
                        allocation_epoch=new_epoch,
                        reg_epoch=new_epoch,
                        reg_seq=reg_data.get("reg_seq"),
                        write_generation=int(reg_data.get("write_generation", 0) or 0),
                        producer_request_id=reg_data.get("producer_request_id"),
                        local_block_ids=new_reg["local_block_ids"],
                        decode_host=reg_data.get("decode_host"),
                        decode_port=reg_data.get("decode_port"),
                        decode_tp_size=reg_data.get("decode_tp_size"),
                        decode_pp_size=reg_data.get("decode_pp_size"),
                        decode_pp_split=reg_data.get("decode_pp_split"),
                        remote_engine_id=reg_data.get("remote_engine_id"),
                        remote_host=reg_data.get("remote_host"),
                        remote_port=reg_data.get("remote_port"),
                        remote_tp_size=reg_data.get("remote_tp_size"),
                        remote_pp_size=reg_data.get("remote_pp_size"),
                        remote_pp_split=reg_data.get("remote_pp_split"),
                        remote_block_starts=reg_data.get("remote_block_starts"),
                    )
                    replayed.append(
                        ChunkPushPlan(
                            request_id=plan.request_id,
                            local_block_ids=plan.local_block_ids,
                            decode_engine_id=plan.decode_engine_id,
                            remote_request_id=plan.remote_request_id,
                            prefill_tokens=plan.prefill_tokens,
                            layer_start=plan.layer_start,
                            layer_end=plan.layer_end,
                            prefill_chunk_index=plan.prefill_chunk_index,
                            is_last_chunk=plan.is_last_chunk,
                            block_offsets=plan.block_offsets,
                            registration=reg_copy,
                            ordered_layers=plan.ordered_layers,
                            armed_at=plan.armed_at,
                        )
                    )
                self._wr_replay[rid] = replayed
                info.update(
                    epoch=new_epoch,
                    reg_seq=reg_data.get("reg_seq"),
                    generation=int(info.get("generation", 0) or 0) + 1,
                    submitted=False,
                    submit_ambiguous=False,
                    registration=new_reg,
                )
                for key, owner in list(self._wr_handle_owner.items()):
                    if owner[1] == rid:
                        self._wr_handle_owner.pop(key, None)
                        self._wr_proven_handles.discard(key)
                new_generation = int(info.get("generation", 0) or 0)
            with self._sending_transfers_lock:
                self._mark_chunk_open_locked(rid)
            lock = getattr(self, "_wr_failed_epochs_lock", None)
            with lock or contextlib.nullcontext():
                for key in [k for k in self._wr_unproven if k[0] == rid]:
                    self._wr_unproven.discard(key)
                expiry = getattr(self, "_wr_unproven_expiry", None)
                if isinstance(expiry, dict):
                    for key in [k for k in expiry if k[0] == rid]:
                        expiry.pop(key, None)
        _log_new_generation(True, new_generation, len(replayed), "")
        self._wr_progress_replay(rid)
        return True

    def _wr_demote_unstarted_chunk_plans_locked(self, producer: str) -> bool:
        """Demote unstarted old-epoch ``_chunk_plans`` back to ``_chunk_pending``.

        Caller must hold ``_chunk_lock``. Preserves ``_chunk_expected_layers``,
        ``_chunk_meta``, ``_chunk_armed_at``, and ``_chunk_deferred`` so Gen 1
        can re-bind and promote pending chunks for both single- and multi-chunk
        PP/TP prefill ranks.
        """
        demoted_any = False
        for plan_key in [key for key in list(self._chunk_plans) if key[0] == producer]:
            plan = self._chunk_plans.pop(plan_key, None)
            if plan is None:
                continue
            self._chunk_dec_live_locked(producer)
            chunk_meta = getattr(self, "_chunk_meta", {}).get(plan_key)
            if chunk_meta is None:
                chunk_meta = ChunkPushReqMeta(
                    local_block_ids=tuple(
                        tuple(group) for group in plan.local_block_ids
                    ),
                    decode_engine_id=plan.decode_engine_id,
                    prefill_tokens=plan.prefill_tokens,
                    block_offsets=tuple(plan.block_offsets),
                    chunk_index=plan.prefill_chunk_index,
                    is_last_chunk=plan.is_last_chunk,
                )
            if plan_key not in self._chunk_pending:
                self._chunk_pending[plan_key] = chunk_meta
                self._chunk_inc_pending_locked(producer)
            demoted_any = True
        return demoted_any or any(key[0] == producer for key in self._chunk_pending)

    def _wr_begin_retry_drain(self, producer, reg_data, record):
        self._wr_ensure()
        old_epoch = str(
            reg_data.get("reg_epoch") or reg_data.get("allocation_epoch") or ""
        )
        record.retry_generation = True
        record.producer = producer
        with self._chunk_lock:
            self._wr_retire_producer_locked(producer, old_epoch)
            has_unstarted = self._wr_demote_unstarted_chunk_plans_locked(producer)
            with self._wr_state_lock:
                gen_plans = list(self._wr_generation_plans.get(producer) or ())
            has_incomplete_prefix = bool(gen_plans) and not any(
                getattr(plan, "is_last_chunk", False) for plan in gen_plans
            )
            self._chunk_registrations.pop(producer, None)
            self._forget_chunk_reg_received_at(producer)
            with self._sending_transfers_lock:
                if not (has_unstarted or has_incomplete_prefix):
                    self._unmark_chunk_open_locked(producer)
                has_inflight = bool(self._sending_transfers.get(producer))
        if not hasattr(self, "_draining_d_cancels"):
            self._draining_d_cancels = {}
        self._draining_d_cancels[producer] = record
        self._wr_retry_drain[producer] = record
        record.draining = True
        rank = int(getattr(self, "_worker_global_rank", 0) or 0)
        logger.info(
            "WRITE recovery retry drain begin req_id=%s epoch=%s inflight=%s "
            "drained=%s rank=%s",
            producer,
            old_epoch,
            has_inflight,
            False,
            rank,
        )
        if not has_inflight:
            if self._wr_handle_drain_proven(producer, old_epoch):
                self._finish_retry_drain_cancellation(record)
            else:
                logger.warning(
                    "WRITE recovery retry drain unproven req_id=%s epoch=%s "
                    "inflight=%s drained=%s rank=%s",
                    producer,
                    old_epoch,
                    has_inflight,
                    False,
                    rank,
                )
            return
        if not hasattr(self, "_cancel_ack_inflight_sends"):
            self._cancel_ack_inflight_sends = set()
        self._cancel_ack_inflight_sends.add(producer)

    def _finish_retry_drain_cancellation(self, record):
        producer = record.producer
        old_epoch = str(
            record.registration.get("reg_epoch")
            or record.registration.get("allocation_epoch")
            or ""
        )
        record.draining = False
        record.drained = True
        self._retain_d_cancellation(record)
        if producer is not None:
            self._wr_retry_drain.pop(producer, None)
            with self._wr_state_lock:
                self._wr_retry_drained.add((producer, old_epoch))
        cancel_ack = getattr(self, "_cancel_ack_inflight_sends", None)
        if isinstance(cancel_ack, set) and producer is not None:
            cancel_ack.discard(producer)
        logger.info(
            "WRITE recovery retry drain complete req_id=%s epoch=%s "
            "inflight=false drained=true rank=%s",
            producer,
            old_epoch,
            int(getattr(self, "_worker_global_rank", 0) or 0),
        )
        self._emit_cancel_ack_on_writer(
            record.registration["request_id"], reg=record.registration
        )

    def request_staging_safe_state(self, req_id: str) -> dict[str, Any]:
        """Read-only Host Staging ownership/safe-completion query for PREFILL."""
        self._wr_ensure()
        stage_active_cnt, queued_cnt = self._staging_counts_for(req_id)
        with self._chunk_lock:
            pending_chunks = any(key[0] == req_id for key in self._chunk_pending)
            planned_chunks = any(key[0] == req_id for key in self._chunk_plans)
            expected_layers = any(
                key[0] == req_id for key in self._chunk_expected_layers
            )
            deferred = any(
                task.request_id == req_id
                for task in getattr(self, "_chunk_deferred", [])
            )
            draining = req_id in getattr(self, "_chunk_draining_reqs", ())
            queued = bool(queued_cnt)
            stage_active = bool(stage_active_cnt)
            pool_blocks: set[int] = set()
            for key, chunk_meta in getattr(self, "_chunk_meta", {}).items():
                if key[0] != req_id:
                    continue
                for group in getattr(chunk_meta, "quant_block_ids", ()) or ():
                    pool_blocks.update(int(b) for b in group)
                for group in getattr(chunk_meta, "requantize_block_ids", ()) or ():
                    pool_blocks.update(int(b) for b in group)
        with self._sending_transfers_lock:
            inflight = bool(self._sending_transfers.get(req_id))
            open_chunk = req_id in getattr(self, "_chunk_open", ())
        with self._wr_state_lock:
            info = dict(self._wr_generation_info.get(req_id) or {})
        epoch = str(info.get("epoch") or "")
        drain_proven = (
            self._wr_handle_drain_proven(req_id, epoch) if epoch else not inflight
        )
        unproven = self._wr_is_unproven(req_id, epoch, any_epoch=True)
        staging_busy = bool(
            stage_active
            or queued
            or pending_chunks
            or planned_chunks
            or expected_layers
            or deferred
            or draining
        )
        write_busy = bool(
            inflight
            or open_chunk
            or self._wr_holds_request(req_id)
            or req_id in getattr(self, "_source_draining", {})
        )
        safe = not staging_busy and not write_busy and not unproven
        return {
            "request_id": req_id,
            "safe": safe,
            "staging_busy": staging_busy,
            "write_busy": write_busy,
            "inflight": inflight,
            "drain_proven": bool(drain_proven),
            "unproven": unproven,
            "generation": int(info.get("generation", 0) or 0),
            "pool_block_ids": sorted(pool_blocks),
        }

    def _wr_clear_request(self, rid: str) -> None:
        self._wr_ensure()
        self._wr_pending.pop(rid, None)
        self._wr_active.discard(rid)
        self._wr_retry_used.discard(rid)
        with self._wr_state_lock:
            self._wr_replay.pop(rid, None)
            self._wr_replay_active.discard(rid)
            self._wr_generation_plans.pop(rid, None)
            self._wr_generation_info.pop(rid, None)
            for key, owner in list(self._wr_handle_owner.items()):
                if owner[1] == rid:
                    self._wr_handle_owner.pop(key, None)
                    self._wr_proven_handles.discard(key)
            self._wr_retry_drained.difference_update(
                [key for key in self._wr_retry_drained if key[0] == rid]
            )
            self._wr_latest_reg.pop(rid, None)
            base_rid = get_base_request_id(rid)
            if self._wr_alias_to_rid.get(base_rid) == rid:
                self._wr_alias_to_rid.pop(base_rid, None)
                if base_rid != rid:
                    self._wr_latest_reg.pop(base_rid, None)
            self._wr_done_pending_epoch.pop(rid, None)
            self._wr_legacy_regs.discard(rid)
        self._wr_scopes.pop(rid, None)
        self._wr_suppressed_report.discard(rid)
        # Keep unproven (rid, epoch) records until explicit safety: eviction or
        # local finalize must never let a probe upgrade unproven to terminated.
        keep_unproven = self._wr_is_unproven(rid, any_epoch=True)
        self._wr_retry_drain.pop(rid, None)
        lock = getattr(self, "_wr_failed_epochs_lock", None)
        with lock or contextlib.nullcontext():
            if not keep_unproven:
                entry = self._wr_failed_epochs.get(rid)
                # Keep unconverged failure records across PUSH_REG_CANCEL /
                # done_sending eviction until build_connector_worker_meta
                # emits the rank's terminal drain evidence to the scheduler.
                if not isinstance(entry, dict) or entry.get("converged_at") is not None:
                    self._wr_failed_epochs.pop(rid, None)
        self._wr_probe_fence.pop(rid, None)
        self._clear_staging_counts(rid)
        self._wr_started_reqs.discard(rid)
        self._wr_fenced_stage_reqs.discard(rid)
        self._wr_any_write_submitted.discard(rid)
        self._wr_blocked_reqs.discard(rid)

    def _store_recovery_gate_state(self, rid: str) -> str:
        self._wr_ensure()
        tombstone = getattr(self, "_is_aborted_req_tombstone", None)
        if callable(tombstone) and tombstone(rid):
            return "blocked"
        if rid in self._wr_blocked_reqs:
            return "blocked"
        if rid in getattr(self, "_source_draining", {}):
            return "pending"
        if rid in getattr(self, "_stopped_producers", {}):
            return "blocked"
        state = self.request_staging_safe_state(rid)
        with self._wr_state_lock:
            info = dict(self._wr_generation_info.get(rid) or {})
            any_submitted = rid in self._wr_any_write_submitted
        submitted = bool(any_submitted or info.get("submitted"))
        if submitted:
            if state["unproven"]:
                return "pending" if state["inflight"] else "blocked"
            if state["inflight"] or state["staging_busy"] or state["write_busy"]:
                return "pending"
            return "drained" if state["drain_proven"] else "blocked"
        if rid not in self._wr_started_reqs:
            if state["staging_busy"] or state["write_busy"] or state["inflight"]:
                return "pending"
            return "safe"
        fenced = rid in self._wr_fenced_stage_reqs
        if fenced:
            stage_active_cnt, queued_cnt = self._staging_counts_for(rid)
            with self._chunk_lock:
                deferred = any(
                    task.request_id == rid
                    for task in getattr(self, "_chunk_deferred", [])
                )
                draining = rid in getattr(self, "_chunk_draining_reqs", ())
            busy = bool(stage_active_cnt or queued_cnt or deferred or draining)
        else:
            busy = bool(state["staging_busy"] or state["write_busy"])
        return "pending" if busy else "drained"

    def _wr_probe_store_recovery(self, rid: str, fence: int = 0) -> None:
        self._wr_ensure()
        if isinstance(fence, bool):
            fence = 0
        try:
            fence = int(fence)
        except (TypeError, ValueError):
            fence = 0
        last = int(self._wr_probe_fence.get(rid, -1))
        if fence < last:
            # Stale probe for an older fence/generation; never re-fence or
            # report for a newer operation.
            return
        self._wr_probe_fence[rid] = fence
        with self._chunk_lock:
            self._wr_fenced_stage_reqs.add(rid)
        state = self._store_recovery_gate_state(rid)
        recovery = getattr(self, "_recovery", None)
        queue_obj = getattr(recovery, "staging_states", None)
        if queue_obj is not None:
            queue_obj.put((rid, state, fence))

    def _wr_mark_store_recovery_blocked(self, rid: str) -> None:
        self._wr_ensure()
        self._wr_blocked_reqs.add(rid)
        self._wr_fenced_stage_reqs.add(rid)
        self._clear_aborted_chunk_pending_state(rid)

    def _wr_reset_store_recovery(self, rid: str) -> None:
        self._wr_ensure()
        self._wr_stage_generation[rid] = (
            int(self._wr_stage_generation.get(rid, 0) or 0) + 1
        )
        with self._chunk_lock:
            plan_keys = [
                key
                for key in (
                    set(self._chunk_pending)
                    | set(self._chunk_plans)
                    | set(self._chunk_expected_layers)
                )
                if key[0] == rid
            ]
            for plan_key in plan_keys:
                if self._chunk_pending.pop(plan_key, None) is not None:
                    self._chunk_dec_pending_locked(rid)
                if self._chunk_plans.pop(plan_key, None) is not None:
                    self._chunk_dec_live_locked(rid)
                self._chunk_expected_layers.pop(plan_key, None)
                self._chunk_meta.pop(plan_key, None)
                if hasattr(self, "_chunk_armed_at"):
                    self._chunk_armed_at.pop(plan_key, None)
            self._chunk_deferred = [
                task
                for task in getattr(self, "_chunk_deferred", [])
                if task.request_id != rid
            ]
            self._chunk_registrations.pop(rid, None)
            self._forget_chunk_reg_received_at(rid)
            self._wr_retire_producer_locked(rid, "")
            if rid in self._stopped_producers:
                self._stopped_producers.pop(rid, None)
                self._stopped_producer_index.discard(rid)
            with self._sending_transfers_lock:
                self._unmark_chunk_open_locked(rid)
        with self._wr_state_lock:
            self._wr_replay.pop(rid, None)
            self._wr_replay_active.discard(rid)
            self._wr_generation_plans.pop(rid, None)
            self._wr_generation_info.pop(rid, None)
            self._wr_retry_drained.difference_update(
                [key for key in self._wr_retry_drained if key[0] == rid]
            )
        self._wr_started_reqs.discard(rid)
        self._wr_any_write_submitted.discard(rid)
        self._clear_staging_counts(rid, include_stage=False)
        self._wr_blocked_reqs.discard(rid)
        self._wr_fenced_stage_reqs.discard(rid)

    def _push_obs_stats(self) -> PushObservabilityStats:
        stats = getattr(self, "_obs_stats", None)
        if stats is None:
            stats = PushObservabilityStats()
            self._obs_stats = stats
        return stats

    def get_push_observability_stats(self) -> dict[str, int | float]:
        return self._push_obs_stats().snapshot()

    def _sync_block_size_with_kernel(self) -> None:
        self._scheduler_block_size = self.block_size
        if getattr(self, "dsv41_layout", None) is not None:
            self._logical_num_blocks = self.num_blocks
            self._physical_blocks_per_logical_kv_block = 1
            return
        # Same mixed-manager skip as IluNixlRegistrationMixin: P/D must agree
        # on whether kernel sync ran, otherwise handshake block sizes diverge.
        if has_mixed_transfer_attention_manager_blocks(self.kv_cache_config):
            self._logical_num_blocks = self.num_blocks
            self._physical_blocks_per_logical_kv_block = 1
            return
        super()._sync_block_size_with_kernel()

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        if getattr(self, "pcp_rank", 0) > 0 and not getattr(
            self, "pcp_dcp_sharded", False
        ):
            return
        self._ensure_req_indices()
        self._set_store_recovery_reqs(getattr(metadata, "store_recovered_reqs", ()))
        scopes = getattr(metadata, "write_recovery_scopes", None)
        if isinstance(scopes, dict) and scopes:
            self._wr_remember_scopes(scopes)
        for rid in getattr(metadata, "store_recovery_reset_reqs", ()) or ():
            self._wr_reset_store_recovery(rid)
        for rid in getattr(metadata, "store_recovery_blocked_reqs", ()) or ():
            self._wr_mark_store_recovery_blocked(rid)
        probe_fences = getattr(metadata, "store_recovery_probe_fences", None) or {}
        for rid in getattr(metadata, "store_recovery_probes", ()) or ():
            fence = probe_fences.get(rid, 0) if isinstance(probe_fences, dict) else 0
            self._wr_probe_store_recovery(rid, fence)
        for item in getattr(metadata, "write_recovery_evidence_probes", ()) or ():
            if isinstance(item, (tuple, list)) and len(item) == 2:
                self._wr_probe_failed_epoch(item[0], item[1])
        release_reqs = getattr(metadata, "write_recovery_release_reqs", ()) or ()
        with self._chunk_lock:
            for rid, peer in getattr(metadata, "producer_peers", {}).items():
                if rid not in self._stopped_producers:
                    self._producer_peers[rid] = peer
                    self._producer_peer_index.add(rid)
        if metadata.reqs_to_recv:
            for req_id in list(metadata.reqs_to_recv):
                meta = metadata.reqs_to_recv[req_id]
                if not getattr(meta, "awaiting_kvs", True) and not any(
                    meta.local_block_ids
                ):
                    metadata.reqs_to_recv.pop(req_id, None)
                    if (
                        req_id not in metadata.push_registrations
                        and meta.remote is not None
                        and meta.remote.host
                        and meta.remote.port
                    ):
                        metadata.push_registrations[req_id] = {
                            "request_id": req_id,
                            "decode_engine_id": self.engine_id,
                            "decode_host": "",
                            "decode_port": 0,
                            "decode_tp_size": self.world_size,
                            "decode_pp_size": self.pp_world_size,
                            "decode_pp_split": self.pp_split,
                            "local_block_ids": (),
                            "notify_release_only": True,
                            "remote_engine_id": meta.remote.engine_id,
                            "remote_host": meta.remote.host,
                            "remote_port": meta.remote.port,
                            "remote_tp_size": meta.tp_size,
                            "remote_dcp_size": getattr(meta, "dcp_size", 1),
                            "remote_pp_size": getattr(
                                meta, "remote_pp_size", meta.pp_size
                            ),
                            "remote_pp_split": getattr(meta, "remote_pp_split", "")
                            or "",
                        }
                else:
                    self._recv_meta_index.add(req_id)

        pending_recv_ids = list(metadata.reqs_to_recv) if metadata.reqs_to_recv else []
        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            deadline = time.perf_counter() + self._get_push_recv_timeout()
            for rid, reg in metadata.push_registrations.items():
                epoch = recovery._allocation_epoch(reg)
                if epoch and not reg.get("notify_release_only"):
                    recovery.activate(
                        rid,
                        epoch,
                        deadline,
                        shared=self._registration_has_other_sender(reg),
                        engine_id=reg.get("remote_engine_id"),
                        retry_generation=bool(
                            int(reg.get("write_generation", 0) or 0) > 0
                        ),
                        has_recovery_scope=(self._wr_scope(rid) is not None),
                    )
            for rid in getattr(metadata, "aborted_recv_reqs", ()) or ():
                mark_aborted = getattr(recovery, "mark_aborted", None)
                if callable(mark_aborted):
                    mark_aborted(rid)
        retry_rejections = getattr(metadata, "write_retry_rejections", ()) or ()
        if retry_rejections and recovery is not None:
            for rid, epoch, reason in retry_rejections:
                recovery.reject_retry(rid, epoch, reason)
        retry_syncs = getattr(metadata, "write_retry_sync_reqs", ()) or ()
        if retry_syncs and recovery is not None:
            for rid, epoch in retry_syncs:
                recovery.sync_write_retry(rid, epoch)
        recv_commits = getattr(metadata, "write_recv_commit_reqs", ()) or ()
        if recv_commits and recovery is not None:
            for rid, epoch in recv_commits:
                recovery.commit_recv(rid, epoch)
        super().start_load_kv(metadata)
        if release_reqs:
            now_rel = time.perf_counter()
            with self._sending_transfers_lock:
                for rid in release_reqs:
                    self._send_failures.discard(rid)
            evict_only: list[str] = []
            with self._send_done_pending_lock:
                for rid in release_reqs:
                    if rid in self._reqs_to_send or rid in self._reqs_to_process:
                        self._send_done_pending.setdefault(rid, now_rel)
                    else:
                        evict_only.append(rid)
            if evict_only:
                if self._writer_is_live():
                    for rid in evict_only:
                        self._evict_finished_inbox.put(rid)
                    self._push_writer_wake.set()
                else:
                    for rid in evict_only:
                        self._evict_finished_request(rid)
        if metadata.reqs_to_send:
            hard_deadlines = getattr(self, "_lease_hard_deadlines", None)
            if not isinstance(hard_deadlines, dict):
                hard_deadlines = {}
                self._lease_hard_deadlines = hard_deadlines
            now_local = time.perf_counter()
            max_dur = self._get_max_lease_duration()
            for req_id in metadata.reqs_to_send:
                if req_id in self._reqs_to_send:
                    hard_deadlines.setdefault(req_id, now_local + max_dur)
        if pending_recv_ids:
            recv_deadlines = getattr(self, "_recv_deadlines", None)
            if not isinstance(recv_deadlines, dict):
                recv_deadlines = {}
                self._recv_deadlines = recv_deadlines
            recv_state_lock = getattr(self, "_recv_state_lock", None)
            recving_engine_by_req = getattr(self, "_recving_engine_by_req", None)
            disconnect_failed = getattr(self, "_disconnect_failed_recv_reqs", None)
            settled_bases = getattr(self, "_settled_recv_bases", None)
            deadline = time.perf_counter() + self._get_push_recv_timeout()
            for req_id in pending_recv_ids:
                meta = self._recving_metadata.get(req_id)
                if meta is None:
                    continue
                if isinstance(settled_bases, dict):
                    settled_bases.pop(canonical_base_req_id(req_id), None)
                    settled_bases.pop(get_base_request_id(req_id), None)
                recv_deadlines.setdefault(req_id, deadline)
                remote = getattr(meta, "remote", None)
                remote_eid = (
                    getattr(remote, "engine_id", None) if remote is not None else None
                )
                if remote_eid:
                    if isinstance(recving_engine_by_req, dict):
                        if recv_state_lock is not None:
                            with recv_state_lock:
                                recving_engine_by_req[req_id] = remote_eid
                        else:
                            recving_engine_by_req[req_id] = remote_eid
                    # Fail immediately if this request raced with an already-dispatched
                    # disconnect for its remote producer.
                    if self._is_consumer_disconnect_dispatched(remote_eid):
                        if isinstance(disconnect_failed, set):
                            if recv_state_lock is not None:
                                with recv_state_lock:
                                    disconnect_failed.add(req_id)
                            else:
                                disconnect_failed.add(req_id)
                        self._failed_recv_reqs.put(req_id)
        expired_recv_reqs = getattr(metadata, "expired_recv_reqs", ()) or ()
        if expired_recv_reqs:
            sched_expired = getattr(self, "_scheduler_expired_recv_reqs", None)
            if not isinstance(sched_expired, set):
                sched_expired = set()
                self._scheduler_expired_recv_reqs = sched_expired
            sched_expired.update(expired_recv_reqs)
        failed_recv_reqs = getattr(metadata, "failed_recv_reqs", ()) or ()
        if failed_recv_reqs:
            recv_state_lock = getattr(self, "_recv_state_lock", None)
            disconnect_failed = getattr(self, "_disconnect_failed_recv_reqs", None)
            for req_id in failed_recv_reqs:
                if isinstance(disconnect_failed, set):
                    if recv_state_lock is not None:
                        with recv_state_lock:
                            disconnect_failed.add(req_id)
                    else:
                        disconnect_failed.add(req_id)
                self._failed_recv_reqs.put(req_id)
        aborted_recv_reqs = getattr(metadata, "aborted_recv_reqs", ()) or ()
        if aborted_recv_reqs:
            aborted_set = getattr(self, "_aborted_recv_reqs", None)
            if not isinstance(aborted_set, set):
                aborted_set = set()
                self._aborted_recv_reqs = aborted_set
            for req_id in aborted_recv_reqs:
                if req_id in self._recving_metadata:
                    aborted_set.add(req_id)
        if metadata.reqs_not_processed:
            with self._send_done_pending_lock:
                for req_id in metadata.reqs_not_processed:
                    self._send_done_pending.pop(req_id, None)
            abort_inbox = getattr(self, "_abort_err_inbox", None)
            for req_id in metadata.reqs_not_processed:
                self._clear_lease_tracking(req_id)
                if abort_inbox is not None:
                    abort_inbox.put((req_id, False))
                else:
                    self._evict_finished_inbox.put(req_id)
            self._push_writer_wake.set()
        aborted_chunk_sends = getattr(metadata, "aborted_chunk_send_reqs", ()) or ()
        if aborted_chunk_sends:
            now_local = time.perf_counter()
            with self._sending_transfers_lock:
                for req_id in aborted_chunk_sends:
                    self._send_failures.discard(req_id)
            with self._send_done_pending_lock:
                for req_id in aborted_chunk_sends:
                    self._send_done_pending.pop(req_id, None)
            abort_inbox = getattr(self, "_abort_err_inbox", None)
            for req_id in aborted_chunk_sends:
                self._reqs_to_send.setdefault(
                    req_id, now_local + self._kv_lease_duration_cfg
                )
                if abort_inbox is not None:
                    abort_inbox.put((req_id, True))
                else:
                    self._evict_finished_inbox.put(req_id)
                    self._writer_done_sending.put((req_id, False))
            self._push_writer_wake.set()
        for item in getattr(metadata, "disconnected_engines", ()) or ():
            if isinstance(item, (tuple, list)):
                dead_eid = item[0]
                teardown_id = int(item[1]) if len(item) > 1 and item[1] else 0
            else:
                dead_eid = item
                teardown_id = 0
            self._enqueue_disconnect(str(dead_eid), teardown_id)
        if pending_recv_ids:
            self._complete_empty_d_recvs(pending_recv_ids)
        self._link_pre_recvs()
        self._arm_chunk_requests(metadata)

    def bind_connector_metadata(self, metadata: NixlConnectorMetadata) -> None:
        self._chunk_current = set()

    def _pp_local_layer_range(self) -> tuple[int, int]:
        return self._pp_layer_range(
            self.pp_split, self.pp_rank, getattr(self, "layer_region_ids", None)
        )

    def _ordered_local_layers(self) -> list[str]:
        from vllm.model_executor.models.utils import extract_layer_index

        stage_sets = parse_pp_stage_layer_sets(self.pp_split)
        local_layers = stage_sets[self.pp_rank] if self.pp_split else frozenset()
        target_total_layers = pp_total_layers(self.pp_split)
        owns_mtp_layers = self._mtp_enabled() and self.pp_rank == len(stage_sets) - 1
        hf_text_config = getattr(
            getattr(getattr(self, "vllm_config", None), "model_config", None),
            "hf_text_config",
            None,
        )
        is_legacy_looped_split = getattr(
            hf_text_config, "loop_cycles", 0
        ) > 1 and not str(self.pp_split or "").strip().startswith("v1:")
        target_layers: list[tuple[int, str]] = []
        mtp_layers: list[tuple[int, str]] = []
        for layer_name in self.layer_region_ids:
            try:
                layer_idx = extract_layer_index(layer_name)
            except (AssertionError, ValueError):
                continue
            if is_mtp_layer_name(
                layer_name,
                target_total_layers=(
                    None if is_legacy_looped_split else target_total_layers
                ),
            ):
                if owns_mtp_layers:
                    mtp_layers.append((layer_idx, layer_name))
                elif (
                    not is_legacy_looped_split
                    and self.pp_rank == len(stage_sets) - 1
                    and layer_idx >= target_total_layers
                ):
                    target_layers.append((layer_idx, layer_name))
            elif is_legacy_looped_split or layer_idx in local_layers:
                target_layers.append((layer_idx, layer_name))
        return [name for _, name in sorted(target_layers)] + [
            name for _, name in sorted(mtp_layers)
        ]

    @staticmethod
    def _record_chunk_event() -> Any:
        if torch.cuda.is_available():
            return torch.cuda.current_stream().record_event()
        return None

    @staticmethod
    def _event_ready(event: Any) -> bool:
        if event is None:
            return True
        return bool(event.query())

    # --- Single-Owner Writer Loop & Control-Plane Disconnect Channel ---- #

    def _start_push_writer(self) -> None:
        with self._get_nixl_lifecycle_lock():
            if getattr(self, "_nixl_shutting_down", False):
                logger.warning(
                    "Skipping nixl-push-writer start: NIXL shutdown in progress."
                )
                return
            if self._push_writer_thread is None:
                self._push_writer_thread = threading.Thread(
                    target=self._push_writer_loop,
                    daemon=True,
                    name="nixl-push-writer",
                )
                self._push_writer_thread.start()
                logger.info(
                    "nixl-push-writer thread started (rank=%d, explicit_ucx_progress=%s)",
                    self.tp_rank,
                    self._explicit_ucx_progress,
                )
            self._start_ctrl_listener()

    def _start_ctrl_listener(self) -> None:
        if getattr(self, "_nixl_shutting_down", False):
            return
        if not getattr(self, "_scheduler_side_channel_addr", ""):
            return
        thread = getattr(self, "_ctrl_listener_thread", None)
        if thread is not None and thread.is_alive():
            return
        stop_ev = getattr(self, "_ctrl_listener_stop", None)
        if stop_ev is None or stop_ev.is_set():
            self._ctrl_listener_stop = threading.Event()
        self._ctrl_listener_thread = threading.Thread(
            target=self._ctrl_listener_loop,
            daemon=True,
            name="nixl-push-ctrl",
        )
        self._ctrl_listener_thread.start()

    def _send_teardown_report_req(
        self,
        ctx: zmq.Context,
        report: tuple[str, int, int, int, str],
    ) -> None:
        engine_id, generation, teardown_id, global_rank, status = report
        payload = msgspec.msgpack.encode(
            (
                TEARDOWN_COMPLETE_MSG,
                (engine_id, generation, teardown_id, global_rank, status),
            )
        )
        addr = self._scheduler_side_channel_addr
        max_attempts = max(1, int(getattr(self, "_teardown_report_max_attempts", 5)))
        timeout_ms = max(1, int(getattr(self, "_teardown_report_timeout_ms", 3000)))
        retry_delay_s = max(
            0.0, float(getattr(self, "_teardown_report_retry_delay_s", 0.2))
        )
        for attempt in range(max_attempts):
            sock = ctx.socket(zmq.REQ)
            try:
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
                sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
                sock.connect(addr)
                sock.send(payload)
                sock.recv()
                return
            except Exception as exc:
                logger.warning(
                    "NIXL push teardown report retry %d/%d failed for %s: %s",
                    attempt + 1,
                    max_attempts,
                    engine_id,
                    exc,
                )
                if retry_delay_s > 0.0:
                    time.sleep(retry_delay_s * (attempt + 1))
            finally:
                sock.close(linger=0)
        logger.error(
            "Unable to deliver NIXL push teardown report for %s rank %s",
            engine_id,
            global_rank,
        )

    def _ctrl_listener_loop(self) -> None:
        """Listen for async disconnect pushes from Scheduler ROUTER & send ACKs."""
        addr = self._scheduler_side_channel_addr
        worker_rank = int(getattr(self, "_worker_global_rank", 0))
        engine_id = str(getattr(self, "engine_id", "") or "")
        engine_digest = hashlib.sha256(engine_id.encode("utf-8")).hexdigest()[:32]
        routing_id = f"worker-ctrl-{engine_digest}-{worker_rank}".encode("ascii")
        ctx = zmq.Context()
        dealer = ctx.socket(zmq.DEALER)
        monitor: zmq.Socket | None = None
        try:
            dealer.setsockopt(zmq.LINGER, 0)
            dealer.setsockopt(zmq.RCVTIMEO, 100)
            dealer.setsockopt(zmq.ROUTING_ID, routing_id)
            parse_monitor_message = None
            try:
                if hasattr(dealer, "get_monitor_socket"):
                    from zmq.utils.monitor import (
                        parse_monitor_message as _parse_monitor_message,
                    )

                    parse_monitor_message = _parse_monitor_message
                    monitor = dealer.get_monitor_socket(
                        zmq.EVENT_CONNECTED | zmq.EVENT_DISCONNECTED
                    )
            except Exception:
                logger.debug(
                    "Worker control socket monitor unavailable on rank %d",
                    worker_rank,
                    exc_info=True,
                )
                monitor = None
            dealer.connect(addr)
            registered = False
            had_connected = False
            last_reg_attempt = 0.0
            reg_payload = msgspec.msgpack.encode(
                (WORKER_CTRL_REGISTER_MSG, worker_rank)
            )

            while not self._ctrl_listener_stop.is_set():
                if monitor is not None and parse_monitor_message is not None:
                    while True:
                        try:
                            ev_frames = monitor.recv_multipart(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        except Exception:
                            break
                        try:
                            ev = parse_monitor_message(ev_frames).get("event")
                        except Exception:
                            continue
                        if ev == zmq.EVENT_DISCONNECTED:
                            registered = False
                        elif ev == zmq.EVENT_CONNECTED:
                            if had_connected:
                                registered = False
                                last_reg_attempt = 0.0
                            had_connected = True

                now_mono = time.monotonic()
                if not registered and (now_mono - last_reg_attempt) >= 0.2:
                    try:
                        dealer.send_multipart((b"", reg_payload))
                    except Exception:
                        logger.debug(
                            "Worker control registration send failed", exc_info=True
                        )
                    last_reg_attempt = now_mono

                # Deliver any pending teardown ACK reports reliably via REQ.
                while True:
                    try:
                        report = self._teardown_report_outbox.get_nowait()
                    except queue.Empty:
                        break
                    self._send_teardown_report_req(ctx, report)

                try:
                    frames = dealer.recv_multipart()
                except zmq.Again:
                    continue
                except Exception:
                    if self._ctrl_listener_stop.is_set():
                        break
                    logger.debug(
                        "Worker control listener recv error; continuing",
                        exc_info=True,
                    )
                    continue

                if not frames:
                    continue
                raw = frames[-1]
                if raw == WORKER_CTRL_REGISTERED_REPLY:
                    registered = True
                    continue
                try:
                    msg = msgspec.msgpack.decode(raw)
                except Exception:
                    logger.debug(
                        "Ignoring undecodable control message on worker rank %d",
                        worker_rank,
                    )
                    continue
                if (
                    isinstance(msg, (list, tuple))
                    and len(msg) == 3
                    and msg[0] == REG_RELAY
                    and msg[1] == engine_id
                    and self._recovery is not None
                    and isinstance(msg[2], bytes)
                    and msg[2].startswith(PUSH_REG_NOTIF_PREFIX)
                ):
                    self._recovery.enqueue("relay", msg[2])
                    continue
                if (
                    isinstance(msg, (list, tuple))
                    and msg
                    and msg[0] in ("disconnect", b"disconnect")
                ):
                    arg = msg[1] if len(msg) > 1 else ""
                    dead_eid, teardown_id = _parse_disconnect_payload(arg)
                    superseded_tids = (
                        _parse_superseded_tids(msg[2], exclude_tid=teardown_id)
                        if (
                            len(msg) > 2
                            and dead_eid != DISCONNECT_ALL_ENGINE_ID
                            and teardown_id > 0
                        )
                        else ()
                    )
                    if dead_eid:
                        self._enqueue_disconnect(
                            dead_eid,
                            teardown_id,
                            superseded_tids=superseded_tids,
                        )

            # Flush any remaining teardown reports queued just before stop.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    report = self._teardown_report_outbox.get_nowait()
                except queue.Empty:
                    break
                self._send_teardown_report_req(ctx, report)
        finally:
            if monitor is not None:
                with contextlib.suppress(Exception):
                    dealer.disable_monitor()
                monitor.close(linger=0)
            dealer.close(linger=0)
            ctx.destroy(linger=0)

    def _enqueue_disconnect(
        self,
        engine_id: str,
        teardown_id: int = 0,
        superseded_tids: tuple[int, ...] | list[int] = (),
    ) -> None:
        if not engine_id:
            return
        tid_int = int(teardown_id)
        superseded = (
            _parse_superseded_tids(superseded_tids, exclude_tid=tid_int)
            if (
                superseded_tids
                and engine_id != DISCONNECT_ALL_ENGINE_ID
                and tid_int > 0
            )
            else ()
        )
        if self._writer_is_live() and hasattr(self, "_disconnect_inbox"):
            if superseded:
                self._disconnect_inbox.put((engine_id, tid_int, superseded))
            else:
                self._disconnect_inbox.put((engine_id, tid_int))
            self._push_writer_wake.set()
            return
        self._mark_engine_disconnected(engine_id, tid_int, superseded_tids=superseded)

    def _is_consumer_disconnect_dispatched(self, engine_id: str) -> bool:
        if not getattr(self, "_is_consumer_role", False):
            return False
        sessions = getattr(self, "_remote_sessions", None)
        if not isinstance(sessions, dict):
            return False
        lock = getattr(self, "_session_lock", None)
        if lock is not None:
            with lock:
                session = sessions.get(engine_id)
                return bool(
                    session is not None
                    and session.is_draining_or_stuck
                    and session.disconnect_fail_dispatched
                )
        session = sessions.get(engine_id)
        return bool(
            session is not None
            and session.is_draining_or_stuck
            and session.disconnect_fail_dispatched
        )

    def _has_draining_or_stuck_sessions(self) -> bool:
        sessions = getattr(self, "_remote_sessions", None)
        if not isinstance(sessions, dict) or not sessions:
            return False
        lock = getattr(self, "_session_lock", None)
        if lock is not None:
            with lock:
                return any(s.is_draining_or_stuck for s in sessions.values())
        return any(s.is_draining_or_stuck for s in sessions.values())

    def _has_pending_recvs_for_engine(
        self, engine_id: str, *, exclude_req_id: str | None = None
    ) -> bool:
        recving_by_req = getattr(self, "_recving_engine_by_req", None)
        if isinstance(recving_by_req, dict):
            lock = getattr(self, "_recv_state_lock", None)
            with lock or contextlib.nullcontext():
                return any(
                    eid == engine_id
                    and (exclude_req_id is None or rid != exclude_req_id)
                    for rid, eid in recving_by_req.items()
                )
        return any(
            (exclude_req_id is None or rid != exclude_req_id)
            and meta.remote is not None
            and meta.remote.engine_id == engine_id
            for rid, meta in getattr(self, "_recving_metadata", {}).items()
        )

    def _fail_pending_recvs_for_engine(self, engine_id: str) -> list[str]:
        """Mark every D-side request waiting on ``engine_id`` as failed immediately."""
        recving_by_req = getattr(self, "_recving_engine_by_req", None)
        disconnect_failed = getattr(self, "_disconnect_failed_recv_reqs", None)
        lock = getattr(self, "_recv_state_lock", None)
        matched: list[str] = []
        if isinstance(recving_by_req, dict):
            if lock is not None:
                with lock:
                    matched = [
                        req_id
                        for req_id, eid in recving_by_req.items()
                        if eid == engine_id
                    ]
                    if isinstance(disconnect_failed, set):
                        disconnect_failed.update(matched)
            else:
                matched = [
                    req_id for req_id, eid in recving_by_req.items() if eid == engine_id
                ]
                if isinstance(disconnect_failed, set):
                    disconnect_failed.update(matched)
        else:
            matched = [
                req_id
                for req_id, meta in list(getattr(self, "_recving_metadata", {}).items())
                if meta.remote is not None and meta.remote.engine_id == engine_id
            ]
            if isinstance(disconnect_failed, set):
                disconnect_failed.update(matched)

        failed_q = getattr(self, "_failed_recv_reqs", None)
        recving_transfers = getattr(self, "_recving_transfers", {})
        emitted: list[str] = []
        for req_id in matched:
            if req_id in recving_transfers:
                continue
            emitted.append(req_id)
            if failed_q is not None:
                failed_q.put(req_id)
        if emitted:
            logger.warning(
                "Remote producer %s disconnected; failing %d pending recv "
                "request(s) immediately.",
                engine_id,
                len(emitted),
            )
        return emitted

    def _has_inflight_sends_for_engine(self, engine_id: str) -> bool:
        send_lock = getattr(self, "_sending_transfers_lock", None)
        if send_lock is None:
            return False
        with send_lock:
            inflight_engines = getattr(self, "_inflight_send_engines", {})
            for rid, eid in inflight_engines.items():
                if eid == engine_id and self._sending_transfers.get(rid):
                    return True
        return False

    def _abort_pending_sends_for_engine(self, engine_id: str) -> None:
        """Cancel P-side queued/chunked sends for ``engine_id`` that are not in PROC."""
        self._ensure_req_indices()
        aborted_reqs: set[str] = set()

        with self._chunk_lock:
            for reg_id, reg in list(
                getattr(self, "_pending_d_registrations", {}).items()
            ):
                if isinstance(reg, dict) and reg.get("decode_engine_id") == engine_id:
                    self._pending_d_registrations.pop(reg_id, None)
                    self._pending_reg_index.discard(reg_id)
                    self._forget_pending_reg_received_at(reg_id)
                    reg_for_fence = reg
                    if not isinstance(reg_for_fence.get("request_id"), str):
                        # Partial pending dicts may omit request_id; fence by key.
                        reg_for_fence = dict(reg_for_fence)
                        reg_for_fence["request_id"] = reg_id
                    self._fence_aborted_d_registration_locked(reg_for_fence)

            for plan_key in list(getattr(self, "_chunk_pending", ())):
                req_id = plan_key[0]
                cm = self._chunk_pending.get(plan_key)
                reg = getattr(self, "_chunk_registrations", {}).get(req_id)
                target_eid = (
                    reg.get("decode_engine_id")
                    if isinstance(reg, dict)
                    else getattr(cm, "decode_engine_id", None)
                )
                if target_eid == engine_id:
                    self._chunk_pending.pop(plan_key, None)
                    self._chunk_dec_pending_locked(req_id)
                    self._chunk_expected_layers.pop(plan_key, None)
                    self._chunk_meta.pop(plan_key, None)
                    if hasattr(self, "_chunk_armed_at"):
                        self._chunk_armed_at.pop(plan_key, None)
                    aborted_reqs.add(req_id)

            for plan_key in list(getattr(self, "_chunk_plans", ())):
                plan = self._chunk_plans.get(plan_key)
                if plan is not None and plan.decode_engine_id == engine_id:
                    self._chunk_plans.pop(plan_key, None)
                    self._chunk_dec_live_locked(plan_key[0])
                    self._chunk_expected_layers.pop(plan_key, None)
                    self._chunk_meta.pop(plan_key, None)
                    if hasattr(self, "_chunk_armed_at"):
                        self._chunk_armed_at.pop(plan_key, None)
                    aborted_reqs.add(plan_key[0])

            for req_id, reg in list(getattr(self, "_chunk_registrations", {}).items()):
                if isinstance(reg, dict) and reg.get("decode_engine_id") == engine_id:
                    self._chunk_registrations.pop(req_id, None)
                    aborted_reqs.add(req_id)

            if aborted_reqs and hasattr(self, "_chunk_deferred"):
                self._chunk_deferred = [
                    task
                    for task in self._chunk_deferred
                    if task.request_id not in aborted_reqs
                ]

        if aborted_reqs:
            release_now: list[str] = []
            with self._sending_transfers_lock:
                for rid in aborted_reqs:
                    self._unmark_chunk_open_locked(rid)
                    if not self._sending_transfers.get(rid):
                        if hasattr(self, "_inflight_send_engines"):
                            self._inflight_send_engines.pop(rid, None)
                        if hasattr(self, "_inflight_send_targets"):
                            self._inflight_send_targets.pop(rid, None)
                        release_now.append(rid)
            for rid in release_now:
                if hasattr(self, "_tail_chunk_ready_at"):
                    self._tail_chunk_ready_at.pop(rid, None)
                self._writer_done_sending.put((rid, False))
            logger.info(
                "Aborted %d pending push send(s) for disconnected engine %s "
                "(%d ready for immediate KV block release).",
                len(aborted_reqs),
                engine_id,
                len(release_now),
            )

    def _fence_aborted_d_registration_locked(self, reg: dict[str, Any]) -> None:
        """Fence a dropped pending registration so duplicates cannot refresh it.

        Caller must hold ``_chunk_lock``. A duplicate reliable PUSH_REG for a
        disconnected engine must not re-stage the registration with a fresh
        ``received_at`` age.
        """
        cancellations = getattr(self, "_cancelled_d_regs", None)
        if not isinstance(cancellations, dict):
            cancellations = {}
            self._cancelled_d_regs = cancellations
        key = registration_key(reg)
        if key in cancellations:
            return
        record = DecodeCancellation(reg, time.perf_counter())
        cancellations[key] = record
        self._retain_d_cancellation(record)

    def _remember_acked_teardown(
        self,
        engine_id: str,
        teardown_id: int | None,
        report: tuple[str, int, int, int, str] | None = None,
    ) -> None:
        if not teardown_id:
            return
        tid = int(teardown_id)
        acked = getattr(self, "_acked_teardown_ids", None)
        if not isinstance(acked, dict):
            acked = {}
            self._acked_teardown_ids = acked
        acked[tid] = engine_id
        if len(acked) > 4096:
            acked.pop(next(iter(acked)))
        if report is not None:
            reports = getattr(self, "_acked_teardown_reports", None)
            if not isinstance(reports, dict):
                reports = {}
                self._acked_teardown_reports = reports
            reports[tid] = report
            if len(reports) > 4096:
                reports.pop(next(iter(reports)))

    def _report_teardown(self, session: RemoteEngineSession, status: str) -> None:
        if session.teardown_id is None:
            return
        if status == "closed":
            if session.reported_teardown_id == session.teardown_id:
                return
            session.reported_teardown_id = session.teardown_id
        else:
            # Non-terminal ("stuck") reports must never permanently mark the
            # teardown_id as acked/closed: a later STUCK -> CLOSED transition
            # or a retry (with the same or a fresh teardown_id) must be able to
            # report "closed" once in-flight transfers drain.
            if (
                session.reported_teardown_id == session.teardown_id
                or getattr(session, "stuck_reported_teardown_id", None)
                == session.teardown_id
            ):
                return
            session.stuck_reported_teardown_id = session.teardown_id
        rank = int(getattr(self, "_worker_global_rank", 0))
        report = (
            session.engine_id,
            session.generation,
            session.teardown_id,
            rank,
            status,
        )
        if status == "closed":
            obs = getattr(session, "observed_teardown_ids", None)
            if isinstance(obs, dict) and obs:
                for prev_tid in list(obs):
                    if prev_tid and prev_tid != session.teardown_id:
                        self._remember_acked_teardown(
                            session.engine_id,
                            prev_tid,
                            report=(
                                session.engine_id,
                                session.generation,
                                prev_tid,
                                rank,
                                "closed",
                            ),
                        )
                obs.clear()
            sup = getattr(session, "superseded_teardown_ids", None)
            if isinstance(sup, dict):
                sup.clear()
            self._remember_acked_teardown(
                session.engine_id, session.teardown_id, report=report
            )
        outbox = getattr(self, "_teardown_report_outbox", None)
        if outbox is not None:
            outbox.put(report)

    def _finalize_closed_session(self, session: RemoteEngineSession) -> None:
        engine_id = session.engine_id
        self._cleanup_remote_engine(engine_id, log_eviction=False)
        lock = getattr(self, "_session_lock", None)
        if lock is not None:
            with lock:
                session.state = RemoteSessionState.CLOSED
        else:
            session.state = RemoteSessionState.CLOSED
        logger.info(
            "Closed remote engine %s generation %s",
            engine_id,
            session.generation,
        )
        self._report_teardown(session, "closed")

    def _collect_all_known_remote_engines(self) -> set[str]:
        """Collect every remote engine_id with cached agents, sessions, or work."""
        eids: set[str] = set()
        hs_lock = getattr(self, "_handshake_lock", None)
        with hs_lock or contextlib.nullcontext():
            remote_agents = getattr(self, "_remote_agents", None)
            if isinstance(remote_agents, dict):
                eids.update(remote_agents.keys())
            inbound = getattr(self, "_inbound_notif_agents", None)
            if isinstance(inbound, dict):
                eids.update(inbound.keys())
            hs_futs = getattr(self, "_handshake_futures", None)
            if isinstance(hs_futs, dict):
                eids.update(hs_futs.keys())
            push_by_addr = getattr(self, "_push_engine_by_address", None)
            if isinstance(push_by_addr, dict):
                eids.update(push_by_addr.values())
        session_lock = getattr(self, "_session_lock", None)
        with session_lock or contextlib.nullcontext():
            sessions = getattr(self, "_remote_sessions", None)
            if isinstance(sessions, dict):
                for eid, sess in sessions.items():
                    if sess.state != RemoteSessionState.CLOSED:
                        eids.add(eid)
        recving_by_req = getattr(self, "_recving_engine_by_req", None)
        if isinstance(recving_by_req, dict):
            recv_lock = getattr(self, "_recv_state_lock", None)
            with recv_lock or contextlib.nullcontext():
                eids.update(recving_by_req.values())
        else:
            for meta in list(getattr(self, "_recving_metadata", {}).values()):
                remote = getattr(meta, "remote", None)
                if remote is not None and getattr(remote, "engine_id", None):
                    eids.add(remote.engine_id)
        send_lock = getattr(self, "_sending_transfers_lock", None)
        with send_lock or contextlib.nullcontext():
            inflight_engines = getattr(self, "_inflight_send_engines", None)
            if isinstance(inflight_engines, dict):
                eids.update(eid for eid in inflight_engines.values() if eid)
        chunk_lock = getattr(self, "_chunk_lock", None)
        with chunk_lock or contextlib.nullcontext():
            for reg in list(getattr(self, "_pending_d_registrations", {}).values()):
                if isinstance(reg, dict) and (eid := reg.get("decode_engine_id")):
                    eids.add(eid)
            for cm in list(getattr(self, "_chunk_pending", {}).values()):
                if getattr(cm, "decode_engine_id", None):
                    eids.add(cm.decode_engine_id)
            for plan in list(getattr(self, "_chunk_plans", {}).values()):
                if getattr(plan, "decode_engine_id", None):
                    eids.add(plan.decode_engine_id)
            for reg in list(getattr(self, "_chunk_registrations", {}).values()):
                if isinstance(reg, dict) and (eid := reg.get("decode_engine_id")):
                    eids.add(eid)
        eids.discard("")
        eids.discard(DISCONNECT_ALL_ENGINE_ID)
        return eids

    def _emit_bulk_teardown_report(self, teardown_id: int, status: str) -> None:
        if not teardown_id:
            return
        report = (
            DISCONNECT_ALL_ENGINE_ID,
            0,
            int(teardown_id),
            int(getattr(self, "_worker_global_rank", 0)),
            status,
        )
        if status == "closed":
            self._remember_acked_teardown(
                DISCONNECT_ALL_ENGINE_ID, int(teardown_id), report=report
            )
        outbox = getattr(self, "_teardown_report_outbox", None)
        if outbox is not None:
            outbox.put(report)

    def _sweep_unmapped_inbound_agents(self, candidates: set[str]) -> None:
        if not candidates:
            return
        with getattr(self, "_handshake_lock", None) or contextlib.nullcontext():
            active_agents: set[str] = set()
            remote_agents = getattr(self, "_remote_agents", None)
            if isinstance(remote_agents, dict):
                for ranks in remote_agents.values():
                    if isinstance(ranks, dict):
                        active_agents.update(ranks.values())
            inbound = getattr(self, "_inbound_notif_agents", None)
            if isinstance(inbound, dict):
                for names in inbound.values():
                    active_agents.update(names)
            to_remove = [name for name in candidates if name not in active_agents]
            unmapped = getattr(self, "_unmapped_inbound_agents", None)
            if isinstance(unmapped, set):
                for name in to_remove:
                    unmapped.discard(name)
            known = getattr(self, "_known_inbound_agents", None)
            if isinstance(known, set):
                for name in to_remove:
                    known.discard(name)
        for agent_name in to_remove:
            try:
                self.nixl_wrapper.remove_remote_agent(agent_name)
            except Exception:
                logger.debug(
                    "Failed to remove unmapped inbound remote agent %s",
                    agent_name,
                    exc_info=True,
                )

    def _check_pending_bulk_teardowns(self) -> None:
        bulk = getattr(self, "_pending_bulk_teardowns", None)
        if not isinstance(bulk, dict) or not bulk:
            return
        sessions = getattr(self, "_remote_sessions", None)
        session_lock = getattr(self, "_session_lock", None)
        bulk_unmapped = getattr(self, "_pending_bulk_unmapped_agents", None)
        for tid, target_eids in list(bulk.items()):
            any_draining = False
            any_stuck = False
            with session_lock or contextlib.nullcontext():
                for eid in target_eids:
                    sess = sessions.get(eid) if isinstance(sessions, dict) else None
                    if sess is None or sess.state == RemoteSessionState.CLOSED:
                        continue
                    if sess.state == RemoteSessionState.STUCK:
                        any_stuck = True
                    elif sess.state == RemoteSessionState.DRAINING:
                        any_draining = True
            if not any_draining:
                bulk.pop(tid, None)
                if isinstance(bulk_unmapped, dict):
                    self._sweep_unmapped_inbound_agents(bulk_unmapped.pop(tid, set()))
                self._emit_bulk_teardown_report(tid, "stuck" if any_stuck else "closed")

    def _mark_all_engines_disconnected(self, teardown_id: int = 0) -> None:
        if teardown_id:
            tid_int = int(teardown_id)
            acked = getattr(self, "_acked_teardown_ids", None)
            if (
                isinstance(acked, dict)
                and acked.get(tid_int) == DISCONNECT_ALL_ENGINE_ID
            ):
                reports = getattr(self, "_acked_teardown_reports", None)
                cached_report = (
                    reports.get(tid_int) if isinstance(reports, dict) else None
                )
                if cached_report is not None:
                    outbox = getattr(self, "_teardown_report_outbox", None)
                    if outbox is not None:
                        outbox.put(cached_report)
                return
            bulk = getattr(self, "_pending_bulk_teardowns", None)
            if isinstance(bulk, dict) and tid_int in bulk:
                self._check_pending_bulk_teardowns()
                return

        pending_inv = getattr(self, "_pending_invalidated_eids", None)
        if isinstance(pending_inv, set):
            pending_inv.clear()
        with getattr(self, "_handshake_lock", None) or contextlib.nullcontext():
            unmapped = getattr(self, "_unmapped_inbound_agents", None)
            unmapped_snapshot = set(unmapped) if isinstance(unmapped, set) else set()
            if isinstance(unmapped, set):
                unmapped.clear()

        peer_eids = self._collect_all_known_remote_engines()
        if not peer_eids:
            self._sweep_unmapped_inbound_agents(unmapped_snapshot)
            self._emit_bulk_teardown_report(teardown_id, "closed")
            return

        logger.info(
            "Starting symmetric local teardown of %d remote engine(s) (teardown_id=%s)",
            len(peer_eids),
            teardown_id,
        )
        for eid in sorted(peer_eids):
            self._mark_engine_disconnected(eid, teardown_id=0)

        if teardown_id:
            bulk = getattr(self, "_pending_bulk_teardowns", None)
            if not isinstance(bulk, dict):
                bulk = {}
                self._pending_bulk_teardowns = bulk
            bulk[int(teardown_id)] = set(peer_eids)
            if unmapped_snapshot:
                bulk_unmapped = getattr(self, "_pending_bulk_unmapped_agents", None)
                if not isinstance(bulk_unmapped, dict):
                    bulk_unmapped = {}
                    self._pending_bulk_unmapped_agents = bulk_unmapped
                bulk_unmapped[int(teardown_id)] = unmapped_snapshot
            self._check_pending_bulk_teardowns()
        else:
            self._sweep_unmapped_inbound_agents(unmapped_snapshot)

    def _mark_engine_disconnected(
        self,
        engine_id: str,
        teardown_id: int = 0,
        superseded_tids: tuple[int, ...] | list[int] = (),
    ) -> None:
        if engine_id == DISCONNECT_ALL_ENGINE_ID:
            self._mark_all_engines_disconnected(teardown_id)
            return
        tid_int = int(teardown_id) if teardown_id else 0
        superseded = (
            _parse_superseded_tids(superseded_tids, exclude_tid=tid_int)
            if superseded_tids and tid_int > 0
            else ()
        )
        pending_inv = getattr(self, "_pending_invalidated_eids", None)
        if isinstance(pending_inv, set):
            pending_inv.discard(engine_id)
        now = time.perf_counter()
        sessions = getattr(self, "_remote_sessions", None)
        if not isinstance(sessions, dict):
            sessions = {}
            self._remote_sessions = sessions
        gens = getattr(self, "_engine_generations", None)
        if not isinstance(gens, dict):
            gens = {}
            self._engine_generations = gens
        lock = getattr(self, "_session_lock", None)
        is_consumer = bool(getattr(self, "_is_consumer_role", False))
        role: WorkerRole = getattr(
            self, "_session_role", "consumer" if is_consumer else "producer"
        )
        timeout = float(
            getattr(self, "_consumer_disconnect_grace", 30.0)
            if is_consumer
            else getattr(self, "_producer_disconnect_drain_timeout", 300.0)
        )
        # Ignore stale metadata / proxy retries for an already-ACKed teardown so
        # a reconnected ACTIVE generation is not drained again, but replay the
        # cached completion report in case the initial ACK was lost in transit.
        if tid_int:
            acked = getattr(self, "_acked_teardown_ids", None)
            if isinstance(acked, dict) and acked.get(tid_int) == engine_id:
                reports = getattr(self, "_acked_teardown_reports", None)
                cached_report = (
                    reports.get(tid_int) if isinstance(reports, dict) else None
                )
                if superseded:
                    rep_gen = (
                        cached_report[1]
                        if cached_report is not None and cached_report[0] == engine_id
                        else 0
                    )
                    rep_rank = (
                        cached_report[3]
                        if cached_report is not None and cached_report[0] == engine_id
                        else int(getattr(self, "_worker_global_rank", 0))
                    )
                    for prev_tid in superseded:
                        if acked.get(prev_tid) != engine_id:
                            self._remember_acked_teardown(
                                engine_id,
                                prev_tid,
                                report=(
                                    engine_id,
                                    rep_gen,
                                    prev_tid,
                                    rep_rank,
                                    "closed",
                                ),
                            )
                if cached_report is not None and cached_report[0] == engine_id:
                    outbox = getattr(self, "_teardown_report_outbox", None)
                    if outbox is not None:
                        outbox.put(cached_report)
                return

        def _transition() -> tuple[RemoteEngineSession, bool]:
            session = sessions.get(engine_id)
            if session is not None and session.state == RemoteSessionState.CLOSED:
                if tid_int:
                    session.teardown_id = tid_int
                    session.reported_teardown_id = None
                    session.stuck_reported_teardown_id = None
                    if superseded and hasattr(session, "record_teardown_id"):
                        for prev_tid in superseded:
                            session.record_teardown_id(prev_tid)
                return session, True
            if session is None:
                gen = gens.get(engine_id, 0) + 1
                gens[engine_id] = gen
                session = RemoteEngineSession(
                    engine_id=engine_id,
                    generation=gen,
                    role=role,
                )
                sessions[engine_id] = session
            if tid_int:
                sup_map = getattr(session, "superseded_teardown_ids", None)
                is_superseded_late = (
                    session.teardown_id is not None
                    and session.teardown_id != tid_int
                    and isinstance(sup_map, dict)
                    and tid_int in sup_map
                    and not superseded
                )
                if hasattr(session, "record_superseded_teardown_id"):
                    for prev_tid in superseded:
                        session.record_superseded_teardown_id(prev_tid)
                elif hasattr(session, "record_teardown_id"):
                    for prev_tid in superseded:
                        session.record_teardown_id(prev_tid)
                if hasattr(session, "record_teardown_id"):
                    session.record_teardown_id(tid_int)
                if not is_superseded_late:
                    if isinstance(sup_map, dict):
                        sup_map.pop(tid_int, None)
                    session.teardown_id = tid_int
                    if session.state == RemoteSessionState.STUCK:
                        # Allow explicit retries (with either the same or a fresh
                        # teardown_id) to re-check in-flight sends and report fresh
                        # status while avoiding writer-loop spam.
                        session.stuck_reported_teardown_id = None
            session.start_draining(now, timeout)
            return session, False

        if lock is not None:
            with lock:
                session, already_closed = _transition()
        else:
            session, already_closed = _transition()

        if already_closed:
            # Re-verify no stale pending receives, pending sends, or residual
            # inbound unexpected-EP agents exist for this engine before ACKing
            # an already-closed session.
            if is_consumer:
                if self._has_pending_recvs_for_engine(engine_id):
                    self._fail_pending_recvs_for_engine(engine_id)
            else:
                self._abort_pending_sends_for_engine(engine_id)
            hs_lock = getattr(self, "_handshake_lock", None)
            with hs_lock or contextlib.nullcontext():
                has_residual = bool(
                    (
                        isinstance(getattr(self, "_remote_agents", None), dict)
                        and engine_id in self._remote_agents
                    )
                    or (
                        isinstance(getattr(self, "_inbound_notif_agents", None), dict)
                        and engine_id in self._inbound_notif_agents
                    )
                    or (
                        isinstance(getattr(self, "_push_engine_by_address", None), dict)
                        and engine_id in self._push_engine_by_address.values()
                    )
                )
            if has_residual and not self._has_inflight_sends_for_engine(engine_id):
                self._cleanup_remote_engine(engine_id, log_eviction=False)
            if tid_int:
                self._report_teardown(session, "closed")
            return

        if not is_consumer:
            self._abort_pending_sends_for_engine(engine_id)

        self._progress_single_session(session, now)

    def _progress_single_session(
        self, session: RemoteEngineSession, now: float
    ) -> None:
        if session.state == RemoteSessionState.CLOSED:
            return
        if session.state == RemoteSessionState.DRAINING:
            if session.role == "consumer":
                has_pending = self._has_pending_recvs_for_engine(session.engine_id)
                if (
                    has_pending
                    and session.drain_deadline is not None
                    and now >= session.drain_deadline
                ):
                    self._fail_pending_recvs_for_engine(session.engine_id)
                    session.disconnect_fail_dispatched = True
                    has_pending = False
                elif not has_pending:
                    session.disconnect_fail_dispatched = True
                if not has_pending:
                    self._finalize_closed_session(session)
                return

            has_proc = self._has_inflight_sends_for_engine(session.engine_id)
            if not has_proc:
                self._finalize_closed_session(session)
                return
            if session.drain_deadline is not None and now >= session.drain_deadline:
                lock = getattr(self, "_session_lock", None)
                if lock is not None:
                    with lock:
                        session.state = RemoteSessionState.STUCK
                else:
                    session.state = RemoteSessionState.STUCK
                if not session.stuck_reported:
                    session.stuck_reported = True
                    logger.error(
                        "Remote engine %s generation %s remains in PROC after "
                        "disconnect drain timeout (%.1fs); retaining NIXL "
                        "resources.",
                        session.engine_id,
                        session.generation,
                        float(
                            getattr(self, "_producer_disconnect_drain_timeout", 300.0)
                        ),
                    )
                    self._report_teardown(session, "stuck")
            return

        if session.state == RemoteSessionState.STUCK:
            if session.role == "producer" and not self._has_inflight_sends_for_engine(
                session.engine_id
            ):
                self._finalize_closed_session(session)
            elif (
                session.teardown_id is not None
                and session.reported_teardown_id != session.teardown_id
                and getattr(session, "stuck_reported_teardown_id", None)
                != session.teardown_id
            ):
                self._report_teardown(session, "stuck")

    def _progress_remote_sessions(self, now: float) -> None:
        sessions = getattr(self, "_remote_sessions", None)
        if isinstance(sessions, dict) and sessions:
            lock = getattr(self, "_session_lock", None)
            if lock is not None:
                with lock:
                    snapshot = list(sessions.values())
            else:
                snapshot = list(sessions.values())
            for session in snapshot:
                if session.is_draining_or_stuck:
                    self._progress_single_session(session, now)
        self._check_pending_bulk_teardowns()

    def _mark_remote_engine_invalidated(self, engine_id: str) -> None:
        """Route a NIXL disconnect/not-found peer through standard session teardown.

        Uses ``_enqueue_disconnect`` so callers holding ``_sending_transfers_lock``
        (e.g. ``_pop_done_transfers``) never re-enter lock-acquiring session
        teardown synchronously.
        """
        if not engine_id:
            return
        pending_inv = getattr(self, "_pending_invalidated_eids", None)
        if not isinstance(pending_inv, set):
            pending_inv = set()
            self._pending_invalidated_eids = pending_inv
        if engine_id in pending_inv:
            return
        pending_inv.add(engine_id)
        if self._session_accepts_work(engine_id):
            logger.warning(
                "Remote engine %s reported invalidated/disconnected by NIXL; "
                "scheduling session drain and cleanup.",
                engine_id,
            )
        self._enqueue_disconnect(engine_id, 0)

    def _drain_single_owner_inboxes(self) -> None:
        # Disconnect events (highest priority so stale installs/sends are rejected)
        if hasattr(self, "_disconnect_inbox"):
            while True:
                try:
                    item = self._disconnect_inbox.get_nowait()
                except queue.Empty:
                    break
                if len(item) >= 3:
                    dead_eid, teardown_id, superseded_tids = item[0], item[1], item[2]
                else:
                    dead_eid, teardown_id = item[0], item[1]
                    superseded_tids = ()
                self._mark_engine_disconnected(
                    dead_eid, teardown_id, superseded_tids=superseded_tids
                )

        # Phase-2 handshake NIXL installations
        if hasattr(self, "_handshake_install_inbox"):
            while True:
                try:
                    hs_task = self._handshake_install_inbox.get_nowait()
                except queue.Empty:
                    break
                if hs_task.done_future.cancelled() or hs_task.done_future.done():
                    self._untrack_pending_handshake_future(hs_task.done_future)
                    continue
                if getattr(self, "_nixl_shutting_down", False):
                    self._resolve_handshake_install_future(
                        hs_task.done_future,
                        exc=RuntimeError("NIXL shutdown in progress."),
                    )
                    continue
                try:
                    agents = self._install_fetched_handshake(
                        engine_id=hs_task.engine_id,
                        host=hs_task.host,
                        port=hs_task.port,
                        remote_tp_size=hs_task.remote_tp_size,
                        remote_pp_size=hs_task.remote_pp_size,
                        notif_agents_only=hs_task.notif_agents_only,
                        fetched_ranks=hs_task.fetched_ranks,
                        generation=hs_task.generation,
                    )
                    if getattr(self, "_nixl_shutting_down", False):
                        self._resolve_handshake_install_future(
                            hs_task.done_future,
                            exc=RuntimeError("NIXL shutdown in progress."),
                        )
                    else:
                        self._resolve_handshake_install_future(
                            hs_task.done_future,
                            result=agents,
                        )
                except Exception as exc:
                    self._resolve_handshake_install_future(
                        hs_task.done_future,
                        exc=exc,
                    )

        # Heartbeat sends
        if hasattr(self, "_hb_send_inbox"):
            while True:
                try:
                    eid, hb_info = self._hb_send_inbox.get_nowait()
                except queue.Empty:
                    break
                self._writer_send_heartbeat(eid, hb_info)

        # Deferred raw notifications
        if hasattr(self, "_raw_notif_send_inbox"):
            while True:
                try:
                    agent_name, notif_id = self._raw_notif_send_inbox.get_nowait()
                except queue.Empty:
                    break
                try:
                    self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
                except Exception:
                    self.xfer_stats.record_failed_notification()

    def _push_writer_loop(self) -> None:
        current_platform.set_device(self._worker_device_id)
        self._ensure_req_indices()

        sleep_s = 1.0 / 1000.0
        wake = self._push_writer_wake
        native_wake = isinstance(wake, PushWriterWake)
        if native_wake:
            logger.info(
                "nixl-push-writer uses native notification wakeup "
                "(explicit_ucx_progress=%s)",
                self._explicit_ucx_progress,
            )
        idle_poll_confirmed = False
        confirm_idle_poll = False
        while not self._push_writer_stop.is_set():
            # Read the event before consuming queues so producers cannot lose
            # a wake between observing an empty queue and entering the wait.
            wake.clear()
            if self._push_writer_stop.is_set():
                break
            failed = False
            retry_wait = None
            recovery = getattr(self, "_recovery", None)
            try:
                # 0. Single-Owner NIXL installs, heartbeats, and raw notifs.
                self._drain_single_owner_inboxes()
                self._wr_drain_inbox()
                # Close an expired source before processing deferred submissions.
                if hasattr(self, "_source_retire_inbox"):
                    while True:
                        try:
                            rid, expired = self._source_retire_inbox.get_nowait()
                        except queue.Empty:
                            break
                        self._retire_source_on_writer(rid, expired)

                # 1. D registrations to send (leader-filtered + RLE compressed).
                while True:
                    try:
                        rid, rd = self._reg_send_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._send_registration_to_p(rid, rd)

                # 2. Resume P->D pushes after their async handshake completes.
                while True:
                    try:
                        rid, blocks, rd = self._deferred_push_inbox.get_nowait()
                    except queue.Empty:
                        break
                    if self._producer_push_fenced(rid, rd):
                        if rid in self._stopped_producers and not rd[
                            "request_id"
                        ].startswith(_CHUNK_PROGRESS_PREFIX):
                            with self._sending_transfers_lock:
                                active = bool(self._sending_transfers.get(rid))
                            if not active:
                                self._report_source_write(rid)
                        continue
                    self._do_start_push_kv(rid, blocks, rd)

                # 3. P-side finished blocks; match against pending regs.
                while True:
                    try:
                        rid, blocks = self._finished_blocks_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._handle_finished_blocks_on_writer(rid, blocks)

                # 3a. Emit fast :ERR / CANCEL ack for aborted sends and leases
                # capped by max absolute duration BEFORE evicting peer target metadata.
                if hasattr(self, "_deferred_cancel_ack_inbox"):
                    while True:
                        try:
                            rem_req_id, dst_eid, *epoch = (
                                self._deferred_cancel_ack_inbox.get_nowait()
                            )
                        except queue.Empty:
                            break
                        if not self._session_accepts_work(dst_eid):
                            continue
                        self._send_cancel_ack_to_paired_ranks(
                            rem_req_id, dst_eid, *epoch
                        )
                if hasattr(self, "_deferred_abort_err_inbox"):
                    while True:
                        try:
                            rem_req_id, dst_eid, *epoch = (
                                self._deferred_abort_err_inbox.get_nowait()
                            )
                        except queue.Empty:
                            break
                        if not self._session_accepts_work(dst_eid):
                            continue
                        for rkey in sorted(self._remote_agents.get(dst_eid, ())):
                            self._emit_fast_err_notif(rem_req_id, dst_eid, rkey, *epoch)
                if hasattr(self, "_abort_err_inbox"):
                    while True:
                        try:
                            item = self._abort_err_inbox.get_nowait()
                        except queue.Empty:
                            break
                        if isinstance(item, tuple):
                            rid, is_chunk_aborted = item
                        else:
                            rid, is_chunk_aborted = item, False
                        self._handle_aborted_send_on_writer(
                            rid, is_chunk_aborted=is_chunk_aborted
                        )
                # 3b. Evict finished/expired block state.
                while True:
                    try:
                        rid = self._evict_finished_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._evict_finished_request(rid)

                # 4. NIXL notifs: route PUSH_REG; forward the rest.
                incoming = self.nixl_wrapper.get_new_notifs()
                if confirm_idle_poll:
                    logger.info(
                        "nixl-push-writer polled notifications after idle timeout "
                        "(explicit_ucx_progress=%s)",
                        self._explicit_ucx_progress,
                    )
                    idle_poll_confirmed = True
                    confirm_idle_poll = False
                known_inbound = getattr(self, "_known_inbound_agents", None)
                for remote_agent_name, notifs in incoming.items():
                    for notif in notifs:
                        if recovery is not None and recovery.consume(
                            notif, remote_agent_name
                        ):
                            continue
                        if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                            self._handle_push_reg_notif(
                                notif, remote_agent_name=remote_agent_name or None
                            )
                        else:
                            self._pending_completion_notifs.put(notif)
                            if remote_agent_name and (
                                not isinstance(known_inbound, set)
                                or remote_agent_name not in known_inbound
                            ):
                                try:
                                    self._record_inbound_notif_for_msg(
                                        notif, remote_agent_name
                                    )
                                except Exception:
                                    logger.debug(
                                        "Failed to record inbound notif agent %s",
                                        remote_agent_name,
                                        exc_info=True,
                                    )
                                if known_inbound is None:
                                    known_inbound = getattr(
                                        self, "_known_inbound_agents", None
                                    )

                if recovery is not None:
                    retry_wait = recovery.progress()

                # 4b. Non-blocking chunk promotion + ready chunked-bulk WRITEs.
                self._activate_pending_chunks()
                self._drain_chunk_inbox()
                self._wr_progress_replay()

                # 5. Reap completed WRITE transfers & emit fast :ERR on async failure.
                if self._sending_transfers:
                    aborted_inflight = getattr(self, "_aborted_inflight_sends", None)
                    cancel_ack_inflight = getattr(
                        self, "_cancel_ack_inflight_sends", None
                    )
                    with self._sending_transfers_lock:
                        done_send, failed_send = self._pop_done_transfers(
                            self._sending_transfers
                        )
                        failed_targets: dict[str, tuple[str, str, list[int]]] = {}
                        aborted_targets: dict[
                            str, tuple[str, str, list[int]] | None
                        ] = {}
                        cancel_ack_targets: dict[
                            str, tuple[str, str, list[int]] | None
                        ] = {}
                        for rid in done_send:
                            if hasattr(self, "_inflight_send_engines"):
                                self._inflight_send_engines.pop(rid, None)
                            target = getattr(self, "_inflight_send_targets", {}).pop(
                                rid, None
                            )
                            is_cancel_ack = (
                                isinstance(cancel_ack_inflight, set)
                                and rid in cancel_ack_inflight
                            )
                            is_aborted = (
                                isinstance(aborted_inflight, set)
                                and rid in aborted_inflight
                            )
                            if (
                                rid in failed_send
                                and target is not None
                                and not is_cancel_ack
                                and not is_aborted
                            ):
                                failed_targets[rid] = target
                            if is_cancel_ack:
                                cancel_ack_targets[rid] = target
                            elif is_aborted:
                                aborted_targets[rid] = target
                    pending_inv = getattr(self, "_pending_invalidated_eids", ())
                    retry_drain_handled: set[str] = set()
                    for rid, (dst_eid, rem_req_id, rkeys) in failed_targets.items():
                        if dst_eid in pending_inv or not self._session_accepts_work(
                            dst_eid
                        ):
                            continue
                        if self._wr_handle_write_failure(
                            rid, (dst_eid, rem_req_id, rkeys)
                        ):
                            continue
                        for rkey in rkeys:
                            self._emit_registration_error(
                                rid, rem_req_id, dst_eid, rkey
                            )
                    for rid, target in cancel_ack_targets.items():
                        cancel_ack_inflight.discard(rid)
                        if isinstance(aborted_inflight, set):
                            aborted_inflight.discard(rid)
                        draining = getattr(self, "_draining_d_cancels", {})
                        cancellation = draining.get(rid)
                        retry_drain = bool(
                            cancellation is not None
                            and getattr(cancellation, "retry_generation", False)
                        )
                        if retry_drain:
                            retry_drain_handled.add(rid)
                            producer = cancellation.producer or rid
                            old_epoch = str(
                                cancellation.registration.get("reg_epoch")
                                or cancellation.registration.get("allocation_epoch")
                                or ""
                            )
                            if not self._wr_handle_drain_proven(producer, old_epoch):
                                continue
                            draining.pop(rid, None)
                            self._finish_retry_drain_cancellation(cancellation)
                            continue
                        if cancellation is not None:
                            draining.pop(rid, None)
                            self._finish_d_cancellation(cancellation)
                        elif target is not None:
                            dst_eid, rem_req_id, _ = target
                            if (
                                dst_eid not in pending_inv
                                and self._session_accepts_work(dst_eid)
                            ):
                                self._send_producer_cancel(rid, rem_req_id, dst_eid)
                        else:
                            self._emit_cancel_ack_on_writer(rid)
                        self._evict_finished_request(rid)
                    for rid, target in aborted_targets.items():
                        aborted_inflight.discard(rid)
                        if target is not None:
                            dst_eid, rem_req_id, _ = target
                            if (
                                dst_eid not in pending_inv
                                and self._session_accepts_work(dst_eid)
                            ):
                                self._send_producer_cancel(rid, rem_req_id, dst_eid)
                        else:
                            self._emit_cancel_ack_on_writer(rid)
                        self._evict_finished_request(rid)
                    for rid in done_send:
                        logger.debug(
                            "PUSH_REG WRITE reaped p=%s pp=%s tp=%s failed=%s",
                            rid,
                            self.pp_rank,
                            self.tp_rank,
                            rid in failed_send,
                        )
                        if rid in retry_drain_handled:
                            continue
                        if (
                            hasattr(self, "_tail_chunk_ready_at")
                            and rid in self._tail_chunk_ready_at
                        ):
                            t_ready = self._tail_chunk_ready_at.pop(rid)
                            self._push_obs_stats().record_tail_chunk_exposed(
                                (time.perf_counter() - t_ready) * 1000.0
                            )
                        source_draining = getattr(self, "_source_draining", {})
                        if rid in source_draining:
                            self._finish_source_retirement(
                                rid, source_draining.pop(rid)
                            )
                        else:
                            self._report_source_write(
                                rid,
                                rid in failed_send
                                and rid not in aborted_targets
                                and rid not in cancel_ack_targets,
                            )

                self._wr_progress_replay()

                # 6. Tear down replaced / TTL-expired remote engines safely on writer.
                if hasattr(self, "_evict_engine_inbox"):
                    while True:
                        try:
                            item = self._evict_engine_inbox.get_nowait()
                        except queue.Empty:
                            break
                        if isinstance(item, tuple):
                            old_eid, log_eviction = item
                        else:
                            old_eid, log_eviction = item, False
                        if hasattr(self, "_pending_engine_evictions"):
                            self._pending_engine_evictions.discard(old_eid)
                        if not self._session_accepts_work(old_eid):
                            continue
                        if (
                            old_eid in self._remote_agents
                            and old_eid not in self._engines_with_inflight_transfers()
                        ):
                            self._cleanup_remote_engine(
                                old_eid, log_eviction=log_eviction
                            )
                            sessions = getattr(self, "_remote_sessions", None)
                            if isinstance(sessions, dict) and old_eid in sessions:
                                with self._session_lock:
                                    sessions[old_eid].state = RemoteSessionState.CLOSED
                            if not log_eviction:
                                logger.info(
                                    "Released NIXL state for replaced remote engine %s.",
                                    old_eid,
                                )

                # 6b. Progress draining / stuck disconnect sessions.
                self._progress_remote_sessions(time.perf_counter())
            except Exception:
                failed = True
                logger.exception("nixl-push-writer error; continuing")

            active = bool(
                self._push_finished_blocks
                or self._chunk_pending
                or self._chunk_deferred
                or not self._chunk_inbox.empty()
                or self._sending_transfers
                or self._has_draining_or_stuck_sessions()
                or (
                    hasattr(self, "_disconnect_inbox")
                    and not self._disconnect_inbox.empty()
                )
                or (
                    hasattr(self, "_source_retire_inbox")
                    and not self._source_retire_inbox.empty()
                )
                or (
                    hasattr(self, "_abort_err_inbox")
                    and not self._abort_err_inbox.empty()
                )
                or (
                    hasattr(self, "_deferred_abort_err_inbox")
                    and not self._deferred_abort_err_inbox.empty()
                )
                or (
                    hasattr(self, "_deferred_cancel_ack_inbox")
                    and not self._deferred_cancel_ack_inbox.empty()
                )
                or (
                    hasattr(self, "_handshake_install_inbox")
                    and not self._handshake_install_inbox.empty()
                )
            )
            if native_wake:
                wake.wait(timeout=sleep_s if active or failed else retry_wait)
            elif active:
                self._push_writer_stop.wait(timeout=sleep_s)
            else:
                # Older backends support only periodic notification polling.
                woke = wake.wait(timeout=0.005)
                confirm_idle_poll = not woke and not idle_poll_confirmed

    def _pop_done_transfers(
        self, transfers, kind: str | None = None
    ) -> tuple[set[str], set[str]]:
        is_send = transfers is getattr(self, "_sending_transfers", None)
        open_req_ids = set(self._chunk_open) if is_send else set()
        if is_send:
            open_req_ids.update(key[0] for key in self._chunk_pending)

        if is_send:
            done_req_ids: set[str] = set()
            failed_req_ids: set[str] = set()
            inflight_engines = getattr(self, "_inflight_send_engines", {})
            for req_id, handles in list(transfers.items()):
                in_progress: list[int] = []
                for handle in handles:
                    try:
                        xfer_state = self.nixl_wrapper.check_xfer_state(handle)
                        if xfer_state == "DONE":
                            self._wr_note_handle_terminal(handle, True)
                            res = self.nixl_wrapper.get_xfer_telemetry(handle)
                            self.xfer_stats.record_transfer(res)
                            self.nixl_wrapper.release_xfer_handle(handle)
                        elif xfer_state == "PROC":
                            in_progress.append(handle)
                        else:
                            self._wr_note_handle_terminal(handle, True)
                            self._log_failure(
                                failure_type="transfer_failed",
                                req_id=req_id,
                                xfer_state=xfer_state,
                            )
                            if not self._handle_failed_transfer(
                                req_id, handle, failed_req_ids
                            ):
                                in_progress.append(handle)
                    except Exception as e:
                        self._wr_note_handle_terminal(handle, False)
                        self._log_failure(
                            failure_type="transfer_exception",
                            req_id=req_id,
                            error=e,
                        )
                        if is_nixl_peer_invalid_error(e):
                            dst_eid = inflight_engines.get(req_id)
                            if dst_eid:
                                self._mark_remote_engine_invalidated(dst_eid)
                        if not self._handle_failed_transfer(
                            req_id, handle, failed_req_ids
                        ):
                            in_progress.append(handle)

                if not in_progress:
                    done_req_ids.add(req_id)
                    del transfers[req_id]
                else:
                    transfers[req_id] = in_progress
        else:
            stock_pop_done = super()._pop_done_transfers
            raw_result = (
                stock_pop_done(transfers, kind)
                if kind is not None and self._stock_pop_done_transfers_supports_kind
                else stock_pop_done(transfers)
            )
            if isinstance(raw_result, tuple):
                done_req_ids, failed_req_ids = raw_result
            else:
                done_req_ids, failed_req_ids = raw_result, set()

        if open_req_ids:
            aborted_inflight = getattr(self, "_aborted_inflight_sends", None)
            cancel_ack_inflight = getattr(self, "_cancel_ack_inflight_sends", None)
            terminating_inflight: set[str] = set()
            if isinstance(aborted_inflight, set):
                terminating_inflight.update(aborted_inflight)
            if isinstance(cancel_ack_inflight, set):
                terminating_inflight.update(cancel_ack_inflight)
            premature_done = {
                rid
                for rid in done_req_ids
                if rid not in terminating_inflight and rid in open_req_ids
            }
            # Intermediate chunks complete before the final chunk is submitted;
            # suppress per-chunk completion here and let the terminal chunk emit
            # the request-level completion once all chunks are done.
            done_req_ids -= premature_done
        if TRACE and is_send and done_req_ids:
            now = trace.now_ms()
            for rid in done_req_ids:
                trace.emit(("X", rid, round(now, 3)))
        return done_req_ids, failed_req_ids

    # --- WRITE Execution & V2 Bitset / Fast-:ERR Notifications --------- #

    def _handle_finished_blocks_on_writer(self, rid, blocks):
        if (
            self._known_no_write_rank()
            or rid in self._stopped_producers
            or self._is_aborted_req_tombstone(rid)
        ):
            self._report_source_write(rid)
            return
        matched = self._pop_matching_registration(rid)
        if matched is not None:
            self._do_start_push_kv(rid, blocks, matched)
        else:
            self._push_finished_blocks[rid] = blocks
            self._finished_blocks_index.add(rid)

    def _producer_epoch(self, rid):
        return getattr(self, "_producer_regs", {}).get(rid, {}).get("reg_epoch")

    def _producer_push_fenced(self, rid, reg):
        return (
            rid in self._stopped_producers
            or self._is_cancelled_d_reg(registration_key(reg))
            or self._is_aborted_req_tombstone(rid)
        )

    def _emit_registration_error(
        self, rid, remote_id, engine, rank, *, reason=None, epoch=None
    ):
        if epoch is None:
            epoch = self._producer_epoch(rid)
        status = typed_error_status(reason)
        if status == "ERR":
            if epoch is None:
                self._emit_fast_err_notif(remote_id, engine, rank)
            else:
                self._emit_fast_err_notif(remote_id, engine, rank, epoch)
            return
        if epoch is None:
            self._emit_fast_err_notif(remote_id, engine, rank, status=status)
        else:
            self._emit_fast_err_notif(remote_id, engine, rank, epoch, status=status)

    def _send_producer_cancel(self, rid, remote_id, engine):
        epoch = self._producer_epoch(rid)
        if epoch is None:
            self._send_cancel_ack_to_paired_ranks(remote_id, engine)
        else:
            self._send_cancel_ack_to_paired_ranks(remote_id, engine, epoch)

    def _uses_region_mapped_xfer(self, engine_id: str) -> bool:
        return (
            engine_id in self.local_region_ids_by_group
            and engine_id in self.remote_region_ids_by_group
        )

    def _local_xfer_handle(self, remote_block_size: int) -> int:
        block_size = (
            self.block_size if self._wire_plan is not None else remote_block_size
        )
        return self.src_xfer_handles_by_block_size[block_size]

    def _convert_remote_logical_block_ids(
        self, block_ids, remote_physical_per_logical: int
    ):
        legacy_converter = getattr(self, "_logical_to_remote_kernel_block_ids", None)
        if legacy_converter is not None:
            return legacy_converter(block_ids, remote_physical_per_logical)
        return self._logical_to_kernel_block_ids(block_ids, remote_physical_per_logical)

    def _make_pp_aware_notif_id(
        self,
        remote_request_id: str,
        dst_engine_id: str,
        remote_key: int,
        *,
        status: str = "OK",
        epoch: str | None = None,
    ) -> bytes:
        assert self.transfer_topo is not None
        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        remote_pp_rank = remote_key // remote_info.remote_tp_size
        pp_producers = self._effective_pp_producers_for_remote(
            dst_engine_id, remote_pp_rank
        )
        wire = format_push_notif(
            remote_request_id,
            self.world_size,
            pp_producers,
            src_pp=getattr(self, "pp_rank", 0),
            src_tp=getattr(self, "tp_rank", 0),
            status=status,
        )

        recovery = getattr(self, "_recovery", None)
        if recovery is not None and epoch is not None:
            return recovery.result(epoch, wire)
        return wire

    def _send_push_notif_safe(
        self,
        agent_name: str,
        notif_msg: bytes,
        *,
        req_id: str,
        dst_engine_id: str,
        remote_key: int,
    ) -> bool:
        try:
            self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
            return True
        except Exception as e:
            self._log_failure(
                failure_type="notification_failed",
                req_id=req_id,
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_key,
            )
            self.xfer_stats.record_failed_notification()
            if is_nixl_peer_invalid_error(e):
                self._mark_remote_engine_invalidated(dst_engine_id)
            with self._sending_transfers_lock:
                self._send_failures.add(req_id)
            return False

    def _emit_fast_err_notif(
        self,
        remote_request_id: str,
        dst_engine_id: str,
        remote_key: int,
        epoch: str | None = None,
        *,
        status: str = "ERR",
    ) -> None:
        self._emit_control_notif(
            remote_request_id,
            dst_engine_id,
            remote_key,
            status=status,
            epoch=epoch,
        )

    def _emit_cancel_ack_notif(
        self,
        remote_request_id: str,
        dst_engine_id: str,
        remote_key: int,
        epoch: str | None = None,
    ) -> None:
        self._emit_control_notif(
            remote_request_id, dst_engine_id, remote_key, status="CANCEL", epoch=epoch
        )

    def _emit_control_notif(
        self,
        remote_request_id: str,
        dst_engine_id: str,
        remote_key: int,
        *,
        status: str,
        epoch: str | None = None,
    ) -> None:
        raw_req_id = (
            remote_request_id[len(_CHUNK_PROGRESS_PREFIX) :].split(":", 1)[-1]
            if remote_request_id.startswith(_CHUNK_PROGRESS_PREFIX)
            else remote_request_id
        )
        agent_name = self._remote_agents.get(dst_engine_id, {}).get(remote_key)
        if agent_name is None:
            return
        try:
            ctrl_notif = self._make_pp_aware_notif_id(
                raw_req_id, dst_engine_id, remote_key, status=status, epoch=epoch
            )
            self.nixl_wrapper.send_notif(agent_name, notif_msg=ctrl_notif)
            if status == "ERR":
                self._push_obs_stats().fast_err_notifs_sent += 1
        except Exception as e:
            if is_nixl_peer_invalid_error(e):
                self._mark_remote_engine_invalidated(dst_engine_id)
            logger.debug(
                "Failed to send %s notif to %s rank %s",
                status,
                dst_engine_id,
                remote_key,
                exc_info=True,
            )

    def _send_cancel_ack_to_paired_ranks(
        self, rem_req_id: str, dst_eid: str, epoch: str | None = None
    ) -> None:
        is_predictable_empty = self._is_predictable_empty_producer()
        if getattr(self, "_empty_producer_rank", False) and is_predictable_empty:
            return
        remote_agents = getattr(self, "_remote_agents", {}).get(dst_eid)
        if not remote_agents:
            return
        inactive_keys = (
            getattr(self, "_inactive_remote_keys", {}).get(dst_eid, set())
            if is_predictable_empty
            else set()
        )
        for rkey in sorted(k for k in remote_agents if k not in inactive_keys):
            if epoch is None:
                self._emit_cancel_ack_notif(rem_req_id, dst_eid, rkey)
            else:
                self._emit_cancel_ack_notif(rem_req_id, dst_eid, rkey, epoch)

    def _send_fast_err_notif_from_registration(
        self, request_id: str, reg: dict[str, Any]
    ) -> None:
        dst_eid = reg.get("decode_engine_id")
        rem_req_id = reg.get("request_id")
        if not dst_eid or not rem_req_id:
            return
        for rkey in sorted(self._remote_agents.get(dst_eid, ())):
            self._emit_registration_error(
                request_id, str(rem_req_id), str(dst_eid), rkey
            )
        with self._sending_transfers_lock:
            self._send_failures.add(request_id)

    def _do_start_push_kv(
        self,
        request_id: str,
        local_block_ids,
        registration_data: dict[str, Any],
    ) -> None:
        if registration_data.get("reg_epoch"):
            logger.debug(
                "PUSH_REG matched p=%s d=%s epoch=%s pp=%d tp=%d",
                request_id,
                registration_data["request_id"],
                registration_data["reg_epoch"],
                self.pp_rank,
                self.tp_rank,
            )
        self._ensure_req_indices()
        expired = False
        with self._chunk_lock:
            if request_id in getattr(
                self, "_wr_fenced_stage_reqs", ()
            ) or request_id in getattr(self, "_wr_blocked_reqs", ()):
                return None
            fenced = self._producer_push_fenced(request_id, registration_data)
            matched = not fenced and self._bind_producer_locked(
                request_id, registration_data
            )
            if matched and self._recovery_chunk_guard_expired(
                request_id, (request_id, registration_data)
            ):
                self._abort_expired_recovery_chunk_locked(
                    request_id, (request_id, registration_data)
                )
                expired = True
        if not matched or expired:
            return None
        if registration_data.get("notify_release_only"):
            decode_req_id = str(registration_data.get("request_id", ""))
            if not decode_req_id.startswith(_CHUNK_PROGRESS_PREFIX):
                with self._sending_transfers_lock:
                    has_inflight = bool(self._sending_transfers.get(request_id))
                if not has_inflight:
                    self._report_source_write(request_id)
            return None

        # P0-4 Empty/skipped V4.1 producer rank excluded from D's effective_pp_producers:
        # finish immediately with zero network traffic or P->D handshake!
        if (
            getattr(self, "_empty_producer_rank", False)
            and self._is_predictable_empty_producer()
        ):
            decode_req_id = str(registration_data.get("request_id", ""))
            if not decode_req_id.startswith(_CHUNK_PROGRESS_PREFIX):
                self._report_source_write(request_id)
            return None

        decode_engine_id = registration_data["decode_engine_id"]
        if not self._session_accepts_work(decode_engine_id):
            logger.warning(
                "Skipping push WRITE for request %s: decode engine %s is disconnecting.",
                request_id,
                decode_engine_id,
            )
            decode_req_id = str(registration_data.get("request_id", ""))
            if not decode_req_id.startswith(_CHUNK_PROGRESS_PREFIX):
                with self._sending_transfers_lock:
                    has_inflight = bool(self._sending_transfers.get(request_id))
                if not has_inflight:
                    self._report_source_write(request_id)
            return None
        fut = self._ensure_handshake(
            decode_engine_id,
            registration_data["decode_host"],
            int(registration_data["decode_port"]),
            int(registration_data["decode_tp_size"]),
            int(registration_data.get("decode_pp_size", 1)),
            registration_data.get("decode_pp_split", "") or "",
        )
        if fut is not None:

            def _on_handshake(
                f,
                rid: str = request_id,
                blocks=local_block_ids,
                rd: dict[str, Any] = registration_data,
            ) -> None:
                if (error := f.exception()) is not None:
                    self._log_failure(
                        failure_type="push_handshake_failed",
                        req_id=rid,
                        error=error,
                    )
                    return
                self._deferred_push_inbox.put((rid, blocks, rd))
                self._push_writer_wake.set()

            fut.add_done_callback(_on_handshake)
            return None

        with self._chunk_lock:
            if request_id in getattr(
                self, "_wr_fenced_stage_reqs", ()
            ) or request_id in getattr(self, "_wr_blocked_reqs", ()):
                return None
            if self._producer_push_fenced(request_id, registration_data):
                return None
            if self._recovery_chunk_guard_expired(
                request_id, (request_id, registration_data)
            ):
                self._abort_expired_recovery_chunk_locked(
                    request_id, (request_id, registration_data)
                )
                return None
            self._mark_write_submitted(request_id)
            if getattr(self, "_write_recovery_enabled", False):
                self._wr_ensure()
                self._wr_started_reqs.add(request_id)
                self._wr_record_plan(request_id, local_block_ids, registration_data)
        if not self._uses_region_mapped_xfer(decode_engine_id):
            return super()._do_start_push_kv(
                request_id, local_block_ids, registration_data
            )

        self._engine_last_active[decode_engine_id] = time.perf_counter()
        remote_block_ids = registration_data["local_block_ids"]
        decode_request_id = registration_data["request_id"]
        logical_local = self._as_grouped_block_ids(local_block_ids)
        logical_remote = self._as_grouped_block_ids(remote_block_ids)
        physical_local = (
            self._logical_to_kernel_block_ids(
                logical_local, self._physical_blocks_per_logical_kv_block
            )
            if logical_local
            else ()
        )
        push_meta = ReqMeta(
            local_block_ids=logical_local,
            local_physical_block_ids=physical_local,
            tp_size=self.world_size,
            remote=RemoteMeta(
                block_ids=logical_remote,
                host="",
                port=0,
                engine_id=decode_engine_id,
                request_id=decode_request_id,
            ),
            remote_block_starts=registration_data.get("remote_block_starts"),
        )
        chunk_offsets = registration_data.get("chunk_block_offsets")
        if chunk_offsets is not None:
            push_meta.chunk_block_offsets = list(chunk_offsets)

        t0 = time.perf_counter()
        self._xfer_blocks_for_req(req_id=request_id, meta=push_meta)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > 200.0:
            logger.warning(
                "_do_start_push_kv for %s took %.1fms (slow NIXL submission)",
                request_id,
                elapsed_ms,
            )
        return None

    def _xfer_blocks_for_req(self, req_id: str, meta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        if not self._uses_region_mapped_xfer(engine_id):
            return super()._xfer_blocks_for_req(req_id, meta)

        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)
        is_progress_only = meta.remote.request_id.startswith(_CHUNK_PROGRESS_PREFIX)
        inactive_keys = getattr(self, "_inactive_remote_keys", {}).get(engine_id, set())
        remote_agents = self._remote_agents.get(engine_id, {})

        if getattr(self, "_empty_producer_rank", False):
            if not is_progress_only:
                send_failed = False
                if not self._is_predictable_empty_producer():
                    for remote_key in sorted(remote_agents):
                        notif_id = self._make_pp_aware_notif_id(
                            meta.remote.request_id,
                            engine_id,
                            remote_key,
                            epoch=self._producer_epoch(req_id),
                        )
                        if not self._send_push_notif_safe(
                            remote_agents[remote_key],
                            notif_id,
                            req_id=req_id,
                            dst_engine_id=engine_id,
                            remote_key=remote_key,
                        ):
                            send_failed = True
                self._report_source_write(req_id, send_failed)
            return

        engine_routes = getattr(self, "_mamba_hma_routes", {}).get(engine_id)
        engine_pairings = getattr(self, "region_pairings", {}).get(engine_id)
        remote_block_starts = getattr(meta, "remote_block_starts", None)
        chunk_block_offsets = getattr(meta, "chunk_block_offsets", None)
        uses_logical_pair_routing = bool(
            engine_routes
            or engine_pairings
            or remote_block_starts is not None
            or chunk_block_offsets is not None
        )

        if uses_logical_pair_routing:
            local_logical_ids = list(meta.local_block_ids)
            remote_logical_ids = list(meta.remote.block_ids)
        else:
            meta.remote.block_ids = self._convert_remote_logical_block_ids(
                meta.remote.block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )
            local_logical_ids = list(meta.local_physical_block_ids)
            remote_logical_ids = list(meta.remote.block_ids)

        num_local_groups = len(local_logical_ids)
        group_spec_types = getattr(self, "_group_spec_types", ())
        replicate_mla = self.use_mla and tp_ratio < 0
        skip_replicated_mla_follower = (
            self.use_mla and tp_ratio > 1 and (self.tp_rank % tp_ratio != 0)
        )

        handles = []
        active_rkeys: list[int] = []
        try:
            for remote_key in sorted(remote_agents):
                with self._sending_transfers_lock:
                    send_failed = req_id in self._send_failures
                if send_failed or not self._session_accepts_work(engine_id):
                    break
                if remote_key in inactive_keys:
                    if (
                        not is_progress_only
                        and not self._is_predictable_empty_producer()
                    ):
                        notif_id = self._make_pp_aware_notif_id(
                            meta.remote.request_id,
                            engine_id,
                            remote_key,
                            epoch=self._producer_epoch(req_id),
                        )
                        self._send_push_notif_safe(
                            remote_agents[remote_key],
                            notif_id,
                            req_id=req_id,
                            dst_engine_id=engine_id,
                            remote_key=remote_key,
                        )
                    continue

                active_rkeys.append(remote_key)
                remote_tp_rank = remote_key % remote_info.remote_tp_size

                def _group_targets_rank(
                    g: int, *, _remote_tp_rank: int = remote_tp_rank
                ) -> bool:
                    is_ssm_grp = g < len(group_spec_types) and _is_ssm_spec(
                        group_spec_types[g]
                    )
                    if is_ssm_grp:
                        return (
                            g < len(plan.source_ranks_per_group)
                            and _remote_tp_rank in plan.source_ranks_per_group[g]
                        )
                    if skip_replicated_mla_follower:
                        return False
                    if replicate_mla:
                        return True
                    return (
                        g < len(plan.source_ranks_per_group)
                        and _remote_tp_rank in plan.source_ranks_per_group[g]
                    )

                if uses_logical_pair_routing:
                    read_spec = ReadSpec(
                        remote_rank=remote_key,
                        local_block_ids=[
                            list(local_logical_ids[g]) if _group_targets_rank(g) else []
                            for g in range(num_local_groups)
                        ],
                        remote_block_ids=[list(grp) for grp in remote_logical_ids],
                    )
                else:
                    read_spec = ReadSpec(
                        remote_rank=remote_key,
                        local_block_ids=[
                            list(local_logical_ids[g]) if _group_targets_rank(g) else []
                            for g in range(num_local_groups)
                        ],
                        remote_block_ids=[
                            list(remote_logical_ids[g])
                            if g < len(remote_logical_ids) and _group_targets_rank(g)
                            else []
                            for g in range(num_local_groups)
                        ],
                    )

                if self._needs_split_local_xfer_handles(tp_ratio, plan):
                    split_idx = plan.all_source_ranks.index(remote_tp_rank)
                    split_key = (tp_ratio, remote_info.remote_block_size)
                    handles_by_ratio = self.src_xfer_handles_by_tp_ratio.get(split_key)
                    if handles_by_ratio is None:
                        handles_by_ratio = self.src_xfer_handles_by_tp_ratio[tp_ratio]
                    local_xfer_side_handle = handles_by_ratio[split_idx]
                else:
                    local_xfer_side_handle = self._local_xfer_handle(
                        remote_info.remote_block_size
                    )
                remote_xfer_side_handle = self.dst_xfer_side_handles[engine_id][
                    remote_key
                ]
                handle = self._xfer_blocks(
                    read_spec=read_spec,
                    dst_engine_id=engine_id,
                    request_id=req_id,
                    remote_request_id=meta.remote.request_id,
                    local_xfer_side_handle=local_xfer_side_handle,
                    remote_xfer_side_handle=remote_xfer_side_handle,
                    remote_block_starts=remote_block_starts,
                    chunk_block_offsets=chunk_block_offsets,
                    uses_logical_pair_routing=uses_logical_pair_routing,
                )
                if handle is not None:
                    handles.append(handle)
        finally:
            if handles:
                with self._sending_transfers_lock:
                    self._sending_transfers[req_id].extend(handles)
                    if hasattr(self, "_inflight_send_engines"):
                        self._inflight_send_engines[req_id] = engine_id
                    if hasattr(self, "_inflight_send_targets"):
                        self._inflight_send_targets[req_id] = (
                            engine_id,
                            meta.remote.request_id,
                            active_rkeys,
                        )

        if not handles and not is_progress_only:
            with self._sending_transfers_lock:
                has_inflight = bool(self._sending_transfers.get(req_id))
                has_failed = req_id in self._send_failures
            if not has_inflight and not has_failed:
                if (
                    hasattr(self, "_tail_chunk_ready_at")
                    and req_id in self._tail_chunk_ready_at
                ):
                    t_ready = self._tail_chunk_ready_at.pop(req_id)
                    self._push_obs_stats().record_tail_chunk_exposed(
                        (time.perf_counter() - t_ready) * 1000.0
                    )
                self._report_source_write(req_id)

    def _get_or_compile_xfer_plan(
        self, dst_engine_id: str, remote_key: int, block_size_ratio: int
    ) -> CompiledXferPlan:
        cached = (
            getattr(self, "_compiled_xfer_plans", {})
            .get(dst_engine_id, {})
            .get(remote_key)
        )
        if cached is not None:
            return cached
        return self._compile_and_cache_xfer_plan(
            dst_engine_id, remote_key, block_size_ratio
        )

    def _xfer_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
        *,
        remote_block_starts: list[int] | None = None,
        chunk_block_offsets: list[int] | None = None,
        uses_logical_pair_routing: bool = False,
    ) -> int | None:
        if not self._uses_region_mapped_xfer(dst_engine_id):
            return super()._xfer_blocks(
                read_spec,
                dst_engine_id,
                request_id,
                remote_request_id,
                local_xfer_side_handle,
                remote_xfer_side_handle,
            )

        assert self.transfer_topo is not None
        remote_key = read_spec.remote_rank
        local_block_ids = list(read_spec.local_block_ids)
        remote_block_ids = list(read_spec.remote_block_ids)
        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = nixl_block_size_ratio(
            self.transfer_topo.block_size, remote_info.remote_block_size
        )
        notif_id = self._make_pp_aware_notif_id(
            remote_request_id,
            dst_engine_id,
            remote_key,
            epoch=self._producer_epoch(request_id),
        )
        is_progress_only = remote_request_id.startswith(_CHUNK_PROGRESS_PREFIX)

        if (
            len(local_block_ids) == 0
            or not any(local_block_ids)
            or not any(remote_block_ids)
        ):
            if not is_progress_only:
                agent_name = self._remote_agents.get(dst_engine_id, {}).get(remote_key)
                if agent_name is not None:
                    self._send_push_notif_safe(
                        agent_name,
                        notif_id,
                        req_id=request_id,
                        dst_engine_id=dst_engine_id,
                        remote_key=remote_key,
                    )
            return None

        local_ratio = (
            1
            if self._wire_plan is not None
            else self._physical_blocks_per_logical_kv_block
        )
        remote_ratio = remote_info.remote_physical_blocks_per_logical

        compiled = self._get_or_compile_xfer_plan(
            dst_engine_id, remote_key, block_size_ratio
        )
        if (
            compiled.mode == "groups"
            and block_size_ratio > 1
            and self._wire_plan is None
        ):
            if uses_logical_pair_routing:
                local_block_ids = [
                    expand_logical_group(grp, local_ratio) for grp in local_block_ids
                ]
                remote_block_ids = [
                    expand_logical_group(grp, remote_ratio) for grp in remote_block_ids
                ]
            local_block_ids, remote_block_ids = (
                self._map_block_ids_for_block_size_ratio(
                    local_block_ids, remote_block_ids, block_size_ratio
                )
            )
            uses_logical_pair_routing = False

        local_descs_list: list[np.ndarray] = []
        remote_descs_list: list[np.ndarray] = []

        for bucket in compiled.buckets:
            l_gid = bucket.local_group_idx
            r_gid = bucket.remote_group_idx
            if l_gid >= len(local_block_ids) or r_gid >= len(remote_block_ids):
                if compiled.mode in ("routes", "pairings"):
                    raise RuntimeError(
                        "Cannot align producer and consumer KV cache groups "
                        f"for {compiled.mode}: local_group={l_gid}/"
                        f"{len(local_block_ids)}, remote_group={r_gid}/"
                        f"{len(remote_block_ids)}"
                    )
                continue

            if uses_logical_pair_routing or compiled.mode in (
                "routes",
                "pairings",
            ):
                p_chunk_off = (
                    chunk_block_offsets[l_gid]
                    if chunk_block_offsets is not None
                    and l_gid < len(chunk_block_offsets)
                    else None
                )
                d_start_off = (
                    remote_block_starts[r_gid]
                    if (
                        not bucket.is_ssm
                        and remote_block_starts is not None
                        and r_gid < len(remote_block_starts)
                    )
                    else None
                )
                bucket_local_ratio = (
                    getattr(bucket, "local_page_ratio", 1)
                    if self._wire_plan is not None
                    else local_ratio
                )
                if not bucket.is_ssm and bucket_local_ratio != remote_ratio:
                    # 4480-token P blocks and 640-token D blocks expand to
                    # different kernel-page counts. Pair the shared token
                    # prefix after expansion; do not zip logical block ids.
                    p_page_off = (
                        p_chunk_off * bucket_local_ratio
                        if p_chunk_off is not None and p_chunk_off >= 0
                        else 0
                    )
                    d_page_off = (
                        d_start_off * remote_ratio
                        if d_start_off is not None and d_start_off >= 0
                        else 0
                    )
                    grp_local, grp_remote = pair_kernel_pages(
                        list(local_block_ids[l_gid]),
                        list(remote_block_ids[r_gid]),
                        local_ratio=bucket_local_ratio,
                        remote_ratio=remote_ratio,
                        local_page_offset=p_page_off,
                        remote_page_offset=d_page_off,
                    )
                else:
                    grp_local, grp_remote = align_push_group_blocks(
                        list(local_block_ids[l_gid]),
                        list(remote_block_ids[r_gid]),
                        p_chunk_offset=p_chunk_off,
                        d_start_offset=d_start_off,
                        is_ssm=bucket.is_ssm,
                        req_id=request_id,
                        local_group_idx=l_gid,
                    )
                    if grp_local and not bucket.is_ssm and uses_logical_pair_routing:
                        grp_local = expand_logical_group(grp_local, bucket_local_ratio)
                        grp_remote = expand_logical_group(grp_remote, remote_ratio)
            else:
                grp_local = list(local_block_ids[l_gid])
                grp_remote = list(remote_block_ids[r_gid])
                if len(grp_local) != len(grp_remote):
                    aligned = min(len(grp_local), len(grp_remote))
                    grp_local = grp_local[-aligned:] if aligned else []
                    grp_remote = grp_remote[-aligned:] if aligned else []

            if not grp_local:
                continue
            pair = bucket.compute_desc_pair(grp_local, grp_remote)
            if pair is not None:
                local_descs_list.append(pair[0])
                remote_descs_list.append(pair[1])

        if not local_descs_list:
            if not is_progress_only:
                agent_name = self._remote_agents.get(dst_engine_id, {}).get(remote_key)
                if agent_name is not None:
                    self._send_push_notif_safe(
                        agent_name,
                        notif_id,
                        req_id=request_id,
                        dst_engine_id=dst_engine_id,
                        remote_key=remote_key,
                    )
            return None

        local_block_descs_ids = concat_descriptor_arrays(local_descs_list)
        remote_block_descs_ids = concat_descriptor_arrays(remote_descs_list)
        assert len(local_block_descs_ids) == len(remote_block_descs_ids), (
            "Heterogeneous PP WRITE descriptor count mismatch: "
            f"local={len(local_block_descs_ids)}, "
            f"remote={len(remote_block_descs_ids)}"
        )

        handle = None
        try:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "WRITE",
                local_xfer_side_handle,
                local_block_descs_ids,
                remote_xfer_side_handle,
                remote_block_descs_ids,
                notif_msg=b"" if is_progress_only else notif_id,
            )
            self.nixl_wrapper.transfer(handle)
            self._wr_note_submit(request_id, handle)
            logger.debug(
                "PUSH_REG WRITE submitted p=%s d=%s peer=%s rank=%s descriptors=%d",
                request_id,
                remote_request_id,
                dst_engine_id,
                remote_key,
                len(local_block_descs_ids),
            )
            self._push_obs_stats().compiled_xfer_submissions += 1
            return handle
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Heterogeneous PP push WRITE submission failed",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_key,
            )
            peer_invalid = is_nixl_peer_invalid_error(e)
            if handle is not None:
                self._wr_note_unproven(request_id, handle)
            if peer_invalid:
                self._mark_remote_engine_invalidated(dst_engine_id)
            with self._sending_transfers_lock:
                first_failure = request_id not in self._send_failures
                self._send_failures.add(request_id)
            handled_recovery = self._wr_handle_write_failure(
                request_id, (dst_engine_id, remote_request_id, [remote_key])
            )
            if not peer_invalid and not handled_recovery:
                if first_failure:
                    inactive = (
                        getattr(self, "_inactive_remote_keys", {}).get(
                            dst_engine_id, set()
                        )
                        if self._is_predictable_empty_producer()
                        else set()
                    )
                    paired = sorted(
                        k
                        for k in self._remote_agents.get(dst_engine_id, ())
                        if k not in inactive
                    )
                    target_keys = (
                        paired if remote_key in paired else [remote_key, *paired]
                    )
                    for err_key in target_keys:
                        self._emit_registration_error(
                            request_id, remote_request_id, dst_engine_id, err_key
                        )
                else:
                    self._emit_registration_error(
                        request_id, remote_request_id, dst_engine_id, remote_key
                    )
            if not self._handle_failed_transfer(request_id, handle):
                return handle
            return None

    # --- O(1) Recv Resolution & V2 Bitset Notification Accounting ------ #

    def _resolve_recving_req_id(self, notif_req_id: str) -> str | None:
        recv_map = self._recving_metadata
        if not recv_map:
            return None
        recovery = getattr(self, "_recovery", None)
        if notif_req_id in recv_map:
            return notif_req_id if recovery is None else None
        self._ensure_req_indices()
        candidates = self._recv_meta_index.match_all(notif_req_id).intersection(
            recv_map
        )
        if candidates:
            if len(candidates) != 1:
                return None
            matched = next(iter(candidates))
            return matched if recovery is None else None
        notif_keys = set(request_id_match_keys(notif_req_id))
        candidates = set()
        for recv_req_id in recv_map:
            self._recv_meta_index.add(recv_req_id)
            if set(request_id_match_keys(recv_req_id)) & notif_keys:
                candidates.add(recv_req_id)
        if len(candidates) != 1:
            return None
        matched = candidates.pop()
        return matched if recovery is None else None

    def _complete_d_recv_notif(self, recv_req_id: str) -> None:
        self._recving_transfers.setdefault(recv_req_id, [])

    def _expected_d_producer_coords(self, recv_req_id: str):
        meta = getattr(self, "_recving_metadata", {}).get(recv_req_id)
        if meta is None:
            return None
        remote = getattr(meta, "remote", None)
        engine_id = getattr(remote, "engine_id", None) if remote is not None else None
        consumer_pp_split = str(getattr(self, "pp_split", "") or "")
        if not engine_id or not consumer_pp_split:
            return None
        producer_pp_split = str(getattr(meta, "remote_pp_split", "") or "")
        if not producer_pp_split:
            producer_pp_split = str(
                getattr(self, "_remote_pp_split_by_engine", {}).get(engine_id, "")
            )
        if not producer_pp_split:
            return None
        producer_tp_size = None
        topo = getattr(self, "transfer_topo", None)
        if topo is not None:
            try:
                producer_tp_size = int(topo.get_engine_info(engine_id).remote_tp_size)
            except (AttributeError, KeyError, TypeError, ValueError):
                producer_tp_size = None
        if not producer_tp_size:
            producer_tp_size = int(getattr(meta, "tp_size", 1) or 1)
        kv_layer_end = getattr(self, "_remote_kv_layer_end_by_engine", {}).get(
            engine_id
        )
        return expected_producer_coordinates(
            consumer_pp_rank=int(getattr(self, "pp_rank", 0)),
            consumer_pp_split=consumer_pp_split,
            producer_pp_split=producer_pp_split,
            consumer_tp_rank=int(getattr(self, "tp_rank", 0)),
            consumer_tp_size=int(getattr(self, "world_size", 1)),
            producer_tp_size=producer_tp_size,
            dsv41_layout=getattr(self, "dsv41_layout", None),
            kv_layer_end=kv_layer_end,
        )

    def _expected_d_notifications(self, recv_req_id, parsed):
        expected_coords = None
        if recv_req_id is not None:
            expected_coords = self._expected_d_producer_coords(recv_req_id)
        if expected_coords is not None:
            return expected_coords, len(expected_coords)
        n_producers = int(parsed.tp_size)
        try:
            tp_ratio = self.transfer_topo.tp_ratio(n_producers)
        except AssertionError as exc:
            raise ValueError(str(exc)) from exc
        producers_per_consumer = -tp_ratio if n_producers > self.world_size else 1
        return None, producers_per_consumer * int(parsed.pp_producers)

    def _complete_empty_d_recvs(self, req_ids) -> None:
        # Active registrations (including source-free slices) complete only
        # through RegistrationRecovery.deliver_terminals, after its epoch,
        # engine and generation checks.
        active = getattr(getattr(self, "_recovery", None), "active", {})
        disconnect_failed = getattr(self, "_disconnect_failed_recv_reqs", set())
        scheduler_expired = getattr(self, "_scheduler_expired_recv_reqs", set())
        aborted = getattr(self, "_aborted_recv_reqs", set())
        for req_id in req_ids:
            if req_id in active or req_id in getattr(self, "_recving_transfers", {}):
                continue
            if (
                req_id in disconnect_failed
                or req_id in scheduler_expired
                or req_id in aborted
            ):
                continue
            try:
                expected_coords = self._expected_d_producer_coords(req_id)
            except ValueError as exc:
                logger.error(
                    "Rejecting unsupported heterogeneous push topology for %s: %s",
                    req_id,
                    exc,
                )
                self._failed_recv_reqs.put(req_id)
                continue
            if expected_coords == ():
                logger.debug("Completing source-free decode slice %s locally", req_id)
                self._complete_d_recv_notif(req_id)

    def _is_settled_recv_base(self, req_id: str) -> bool:
        settled = getattr(self, "_settled_recv_bases", None)
        if not isinstance(settled, dict):
            return False
        now = time.perf_counter()
        for key in (canonical_base_req_id(req_id), get_base_request_id(req_id)):
            ts = settled.get(key)
            if ts is None:
                continue
            if now - ts > 120.0:
                settled.pop(key, None)
                continue
            return True
        return False

    def _fail_d_recv_notif(self, notif_req_id: str) -> None:
        recv_req_id = self._resolve_recving_req_id(notif_req_id)
        if recv_req_id is not None:
            self._failed_recv_reqs.put(recv_req_id)
        else:
            if self._is_settled_recv_base(notif_req_id):
                return
            if not hasattr(self, "_failed_pre_recvs"):
                self._failed_pre_recvs = set()
            self._failed_pre_recvs.add(notif_req_id)

    def _clear_recv_quorum_state(self, recv_count_key: str) -> None:
        bitsets = getattr(self, "_recv_notif_bitsets", None)
        if isinstance(bitsets, dict):
            bitsets.pop(recv_count_key, None)
        cancel = getattr(self, "_recv_cancel_bitsets", None)
        if isinstance(cancel, dict):
            cancel.pop(recv_count_key, None)
        cancel_anon = getattr(self, "_recv_cancel_anonymous_counts_by_req", None)
        if isinstance(cancel_anon, dict):
            cancel_anon.pop(recv_count_key, None)
        counts = getattr(self, "consumer_notification_counts_by_req", None)
        if isinstance(counts, dict):
            counts.pop(recv_count_key, None)

    def _pre_quorum_matches(
        self,
        recv_count_key: str,
        expected_coords,
        *,
        cancel: bool,
    ) -> bool:
        attr = "_recv_cancel_bitsets" if cancel else "_recv_notif_bitsets"
        bitsets = getattr(self, attr, None)
        if not isinstance(bitsets, dict):
            bitsets = {}
            setattr(self, attr, bitsets)
        seen = set(bitsets.get(recv_count_key, ()))
        if cancel:
            anon_counts = getattr(self, "_recv_cancel_anonymous_counts_by_req", None)
            has_cancel_evidence = recv_count_key in bitsets or (
                isinstance(anon_counts, dict) and recv_count_key in anon_counts
            )
            # An ERR clears all CANCEL/OK evidence before it reaches
            # _failed_pre_recvs, whereas a CANCEL always records either a
            # coordinate bitset (even if all coords later prune to empty) or
            # a legacy anonymous CANCEL count.
            if not has_cancel_evidence:
                return True
            anonymous_count = (
                anon_counts.get(recv_count_key, 0)
                if isinstance(anon_counts, dict)
                else 0
            )
        else:
            anonymous_count = self.consumer_notification_counts_by_req.get(
                recv_count_key, 0
            )
        matched, valid_seen, _missing, dropped = evaluate_pre_quorum(
            seen, anonymous_count, expected_coords
        )
        if dropped:
            self._push_obs_stats().duplicate_notifs_ignored += dropped
            bitsets[recv_count_key] = set(valid_seen)
        return matched

    def _prune_early_coords(self, seen, expected_coords) -> None:
        # Partial evidence collected before metadata may never have reached
        # the pre-receive quorum. Count only members of the proven writer set.
        if expected_coords is not None and seen:
            before = len(seen)
            seen.intersection_update(expected_coords)
            if len(seen) != before:
                self._push_obs_stats().duplicate_notifs_ignored += before - len(seen)

    def _link_pre_recvs(self) -> None:
        if getattr(self, "_recovery", None) is not None:
            return  # Scoped results are delivered by the allocation ledger.
        failed_pre = getattr(self, "_failed_pre_recvs", None)
        if failed_pre:
            still_failed: set[str] = set()
            for pre_id in failed_pre:
                recv_req_id = self._resolve_recving_req_id(pre_id)
                if recv_req_id is None:
                    still_failed.add(pre_id)
                    continue
                recv_count_key = f"recv:{canonical_base_req_id(pre_id)}"
                try:
                    expected_coords = self._expected_d_producer_coords(recv_req_id)
                except ValueError as exc:
                    logger.error(
                        "Rejecting unsupported heterogeneous push topology for %s: %s",
                        recv_req_id,
                        exc,
                    )
                    self._clear_recv_quorum_state(recv_count_key)
                    self._failed_recv_reqs.put(recv_req_id)
                    continue
                if expected_coords is not None and not self._pre_quorum_matches(
                    recv_count_key, expected_coords, cancel=True
                ):
                    still_failed.add(pre_id)
                    continue
                self._clear_recv_quorum_state(recv_count_key)
                self._failed_recv_reqs.put(recv_req_id)
            self._failed_pre_recvs = still_failed

        if self.pre_recvs:
            still_pending: set[str] = set()
            for pre_id in self.pre_recvs:
                recv_req_id = self._resolve_recving_req_id(pre_id)
                if recv_req_id is None:
                    still_pending.add(pre_id)
                    continue
                recv_count_key = f"recv:{canonical_base_req_id(pre_id)}"
                try:
                    expected_coords = self._expected_d_producer_coords(recv_req_id)
                except ValueError as exc:
                    logger.error(
                        "Rejecting unsupported heterogeneous push topology for %s: %s",
                        recv_req_id,
                        exc,
                    )
                    self._clear_recv_quorum_state(recv_count_key)
                    self._failed_recv_reqs.put(recv_req_id)
                    continue
                if expected_coords is not None and not self._pre_quorum_matches(
                    recv_count_key, expected_coords, cancel=False
                ):
                    still_pending.add(pre_id)
                    continue
                self._clear_recv_quorum_state(recv_count_key)
                self._complete_d_recv_notif(recv_req_id)
            self.pre_recvs = still_pending

    def _get_new_notifs(self) -> set[str]:
        assert self.transfer_topo is not None
        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            self._ensure_req_indices()
            recovery.deliver_terminals()
        if not hasattr(self, "_recv_notif_bitsets"):
            self._recv_notif_bitsets = defaultdict(set)
        if not hasattr(self, "_recv_cancel_bitsets"):
            self._recv_cancel_bitsets = defaultdict(set)
        if not hasattr(self, "_recv_cancel_anonymous_counts_by_req"):
            self._recv_cancel_anonymous_counts_by_req = defaultdict(int)
        notified_req_ids: set[str] = set()
        errored_in_batch: set[str] = set()

        while True:
            try:
                notif = self._pending_completion_notifs.get_nowait()
            except queue.Empty:
                break

            msg = notif.decode("utf-8")
            if msg.startswith("HB:"):
                self._handle_heartbeat(msg[3:])
                continue

            parsed = parse_push_notif(msg)
            req_id = parsed.req_id
            if req_id.startswith(_CHUNK_PROGRESS_PREFIX):
                continue

            kv_role = self.kv_transfer_config.kv_role
            if kv_role == "kv_consumer":
                is_d_recv = True
            elif kv_role == "kv_producer":
                is_d_recv = False
            elif kv_role == "kv_both":
                is_d_recv = (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                )
            else:
                raise RuntimeError(f"Unsupported KV transfer role: {kv_role}")

            if is_d_recv:
                if recovery is not None:
                    continue
                base_req_id = get_base_request_id(req_id)
                cancel_key = canonical_base_req_id(req_id)
                recv_count_key = f"recv:{cancel_key}"
                if parsed.status == "CANCEL":
                    recv_req_id = self._resolve_recving_req_id(req_id)
                    if cancel_key in errored_in_batch or (
                        recv_req_id is None and self._is_settled_recv_base(req_id)
                    ):
                        continue
                    try:
                        expected_coords, expected_notifications = (
                            self._expected_d_notifications(recv_req_id, parsed)
                        )
                    except ValueError as exc:
                        logger.error(
                            "Rejecting unsupported heterogeneous push CANCEL "
                            "topology for %s: %s",
                            req_id,
                            exc,
                        )
                        self._fail_d_recv_notif(req_id)
                        continue
                    if expected_notifications <= 0:
                        cancel_count = 1
                        expected_notifications = 1
                    elif parsed.src_pp is not None and parsed.src_tp is not None:
                        writer_coord = (parsed.src_pp, parsed.src_tp)
                        if (
                            expected_coords is not None
                            and writer_coord not in expected_coords
                        ):
                            self._push_obs_stats().duplicate_notifs_ignored += 1
                            logger.debug(
                                "Ignoring unexpected push CANCEL ack request=%s "
                                "coord=%s expected=%s",
                                req_id,
                                writer_coord,
                                expected_coords,
                            )
                            continue
                        cancel_seen = self._recv_cancel_bitsets[recv_count_key]
                        self._prune_early_coords(cancel_seen, expected_coords)
                        cancel_seen.add(writer_coord)
                        cancel_count = len(cancel_seen)
                    else:
                        self._recv_cancel_anonymous_counts_by_req[recv_count_key] += 1
                        cancel_count = self._recv_cancel_anonymous_counts_by_req[
                            recv_count_key
                        ]
                    if cancel_count < expected_notifications:
                        continue
                    if recv_req_id is None:
                        # Keep CANCEL quorum evidence until metadata resolves
                        # exact producer coordinates in _link_pre_recvs.
                        self._fail_d_recv_notif(req_id)
                        continue
                    errored_in_batch.add(cancel_key)
                    self._clear_recv_quorum_state(recv_count_key)
                    failed_pre = getattr(self, "_failed_pre_recvs", None)
                    if isinstance(failed_pre, set):
                        self._failed_pre_recvs = {
                            pre_id
                            for pre_id in failed_pre
                            if canonical_base_req_id(pre_id)
                            != canonical_base_req_id(req_id)
                        }
                    logger.info(
                        "Received quorum push CANCEL ack (%d/%d) for aborted "
                        "request %s; releasing KV immediately.",
                        cancel_count,
                        expected_notifications,
                        req_id,
                    )
                    self._fail_d_recv_notif(req_id)
                    continue

                # P0-4 Fast circuit breaker on :ERR from any producer writer!
                if parsed.status != "OK":
                    recv_req_id = self._resolve_recving_req_id(req_id)
                    if cancel_key in errored_in_batch or (
                        recv_req_id is None and self._is_settled_recv_base(req_id)
                    ):
                        continue
                    errored_in_batch.add(cancel_key)
                    aborted_recv = getattr(self, "_aborted_recv_reqs", None)
                    is_aborted_recv = isinstance(aborted_recv, set) and (
                        req_id in aborted_recv
                        or (recv_req_id is not None and recv_req_id in aborted_recv)
                        or base_req_id in aborted_recv
                        or cancel_key in aborted_recv
                    )
                    if is_aborted_recv:
                        logger.info(
                            "Received fast push ERR notification for aborted "
                            "request %s from producer (pp=%s, tp=%s); releasing "
                            "KV immediately.",
                            req_id,
                            parsed.src_pp,
                            parsed.src_tp,
                        )
                    else:
                        logger.error(
                            "Received fast push ERR notification for request %s "
                            "from producer (pp=%s, tp=%s); failing receive "
                            "immediately.",
                            req_id,
                            parsed.src_pp,
                            parsed.src_tp,
                        )
                    self._clear_recv_quorum_state(recv_count_key)
                    self._fail_d_recv_notif(req_id)
                    continue

                recv_req_id = self._resolve_recving_req_id(req_id)
                if cancel_key in errored_in_batch or (
                    recv_req_id is None and self._is_settled_recv_base(req_id)
                ):
                    continue
                try:
                    expected_coords, expected_notifications = (
                        self._expected_d_notifications(recv_req_id, parsed)
                    )
                except ValueError as exc:
                    logger.error(
                        "Rejecting unsupported heterogeneous push topology for %s: %s",
                        req_id,
                        exc,
                    )
                    self._clear_recv_quorum_state(recv_count_key)
                    self._fail_d_recv_notif(req_id)
                    continue
                if expected_notifications <= 0:
                    self._clear_recv_quorum_state(recv_count_key)
                    if recv_req_id is not None:
                        self._complete_d_recv_notif(recv_req_id)
                    else:
                        self.pre_recvs.add(req_id)
                    continue

                if parsed.src_pp is not None and parsed.src_tp is not None:
                    writer_coord = (parsed.src_pp, parsed.src_tp)
                    if (
                        expected_coords is not None
                        and writer_coord not in expected_coords
                    ):
                        self._push_obs_stats().duplicate_notifs_ignored += 1
                        logger.debug(
                            "Ignoring unexpected push recv notification request=%s "
                            "coord=%s expected=%s",
                            req_id,
                            writer_coord,
                            expected_coords,
                        )
                        continue
                    seen = self._recv_notif_bitsets[recv_count_key]
                    self._prune_early_coords(seen, expected_coords)
                    if writer_coord in seen:
                        self._push_obs_stats().duplicate_notifs_ignored += 1
                        continue
                    seen.add(writer_coord)
                    recv_count = len(seen)
                else:
                    self.consumer_notification_counts_by_req[recv_count_key] += 1
                    recv_count = self.consumer_notification_counts_by_req[
                        recv_count_key
                    ]

                if recv_count < expected_notifications:
                    continue
                if recv_count > expected_notifications:
                    logger.error(
                        "Ignoring excess heterogeneous push recv notification "
                        "request=%s received=%s expected=%s",
                        req_id,
                        recv_count,
                        expected_notifications,
                    )
                    continue
                if recv_req_id is not None:
                    self._clear_recv_quorum_state(recv_count_key)
                    self.pre_recvs.discard(req_id)
                    self.pre_recvs = {
                        pre_id
                        for pre_id in self.pre_recvs
                        if canonical_base_req_id(pre_id)
                        != canonical_base_req_id(req_id)
                    }
                    self._complete_d_recv_notif(recv_req_id)
                else:
                    # Keep quorum evidence until metadata resolves exact coords.
                    self.pre_recvs.add(req_id)
                continue

            n_consumers = parsed.tp_size
            tp_ratio = self.transfer_topo.tp_ratio(n_consumers)
            consumers_per_producer = -tp_ratio if n_consumers > self.world_size else 1
            expected_notifications = consumers_per_producer * parsed.pp_producers
            self.consumer_notification_counts_by_req[req_id] += 1
            if (
                self.consumer_notification_counts_by_req[req_id]
                == expected_notifications
            ):
                del self.consumer_notification_counts_by_req[req_id]
                self._request_source_retirement(req_id, expired=False)
        return notified_req_ids

    def _get_max_lease_duration(self) -> float:
        configured = getattr(self, "_max_lease_duration", None)
        if configured is not None:
            return float(configured)
        return self._get_push_recv_timeout() + float(
            getattr(self, "_kv_lease_duration_cfg", 30)
        )

    def _clear_lease_tracking(self, req_id: str) -> None:
        getattr(self, "_source_retirement_requested", set()).discard(req_id)
        hard_deadlines = getattr(self, "_lease_hard_deadlines", None)
        if isinstance(hard_deadlines, dict):
            hard_deadlines.pop(req_id, None)
        capped = getattr(self, "_lease_capped_reqs", None)
        if isinstance(capped, set):
            capped.discard(req_id)
        err_notified = getattr(self, "_lease_err_notified_reqs", None)
        if isinstance(err_notified, set):
            err_notified.discard(req_id)

    def _emit_lease_expired_err_on_writer(self, req_id: str) -> None:
        """Best-effort fast :ERR to D when P's absolute lease cap fires (writer thread)."""
        dst_eid: str | None = None
        rem_req_id: str | None = None
        rkeys: list[int] | None = None

        send_lock = getattr(self, "_sending_transfers_lock", None)
        targets = getattr(self, "_inflight_send_targets", None)
        if send_lock is not None and isinstance(targets, dict):
            with send_lock:
                target = targets.get(req_id)
            if target is not None:
                dst_eid, rem_req_id, rkeys = target

        if dst_eid is None:
            chunk_lock = getattr(self, "_chunk_lock", None)
            if chunk_lock is not None:
                with chunk_lock:
                    match = self._find_matching_registration(req_id)
                if match is not None:
                    reg = match[1]
                    dst_eid = reg.get("decode_engine_id")
                    rem_req_id = reg.get("request_id")

        if dst_eid is None:
            peer_targets = getattr(self, "_req_peer_targets", None)
            if isinstance(peer_targets, dict):
                pair = peer_targets.get(req_id)
                if pair is not None:
                    dst_eid, rem_req_id = pair

        if not dst_eid or not rem_req_id:
            return
        if not self._session_accepts_work(dst_eid):
            return
        remote_agents = getattr(self, "_remote_agents", {}).get(dst_eid)
        if not remote_agents:
            return
        target_rkeys = rkeys if rkeys else sorted(remote_agents)
        for rkey in target_rkeys:
            self._emit_registration_error(req_id, str(rem_req_id), str(dst_eid), rkey)

    def _aborted_tombstone_ttl(self) -> float:
        return max(self._get_push_recv_timeout(), 120.0)

    def _record_aborted_req_tombstone(
        self,
        req_id: str,
        *,
        notified: bool,
        use_cancel_quorum: bool = False,
        decode_engine_id: str | None = None,
    ) -> None:
        tombstones = getattr(self, "_aborted_req_tombstones", None)
        if not isinstance(tombstones, dict):
            tombstones = {}
            self._aborted_req_tombstones = tombstones
        now = time.perf_counter()
        prev = tombstones.get(req_id)
        already_notified = bool(prev[1]) if prev is not None else False
        prev_cancel = bool(prev[2]) if prev is not None and len(prev) >= 3 else False
        prev_eid = prev[3] if prev is not None and len(prev) >= 4 else None
        resolved_eid = (
            decode_engine_id
            or prev_eid
            or getattr(self, "_producer_peers", {}).get(req_id)
        )
        tombstones[req_id] = (
            now,
            notified or already_notified,
            use_cancel_quorum or prev_cancel,
            resolved_eid,
        )
        if len(tombstones) > 4096:
            cutoff = now - self._aborted_tombstone_ttl()
            tombstones = {k: v for k, v in tombstones.items() if v[0] > cutoff}
            if len(tombstones) > 4096:
                for stale_k in list(tombstones)[: len(tombstones) - 2048]:
                    tombstones.pop(stale_k, None)
            self._aborted_req_tombstones = tombstones

    def _is_aborted_req_tombstone(self, req_id: str) -> bool:
        tombstones = getattr(self, "_aborted_req_tombstones", None)
        if not isinstance(tombstones, dict):
            return False
        entry = tombstones.get(req_id)
        if entry is None:
            return False
        if time.perf_counter() - entry[0] > self._aborted_tombstone_ttl():
            tombstones.pop(req_id, None)
            return False
        return True

    def _consume_aborted_req_tombstone(
        self,
        req_id: str,
        *,
        exact: bool = False,
        decode_engine_id: str | None = None,
    ) -> tuple[bool, bool, bool]:
        """Return ``(hit, should_notify, use_cancel_quorum)`` for a late ``PUSH_REG``."""
        tombstones = getattr(self, "_aborted_req_tombstones", None)
        if not isinstance(tombstones, dict):
            return False, False, False
        now = time.perf_counter()
        ttl = self._aborted_tombstone_ttl()
        cancel_key = req_id
        if not exact and cancel_key not in tombstones:
            req_keys = set(request_id_match_keys(req_id))
            candidates: list[str] = []
            for key in list(tombstones):
                entry_k = tombstones.get(key)
                if entry_k is None:
                    continue
                if now - entry_k[0] > ttl:
                    tombstones.pop(key, None)
                    continue
                if not req_keys.intersection(request_id_match_keys(key)):
                    continue
                tomb_eid = entry_k[3] if len(entry_k) >= 4 else None
                if decode_engine_id and tomb_eid and tomb_eid != decode_engine_id:
                    continue
                candidates.append(key)
            if len(candidates) == 1:
                cancel_key = candidates[0]
        entry = tombstones.get(cancel_key)
        if entry is None:
            return False, False, False
        aborted_at = entry[0]
        already_notified = bool(entry[1])
        use_cancel_quorum = bool(entry[2]) if len(entry) >= 3 else False
        tomb_eid = entry[3] if len(entry) >= 4 else None
        if now - aborted_at > ttl:
            tombstones.pop(cancel_key, None)
            return False, False, False
        if already_notified:
            return True, False, use_cancel_quorum
        tombstones[cancel_key] = (aborted_at, True, use_cancel_quorum, tomb_eid)
        return True, True, use_cancel_quorum

    def _emit_abort_err_on_writer(
        self, req_id: str, reg: dict[str, Any] | None = None
    ) -> bool:
        """Emit fast ``:ERR`` to D when P aborts a request before any WRITE starts."""
        return self._emit_abort_or_cancel_on_writer(
            req_id, reg=reg, use_cancel_quorum=False
        )

    def _emit_cancel_ack_on_writer(
        self, req_id: str, reg: dict[str, Any] | None = None
    ) -> bool:
        """Emit quorum ``CANCEL`` ACK to D for a cancelled/chunk-aborted send."""
        return self._emit_abort_or_cancel_on_writer(
            req_id, reg=reg, use_cancel_quorum=True
        )

    def _emit_abort_or_cancel_on_writer(
        self,
        req_id: str,
        reg: dict[str, Any] | None = None,
        *,
        use_cancel_quorum: bool,
    ) -> bool:
        """Emit fast ``:ERR`` or quorum ``CANCEL`` to D on the writer thread.

        Returns ``True`` when a notification was sent (or a handshake was
        scheduled to deliver it), ``False`` when no D target is known yet.
        """
        dst_eid: str | None = None
        rem_req_id: str | None = None
        rkeys: list[int] | None = None

        if reg is None:
            reg = getattr(self, "_producer_regs", {}).get(req_id)
        if reg is None:
            chunk_lock = getattr(self, "_chunk_lock", None)
            if chunk_lock is not None:
                with chunk_lock:
                    match = self._find_matching_registration(req_id)
            else:
                match = self._find_matching_registration(req_id)
            if match is not None:
                reg = match[1]

        if reg is not None:
            if reg.get("notify_release_only") and not reg.get("cancel_active_recv"):
                return True
            dst_eid = reg.get("decode_engine_id")
            rem_req_id = reg.get("request_id")

        if not dst_eid or not rem_req_id:
            send_lock = getattr(self, "_sending_transfers_lock", None)
            targets = getattr(self, "_inflight_send_targets", None)
            if send_lock is not None and isinstance(targets, dict):
                with send_lock:
                    target = targets.get(req_id)
                if target is not None:
                    dst_eid, rem_req_id, rkeys = target

        if not dst_eid or not rem_req_id:
            peer_targets = getattr(self, "_req_peer_targets", None)
            if isinstance(peer_targets, dict):
                pair = peer_targets.get(req_id)
                if pair is not None:
                    dst_eid, rem_req_id = pair

        if not dst_eid or not rem_req_id:
            return False
        dst_eid_str = str(dst_eid)
        rem_req_id_str = str(rem_req_id)
        epoch = (
            reg.get("reg_epoch") if reg is not None else self._producer_epoch(req_id)
        )
        if not self._session_accepts_work(dst_eid_str):
            return True
        if (
            getattr(self, "_empty_producer_rank", False)
            and self._is_predictable_empty_producer()
        ):
            return True

        def notify(remote_agents):
            if use_cancel_quorum:
                route = (epoch,) if epoch is not None else ()
                self._send_cancel_ack_to_paired_ranks(
                    rem_req_id_str, dst_eid_str, *route
                )
            else:
                target_rkeys = rkeys if rkeys else sorted(remote_agents)
                for rkey in target_rkeys:
                    route = (epoch,) if epoch is not None else ()
                    self._emit_fast_err_notif(rem_req_id_str, dst_eid_str, rkey, *route)

        remote_agents = getattr(self, "_remote_agents", {}).get(dst_eid_str)
        if remote_agents:
            notify(remote_agents)
            return True

        if reg is not None:
            decode_host = reg.get("decode_host")
            decode_port = int(reg.get("decode_port") or 0)
            if decode_host and decode_port > 0:
                # Use full handshake (notif_agents_only=False) so _remote_agents
                # is never populated without transfer descriptors for future WRITEs.
                fut = self._ensure_handshake(
                    dst_eid_str,
                    str(decode_host),
                    decode_port,
                    int(reg.get("decode_tp_size", 1)),
                    int(reg.get("decode_pp_size", 1)),
                    reg.get("decode_pp_split", "") or "",
                )
                if fut is None:
                    notify(getattr(self, "_remote_agents", {}).get(dst_eid_str, {}))
                    return True

                inbox_attr = (
                    "_deferred_cancel_ack_inbox"
                    if use_cancel_quorum
                    else "_deferred_abort_err_inbox"
                )

                def _on_abort_hs_done(
                    f,
                    rid: str = rem_req_id_str,
                    eid: str = dst_eid_str,
                    q_attr: str = inbox_attr,
                ) -> None:
                    if f.cancelled() or f.exception() is not None:
                        return
                    deferred_q = getattr(self, q_attr, None)
                    if deferred_q is not None:
                        route = (epoch,) if epoch is not None else ()
                        deferred_q.put((rid, eid, *route))
                    wake_ev = getattr(self, "_push_writer_wake", None)
                    if wake_ev is not None:
                        wake_ev.set()

                fut.add_done_callback(_on_abort_hs_done)
                return True

        return False

    def _handle_aborted_send_on_writer(
        self, req_id: str, *, is_chunk_aborted: bool = False
    ) -> None:
        """Notify D and clean up P-side state for an aborted producer request."""
        self._ensure_req_indices()
        with self._chunk_lock:
            if req_id in self._stopped_producers:
                if not self._consume_store_recovery_fence_locked(
                    req_id, is_chunk_aborted=is_chunk_aborted
                ):
                    return
            else:
                match = self._find_matching_registration(req_id)
                if match is not None:
                    self._bind_producer_locked(req_id, match[1])
        with self._sending_transfers_lock:
            has_active_write = bool(self._sending_transfers.get(req_id))
        if has_active_write:
            # Never emit CANCEL/:ERR or free blocks while an RDMA WRITE handle is
            # still in PROC. Clear future chunk plans and let step 5 emit quorum
            # CANCEL ack and report finished_sending once all active handles drain.
            self._record_aborted_req_tombstone(
                req_id, notified=True, use_cancel_quorum=True
            )
            self._clear_aborted_chunk_pending_state(req_id)
            aborted_inflight = getattr(self, "_aborted_inflight_sends", None)
            if not isinstance(aborted_inflight, set):
                aborted_inflight = set()
                self._aborted_inflight_sends = aborted_inflight
            aborted_inflight.add(req_id)
            return

        if is_chunk_aborted:
            # Sibling PP/TP producer ranks may still hold in-flight chunk WRITEs;
            # use quorum CANCEL so D releases KV blocks only after all paired
            # producer ranks confirm zero active PROC handles.
            notified = self._emit_cancel_ack_on_writer(req_id)
            self._record_aborted_req_tombstone(
                req_id, notified=notified, use_cancel_quorum=True
            )
        else:
            notified = self._emit_abort_err_on_writer(req_id)
            self._record_aborted_req_tombstone(
                req_id, notified=notified, use_cancel_quorum=False
            )
        self._evict_finished_request(req_id)
        if is_chunk_aborted:
            self._writer_done_sending.put((req_id, False))

    def _is_cancelled_d_reg(self, key: RegistrationKey) -> bool:
        cancellations = getattr(self, "_cancelled_d_regs", {})
        record = cancellations.get(key)
        if record is None:
            return False
        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            recovery.expire_cancellations()
            return key in cancellations
        if not record.draining and (
            time.perf_counter() - record.received_at > self._aborted_tombstone_ttl()
        ):
            cancellations.pop(key, None)
            return False
        return True

    def _retain_d_cancellation(self, record):
        record.received_at = time.perf_counter()
        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            recovery.retain_cancellation(registration_key(record.registration))

    def _cancel_producer_locked(self, reg_data, *, exact_only=False):
        key = registration_key(reg_data)
        bound = self._producer_ids.get(key)
        if bound is not None:
            return bound, True

        _, rid, _ = key
        lookup = reg_data.get("producer_request_id") or rid
        with self._sending_transfers_lock:
            # The stored peer/request tuple is direct evidence for old sends
            # that started before they entered the chunk registration cache.
            inflight = {
                req
                for req, target in self._inflight_send_targets.items()
                if self._sending_transfers.get(req) and target[:2] == key[:2]
            }
            # An unbound epoch must not adopt an old handle from the same
            # decode route. A handle with no target cannot prove absence either.
            unknown = set()
            if key[2] is not None:
                unknown = inflight | {
                    req
                    for req, handles in self._sending_transfers.items()
                    if handles and req not in self._inflight_send_targets
                }
                inflight = set()
            known = set(self._chunk_open) | self._sending_transfers.keys()
        known.update(self._producer_peer_index.match_all(lookup))
        known.update(self._finished_blocks_index.match_all(lookup))
        known.update((lookup, rid))
        for candidate in (lookup, rid):
            if not (
                (
                    candidate not in self._stopped_producers
                    and (
                        candidate in self._reqs_to_send
                        or candidate in self._reqs_to_process
                    )
                )
                or candidate in self._producer_peers
                or candidate in self._push_finished_blocks
                or candidate in self._chunk_open
                or candidate in self._sending_transfers
            ):
                known.discard(candidate)
        matches = inflight | {
            req
            for req in known
            if (
                req in self._chunk_registrations
                and registration_key(self._chunk_registrations[req]) == key
            )
            or (not exact_only and self._registration_targets_producer(reg_data, req))
        }
        if unknown - matches:
            return None, True
        if len(matches) == 1:
            return matches.pop(), True
        alias_keys = set(request_id_match_keys(lookup))
        if exact_only:
            alias_keys.update(request_id_match_keys(rid))
        has_local_candidate = any(
            alias_keys.intersection(request_id_match_keys(req)) for req in known
        )
        return None, has_local_candidate

    def _finish_d_cancellation(self, record):
        record.draining = False
        record.drained = True
        self._retain_d_cancellation(record)
        self._emit_cancel_ack_on_writer(
            record.registration["request_id"], reg=record.registration
        )

    def _handle_d_cancel_active_recv_on_writer(
        self, rid: str, reg_data: dict[str, Any], *, receipt=None
    ) -> None:
        """Fence the exact decode registration and ACK only after its producer drains."""
        self._ensure_req_indices()
        key = registration_key(reg_data)
        if self._is_cancelled_d_reg(key):
            self._push_obs_stats().skipped_redundant_push_regs += 1
            record = self._cancelled_d_regs[key]
            if key[2] is not None and (
                record.registration["reg_seq"] != reg_data["reg_seq"]
                or record.registration.get("producer_request_id")
                != reg_data.get("producer_request_id")
            ):
                return
            if record.drained:
                if getattr(record, "retry_generation", False):
                    self._finish_retry_drain_cancellation(record)
                elif key[2] is not None:
                    self._finish_d_cancellation(record)
                else:
                    self._retain_d_cancellation(record)
                return
            if record.draining:
                return
        else:
            if not hasattr(self, "_cancelled_d_regs"):
                self._cancelled_d_regs = {}
            now = time.perf_counter()
            record = DecodeCancellation(reg_data, now)

        retry_drain = bool(
            reg_data.get("write_retry_drain")
            and getattr(self, "_write_recovery_enabled", False)
        )
        # Expiry fences the old wire, but does not prove the WRITE drained.
        # A reused name alone cannot bind this CANCEL to a new producer.
        expired = receipt is not None and self._recovery.sequence_expired(
            receipt.engine, receipt.sequence
        )
        with self._chunk_lock:
            retired = key in self._retired_regs
            producer, possible_producer = self._cancel_producer_locked(
                reg_data, exact_only=expired or retired
            )
            lookup = reg_data.get("producer_request_id") or rid
            if not retry_drain:
                self._record_store_recovery_cancelled(lookup, producer)
            staged = self._pending_d_registrations.get(lookup)
            if (
                producer is None
                and staged is not None
                and registration_key(staged) == key
            ):
                record.fenced_pending = True
            # An exact previously staged registration that never acquired a
            # producer binding cannot have submitted a handle.
            fenced_unmatched = not possible_producer and record.fenced_pending
            self._drop_pending_registration_locked(reg_data)
            # An unbound receipt can be acknowledged only with no possible
            # producer or outstanding handle for this identity.
            cancel_only = (
                not possible_producer
                and staged is None
                and receipt is not None
                and receipt.cancelled
                and not receipt.accepted
                and receipt.lookup == lookup
            )
            proven = producer is not None or retired or fenced_unmatched or cancel_only
            if expired and not proven and not record.fenced_pending:
                return
            # Install the exact fence before replying, including for relays.
            self._cancelled_d_regs[key] = record
            if not proven:
                self._retain_d_cancellation(record)
                return
            if producer is not None and not retry_drain:
                self._stop_producer_locked(producer)
        if retry_drain:
            if producer is not None:
                self._wr_begin_retry_drain(producer, reg_data, record)
            else:
                self._finish_d_cancellation(record)
            return
        if producer is not None:
            self._clear_aborted_chunk_pending_state(producer)
            with self._sending_transfers_lock:
                has_inflight = bool(self._sending_transfers.get(producer))
            if has_inflight:
                if not hasattr(self, "_draining_d_cancels"):
                    self._draining_d_cancels = {}
                record.draining = True
                self._draining_d_cancels[producer] = record
                self._cancel_ack_inflight_sends.add(producer)
                return

            self._evict_finished_request(producer)
            self._writer_done_sending.put((producer, False))
        self._finish_d_cancellation(record)

    def _session_accepts_work(self, engine_id: str) -> bool:
        """Return False only if ``engine_id`` is explicitly DRAINING or STUCK."""
        sessions = getattr(self, "_remote_sessions", None)
        if not isinstance(sessions, dict):
            return True
        lock = getattr(self, "_session_lock", None)
        if lock is not None:
            with lock:
                session = sessions.get(engine_id)
                return True if session is None else not session.is_draining_or_stuck
        session = sessions.get(engine_id)
        return True if session is None else not session.is_draining_or_stuck

    def _source_lease_due(self, req_id, now):
        expires = self._reqs_to_send.get(req_id)
        return expires is not None and (
            now >= expires
            or now
            >= getattr(self, "_lease_hard_deadlines", {}).get(req_id, float("inf"))
            or req_id in getattr(self, "_lease_capped_reqs", ())
        )

    def _reap_expired_send_leases(self, done_sending: set[str]) -> None:
        # The main thread only nominates expirations. It cannot tell whether
        # the writer is between submitting a WRITE and collecting its handle.
        now = time.perf_counter()
        with self._send_done_pending_lock:
            pending_done = set(self._send_done_pending)
        for req_id in list(self._reqs_to_send):
            if req_id in done_sending:
                continue
            if req_id in pending_done and self._send_ready_to_report(req_id):
                continue
            if self._source_lease_due(req_id, now):
                self._request_source_retirement(req_id, expired=True)

    def _request_source_retirement(self, req_id, *, expired):
        if not self._writer_is_live():
            # Startup and synchronous connector use have no concurrent submitter.
            self._retire_source_on_writer(req_id, expired)
            return
        if not hasattr(self, "_source_retirement_requested"):
            self._source_retirement_requested = set()
        if req_id not in self._source_retirement_requested:
            self._source_retirement_requested.add(req_id)
            self._source_retire_inbox.put((req_id, expired))
            self._push_writer_wake.set()

    def _retire_source_on_writer(self, req_id, expired):
        still_live = req_id in self._reqs_to_send or req_id in self._reqs_to_process
        if not still_live or (
            expired and not self._source_lease_due(req_id, time.perf_counter())
        ):
            getattr(self, "_source_retirement_requested", set()).discard(req_id)
            return
        self._clear_aborted_chunk_pending_state(req_id)
        with self._sending_transfers_lock:
            active = bool(self._sending_transfers.get(req_id))
        if active:
            if not hasattr(self, "_source_draining"):
                self._source_draining = {}
            self._source_draining[req_id] = expired
            return
        getattr(self, "_source_draining", {}).pop(req_id, None)
        self._finish_source_retirement(req_id, expired)

    def _finish_source_retirement(self, req_id, expired):
        if expired:
            hard = getattr(self, "_lease_hard_deadlines", {}).get(req_id)
            if req_id in getattr(self, "_lease_capped_reqs", ()) or (
                hard is not None and time.perf_counter() >= hard
            ):
                self._emit_lease_expired_err_on_writer(req_id)
            count = self.consumer_notification_counts_by_req.pop(req_id, 0)
            self.expected_consumer_notifications_by_req.pop(req_id, None)
            self.xfer_stats.record_kv_expired_req()
            logger.warning(
                "Releasing expired KV blocks for request %s which were "
                "retrieved by %d remote worker(s) before lease expired.",
                req_id,
                count,
            )
        self._evict_finished_request(req_id)
        self._writer_done_sending.put((req_id, False))

    def _report_source_write(self, req_id, failed=False):
        if failed and self._wr_holds_request(req_id):
            self._wr_ensure()
            self._wr_suppressed_report.add(req_id)
            return
        suppressed = getattr(self, "_wr_suppressed_report", None)
        if isinstance(suppressed, set):
            suppressed.discard(req_id)
        if not failed and req_id in getattr(self, "_wr_active", ()):
            self._wr_ensure()
            self._wr_active.discard(req_id)
            self._wr_suppressed_report.discard(req_id)
        if not failed and self._wr_track_result(req_id, True):
            with self._wr_state_lock:
                info = self._wr_generation_info.get(req_id) or {}
                old_epoch = str(info.get("epoch") or "")
            drained = bool(
                old_epoch and self._wr_handle_drain_proven(req_id, old_epoch)
            )
            with self._chunk_lock:
                if drained:
                    self._wr_retire_producer_locked(req_id, old_epoch)
                self._stop_producer_locked(req_id)
            if drained:
                with self._wr_state_lock:
                    self._wr_retry_drained.add((req_id, old_epoch))
            return
        if not failed:
            with self._chunk_lock:
                self._stop_producer_locked(req_id)
        self._writer_done_sending.put((req_id, failed))

    def _send_ready_to_report(self, req_id: str) -> bool:
        """Whether a completed WRITE may be reported as ``finished_sending``.

        All gates must be open:

        1. the scheduler finalized the request and registered its send lease in
           ``_reqs_to_send`` (never ``_reqs_to_process``, which is populated on
           step 0 while the request is still ``RUNNING`` and would trip
           ``assert request.is_finished()`` in ``Scheduler._free_blocks``);
        2. the chunk state machine released the request, i.e. no chunk plan,
           registration or pending chunk still needs those producer blocks;
        3. no NIXL WRITE for this request is still in flight. ``_chunk_open`` is
           cleared as soon as the *last chunk is submitted*, not when it
           completes, so gate 2 alone would free blocks under a live WRITE.
        """
        if req_id not in self._reqs_to_send:
            return False
        if self._chunk_should_retain(req_id):
            return False
        with self._sending_transfers_lock:
            return not self._sending_transfers.get(req_id)

    def _handle_heartbeat(self, payload: str) -> None:
        """Extend leases, bounded by max absolute residence duration.

        Upstream renews every heartbeat without a ceiling. On the push path the
        decoder heartbeats for as long as it is waiting for KV, so a stuck
        decoder could pin producer blocks forever. Cap total residence time by
        ``push_max_lease_duration`` (default:
        ``push_registration_timeout + kv_lease_duration``) and clamp each
        extension to the hard deadline.
        """
        now = time.perf_counter()
        new_expiry = now + self._lease_extension
        hard_deadlines = getattr(self, "_lease_hard_deadlines", None)
        if not isinstance(hard_deadlines, dict):
            hard_deadlines = {}
            self._lease_hard_deadlines = hard_deadlines
        capped_reqs = getattr(self, "_lease_capped_reqs", None)
        if not isinstance(capped_reqs, set):
            capped_reqs = set()
            self._lease_capped_reqs = capped_reqs
        max_dur = self._get_max_lease_duration()

        for req_id in payload.split(","):
            if req_id not in self._reqs_to_send:
                continue
            hard_deadline = hard_deadlines.setdefault(req_id, now + max_dur)
            if now >= hard_deadline:
                if req_id not in capped_reqs:
                    logger.warning(
                        "Max absolute KV lease duration (%.1fs) reached for "
                        "request %s; letting its KV lease expire and notifying "
                        "consumer.",
                        max_dur,
                        req_id,
                    )
                    capped_reqs.add(req_id)
                    self._push_obs_stats().lease_renewal_capped += 1
                self._reqs_to_send[req_id] = now
                continue
            clamped_expiry = min(new_expiry, hard_deadline)
            old = self._reqs_to_send[req_id]
            self._reqs_to_send[req_id] = max(old, clamped_expiry)
            logger.debug(
                "Heartbeat extended lease for request %s by %ds "
                "(old_expiry=%.1f, new_expiry=%.1f, hard_deadline=%.1f)",
                req_id,
                self._lease_extension,
                old,
                clamped_expiry,
                hard_deadline,
            )

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Collect writer-reaped sends and D-side recv completions (vLLM 0.31.0)."""
        self._push_writer_wake.set()
        self._link_pre_recvs()

        self._last_lease_expired = set()
        results = self._base_push_transfer_results()
        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            for rid in results.finished_recving or ():
                recovery.finished(rid, rid in (results.failed_recving or ()))
        lease_expired: set[str] = getattr(self, "_last_lease_expired", set())
        done_sending = results.finished_sending
        now = time.perf_counter()

        done_pushing: set[str] = set()
        failed_pushing: set[str] = set()
        while True:
            try:
                item = self._writer_done_sending.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, tuple):
                rid, is_failed = item
            else:
                rid, is_failed = item, False
            done_pushing.add(rid)
            if is_failed:
                failed_pushing.add(rid)

        early_buffered = 0
        with self._sending_transfers_lock:
            self._send_failures.update(failed_pushing)
            buffered_now = done_pushing - self._send_failures
            self._send_failures.difference_update(done_pushing | done_sending)
            with self._send_done_pending_lock:
                # A failed WRITE is never reportable: its blocks are reclaimed
                # through the lease path, not through ``finished_sending``.
                for req_id in failed_pushing:
                    self._send_done_pending.pop(req_id, None)
                for req_id in buffered_now:
                    if req_id not in self._send_done_pending:
                        self._send_done_pending[req_id] = now
                        if req_id not in self._reqs_to_send:
                            early_buffered += 1
        if early_buffered:
            self._push_obs_stats().completed_early_buffered += early_buffered

        # Decide outside ``_sending_transfers_lock``: ``_chunk_should_retain``
        # acquires it again internally and the lock is not reentrant.
        successful: set[str] = set()
        with self._send_done_pending_lock:
            pending_snapshot = list(self._send_done_pending.items())
        if pending_snapshot:
            orphan_after = max(4.0 * self._kv_lease_duration_cfg, 60.0)
            reportable: list[str] = []
            orphaned: list[str] = []
            dropped: list[str] = []
            for req_id, buffered_at in pending_snapshot:
                if req_id in done_sending:
                    dropped.append(req_id)
                elif self._send_ready_to_report(req_id):
                    reportable.append(req_id)
                elif (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                    and now - buffered_at > orphan_after
                ):
                    # Neither running nor awaiting a lease: request left the
                    # engine without registering a send lease.
                    orphaned.append(req_id)
            with self._send_done_pending_lock:
                for req_id in (*dropped, *orphaned, *reportable):
                    self._send_done_pending.pop(req_id, None)
            for req_id in (*dropped, *orphaned):
                self._clear_lease_tracking(req_id)
            successful.update(reportable)

        for req_id in successful:
            self._reqs_to_send.pop(req_id, None)
            self._reqs_to_process.discard(req_id)
            self._clear_lease_tracking(req_id)
            self.consumer_notification_counts_by_req.pop(req_id, None)
            done_sending.add(req_id)

        retained = {
            req_id
            for req_id in done_sending
            if req_id not in lease_expired and self._chunk_should_retain(req_id)
        }
        if retained:
            done_sending -= retained
            # Still owned by the chunk state machine (e.g. bidirectional notif
            # arrived early): re-arm the lease and buffer the completion until
            # the last chunk completes.
            hard_deadlines = getattr(self, "_lease_hard_deadlines", None)
            if not isinstance(hard_deadlines, dict):
                hard_deadlines = {}
                self._lease_hard_deadlines = hard_deadlines
            max_dur = self._get_max_lease_duration()
            with self._send_done_pending_lock:
                for req_id in retained:
                    self._reqs_to_send.setdefault(
                        req_id, now + self._kv_lease_duration_cfg
                    )
                    hard_deadlines.setdefault(req_id, now + max_dur)
                    self._send_done_pending.setdefault(req_id, now)

        for req_id in done_sending:
            self._evict_finished_inbox.put(req_id)
        if done_sending:
            self._push_writer_wake.set()

        return results

    def get_finished(self) -> tuple[set[str], set[str]]:
        results = self.get_transfer_results()
        return results.finished_sending, results.finished_recving

    def _cleanup_remote_engine_aux_state(self, engine_id: str) -> None:
        with getattr(self, "_handshake_lock", None) or contextlib.nullcontext():
            push_by_addr = getattr(self, "_push_engine_by_address", None)
            if isinstance(push_by_addr, dict):
                for addr_key, eid in list(push_by_addr.items()):
                    if eid == engine_id:
                        del push_by_addr[addr_key]
        for attr in PEER_ROUTE_TABLES:
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict):
                mapping.pop(engine_id, None)

    def _record_inbound_notif_for_msg(
        self, notif: bytes, remote_agent_name: str
    ) -> None:
        if not remote_agent_name:
            return
        known = getattr(self, "_known_inbound_agents", None)
        if isinstance(known, set) and remote_agent_name in known:
            return
        with getattr(self, "_handshake_lock", None) or contextlib.nullcontext():
            history = getattr(self, "_agent_engine_history", None)
            hist_eid = (
                history.get(remote_agent_name) if isinstance(history, dict) else None
            )
        if hist_eid:
            self._record_inbound_notif_agent(hist_eid, remote_agent_name)
            return

        def _record_unmapped() -> None:
            with getattr(self, "_handshake_lock", None) or contextlib.nullcontext():
                unmapped = getattr(self, "_unmapped_inbound_agents", None)
                if not isinstance(unmapped, set):
                    unmapped = set()
                    self._unmapped_inbound_agents = unmapped
                if len(unmapped) < 4096:
                    unmapped.add(remote_agent_name)

        try:
            msg = notif.decode("utf-8")
        except Exception:
            _record_unmapped()
            return
        peer_targets = getattr(self, "_req_peer_targets", None)
        recving_by_req = getattr(self, "_recving_engine_by_req", None)

        def _resolve_engine_id(rid: str, *, prefer_peer: bool) -> str | None:
            keys = request_id_match_keys(rid)
            key_set = set(keys)

            def _from_peer() -> str | None:
                if isinstance(peer_targets, dict):
                    for key in keys:
                        target = peer_targets.get(key)
                        if target is not None:
                            return target[0]
                return None

            def _from_recv() -> str | None:
                if isinstance(recving_by_req, dict):
                    recv_lock = getattr(self, "_recv_state_lock", None)
                    with recv_lock or contextlib.nullcontext():
                        for key in keys:
                            eid = recving_by_req.get(key)
                            if eid:
                                return eid
                        snapshot = tuple(recving_by_req.items())
                    for cand_rid, eid in snapshot:
                        if eid and (set(request_id_match_keys(cand_rid)) & key_set):
                            return eid
                    return None
                recv_meta = getattr(self, "_recving_metadata", None)
                if not isinstance(recv_meta, dict):
                    return None
                for key in keys:
                    meta = recv_meta.get(key)
                    remote = getattr(meta, "remote", None) if meta is not None else None
                    if remote is not None and getattr(remote, "engine_id", None):
                        return remote.engine_id
                return None

            first, second = (
                (_from_peer, _from_recv) if prefer_peer else (_from_recv, _from_peer)
            )
            return first() or second()

        if msg.startswith("HB:"):
            for rid in msg[3:].split(","):
                if rid and (eid := _resolve_engine_id(rid, prefer_peer=True)):
                    self._record_inbound_notif_agent(eid, remote_agent_name)
                    return
            _record_unmapped()
            return
        try:
            req_id = parse_push_notif(msg).req_id
        except Exception:
            _record_unmapped()
            return
        if eid := _resolve_engine_id(req_id, prefer_peer=False):
            self._record_inbound_notif_agent(eid, remote_agent_name)
        else:
            _record_unmapped()

    def _cleanup_remote_engine(
        self, engine_id: str, *, log_eviction: bool = True
    ) -> None:
        pending_inv = getattr(self, "_pending_invalidated_eids", None)
        if isinstance(pending_inv, set):
            pending_inv.discard(engine_id)
        remote_agents = getattr(self, "_remote_agents", {})
        with getattr(self, "_handshake_lock", None) or contextlib.nullcontext():
            has_remote = isinstance(remote_agents, dict) and engine_id in remote_agents
            already_removed = (
                set(remote_agents.get(engine_id, {}).values()) if has_remote else set()
            )
            inbound = getattr(self, "_inbound_notif_agents", None)
            inbound_agents = (
                inbound.pop(engine_id, None) if isinstance(inbound, dict) else None
            ) or ()
            all_agents = already_removed | set(inbound_agents)
            if all_agents:
                known = getattr(self, "_known_inbound_agents", None)
                if isinstance(known, set):
                    known.difference_update(all_agents)
                history = getattr(self, "_agent_engine_history", None)
                if not isinstance(history, dict):
                    history = {}
                    self._agent_engine_history = history
                for name in all_agents:
                    history[name] = engine_id
                    if len(history) > 4096:
                        history.pop(next(iter(history)))

        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            logger.info(
                "PUSH_REG peer cleanup engine=%s generation=%s ttl=%s",
                engine_id,
                recovery._generation(engine_id),
                log_eviction,
            )
            recovery.peers.pop(engine_id, None)
            recovery.peer_writers.pop(engine_id, None)
            recovery.write_recovery_peers.pop(engine_id, None)
        self._cleanup_remote_engine_aux_state(engine_id)
        if has_remote:
            super()._cleanup_remote_engine(engine_id, log_eviction=log_eviction)

        for agent_name in inbound_agents:
            if agent_name in already_removed:
                continue
            try:
                self.nixl_wrapper.remove_remote_agent(agent_name)
            except Exception:
                logger.debug(
                    "Failed to remove inbound remote agent %s for engine %s",
                    agent_name,
                    engine_id,
                    exc_info=True,
                )

    def shutdown(self):
        # Serialize teardown against register_kv_caches() and off-writer
        # handshake installs so UCX cannot abort inside register_memory(),
        # add_remote_agent(), or ucp_ep_rkey_unpack() during teardown.
        self._nixl_shutting_down = True
        # Gracefully drain any active remote sessions on the writer thread
        # before tearing down NIXL resources.
        if self._writer_is_live():
            sessions = getattr(self, "_remote_sessions", {})
            session_lock = getattr(self, "_session_lock", None)
            with session_lock or contextlib.nullcontext():
                active_eids = [
                    eid
                    for eid, sess in sessions.items()
                    if sess.state != RemoteSessionState.CLOSED
                ]
            for eid in active_eids:
                self._enqueue_disconnect(eid, 0)
            drain_bound = min(
                float(getattr(self, "_producer_disconnect_drain_timeout", 300.0)),
                5.0,
            )
            send_lock = getattr(self, "_sending_transfers_lock", None)
            deadline = time.perf_counter() + drain_bound
            while time.perf_counter() < deadline:
                with send_lock or contextlib.nullcontext():
                    has_proc = bool(getattr(self, "_sending_transfers", None))
                if not has_proc and not self._has_draining_or_stuck_sessions():
                    break
                time.sleep(0.01)

        # Wait for any in-flight register_kv_caches() or _nixl_handshake()
        # enqueue/install to finish before stopping background threads. Because
        # _nixl_shutting_down is already True, no new registration, writer/ctrl
        # start, handshake install, or inbox enqueue can begin after this barrier.
        with self._get_nixl_lifecycle_lock():
            pass

        ctrl_stop = getattr(self, "_ctrl_listener_stop", None)
        if ctrl_stop is not None:
            ctrl_stop.set()
        ctrl_thread = getattr(self, "_ctrl_listener_thread", None)
        if ctrl_thread is not None and ctrl_thread.is_alive():
            ctrl_thread.join(timeout=3.0)
        self._ctrl_listener_thread = None

        self._stop_host_wire_on_shutdown()
        writer = getattr(self, "_push_writer_thread", None)
        writer_alive = False
        if writer is not None:
            self._push_writer_stop.set()
            self._push_writer_wake.set()
            writer.join(timeout=2)
            writer_alive = writer.is_alive()
            if not writer_alive:
                self._push_writer_thread = None
        shutdown_exc = RuntimeError("NIXL shutdown in progress.")
        hs_inbox = getattr(self, "_handshake_install_inbox", None)
        if hs_inbox is not None:
            while True:
                try:
                    hs_task = hs_inbox.get_nowait()
                except queue.Empty:
                    break
                self._resolve_handshake_install_future(
                    hs_task.done_future,
                    exc=shutdown_exc,
                )
        self._fail_pending_handshake_futures(shutdown_exc)
        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            recovery.shutdown()
        if writer_alive:
            executor = getattr(self, "_handshake_initiation_executor", None)
            if executor is not None:
                with contextlib.suppress(Exception):
                    executor.shutdown(wait=False)
            wr_executor = getattr(self, "_write_recovery_executor", None)
            if wr_executor is not None:
                self._write_recovery_executor = None
                with contextlib.suppress(Exception):
                    wr_executor.shutdown(wait=False, cancel_futures=True)
            # The NIXL agent may still be in use. Its handles and wake fd must
            # remain valid until the writer exits.
            raise RuntimeError("NIXL push writer did not stop before shutdown")
        try:
            send_lock = getattr(self, "_sending_transfers_lock", None)
            with send_lock or contextlib.nullcontext():
                lingering_proc = len(getattr(self, "_sending_transfers", ()))
            if lingering_proc:
                logger.error(
                    "Shutdown retains %d request(s) with PROC NIXL handles; "
                    "deferring dlist and registered memory release to process exit.",
                    lingering_proc,
                )
                executor = getattr(self, "_handshake_initiation_executor", None)
                if executor is not None:
                    with contextlib.suppress(Exception):
                        executor.shutdown(wait=False)
                return
            with self._get_nixl_lifecycle_lock():
                super().shutdown()
        finally:
            wr_executor = getattr(self, "_write_recovery_executor", None)
            if wr_executor is not None:
                self._write_recovery_executor = None
                with contextlib.suppress(Exception):
                    wr_executor.shutdown(wait=False, cancel_futures=True)
            wake = getattr(self, "_push_writer_wake", None)
            if isinstance(wake, PushWriterWake):
                wake.close()


class IluNixlPushConnectorWorker(
    IluNixlPushConnectorWorkerMixin, NixlPushConnectorWorker
):
    """Iluvatar heterogeneous Push PD worker (Single-Owner chunked-bulk)."""
