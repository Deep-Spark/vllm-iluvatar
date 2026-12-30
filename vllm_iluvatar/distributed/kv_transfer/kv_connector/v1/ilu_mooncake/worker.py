# SPDX-License-Identifier: Apache-2.0
"""Worker-side component for IluMooncakeStoreConnector on CoreX."""

from __future__ import annotations

import dataclasses
import os
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

import torch
import torch.distributed as dist
import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    resolve_dcp_kv_cache_spec,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    UniformTypeKVCacheSpecs,
    group_kernel_blocks,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_iluvatar.v1.core.kv_cache_utils import (
    KV_CACHE_EAGLE_GROUP_IDS_ATTR as STORE_EAGLE_GROUP_IDS_ATTR,
)
from vllm_iluvatar.v1.core.kv_cache_utils import (
    KV_CACHE_PP_BYTES_PER_TOKEN_ATTR as STORE_PP_BYTES_PER_TOKEN_ATTR,
)

from ..ilu_nixl_common.device_mapping import resolve_rank_mooncake_devices
from .config import (
    MOONCAKE_SLAB_SIZE_BYTES,
    ConnectorRolePolicy,
    IluMooncakeStoreConfig,
    get_requester_local_hostname,
    normalize_optional_str,
    parse_bool,
    parse_byte_size,
    resolve_pool_dram_bytes,
    resolve_pool_gds_bytes,
    setup_ilu_mooncake_store,
)
from .coordinator import ExternalCachedBlockPool, MooncakeStoreCoordinator
from .layout import (
    ChunkedTokenDatabase,
    GroupStoreLayout,
    KeyMetadata,
    LBHNCStoreLayout,
    LBNHCStoreLayout,
    LogicalStoreLayout,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    RankNamespace,
    StoreRegion,
    TPShardedStoreLayout,
    _coalesce_adjacent_regions,
    bind_logical_layouts,
    build_pool_key_string,
    compute_store_topology_namespace,
    plan_group_store_regions,
    prepare_logical_layouts,
    resolve_group_pp_owners,
    resolve_store_tp_size,
)
from .lookup_rpc import LookupKeyClient, LookupKeyServer
from .metrics import (
    GDS_OFFLOAD_RPC_FALLBACK,
    GDS_PEER_DIRECT_READ,
    GDS_PEER_DIRECT_READ_FALLBACK,
    MooncakeStoreConnectorStats,
)
from .mla_tp_load import (
    FAILED,
    FATAL,
    PENDING,
    READY,
    MLATPLoad,
    UnsafeKVLoadError,
    rebuild_mla_kv,
    region_byte_view,
    sync_load_state,
)
from .protocol import MooncakeLookupResult, TailKeyBoundary
from .transfer_threads import (
    DEFAULT_MAX_LOAD_BATCH_BYTES,
    DEFAULT_MAX_LOAD_BATCH_KEYS,
    DEFAULT_MAX_LOAD_RETRIES,
    DEFAULT_MOONCAKE_DISK_STAGING_BUFFER_BYTES,
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    KVTransferThread,
    UnsafeKVSaveError,
    batch_probe_no_lease,
)

logger = init_logger(__name__)

# Keep unsafe store handles alive until process exit so Python GC cannot run
# C++ teardown while background GPU DMA may still reference KV pages.
_RETAINED_UNSAFE_STORES: list[Any] = []


class _SyncedLogicalStorePlanningError(RuntimeError):
    """Raised symmetrically on every TP rank when logical planning fails."""


def _group_kv_specs(spec: KVCacheSpec) -> Sequence[KVCacheSpec]:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return tuple(spec.kv_cache_specs.values())
    return (spec,)


__all__ = [
    "IluMooncakeStoreWorker",
    "KVCacheStoreRecvingThread",
    "KVCacheStoreSendingThread",
    "KVTransferThread",
    "LookupKeyClient",
    "LookupKeyServer",
]


def _resolve_parallel_ranks(
    parallel_config: Any,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Return (dp_rank, tp_rank, tp_size, pp_rank, pp_size, pcp_rank, pcp_size, dcp_rank, dcp_size)."""
    dp_rank = int(getattr(parallel_config, "data_parallel_index", 0))
    rank = int(getattr(parallel_config, "rank", 0))
    tp_size_cfg = max(1, int(getattr(parallel_config, "tensor_parallel_size", 1)))
    pp_size = max(1, int(getattr(parallel_config, "pipeline_parallel_size", 1)))
    pcp_size_cfg = max(
        1, int(getattr(parallel_config, "prefill_context_parallel_size", 1))
    )
    dcp_size_cfg = max(
        1, int(getattr(parallel_config, "decode_context_parallel_size", 1))
    )

    try:
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
    except Exception:
        tp_size = tp_size_cfg
        tp_rank = rank % tp_size

    try:
        pcp_size = get_pcp_group().world_size
        pcp_rank = get_pcp_group().rank_in_group if pcp_size > 1 else 0
    except Exception:
        pcp_size = pcp_size_cfg
        pcp_rank = (rank // tp_size) % pcp_size

    try:
        pp_rank = get_pp_group().rank_in_group
    except AssertionError:
        # Process groups may be uninitialized. Match vLLM's PP x PCP x TP order.
        pp_rank = (rank // (pcp_size * tp_size)) % pp_size

    try:
        dcp_size = get_dcp_group().world_size
        dcp_rank = get_dcp_group().rank_in_group if dcp_size > 1 else 0
    except Exception:
        dcp_size = dcp_size_cfg
        dcp_rank = tp_rank % dcp_size if dcp_size > 1 else 0

    return (
        dp_rank,
        tp_rank,
        tp_size,
        pp_rank,
        pp_size,
        pcp_rank,
        pcp_size,
        dcp_rank,
        dcp_size,
    )


def _detect_current_cuda_device(parallel_config: Any) -> int | None:
    if not torch.cuda.is_available():
        return None
    try:
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            return int(torch.accelerator.current_device_index())
        return int(torch.cuda.current_device())
    except Exception:
        local_rank = int(getattr(parallel_config, "local_rank", 0))
        count = torch.cuda.device_count()
        return local_rank % count if count > 0 else None


def _load_mooncake_store_classes() -> tuple[Callable[[], Any], Callable[[], Any]]:
    try:
        from mooncake.store import (  # type: ignore[import-not-found]
            MooncakeDistributedStore,
            ReplicateConfig,
        )

        return MooncakeDistributedStore, ReplicateConfig
    except ImportError as exc:
        raise ImportError(
            "mooncake-transfer-engine-corex is not installed. Build and install "
            "the CoreX Mooncake wheel (COREX_BUILD=1 bash scripts/build_wheel.sh) "
            "to use IluMooncakeStoreConnector."
        ) from exc


class IluMooncakeStoreWorker:
    """Worker-side component managing CoreX GPU/Host KV registration and transfers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        *,
        store_factory: Callable[[], Any] | None = None,
        replicate_config_factory: Callable[[], Any] | None = None,
    ) -> None:
        assert vllm_config.kv_transfer_config is not None
        self.vllm_config = vllm_config
        self._kv_cache_config = kv_cache_config
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        self._extra_config = extra_config

        if store_factory is None or replicate_config_factory is None:
            default_store_cls, default_rep_cls = _load_mooncake_store_classes()
            store_factory = store_factory or default_store_cls
            replicate_config_factory = replicate_config_factory or default_rep_cls

        (
            self.dp_rank,
            self.tp_rank,
            self.tp_size,
            self.pp_rank,
            self.pp_size,
            self.pcp_rank,
            self.pcp_size,
            self.dcp_rank,
            self.dcp_size,
        ) = _resolve_parallel_ranks(parallel_config)
        self.rank = int(getattr(parallel_config, "rank", 0))
        self.world_size = max(1, int(getattr(parallel_config, "world_size", 1)))
        engine_id = vllm_config.kv_transfer_config.engine_id or "default"
        self._worker_id = f"{engine_id}:dp{self.dp_rank}:r{self.rank}"
        self.device_index = _detect_current_cuda_device(parallel_config)
        if self.device_index is not None:
            torch.cuda.set_device(self.device_index)

        policy = ConnectorRolePolicy.from_vllm_config(vllm_config)
        self.kv_role = policy.kv_role
        self.save_decode_cache = policy.save_decode_cache
        self.consumer_is_to_put = policy.consumer_is_to_put
        self.can_put = policy.can_put
        self.load_async = policy.load_async
        self._capacity_only = policy.capacity_only
        self._logical_store_id = policy.logical_store_id
        self._decode_writer = policy.decode_writer

        self.cache_config = vllm_config.cache_config
        self._is_hma_required = len(kv_cache_config.kv_cache_groups) > 1
        self.block_size, self.hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self.use_mla = bool(getattr(model_config, "use_mla", False))
        self.num_kv_head = (
            1 if self.use_mla else int(model_config.get_total_num_kv_heads())
        )

        self._store_group_ids = tuple(kv_cache_config.prefix_cacheable_group_ids)
        self._group_pp_owners = (
            resolve_group_pp_owners(vllm_config, kv_cache_config, self._store_group_ids)
            if not self._capacity_only
            else ()
        )
        active_pp_ranks = {
            stage for owners in self._group_pp_owners for stage in owners
        }
        pp_dram_weights = self._compute_pp_dram_weights(kv_cache_config)

        store_config = IluMooncakeStoreConfig.load(extra_config)
        self.store_config = store_config
        self._mem_pool: Any = None
        effective_global_seg = self._init_mooncake_store(
            vllm_config=vllm_config,
            extra_config=extra_config,
            store_config=store_config,
            active_pp_ranks=active_pp_ranks,
            pp_dram_weights=pp_dram_weights,
            store_factory=store_factory,
            replicate_config_factory=replicate_config_factory,
        )

        self.disk_offload_buffer_budget_bytes = (
            DEFAULT_MOONCAKE_DISK_STAGING_BUFFER_BYTES
            if store_config.enable_offload
            else None
        )

        kv_event_config = getattr(vllm_config, "kv_events_config", None)
        self.enable_kv_events = bool(
            kv_event_config and kv_event_config.enable_kv_cache_events
        )

        self.kv_send_thread: KVCacheStoreSendingThread | None = None
        self.kv_recv_threads: list[KVCacheStoreRecvingThread] = []
        self.num_recv_threads = max(
            1,
            int(
                extra_config.get(
                    "num_recv_threads",
                    getattr(envs, "VLLM_MOONCAKE_LOAD_RECV_THREADS", 1),
                )
            ),
        )
        self.max_load_batch_keys = max(
            0,
            int(extra_config.get("max_load_batch_keys", DEFAULT_MAX_LOAD_BATCH_KEYS)),
        )
        self.max_load_batch_bytes = max(
            0,
            parse_byte_size(
                extra_config.get("max_load_batch_bytes", DEFAULT_MAX_LOAD_BATCH_BYTES),
                field_name="max_load_batch_bytes",
            ),
        )
        self.max_load_retries = max(
            0,
            int(extra_config.get("max_load_retries", DEFAULT_MAX_LOAD_RETRIES)),
        )
        load_failure_policy = (
            getattr(vllm_config.kv_transfer_config, "kv_load_failure_policy", "fail")
            or "fail"
        )
        explicit_probe = extra_config.get("probe_without_lease")
        explicit_lookup_probe = extra_config.get("lookup_probe_without_lease")
        self.probe_without_lease = parse_bool(explicit_probe, default=True)
        default_lookup_probe = load_failure_policy == "recompute"
        if explicit_lookup_probe is not None:
            self.lookup_probe_without_lease = parse_bool(
                explicit_lookup_probe, default=default_lookup_probe
            )
        elif explicit_probe is not None:
            self.lookup_probe_without_lease = self.probe_without_lease
        else:
            self.lookup_probe_without_lease = default_lookup_probe
        if (
            self.lookup_probe_without_lease
            and load_failure_policy != "recompute"
            and policy.enable_lookup
            and self.rank == 0
        ):
            logger.warning(
                "Mooncake lookup_exists no-lease probe is enabled while "
                "kv_load_failure_policy=%r; concurrent eviction between lookup "
                "and BatchGet may fail requests with OBJECT_NOT_FOUND (-704) "
                "instead of recomputing.",
                load_failure_policy,
            )
        self.recv_request_queue: queue.Queue[Any] = queue.Queue()
        self._recv_load_fatal = threading.Event()
        self._load_tp = None
        self._tp_gds_reads = False
        self._ordinary_load_pending = False
        self._mla_group_views: list[tuple[torch.Tensor, ...]] = []
        self._mla_loads: deque[MLATPLoad] = deque()
        self._mla_load_fatal = False
        self.finished_store_req: set[str] = set()
        self._registered_buffer_addrs: list[int] = []
        self._has_device_regions = False
        self._kv_connector_stats_lock = threading.Lock()
        self.kv_connector_stats = MooncakeStoreConnectorStats()
        self.token_dbs: list[ChunkedTokenDatabase] = []
        self.lookup_server: LookupKeyServer | None = None

        if self._capacity_only:
            logger.info(
                "Mooncake store worker rank=%d running in capacity-only mode "
                "(segment=%d bytes)",
                self.rank,
                effective_global_seg,
            )
            return

        self._init_coordinator_and_databases(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            model_config=model_config,
            extra_config=extra_config,
        )

    def _compute_pp_dram_weights(
        self, kv_cache_config: KVCacheConfig
    ) -> dict[int, float]:
        """Compute deterministic KV bytes-per-token weight for each owning PP stage."""
        weights: dict[int, float] = {}
        if self._capacity_only or self.pp_size <= 1 or not self._group_pp_owners:
            return weights

        active_pp_ranks = {
            stage for owners in self._group_pp_owners for stage in owners
        }
        propagated = getattr(kv_cache_config, STORE_PP_BYTES_PER_TOKEN_ATTR, None)
        if (
            propagated is not None
            and len(propagated) == self.pp_size
            and all(
                0 <= stage < self.pp_size and float(propagated[stage]) > 0
                for stage in active_pp_ranks
            )
        ):
            return {stage: float(propagated[stage]) for stage in active_pp_ranks}

        # Fallback for configs constructed outside make_get_kv_cache_configs:
        # UniformTypeKVCacheSpecs is projected per worker, so local page_size_bytes
        # cannot produce cross-rank-consistent weights; fall back to uniform sizing.
        for gid in self._store_group_ids:
            if isinstance(
                kv_cache_config.kv_cache_groups[gid].kv_cache_spec,
                UniformTypeKVCacheSpecs,
            ):
                return {}

        for gid, owners in zip(
            self._store_group_ids, self._group_pp_owners, strict=True
        ):
            group = kv_cache_config.kv_cache_groups[gid]
            spec = group.kv_cache_spec
            page_bytes = float(getattr(spec, "page_size_bytes", 0) or 0)
            block_size = float(max(1, getattr(spec, "block_size", 1) or 1))
            group_weight = page_bytes / block_size if page_bytes > 0 else 1.0
            for stage in owners:
                weights[stage] = weights.get(stage, 0.0) + group_weight
        return weights

    def _init_mooncake_store(
        self,
        *,
        vllm_config: VllmConfig,
        extra_config: Mapping[str, Any],
        store_config: IluMooncakeStoreConfig,
        active_pp_ranks: set[int],
        pp_dram_weights: Mapping[int, float],
        store_factory: Callable[[], Any],
        replicate_config_factory: Callable[[], Any],
    ) -> int:
        assert vllm_config.kv_transfer_config is not None
        contribute_memory = parse_bool(
            extra_config.get("contribute_memory", True), default=True
        )
        contribute_on_empty = parse_bool(
            extra_config.get("contribute_memory_on_empty_rank", False),
            default=False,
        )
        weighted_pp_alloc = parse_bool(
            extra_config.get("weighted_pp_segment_allocation", True),
            default=True,
        )
        rank_weight: float | None = None
        total_weight: float | None = None
        min_weight: float | None = None
        if not self._capacity_only and self.pp_size > 1 and active_pp_ranks:
            rank_owns_store_kv = self.pp_rank in active_pp_ranks or contribute_on_empty
            participating_ranks = (
                max(1, len(active_pp_ranks)) * self.tp_size * self.pcp_size
            )
            if (
                weighted_pp_alloc
                and not contribute_on_empty
                and pp_dram_weights
                and self.pp_rank in pp_dram_weights
            ):
                rank_weight = pp_dram_weights[self.pp_rank]
                total_weight = (
                    sum(pp_dram_weights.values()) * self.tp_size * self.pcp_size
                )
                min_weight = min(pp_dram_weights.values())
        else:
            rank_owns_store_kv = True
            participating_ranks = self.world_size

        pool_dram_bytes = resolve_pool_dram_bytes(extra_config)
        effective_global_seg = store_config.resolve_rank_segment_size(
            participating_ranks=participating_ranks,
            contribute_memory=contribute_memory and rank_owns_store_kv,
            pool_dram_bytes=pool_dram_bytes,
            rank_weight=rank_weight,
            total_weight=total_weight,
            min_weight=min_weight,
        )
        pool_gds_bytes = resolve_pool_gds_bytes(extra_config)
        effective_gds_arena = store_config.resolve_rank_gds_arena_bytes(
            participating_ranks=participating_ranks,
            contribute_memory=contribute_memory and rank_owns_store_kv,
            pool_gds_bytes=pool_gds_bytes,
            rank_weight=rank_weight,
            total_weight=total_weight,
            min_weight=min_weight,
        )
        self._gds_enabled = bool(store_config.enable_gds and effective_global_seg > 0)
        self._gds_arena_bytes = effective_gds_arena
        self._last_offload_read_counts: dict[str, int] = {}
        effective_local_buf = (
            store_config.local_buffer_size
            if (contribute_memory and rank_owns_store_kv)
            or store_config.mode == "standalone-store"
            or store_config.protocol == "tcp"
            else 0
        )

        rank_ssd_path: str | None = None
        if (
            store_config.enable_offload
            and effective_global_seg > 0
            and store_config.ssd_offload_path
        ):
            safe_engine = re.sub(
                r"[^A-Za-z0-9_.-]+",
                "_",
                vllm_config.kv_transfer_config.engine_id or "default",
            )
            rank_ssd_path = os.path.join(
                store_config.ssd_offload_path,
                f"{safe_engine}_dp{self.dp_rank}_r{self.rank}",
            )
            os.makedirs(rank_ssd_path, exist_ok=True)

        if store_config.protocol == "rdma":
            rank_device_name = resolve_rank_mooncake_devices(
                device_index=getattr(self, "device_index", None)
            )
            if rank_device_name is not None:
                if os.getenv("MC_MS_AUTO_DISC", "").strip() == "1":
                    logger.warning(
                        "MC_MS_AUTO_DISC=1 is set; Mooncake TransferEngine "
                        "auto-discovery will ignore per-rank RDMA device_name "
                        "%r resolved from VLLM_ILU_MOONCAKE_DEVICE_MAPPING.",
                        rank_device_name,
                    )
                if (
                    store_config.device_name
                    and store_config.device_name != rank_device_name
                ):
                    logger.info(
                        "Overriding Mooncake RDMA device_name %r -> %r "
                        "(from VLLM_ILU_MOONCAKE_DEVICE_MAPPING)",
                        store_config.device_name,
                        rank_device_name,
                    )
                store_config = dataclasses.replace(
                    store_config, device_name=rank_device_name
                )
                self.store_config = store_config

        self.store = store_factory()
        local_hostname = get_requester_local_hostname(get_ip(), extra_config)
        setup_ilu_mooncake_store(
            self.store,
            store_config,
            local_hostname,
            global_segment_size=effective_global_seg,
            local_buffer_size=effective_local_buf,
            rank_ssd_path=rank_ssd_path,
            rank_gds_arena_bytes=effective_gds_arena,
        )

        preferred_segment = (
            store_config.preferred_segment
            if isinstance(store_config.preferred_segment, str)
            else None
        )
        if (
            preferred_segment is None
            and store_config.protocol == "tcp"
            and effective_global_seg > 0
        ):
            get_hostname = getattr(self.store, "get_hostname", None)
            if callable(get_hostname):
                preferred_segment = normalize_optional_str(get_hostname())
        self.preferred_segment = preferred_segment
        self.store_replicate_config = replicate_config_factory()
        self.enable_group_semantics = parse_bool(
            extra_config.get("enable_group_semantics"),
            default=bool(self._logical_store_id),
        )
        self._supports_group_ids = hasattr(self.store_replicate_config, "group_ids")
        if self._logical_store_id and (
            not self.enable_group_semantics or not self._supports_group_ids
        ):
            raise ValueError(
                "logical Store requires Mooncake ReplicateConfig.group_ids"
            )
        host_only = (
            local_hostname[1 : local_hostname.index("]")]
            if local_hostname.startswith("[") and "]" in local_hostname
            else local_hostname.rsplit(":", 1)[0]
            if ":" in local_hostname and local_hostname.count(":") == 1
            else local_hostname
        )
        is_loopback_host = host_only in ("127.0.0.1", "localhost", "::1")
        if preferred_segment is not None:
            self.store_replicate_config.preferred_segment = preferred_segment
        elif (
            store_config.prefer_alloc_in_same_node
            and not is_loopback_host
            and hasattr(self.store_replicate_config, "prefer_alloc_in_same_node")
            and getattr(self.store_replicate_config, "replica_num", 1) == 1
            and getattr(self.store_replicate_config, "nof_replica_num", 0) == 0
        ):
            self.store_replicate_config.prefer_alloc_in_same_node = True

        used_weighted = (
            effective_global_seg > 0
            and pool_dram_bytes is not None
            and rank_weight is not None
            and total_weight is not None
            and min_weight is not None
            and (
                int(pool_dram_bytes * (min(min_weight, rank_weight) / total_weight))
                // MOONCAKE_SLAB_SIZE_BYTES
                * MOONCAKE_SLAB_SIZE_BYTES
            )
            >= MOONCAKE_SLAB_SIZE_BYTES
        )
        weight_str = f"{rank_weight:g}/{total_weight:g}" if used_weighted else "uniform"
        gds_summary = (
            f"enabled(arena={effective_gds_arena}B, "
            f"write_through={store_config.gds_write_through}, "
            f"strict_direct={store_config.gds_strict_direct}, "
            f"path={rank_ssd_path or store_config.ssd_offload_path!r})"
            if self._gds_enabled
            else "disabled"
        )
        logger.info(
            "Initialized IluMooncakeStoreWorker rank=%d/%d (pp=%d/%d, tp=%d/%d): "
            "mode=%s protocol=%s device=%r master=%s segment=%dB (weight=%s) "
            "local_buf=%dB prefer_same_node=%s gds=%s",
            self.rank,
            self.world_size,
            self.pp_rank,
            self.pp_size,
            self.tp_rank,
            self.tp_size,
            store_config.mode,
            store_config.protocol,
            store_config.device_name,
            store_config.master_server_address,
            effective_global_seg,
            weight_str,
            effective_local_buf,
            store_config.prefer_alloc_in_same_node,
            gds_summary,
        )
        return effective_global_seg

    def _init_coordinator_and_databases(
        self,
        *,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        model_config: Any,
        extra_config: Mapping[str, Any],
    ) -> None:
        global_eagle_ids = set(
            getattr(kv_cache_config, STORE_EAGLE_GROUP_IDS_ATTR, None) or ()
        )
        self._kv_cache_groups = [
            dataclasses.replace(
                kv_cache_config.kv_cache_groups[gid],
                kv_cache_spec=resolve_dcp_kv_cache_spec(
                    kv_cache_config.kv_cache_groups[gid].kv_cache_spec,
                    self.dcp_size,
                ),
                is_eagle_group=(
                    kv_cache_config.kv_cache_groups[gid].is_eagle_group
                    or gid in global_eagle_ids
                ),
            )
            for gid in self._store_group_ids
        ]
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        use_eagle_block_drop = bool(
            spec_cfg.use_eagle_block_drop()
            if spec_cfg is not None
            and callable(getattr(spec_cfg, "use_eagle_block_drop", None))
            else False
        )
        self.coord = MooncakeStoreCoordinator(
            self._kv_cache_groups,
            scheduler_block_size=self.block_size,
            hash_block_size=self.hash_block_size,
            use_eagle=use_eagle_block_drop,
            retention_interval=kv_cache_config.prefix_cache_retention_interval,
            dcp_world_size=self.dcp_size,
        )

        self.store_tp_size, extra_ns, store_layout_cls = self._select_store_layout(
            extra_config
        )
        store_namespace = (
            ""
            if self._logical_store_id
            else compute_store_topology_namespace(
                vllm_config,
                kv_cache_config,
                hash_block_size=self.hash_block_size,
                extra_namespace=extra_ns,
            )
        )
        model_name = (
            str(getattr(model_config, "model", "model")).rstrip("/").split("/")[-1]
        )
        metadata = KeyMetadata(
            model_name=model_name,
            tp_rank=self.tp_rank,
            pcp_rank=self.pcp_rank,
            dcp_rank=self.dcp_rank,
            pp_rank=self.pp_rank,
            cache_prefix=str(extra_config.get("cache_prefix", "")),
            store_namespace=store_namespace,
        )
        self._group_tp_replication_factors = (
            self._compute_group_tp_replication_factors()
        )
        self.token_dbs = self._build_token_databases(metadata, store_layout_cls)
        if not self._logical_store_id:
            self._init_lookup_key_prefixes()
            if self.rank == 0:
                self.lookup_server = LookupKeyServer(self, vllm_config)

    def _supports_tp_sharded_store_layout(
        self,
        layout_cls: type[TPShardedStoreLayout] | None,
        extra_config: Mapping[str, Any],
    ) -> bool:
        if (
            layout_cls is None
            or self.pcp_size != 1
            or self.dcp_size != 1
            or len(self._kv_cache_groups) != 1
        ):
            return False
        return type(
            self._kv_cache_groups[0].kv_cache_spec
        ) is FullAttentionSpec and not parse_bool(
            extra_config.get("enable_cross_layers_blocks", False), default=False
        )

    def _select_store_layout(
        self, extra_config: Mapping[str, Any]
    ) -> tuple[int | None, str, type[TPShardedStoreLayout] | None]:
        lcm_enabled = extra_config.get("enable_store_tp_lcm") is True
        if not lcm_enabled and extra_config.get("store_tp_size") is None:
            return None, "", None

        requested_tp = resolve_store_tp_size(extra_config)
        cache_layout = self.cache_config.get_resolved_kv_cache_layout()
        layout_cls: type[TPShardedStoreLayout] | None = {
            KVCacheLayout.LBHNC: LBHNCStoreLayout,
            KVCacheLayout.LBNHC: LBNHCStoreLayout,
        }.get(cache_layout)

        if (
            requested_tp is not None
            and requested_tp >= self.tp_size
            and requested_tp % self.tp_size == 0
            and self._supports_tp_sharded_store_layout(layout_cls, extra_config)
        ):
            assert layout_cls is not None
            if self.num_kv_head % requested_tp == 0:
                return (
                    requested_tp,
                    layout_cls.shared_namespace(requested_tp, self.pp_size),
                    layout_cls,
                )
            if self.num_kv_head == 1:
                return (
                    None,
                    f"@store_pp:{self.pp_size}@store_format:tp_shared_mqa",
                    None,
                )

        layout_name = getattr(cache_layout, "name", str(cache_layout))
        logger.warning(
            "TP-sharded Mooncake store layout unavailable for layout=%s; "
            "falling back to rank-local GroupStoreLayout.",
            layout_name,
        )
        return (
            None,
            f"@store_pp:{self.pp_size}@store_format:rank_local_tp{self.tp_size}_{layout_name}",
            None,
        )

    def _spec_tp_replication_factor(self, spec: KVCacheSpec) -> int:
        if self.dcp_size > 1:
            return 1
        inner_specs = _group_kv_specs(spec)
        if any(isinstance(inner, MambaSpec) for inner in inner_specs):
            return 1
        if all(
            isinstance(inner, (MLAAttentionSpec, SlidingWindowMLASpec))
            for inner in inner_specs
        ):
            return self.tp_size
        return max(1, self.tp_size // max(1, self.num_kv_head))

    def _compute_group_tp_replication_factors(self) -> tuple[int, ...]:
        return tuple(
            self._spec_tp_replication_factor(group.kv_cache_spec)
            for group in self._kv_cache_groups
        )

    def _build_token_databases(
        self,
        metadata: KeyMetadata,
        layout_cls: type[TPShardedStoreLayout] | None,
    ) -> list[ChunkedTokenDatabase]:
        token_dbs: list[ChunkedTokenDatabase] = []
        for g_idx, group in enumerate(self._kv_cache_groups):
            hbs = (
                self.hash_block_size
                if group.kv_cache_spec.prefix_cacheable
                else group.kv_cache_spec.block_size
            )
            group_tp_rank = self.tp_rank
            if layout_cls is None:
                group_tp_rank //= self._group_tp_replication_factors[g_idx]
            group_meta = dataclasses.replace(
                metadata,
                group_id=g_idx,
                tp_rank=group_tp_rank,
            )
            store_layout: TPShardedStoreLayout | GroupStoreLayout
            if layout_cls is not None:
                assert self.store_tp_size is not None
                store_layout = layout_cls(
                    group_meta,
                    group.kv_cache_spec.block_size,
                    hbs,
                    local_tp_size=self.tp_size,
                    store_tp_size=self.store_tp_size,
                    tp_rank=self.tp_rank,
                    num_kv_heads=self.num_kv_head,
                )
            else:
                store_layout = GroupStoreLayout(
                    group_meta, group.kv_cache_spec.block_size, hbs
                )
            token_dbs.append(
                ChunkedTokenDatabase(
                    group_meta,
                    group.kv_cache_spec.block_size,
                    hash_block_size=hbs,
                    store_layout=store_layout,
                )
            )
        return token_dbs

    def _init_lookup_key_prefixes(self) -> None:
        def rank_namespaces(
            factor: int, pp_owners: Sequence[int]
        ) -> tuple[RankNamespace, ...]:
            if not pp_owners:
                return ()
            if self.dcp_size > 1:
                return tuple(
                    (tp_r, pcp_r, tp_r % self.dcp_size, pp_r)
                    for pcp_r in range(self.pcp_size)
                    for tp_r in range(self.tp_size)
                    for pp_r in pp_owners
                )
            return tuple(
                (shard_r, pcp_r, 0, pp_r)
                for pcp_r in range(self.pcp_size)
                for shard_r in range(max(1, self.tp_size // factor))
                for pp_r in pp_owners
            )

        self._lookup_key_prefixes = tuple(
            db.store_layout.lookup_key_prefixes(
                rank_namespaces(
                    self._group_tp_replication_factors[g_idx],
                    self._group_pp_owners[g_idx],
                )
            )
            for g_idx, db in enumerate(self.token_dbs)
        )
        self._group_storing_workers = tuple(
            max(1, self.tp_size // self._group_tp_replication_factors[g_idx])
            * self.pcp_size
            * len(self._group_pp_owners[g_idx])
            for g_idx in range(len(self.token_dbs))
        )

    @property
    def group_tp_replication_factors(self) -> tuple[int, ...]:
        return self._group_tp_replication_factors

    @property
    def group_storing_workers(self) -> tuple[int, ...]:
        return self._group_storing_workers

    def get_mem_pool_context(self) -> AbstractContextManager | None:
        if self._mem_pool is None:
            return None
        return torch.cuda.use_mem_pool(self._mem_pool)

    def _can_gather_mla_tp_load(self) -> bool:
        return (
            getattr(self, "use_mla", False)
            and self.tp_size > 1
            and self.dcp_size == 1
            and getattr(self, "_gds_enabled", False)
            and getattr(self, "load_async", False)
            and bool(
                getattr(
                    getattr(self, "store_config", None),
                    "mla_tp_allgather_load",
                    False,
                )
            )
            and not getattr(self, "_logical_store_id", None)
            and not getattr(self, "_decode_writer", False)
            and bool(self.token_dbs)
            and all(
                isinstance(db.store_layout, GroupStoreLayout)
                and factor == self.tp_size
                and not getattr(group, "host_resident", False)
                and all(
                    isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec))
                    for spec in _group_kv_specs(group.kv_cache_spec)
                )
                for group, db, factor in zip(
                    self._kv_cache_groups,
                    self.token_dbs,
                    self._group_tp_replication_factors,
                    strict=True,
                )
            )
        )

    def _register_mla_tp_load(
        self,
        logical_regions: Sequence[Sequence[StoreRegion]],
        sharded_objects: Sequence[tuple[str, tuple[int, ...], torch.dtype]],
        group_participates: Sequence[bool],
        storages: Mapping[int, torch.UntypedStorage],
        num_blocks: int,
        registration_error: Exception | None,
    ) -> None:
        if (
            self.tp_size <= 1
            or not dist.is_initialized()
            or (tp := get_tp_group()).cpu_group is None
        ):
            if registration_error is not None:
                raise registration_error
            if self.tp_size <= 1:
                return
            if getattr(
                getattr(self, "store_config", None), "mla_tp_allgather_load", False
            ):
                logger.warning(
                    "Mooncake MLA TP AllGather disabled: TP CPU group unavailable"
                )
            return
        self._load_tp = tp

        # Compare the ordinary read protocol even on ranks that cannot gather.
        # Logical regions are captured before local physical coalescing.
        protocol = (
            self.store_config.tenant_id,
            self.load_async,
            self._is_hma_required,
            self.block_size,
            self.coord.hit_alignment,
            self._store_group_ids,
            self._group_pp_owners,
            self._group_tp_replication_factors,
            tuple(group_participates),
            tuple(
                (
                    tuple(group.layer_names),
                    group.kv_cache_spec,
                    db.hash_block_size,
                    type(db.store_layout).__name__,
                    dataclasses.replace(
                        db.store_layout.metadata, tp_rank=0, dcp_rank=0
                    ),
                    len(db.store_layout.local_shard_ids),
                )
                for group, db in zip(self._kv_cache_groups, self.token_dbs, strict=True)
            ),
            tuple(
                tuple((r.layer, r.plane, r.page_bytes) for r in regions)
                for regions in logical_regions
            ),
            tuple(sharded_objects),
        )
        per_group_regions = [
            db.store_layout.regions
            if isinstance(db.store_layout, GroupStoreLayout)
            else ()
            for db in self.token_dbs
        ]

        geometry = None
        views = []
        if (
            storages
            and all(
                bool(regions) == bool(group.layer_names)
                for group, regions in zip(
                    self._kv_cache_groups, per_group_regions, strict=True
                )
            )
            and all(
                storage.device.type == "cuda"
                and storage.device.index == self.device_index
                for storage in storages.values()
            )
        ):
            try:
                views = [
                    tuple(
                        region_byte_view(
                            region, storages[region.storage_addr], num_blocks
                        )
                        for region in regions
                    )
                    for regions in per_group_regions
                ]
            except (KeyError, ValueError, RuntimeError):
                logger.warning(
                    "Mooncake MLA TP load has invalid KV storage", exc_info=True
                )
            else:
                geometry = (
                    num_blocks,
                    tuple(
                        tuple(
                            (r.layer, r.plane, r.page_bytes, r.block_stride_bytes)
                            for r in regions
                        )
                        for regions in per_group_regions
                    ),
                )

        local = (
            protocol,
            self.store_config.mla_tp_allgather_load,
            geometry,
            self._gds_enabled,
            registration_error is not None,
        )
        peers = [None] * tp.world_size
        try:
            dist.all_gather_object(peers, local, group=tp.cpu_group)
        except Exception:
            self._latch_kv_load_fatal()
            raise
        failed_ranks = [rank for rank, peer in enumerate(peers) if peer[4]]
        if failed_ranks:
            raise RuntimeError(
                f"Mooncake TP KV cache registration failed on ranks {failed_ranks} "
                f"(pp={self.pp_rank})"
            ) from registration_error
        if any(peer[0] != protocol for peer in peers):
            raise RuntimeError(
                f"Mooncake TP ranks disagree on the KV load protocol or logical "
                f"store layout (pp={self.pp_rank})"
            )
        self._tp_gds_reads = any(peer[3] for peer in peers)
        if geometry is not None and all(
            enabled and geo == geometry for _, enabled, geo, _, _ in peers
        ):
            self._mla_group_views = views
        elif any(peer[1] for peer in peers):
            logger.warning(
                "Mooncake MLA TP AllGather disabled for pp=%d: "
                "falling back to ordinary reads with compatible store layout. "
                "Per-rank (opt-in, valid geometry, matches TP rank 0)=%s",
                self.pp_rank,
                [
                    (enabled, geo is not None, geo == peers[0][2])
                    for _, enabled, geo, _, _ in peers
                ],
            )

    def _resolve_tp_cpu_group(self) -> Any | None:
        if self.tp_size <= 1 or not dist.is_initialized():
            return None
        tp = get_tp_group()
        if getattr(tp, "cpu_group", None) is None:
            return None
        if int(getattr(tp, "world_size", 0)) != self.tp_size:
            return None
        return tp

    def _bind_kv_cache_regions(
        self,
        kv_caches: Mapping[str, Any],
        kv_cache_scales: Mapping[str, torch.Tensor] | None,
        num_blocks: int,
    ) -> tuple[
        Sequence[Sequence[StoreRegion]],
        Sequence[tuple[str, tuple[int, ...], torch.dtype]],
        Mapping[int, torch.UntypedStorage],
    ]:
        logical_regions: Sequence[Sequence[StoreRegion]] = [()] * len(self.token_dbs)
        sharded_objects: list[tuple[str, tuple[int, ...], torch.dtype]] = []
        storages = {} if self._can_gather_mla_tp_load() else None
        uses_tp_sharded = bool(
            self.token_dbs
            and isinstance(self.token_dbs[0].store_layout, TPShardedStoreLayout)
        )

        if uses_tp_sharded and kv_caches:
            store_layers = {
                name for group in self._kv_cache_groups for name in group.layer_names
            }
            cache_tensors = []
            for name, cache in kv_caches.items():
                if name in store_layers:
                    tensor = group_kernel_blocks(
                        cache if isinstance(cache, torch.Tensor) else cache[0],
                        num_blocks,
                    )
                    cache_tensors.append(tensor)
                    sharded_objects.append(
                        (name, tuple(tensor.shape[1:]), tensor.dtype)
                    )
            seen_addrs: set[int] = set()
            for cache in cache_tensors:
                storage = cache.untyped_storage()
                s_addr = int(storage.data_ptr())
                s_len = int(storage.nbytes())
                if s_addr in seen_addrs or s_len <= 0:
                    continue
                seen_addrs.add(s_addr)
                ret = self.store.register_buffer(s_addr, s_len)
                if ret != 0:
                    raise RuntimeError(
                        f"Mooncake register_buffer failed at {s_addr:#x} "
                        f"len={s_len}: ret={ret}"
                    )
                self._registered_buffer_addrs.append(s_addr)
                if cache.is_cuda:
                    self._has_device_regions = True
            for db in self.token_dbs:
                assert isinstance(db.store_layout, TPShardedStoreLayout)
                if cache_tensors:
                    db.store_layout.register_kv_caches(cache_tensors, num_blocks)
        elif kv_caches or self._logical_store_id:
            comp_cfg = getattr(self.vllm_config, "compilation_config", None)
            forward_context = (
                getattr(comp_cfg, "static_forward_context", None)
                if comp_cfg is not None
                else None
            )
            coalesce = parse_bool(
                self._extra_config.get("coalesce_regions", True), default=True
            )
            honor_skip = parse_bool(
                self._extra_config.get("honor_skip_layers", False), default=False
            )
            local_plan_error: Exception | None = None
            prepared_logical = None
            registrations: list[tuple[int, int]] = []
            try:
                logical_regions, registrations = plan_group_store_regions(
                    self._kv_cache_config,
                    self._store_group_ids,
                    kv_caches,
                    forward_context=forward_context,
                    kv_cache_scales=kv_cache_scales,
                    coalesce=False,
                    honor_skip_layers=honor_skip,
                    storage_by_addr=storages,
                )
                if self._logical_store_id:
                    prepared_logical = prepare_logical_layouts(
                        self.vllm_config,
                        self._kv_cache_groups,
                        logical_regions,
                    )
            except Exception as exc:
                if not self._logical_store_id:
                    raise
                local_plan_error = exc

            if self._logical_store_id:
                tp = self._resolve_tp_cpu_group()
                if tp is not None:
                    plan_ok: list[Any] = [None] * tp.world_size
                    try:
                        dist.all_gather_object(
                            plan_ok, local_plan_error is None, group=tp.cpu_group
                        )
                    except Exception as exc:
                        self._latch_kv_load_fatal()
                        raise UnsafeKVLoadError(
                            "Mooncake TP logical Store planning sync failed"
                        ) from exc
                    failed_ranks = [
                        rank for rank, ok in enumerate(plan_ok) if ok is not True
                    ]
                    if failed_ranks:
                        raise _SyncedLogicalStorePlanningError(
                            f"Mooncake TP logical Store planning failed on ranks "
                            f"{failed_ranks} (pp={self.pp_rank})"
                        ) from local_plan_error
                elif local_plan_error is not None:
                    raise local_plan_error

                bind_logical_layouts(
                    self.vllm_config,
                    self._kv_cache_groups,
                    self.token_dbs,
                    logical_regions,
                    self._logical_store_id,
                    prepared=prepared_logical,
                )
                self._init_lookup_key_prefixes()
                if self.rank == 0 and not self._decode_writer:
                    self.lookup_server = LookupKeyServer(self, self.vllm_config)
            skip_buffer_registration = (
                self._decode_writer
                and bool(self._logical_store_id)
                and not any(
                    getattr(db.store_layout, "put_shard_ids", ())
                    for db in self.token_dbs
                )
            )
            if not skip_buffer_registration:
                for s_addr, s_len in registrations:
                    if s_len <= 0:
                        continue
                    ret = self.store.register_buffer(s_addr, s_len)
                    if ret != 0:
                        raise RuntimeError(
                            f"Mooncake register_buffer failed at {s_addr:#x} "
                            f"len={s_len}: ret={ret}"
                        )
                    self._registered_buffer_addrs.append(s_addr)

            if not self._logical_store_id:
                for db, regions in zip(self.token_dbs, logical_regions, strict=True):
                    assert isinstance(db.store_layout, GroupStoreLayout)
                    db.store_layout.bind_regions(
                        _coalesce_adjacent_regions(regions) if coalesce else regions
                    )

            if not skip_buffer_registration:
                for value in kv_caches.values():
                    t = (
                        value
                        if isinstance(value, torch.Tensor)
                        else (
                            value[0]
                            if isinstance(value, (list, tuple)) and value
                            else None
                        )
                    )
                    if isinstance(t, torch.Tensor) and t.is_cuda:
                        self._has_device_regions = True
                        break

        return logical_regions, sharded_objects, storages or {}

    def register_kv_caches(
        self,
        kv_caches: Mapping[str, Any],
        kv_cache_scales: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        if self._capacity_only:
            return

        num_blocks = int(self._kv_cache_config.num_blocks)
        registration_error = None
        try:
            logical_regions, sharded_objects, storages = self._bind_kv_cache_regions(
                kv_caches, kv_cache_scales, num_blocks
            )
        except (_SyncedLogicalStorePlanningError, UnsafeKVLoadError):
            raise
        except Exception as exc:
            # A local planning or registration error must still join the TP
            # startup handshake so the healthy ranks can fail promptly.
            registration_error = exc
            logical_regions, sharded_objects, storages = (), (), {}

        group_participates = [
            group.kv_cache_spec.prefix_cacheable and db.store_layout.has_regions
            for group, db in zip(self._kv_cache_groups, self.token_dbs, strict=True)
        ]
        self._register_mla_tp_load(
            logical_regions,
            sharded_objects,
            group_participates,
            storages,
            num_blocks,
            registration_error,
        )
        total_regions = sum(
            len(db.store_layout.regions)
            if isinstance(db.store_layout, GroupStoreLayout)
            else int(db.store_layout.has_regions)
            for db in self.token_dbs
        )
        logger.info(
            "Registered Mooncake KV caches on rank=%d (pp=%d, tp=%d): "
            "groups=%d participating=%s regions=%d buffers=%d mla_tp_allgather=%s",
            self.rank,
            self.pp_rank,
            self.tp_rank,
            len(self.token_dbs),
            group_participates,
            total_regions,
            len(self._registered_buffer_addrs),
            bool(getattr(self, "_mla_group_views", ())),
        )

        # Always start send/recv threads even on zero-region PP stages so global
        # store_job_id fencing and async-load finished_recving aggregation complete.
        if self.can_put:
            ready_send = threading.Event()
            group_put_steps = [
                1
                if isinstance(
                    db.store_layout, (TPShardedStoreLayout, LogicalStoreLayout)
                )
                else factor
                for db, factor in zip(
                    self.token_dbs,
                    self._group_tp_replication_factors,
                    strict=True,
                )
            ]
            self.kv_send_thread = KVCacheStoreSendingThread(
                self.store,
                self.coord,
                self.token_dbs,
                self.block_size,
                self.tp_rank,
                group_put_steps,
                self.kv_role,
                ready_send,
                device_index=self.device_index,
                enable_kv_event=self.enable_kv_events,
                replicate_config=self.store_replicate_config,
                enable_group_semantics=self.enable_group_semantics,
                supports_group_ids=self._supports_group_ids,
                record_operation=self._record_kv_connector_operation,
                group_participates=group_participates,
                probe_without_lease=self.probe_without_lease,
                worker_id=self._worker_id,
            )
            self.kv_send_thread.trace_ranks = (
                self.dp_rank,
                self.pp_rank,
                self.tp_size,
                self.pp_size,
            )
            self.kv_send_thread.start()
            ready_send.wait()

        self.kv_recv_threads = []
        if self._decode_writer:
            return
        ready_recvs: list[threading.Event] = []
        for idx in range(self.num_recv_threads):
            ev = threading.Event()
            t = KVCacheStoreRecvingThread(
                self.store,
                self.coord,
                self.token_dbs,
                self.block_size,
                self.tp_rank,
                ev,
                device_index=self.device_index,
                prefer_alloc_in_same_node=self.store_config.prefer_alloc_in_same_node,
                disk_offload_buffer_budget_bytes=self.disk_offload_buffer_budget_bytes,
                record_operation=self._record_kv_connector_operation,
                request_queue=self.recv_request_queue,
                group_participates=group_participates,
                is_hma_required=self._is_hma_required,
                load_fatal=self._recv_load_fatal,
                max_load_batch_keys=self.max_load_batch_keys,
                max_load_batch_bytes=self.max_load_batch_bytes,
                max_load_retries=self.max_load_retries,
            )
            t.name = f"KVCacheStoreRecvingThread-{idx}"
            t.trace_ranks = (self.dp_rank, self.pp_rank, self.tp_size, self.pp_size)
            t.start()
            self.kv_recv_threads.append(t)
            ready_recvs.append(ev)
        for ev in ready_recvs:
            ev.wait()

    def check_load_health(self) -> None:
        # Runners bind metadata before forward even when they defer async loads
        # to post-forward. Only a model-thread latch can reject that step.
        if self._mla_load_fatal:
            raise UnsafeKVLoadError("Mooncake KV load has unrecoverable GPU work")
        self._check_save_health()

    def _check_save_health(self) -> None:
        check = getattr(self.kv_send_thread, "check_save_health", None)
        if callable(check):
            check()

    def _is_recv_load_fatal(self) -> bool:
        fatal = getattr(self, "_recv_load_fatal", None)
        return fatal is not None and fatal.is_set()

    def _is_save_unsafe(self) -> bool:
        send_thread = getattr(self, "kv_send_thread", None)
        check = getattr(send_thread, "check_save_health", None)
        if not callable(check):
            return False
        try:
            check()
        except UnsafeKVSaveError:
            return True
        return False

    def start_load_kv(self, metadata: MooncakeStoreConnectorMetadata) -> None:
        if self._capacity_only:
            return
        self.check_load_health()
        if not self._ordinary_load_pending and not self._mla_loads:
            self._check_kv_load_fatal()
        enqueued = 0
        before_read = None
        event_error = None
        for request in metadata.requests:
            load_spec = request.load_spec
            if load_spec is None or not load_spec.can_load:
                continue
            load_spec.token_len = load_spec.kvpool_cached_tokens
            if (
                enqueued == 0
                and not self.load_async
                and self._is_hma_required
                and self._has_device_regions
            ):
                # The runner can zero synchronous KV blocks on the model
                # stream. Drain those writes before the backend writes raw addresses.
                try:
                    torch.cuda.current_stream().synchronize()
                except Exception:
                    logger.exception("Failed to fence Mooncake synchronous HMA load")
                    self._recv_load_fatal.set()
                    enqueued += 1
                    break
            if (
                self.load_async
                and self._mla_group_views
                and load_spec.token_len > load_spec.vllm_cached_tokens
            ):
                if before_read is None and event_error is None:
                    # The backend writes raw addresses, so CUDA stream ordering
                    # alone cannot protect the destination from block zeroing.
                    try:
                        before_read = torch.cuda.Event()
                        before_read.record()
                    except Exception as exc:
                        logger.exception("Failed to fence Mooncake MLA TP load")
                        event_error = exc
                load = MLATPLoad(request, self.tp_size, before_read)
                self._mla_loads.append(load)
                if event_error is not None:
                    self._recv_load_fatal.set()
                    load.read.set_exception(event_error)
                else:
                    self.recv_request_queue.put(load)
            else:
                self.recv_request_queue.put(request)
                if self.load_async and self._tp_gds_reads:
                    self._ordinary_load_pending = True
            enqueued += 1
        if enqueued > 0 and not self.load_async:
            self.recv_request_queue.join()
            failed = set()
            if self._is_hma_required:
                for receiver in self.kv_recv_threads:
                    failed.update(receiver.get_and_clear_failed_requests())
            state = (
                FATAL if self._recv_load_fatal.is_set() else FAILED if failed else READY
            )
            state = self._confirm_load_state(
                state, sync_tp=self._is_hma_required or self._tp_gds_reads
            )
            if state == FAILED:
                # Synchronous requests are already RUNNING. The aggregator
                # releases failed_recving only with async finished_recving.
                raise RuntimeError(
                    "Mooncake synchronous HMA KV load failed before forward"
                )
        if self._ordinary_load_pending:
            # GDS fallback also writes raw addresses. Keep polling as a group
            # until every receiver completes or one reports an unsafe result.
            state = PENDING if self.recv_request_queue.unfinished_tasks else READY
            if self._recv_load_fatal.is_set():
                state = FATAL
            self._ordinary_load_pending = self._confirm_load_state(state) == PENDING
        if self._mla_loads:
            self._finish_mla_tp_loads()

    def _latch_kv_load_fatal(self) -> None:
        self._mla_load_fatal = True
        self._recv_load_fatal.set()

    def _check_kv_load_fatal(self) -> None:
        if self._recv_load_fatal.is_set():
            self._latch_kv_load_fatal()
            raise UnsafeKVLoadError("Mooncake KV load could not fence KV page access")

    def _confirm_load_state(self, state: int, *, sync_tp: bool = True) -> int:
        try:
            if sync_tp and self._load_tp is not None:
                state = sync_load_state(self._load_tp, state)
            if state == FATAL:
                raise UnsafeKVLoadError(
                    "Mooncake KV load could not fence KV page access"
                )
        except Exception:
            self._latch_kv_load_fatal()
            raise
        return state

    def _finish_mla_tp_loads(self) -> None:
        # Pending work is driven from scheduler metadata on the model thread,
        # including no-forward steps. Background receivers only publish I/O state.
        try:
            tp = get_tp_group()
            receiver = self.kv_recv_threads[0]
            while self._mla_loads:
                load = self._mla_loads[0]
                if self._recv_load_fatal.is_set():
                    state = FATAL
                elif not load.read.done():
                    state = PENDING
                elif load.read.exception() is not None:
                    state = FATAL
                else:
                    state = READY if load.read.result() else FAILED
                state = sync_load_state(tp, state)
                if state == FATAL:
                    raise UnsafeKVLoadError(
                        "Mooncake MLA TP load could not fence KV page access"
                    )
                if state == PENDING:
                    return
                ok = state == READY and rebuild_mla_kv(
                    tp, load.slots, self._mla_group_views
                )
                receiver.finish_mla_tp_load(load, ok)
                self._mla_loads.popleft()
        except Exception:
            # Includes CPU MIN failures before or after rebuilding any window.
            # Keep the request queued and let the executor stop the TP workers.
            self._latch_kv_load_fatal()
            raise

    def wait_for_save(self, metadata: MooncakeStoreConnectorMetadata) -> None:
        self._check_save_health()
        if self._capacity_only or not self.can_put or self._is_recv_load_fatal():
            return
        if metadata.preempted_req_ids and not getattr(
            metadata, "_preemptions_handled", False
        ):
            self.handle_preemptions(metadata)
        current_event = None
        if self._has_device_regions and torch.cuda.is_available():
            for request in metadata.requests:
                if request.can_save:
                    # Blocking (sleep) event avoids busy-polling the CUDA/CoreX
                    # driver lock from the background sender thread.
                    current_event = torch.cuda.Event(blocking=True)
                    current_event.record()
                    break
        for request in metadata.requests:
            if not request.can_save:
                continue
            request.current_event = current_event
            assert self.kv_send_thread is not None
            self.kv_send_thread.add_request(request)

    def get_finished(
        self,
        finished_req_ids: set[str],
        meta: MooncakeStoreConnectorMetadata | None,
    ) -> tuple[set[str], set[str]]:
        if self._capacity_only:
            return set(), set()
        self._check_save_health()
        # Idle/dummy polls bind no metadata. With async scheduling, a prior
        # no_forward's invalid_block_ids may still sit in batch_queue; draining
        # finished_recving here can promote a failed prefix before those errors
        # apply (single-KV-group TP). Hold recv completions until the next bind.
        if meta is None or self._is_recv_load_fatal():
            return set(), set()
        if self.can_put and self.kv_send_thread is not None:
            self._close_ended_store_requests(finished_req_ids, meta)

        done_sending: set[str] = set()
        done_recving: set[str] = set()
        for recv_thread in self.kv_recv_threads:
            done_recving |= recv_thread.get_and_clear_finished_requests()
        if not self.load_async:
            done_recving.clear()
        return done_sending, done_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        if self._is_recv_load_fatal():
            return set()
        block_ids: set[int] = set()
        for recv_thread in self.kv_recv_threads:
            block_ids |= recv_thread.get_and_clear_block_ids_with_load_errors()
        return block_ids

    def get_transfer_results(
        self,
        finished_req_ids: set[str],
        meta: MooncakeStoreConnectorMetadata | None,
    ) -> KVConnectorTransferResults:
        if self._capacity_only:
            return KVConnectorTransferResults(set(), set())
        self._check_save_health()
        # See get_finished: keep finished_recving / failed_recving with bind.
        if meta is None or self._is_recv_load_fatal():
            return KVConnectorTransferResults(set(), set())
        if self.can_put and self.kv_send_thread is not None:
            self._close_ended_store_requests(finished_req_ids, meta)

        done_sending: set[str] = set()
        done_recving: set[str] = set()
        failed_recving: set[str] = set()
        for recv_thread in self.kv_recv_threads:
            finished, failed = recv_thread.get_and_clear_finished_and_failed_requests()
            done_recving |= finished
            failed_recving |= failed
        if not self.load_async:
            done_recving.clear()
        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recving,
        )

    def _record_kv_connector_operation(
        self,
        operation: str,
        duration_seconds: float,
        num_keys: int,
        *,
        num_bytes: int = 0,
        status: str = "ok",
        num_failed_keys: int = 0,
    ) -> None:
        with self._kv_connector_stats_lock:
            self.kv_connector_stats.record_operation(
                operation=operation,
                duration_seconds=duration_seconds,
                num_keys=num_keys,
                num_bytes=num_bytes,
                status=status,
                num_failed_keys=num_failed_keys,
            )

    def get_kv_connector_stats(self) -> MooncakeStoreConnectorStats | None:
        with self._kv_connector_stats_lock:
            if getattr(self, "_gds_enabled", False):
                self._record_offload_read_call_counts()
            if self.kv_connector_stats.is_empty():
                return None
            stats = self.kv_connector_stats
            self.kv_connector_stats = MooncakeStoreConnectorStats()
            return stats

    def _read_monotonic_store_counter(self, getter: str, state_key: str) -> int:
        read_count = getattr(self.store, getter, None)
        if not callable(read_count):
            return 0
        try:
            count = int(read_count())
        except Exception:
            return 0
        delta = count - self._last_offload_read_counts.get(state_key, 0)
        if delta <= 0:
            return 0
        self._last_offload_read_counts[state_key] = count
        return delta

    def _record_offload_read_call_counts(self) -> None:
        for getter, operation in (
            ("get_offload_rpc_read_count", GDS_OFFLOAD_RPC_FALLBACK),
            ("get_offload_local_pinned_read_count", "gds_offload_local_pinned_restore"),
            (
                "get_offload_local_default_read_count",
                "gds_offload_local_default_restore",
            ),
        ):
            delta = self._read_monotonic_store_counter(getter, operation)
            if delta <= 0:
                continue
            if operation == GDS_OFFLOAD_RPC_FALLBACK:
                # Preserve the legacy log and Prometheus fields for this operation.
                self.kv_connector_stats.record_operation(operation, 0.0, delta)
            else:
                self.kv_connector_stats.record_call_count(operation, delta)
        self._record_gds_peer_direct_read_counts()

    def _record_gds_peer_direct_read_counts(self) -> None:
        batches = self._read_monotonic_store_counter(
            "get_peer_gds_direct_read_batches",
            f"{GDS_PEER_DIRECT_READ}.batches",
        )
        keys = self._read_monotonic_store_counter(
            "get_peer_gds_direct_read_keys",
            f"{GDS_PEER_DIRECT_READ}.keys",
        )
        nbytes = self._read_monotonic_store_counter(
            "get_peer_gds_direct_read_bytes",
            f"{GDS_PEER_DIRECT_READ}.bytes",
        )
        fallbacks = self._read_monotonic_store_counter(
            "get_peer_gds_direct_read_fallbacks",
            GDS_PEER_DIRECT_READ_FALLBACK,
        )
        if batches or keys or nbytes:
            self.kv_connector_stats.record_transfer_counters(
                GDS_PEER_DIRECT_READ,
                num_calls=batches,
                num_keys=keys,
                num_bytes=nbytes,
            )
        if fallbacks:
            self.kv_connector_stats.record_call_count(
                GDS_PEER_DIRECT_READ_FALLBACK, fallbacks
            )
        if batches or keys or nbytes or fallbacks:
            logger.debug(
                "Mooncake GDS peer direct read delta (rank=%d): "
                "batches=%d keys=%d bytes=%d fallbacks=%d",
                self.rank,
                batches,
                keys,
                nbytes,
                fallbacks,
            )

    def handle_preemptions(self, meta: MooncakeStoreConnectorMetadata) -> None:
        if self._capacity_only or not self.can_put or self.kv_send_thread is None:
            return
        for req_id in meta.preempted_req_ids:
            self.kv_send_thread.delete_finished_stored_request(req_id)
        meta._preemptions_handled = True

    def _close_ended_store_requests(
        self,
        finished_req_ids: set[str],
        meta: MooncakeStoreConnectorMetadata,
    ) -> None:
        assert self.kv_send_thread is not None
        if not getattr(meta, "_preemptions_handled", False):
            for req_id in meta.preempted_req_ids:
                self.kv_send_thread.delete_finished_stored_request(req_id)
        for req_id in finished_req_ids | self.finished_store_req:
            with self.kv_send_thread.done_task_lock:
                has_pending = bool(self.kv_send_thread.stored_requests.get(req_id))
            if has_pending:
                self.finished_store_req.add(req_id)
            else:
                self.finished_store_req.discard(req_id)
                self.kv_send_thread.delete_finished_stored_request(req_id)

    def build_connector_worker_meta(self) -> MooncakeStoreWorkerMetadata | None:
        if self.kv_send_thread is None:
            return None
        self.kv_send_thread.check_save_health()
        completed, completed_by = self.kv_send_thread.take_completed_reports()
        if not completed:
            return None
        return MooncakeStoreWorkerMetadata(
            completed_saves=completed, completed_by=completed_by
        )

    def lookup(
        self, num_tokens: int, block_hashes: Sequence[BlockHash]
    ) -> MooncakeLookupResult:
        if self._capacity_only or self._decode_writer or self.store is None:
            return MooncakeLookupResult(0)

        keyed_tokens = len(block_hashes) * self.hash_block_size
        token_len = self.coord.align_lookup_length(min(num_tokens, keyed_tokens))
        if not block_hashes or token_len <= 0:
            return MooncakeLookupResult(0)

        candidate_keys: list[str] = []
        candidate_meta: list[tuple[int, bytes, int]] = []
        fine_grained = self.coord.enable_partial_hash_hits
        lookup_masks = None if fine_grained else self.coord.lookup_mask(token_len)

        if (
            self._logical_store_id
            and lookup_masks
            and all(mask is None for mask in lookup_masks)
            and not self.coord.eagle_group_ids
            and self.coord.attention_groups
            and all(
                type(g.spec) is MLAAttentionSpec
                and g.manager_cls is FullAttentionManager
                for g in self.coord.attention_groups
            )
        ):
            result = self._lookup_logical_pages(num_tokens, token_len, block_hashes)
            if result is not None:
                return result

        for g_idx, db in enumerate(self.token_dbs):
            if not self._kv_cache_groups[g_idx].kv_cache_spec.prefix_cacheable:
                continue
            key_prefixes = self._lookup_key_prefixes[g_idx]
            if not key_prefixes:
                continue
            spec_block_size = db.block_size
            if fine_grained:
                max_units = min(len(block_hashes), token_len // self.hash_block_size)
                unit_ids: range | list[int] = range(max_units)
                group_hashes: Sequence[BlockHash] = block_hashes
            else:
                assert lookup_masks is not None
                lookup_mask = lookup_masks[g_idx]
                group_hashes = self.coord.block_hashes_for_spec(
                    block_hashes, self._kv_cache_groups[g_idx].kv_cache_spec
                )
                max_chunks = min(len(group_hashes), cdiv(token_len, spec_block_size))
                mask_limit = (
                    max_chunks
                    if lookup_mask is None
                    else min(max_chunks, len(lookup_mask))
                )
                unit_ids = [
                    cid
                    for cid in range(mask_limit)
                    if lookup_mask is None or lookup_mask[cid]
                ]
            for cid in unit_ids:
                h = group_hashes[cid]
                hash_hex = h.hex()
                for prefix in key_prefixes:
                    candidate_keys.append(build_pool_key_string(prefix, hash_hex))
                candidate_meta.append((g_idx, bytes(h), len(key_prefixes)))

        if not candidate_keys:
            return MooncakeLookupResult(0)

        # Several projected PP groups can read the same source layer. Probe a
        # key once and fan the result back out to all of its physical groups.
        probes = (
            list(dict.fromkeys(candidate_keys))
            if self._logical_store_id
            else candidate_keys
        )
        res = self._probe_lookup_keys(probes)
        if res is None:
            return MooncakeLookupResult(0)
        if self._logical_store_id:
            by_key = dict(zip(probes, res, strict=True))
            res = [by_key[key] for key in candidate_keys]
        present = [status == 1 for status in res]

        exists_set: set[tuple[int, bytes]] = set()
        pos = 0
        for g_idx, hash_bytes, count in candidate_meta:
            if all(present[pos : pos + count]):
                exists_set.add((g_idx, hash_bytes))
            pos += count

        cached_block_pool = ExternalCachedBlockPool(self.hash_block_size, exists_set)
        _, hit_length, shared_prefix_boundary = (
            self.coord.find_longest_cache_hit_with_junction(
                block_hashes,
                token_len,
                cached_block_pool,
            )
        )
        if hit_length >= num_tokens:
            usable = self.coord.align_lookup_length(num_tokens - 1)
            if usable <= 0:
                return MooncakeLookupResult(0)
            _, hit_length, shared_prefix_boundary = (
                self.coord.find_longest_cache_hit_with_junction(
                    block_hashes,
                    usable,
                    cached_block_pool,
                )
            )
        if shared_prefix_boundary >= num_tokens:
            shared_prefix_boundary = self.coord.align_lookup_length(num_tokens - 1)
        if shared_prefix_boundary <= hit_length:
            shared_prefix_boundary = 0
        return MooncakeLookupResult(
            hit_length,
            self._tail_key_boundaries(block_hashes, hit_length, cached_block_pool),
            shared_prefix_boundary=shared_prefix_boundary,
        )

    def _lookup_logical_pages(
        self, num_tokens: int, token_len: int, block_hashes: Sequence[BlockHash]
    ) -> MooncakeLookupResult | None:
        """Probe full MLA pages once per source, keeping every PP destination."""
        width = self.coord.lcm_block_size
        units = width // self.hash_block_size
        # Forwarders share a prefix with the source. Merge only identical
        # prefixes at the same page end within one aligned scheduler block.
        pages: list[dict[str, None]] = [{} for _ in range(units)]
        for db, prefixes, group in zip(
            self.token_dbs,
            self._lookup_key_prefixes,
            self._kv_cache_groups,
            strict=True,
        ):
            if (
                not prefixes
                or not isinstance(db.store_layout, LogicalStoreLayout)
                or not group.kv_cache_spec.prefix_cacheable
                or db.block_size != group.kv_cache_spec.block_size
            ):
                return None
            stride = db.block_size // self.hash_block_size
            for i in range(stride - 1, units, stride):
                for prefix in prefixes:
                    pages[i].setdefault(prefix, None)

        hashes = [
            block_hashes[i].hex() for i in range(token_len // self.hash_block_size)
        ]
        if len(set(hashes)) != len(hashes):
            return None
        limit = self.coord.align_lookup_length(num_tokens - 1)
        if limit <= 0:
            return MooncakeLookupResult(0)
        entries = [
            (hashes[i], prefix)
            for i in range(len(hashes))
            for prefix in pages[i % units]
        ]
        if not entries:
            return MooncakeLookupResult(0)
        keys_per_block = sum(map(len, pages))

        res = self._probe_lookup_keys(
            [build_pool_key_string(prefix, h) for h, prefix in entries]
        )
        if res is None:
            return MooncakeLookupResult(0)
        # No partial hits, masked groups or Eagle drop. Every page in each
        # consecutive block must exist, including all indexers and scales.
        missing = next((i for i, status in enumerate(res) if status != 1), len(res))
        hit = min(missing // keys_per_block * width, limit)
        logger.debug(
            "Mooncake logical prefix blocks=%d hit=%d",
            token_len // width,
            hit,
        )
        return MooncakeLookupResult(hit)

    def _probe_lookup_keys(self, probes: list[str]) -> list[int] | None:
        lookup_start = time.perf_counter()
        try:
            res = batch_probe_no_lease(
                self.store,
                probes,
                use_probe_without_lease=self.lookup_probe_without_lease,
            )
            if self._logical_store_id and len(res) != len(probes):
                raise ValueError("logical Store probe result count mismatch")
            self._record_kv_connector_operation(
                "lookup_exists",
                time.perf_counter() - lookup_start,
                len(probes),
            )
            return res
        except Exception as exc:
            self._record_kv_connector_operation(
                "lookup_exists",
                time.perf_counter() - lookup_start,
                len(probes),
                status="error",
                num_failed_keys=len(probes),
            )
            logger.error("Mooncake lookup probe failed: %s", exc)
            return None

    def _tail_key_boundaries(
        self,
        block_hashes: Sequence[BlockHash],
        hit_length: int,
        cached_block_pool: ExternalCachedBlockPool,
    ) -> tuple[TailKeyBoundary, ...]:
        if hit_length <= 0 or not self.coord.enable_partial_hash_hits:
            return ()
        boundaries: list[TailKeyBoundary] = []
        hit_hash_idx = hit_length // self.hash_block_size - 1
        for group_id, db in enumerate(self.token_dbs):
            if not self._kv_cache_groups[group_id].kv_cache_spec.prefix_cacheable:
                continue
            if not self._lookup_key_prefixes[group_id]:
                continue
            chunk_id = cdiv(hit_length, db.block_size) - 1
            boundary_tokens = hit_length
            contains_hit = cached_block_pool.contains(
                group_id, block_hashes[hit_hash_idx]
            )
            if not contains_hit:
                next_chunk_hash_idx = min(
                    (chunk_id + 1) * db.block_size // self.hash_block_size,
                    len(block_hashes),
                )
                for hash_idx in range(hit_hash_idx + 1, next_chunk_hash_idx):
                    if cached_block_pool.contains(group_id, block_hashes[hash_idx]):
                        boundary_tokens = (hash_idx + 1) * self.hash_block_size
                        break
                else:
                    raise AssertionError(
                        f"No tail key found for cache group {group_id} at "
                        f"hit_length={hit_length}"
                    )
            boundaries.append(TailKeyBoundary(group_id, boundary_tokens))
        return tuple(boundaries)

    def reset_store(self) -> bool:
        if self.store is None:
            return False
        try:
            if self.kv_send_thread is not None:
                self.kv_send_thread.request_queue.join()
            if self.kv_recv_threads:
                self.recv_request_queue.join()
            ret = self.store.remove_all(force=True)
            ok = ret is None or int(ret) >= 0
            if ok and self.kv_send_thread is not None:
                self.kv_send_thread.reset_tracking_state()
            return ok
        except Exception as exc:
            logger.error("Mooncake remove_all failed: %s", exc)
            return False

    def get_kv_events(self) -> list[BlockStored]:
        if self.enable_kv_events and self.kv_send_thread is not None:
            return self.kv_send_thread.get_kv_events()
        return []

    def close(self) -> None:
        alive_threads: list[str] = []
        lookup_server = getattr(self, "lookup_server", None)
        if lookup_server is not None:
            self.lookup_server = None
            lookup_server.close()
            if lookup_server.thread.is_alive():
                alive_threads.append(lookup_server.thread.name)

        store = getattr(self, "store", None)
        if store is None:
            return
        self.store = None

        deadline = time.monotonic() + 5.0
        if self.kv_send_thread is not None:
            while (
                self.kv_send_thread.request_queue.unfinished_tasks
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            self.kv_send_thread.enqueue_stop()
            self.kv_send_thread.join(timeout=2.0)
            if self.kv_send_thread.is_alive():
                alive_threads.append(self.kv_send_thread.name)

        if self.kv_recv_threads:
            while (
                self.recv_request_queue.unfinished_tasks and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            for recv_t in self.kv_recv_threads:
                recv_t.enqueue_stop()
            for recv_t in self.kv_recv_threads:
                recv_t.join(timeout=2.0)
                if recv_t.is_alive():
                    alive_threads.append(recv_t.name)

        if alive_threads:
            logger.warning(
                "Skipping Mooncake buffer unregistration and store.close() "
                "because background thread(s) did not stop in time: %s",
                alive_threads,
            )
            self._retained_unsafe_store = store
            _RETAINED_UNSAFE_STORES.append(store)
            return

        if self._is_recv_load_fatal() or self._is_save_unsafe():
            logger.error(
                "Keeping Mooncake registrations because KV page access is unsafe"
            )
            self._retained_unsafe_store = store
            _RETAINED_UNSAFE_STORES.append(store)
            return

        for addr in reversed(getattr(self, "_registered_buffer_addrs", [])):
            try:
                store.unregister_buffer(addr)
            except Exception as exc:
                logger.debug("Mooncake unregister_buffer(%#x) ignored: %s", addr, exc)
        self._registered_buffer_addrs.clear()

        try:
            store.close()
        except Exception as exc:
            logger.warning("Error closing MooncakeDistributedStore: %s", exc)
        self._mla_loads.clear()
        self._mla_group_views.clear()
