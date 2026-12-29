# SPDX-License-Identifier: Apache-2.0
"""CoreX-adapted Mooncake Store configuration and client setup."""

from __future__ import annotations

import inspect
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from vllm.logger import init_logger

logger = init_logger(__name__)

DEFAULT_METADATA_SERVER = "P2PHANDSHAKE"
DEFAULT_MASTER_SERVER_ADDRESS = "127.0.0.1:50051"
DEFAULT_PROTOCOL = "rdma"
DEFAULT_GLOBAL_SEGMENT_SIZE = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_LOCAL_BUFFER_SIZE = 0  # 0 B: Direct GPU/DRAM transfer via registered buffers
DEFAULT_TCP_LOCAL_BUFFER_SIZE = 64 * 1024 * 1024  # 64 MiB client staging for TCP + GPU
DEFAULT_OFFLOAD_LOCAL_BUFFER_SIZE = (
    512 * 1024 * 1024
)  # 512 MiB when disk offload enabled
DEFAULT_TENANT_ID = "default"
MOONCAKE_SLAB_SIZE_BYTES = 16 * 1024 * 1024  # 16 MiB (facebook::cachelib::Slab::kSize)
GDS_PAGE_SIZE_BYTES = 4096
GDS_READ_COALESCE_GAP_ENV = "MOONCAKE_GDS_READ_COALESCE_GAP_BYTES"
GDS_PEER_DIRECT_READ_ENV = "MOONCAKE_GDS_PEER_DIRECT_READ"
GDS_ARENA_STORAGE_BACKEND = "gds_arena_storage_backend"
GDS_MIN_EXPLICIT_ARENA_BYTES = 4 * 1024 * 1024  # 4 MiB
GDS_LARGE_ARENA_THRESHOLD_BYTES = 64 * 1024 * 1024  # 64 MiB
GDS_DEFAULT_STAGING_BYTES = 64 * 1024 * 1024  # 64 MiB
GDS_MAX_STAGING_BYTES = 1024 * 1024 * 1024  # 1 GiB
GDS_DEFAULT_READ_WORKERS = 2
GDS_DEFAULT_WRITE_WORKERS = 1
GDS_MAX_READ_WORKERS = 32
GDS_MAX_WRITE_WORKERS = 16

SUPPORTED_PROTOCOLS = frozenset({"rdma", "corex", "tcp", "cxl", "nvlink"})
SUPPORTED_GDS_FSYNC_POLICIES = frozenset({"", "batch", "periodic", "none"})
MooncakeMode = Literal["embedded", "standalone-store"]

_SIZE_PATTERN = re.compile(r"^\s*([\d.]+)\s*(tb|tib|gb|gib|mb|mib|kb|kib|b)?\s*$")
_UNIT_MULTIPLIERS: dict[str, int] = {
    "tb": 1024**4,
    "tib": 1024**4,
    "gb": 1024**3,
    "gib": 1024**3,
    "mb": 1024**2,
    "mib": 1024**2,
    "kb": 1024,
    "kib": 1024,
    "b": 1,
}


def parse_byte_size(value: Any, *, field_name: str = "size") -> int:
    """Parse byte counts from int or unit-suffixed strings (e.g. '16GB', '512MB', '0')."""
    if isinstance(value, bool):
        raise TypeError(f"Unsupported boolean value for {field_name}: {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{field_name} must be >= 0, got {value}")
        return value
    if not isinstance(value, str):
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Unsupported type for {field_name}: {type(value).__name__}"
            ) from exc
        if parsed < 0:
            raise ValueError(f"{field_name} must be >= 0, got {parsed}")
        return parsed

    cleaned = value.strip().lower()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty.")

    match = _SIZE_PATTERN.match(cleaned)
    if not match:
        raise ValueError(f"Invalid byte size format for {field_name}: {value!r}")

    number_str = match.group(1)
    unit = match.group(2) or "b"
    try:
        numeric_value = float(number_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric value {number_str!r} for {field_name}: {value!r}"
        ) from exc
    if numeric_value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value!r}")
    return int(numeric_value * _UNIT_MULTIPLIERS[unit])


def normalize_tenant_id(value: Any) -> str:
    if value is None:
        return DEFAULT_TENANT_ID
    if not isinstance(value, str):
        raise TypeError(
            f"tenant_id must be a string or null, got {type(value).__name__}: {value!r}"
        )
    cleaned = value.strip()
    return cleaned if cleaned else DEFAULT_TENANT_ID


def normalize_optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def parse_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off", ""):
            return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def get_requester_local_hostname(
    local_ip: str,
    extra_config: Mapping[str, Any] | None = None,
) -> str:
    """Resolve the local hostname/IP advertised to Mooncake TransferEngine."""
    if extra_config is not None:
        explicit = normalize_optional_str(extra_config.get("local_hostname"))
        if explicit is not None:
            return explicit
    for env_key in ("MOONCAKE_REQUESTER_LOCAL_HOSTNAME", "MOONCAKE_LOCAL_HOSTNAME"):
        override = normalize_optional_str(os.getenv(env_key))
        if override is not None:
            return override
    return local_ip


@dataclass(frozen=True)
class ConnectorRolePolicy:
    """Resolved role and read/write capability flags for IluMooncakeStoreConnector."""

    kv_role: str
    load_async: bool
    lookup_async: bool
    enable_lookup: bool
    consumer_is_to_put: bool
    save_decode_cache: bool
    can_put: bool
    capacity_only: bool
    logical_store_id: str | None = None

    @property
    def decode_writer(self) -> bool:
        return self.logical_store_id is not None and self.kv_role == "kv_consumer"

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: Any,
        *,
        decode_pp_split: str | None = None,
    ) -> ConnectorRolePolicy:
        assert vllm_config.kv_transfer_config is not None
        kv_role = vllm_config.kv_transfer_config.kv_role
        assert kv_role is not None
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        is_consumer = kv_role == "kv_consumer"
        default_lookup = (
            parse_bool(extra.get("consumer_is_to_load", False), default=False)
            if is_consumer
            else True
        )
        enable_lookup = parse_bool(
            extra.get("enable_lookup", default_lookup), default=default_lookup
        )
        consumer_is_to_put = parse_bool(
            extra.get("consumer_is_to_put", False), default=False
        )
        default_save_decode = not parse_bool(
            extra.get("offload_prompt_only", True), default=True
        )
        save_decode_cache = parse_bool(
            extra.get("save_decode_cache", default_save_decode),
            default=default_save_decode,
        )
        can_put = (
            parse_bool(extra.get("enable_store", True), default=True)
            if not is_consumer
            else (consumer_is_to_put or save_decode_cache)
        )
        load_async = parse_bool(extra.get("load_async", True), default=True)
        revision = extra.get("logical_store_id")
        if revision is not None:
            from ..logical_kv_capability import resolve_logical_kv_capability

            pc = vllm_config.parallel_config
            heterogeneous = extra.get("ilu_enable_heterogeneous_store", False)
            if not isinstance(heterogeneous, bool):
                raise ValueError("ilu_enable_heterogeneous_store must be a boolean")
            if not isinstance(revision, str) or not revision.strip():
                raise ValueError(
                    "logical_store_id must identify the shared model revision"
                )
            capability = resolve_logical_kv_capability(vllm_config)
            if (
                capability is None
                or not capability.supports_logical_store
                or pc.tensor_parallel_size < 1
                or pc.pipeline_parallel_size < 1
                or (pc.tensor_parallel_size != 1 and not heterogeneous)
                or pc.prefill_context_parallel_size != 1
                or pc.decode_context_parallel_size != 1
                or extra.get("store_tp_size") is not None
                or extra.get("enable_store_tp_lcm")
                or parse_bool(extra.get("honor_skip_layers"), default=False)
                or getattr(
                    vllm_config.kv_events_config, "enable_kv_cache_events", False
                )
            ):
                raise ValueError(
                    "logical Store requires a model-declared logical KV capability "
                    "with PCP1/DCP1, replicas, and no KV events; "
                    "TP>1 requires ilu_enable_heterogeneous_store"
                )
            if is_consumer and (
                (pc.pipeline_parallel_size != 1 and not heterogeneous)
                or enable_lookup
                or consumer_is_to_put
                or not save_decode_cache
                or parse_bool(extra.get("contribute_memory"), default=True)
            ):
                raise ValueError(
                    "logical D must be PP1 unless heterogeneous Store is enabled, "
                    "save decode only, with lookup and memory contribution disabled"
                )
            if is_consumer and pc.pipeline_parallel_size > 1:
                if (
                    capability.layout is None
                    or not getattr(capability.layout, "kv_source_layers", ())
                    or not capability.has_valid_compression_shape
                ):
                    raise ValueError("logical D PP needs a complete KV source layout")
                capability.validate_decode_pp_split(
                    vllm_config, pp_split=decode_pp_split
                )
            if enable_lookup and not load_async:
                # Only async allocation delays prefix caching and waits for the
                # HMA receive result before the first forward pass.
                logger.warning(
                    "Using load_async=True for logical Store reads to validate "
                    "all PP results before caching or using the prefix"
                )
                load_async = True
        return cls(
            kv_role=kv_role,
            logical_store_id=revision,
            load_async=load_async,
            lookup_async=parse_bool(extra.get("lookup_async", False), default=False),
            enable_lookup=enable_lookup,
            consumer_is_to_put=consumer_is_to_put,
            save_decode_cache=save_decode_cache,
            can_put=can_put,
            capacity_only=is_consumer and not enable_lookup and not can_put,
        )


@dataclass
class IluMooncakeStoreConfig:
    """Configuration for MooncakeDistributedStore on Iluvatar CoreX.

    Supports three layered configuration sources (highest precedence last):
      1. JSON file pointed to by ``MOONCAKE_CONFIG_PATH`` (or ``config_path``
         in ``kv_connector_extra_config``).
      2. Inline dictionary in ``kv_connector_extra_config["mooncake_config"]``
         or top-level Mooncake keys in ``kv_connector_extra_config``.
      3. ``MOONCAKE_*`` environment variables (``MOONCAKE_MASTER``,
         ``MOONCAKE_METADATA_SERVER``, ``MOONCAKE_PROTOCOL``,
         ``MOONCAKE_DEVICE_NAME``, ``MOONCAKE_GLOBAL_SEGMENT_SIZE``,
         ``MOONCAKE_LOCAL_BUFFER_SIZE``, ``MOONCAKE_PREFER_ALLOC_IN_SAME_NODE``).

    Offload/GDS options are also overridable via ``MOONCAKE_ENABLE_OFFLOAD``,
    ``MOONCAKE_SSD_OFFLOAD_PATH``, ``MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR``,
    ``MOONCAKE_GDS_ENABLE``, ``MOONCAKE_GDS_LIB``, ``MOONCAKE_GDS_ARENA_BYTES``,
    ``MOONCAKE_GDS_STAGING_BYTES``, ``MOONCAKE_GDS_STRICT_DIRECT``,
    ``MOONCAKE_GDS_REQUIRE_AVAILABLE``, ``MOONCAKE_GDS_WRITE_THROUGH``,
    ``MOONCAKE_GDS_READ_WORKERS``, ``MOONCAKE_GDS_WRITE_WORKERS``,
    ``MOONCAKE_GDS_FSYNC_POLICY``, ``MOONCAKE_GDS_BANDWIDTH_LIMIT_MIBPS``,
    ``MOONCAKE_GDS_READ_COALESCE_GAP_BYTES``, ``MOONCAKE_GDS_PEER_DIRECT_READ``,
    and ``MOONCAKE_MLA_TP_ALLGATHER_LOAD``.
    ``enable_gds=True`` requires ``enable_offload=True`` and an embedded rank
    segment; for host-only offload on the GDS arena backend set
    ``enable_offload=True``, ``enable_gds=False``, and
    ``offload_storage_backend_descriptor="gds_arena_storage_backend"`` (the
    connector then forces ``MOONCAKE_GDS_ENABLE=0`` and
    ``MOONCAKE_GDS_WRITE_THROUGH=0`` before ``store.setup()``).

    Additionally, when ``protocol == "rdma"``, each worker rank may override
    ``device_name`` via ``VLLM_ILU_MOONCAKE_DEVICE_MAPPING`` (keyed by
    process-local 0-based logical CUDA device index after
    ``CUDA_VISIBLE_DEVICES`` remapping). This override is explicit opt-in and
    does not fall back to ``VLLM_ILU_NIXL_DEVICE_MAPPING``; only enable it when
    all mapped HCAs can reach each other over the RDMA fabric (not
    rail-isolated subnets). Note that setting ``MC_MS_AUTO_DISC=1`` keeps
    Mooncake TransferEngine in auto-discovery mode and ignores manual
    ``device_name``.
    """

    metadata_server: str = DEFAULT_METADATA_SERVER
    master_server_address: str = DEFAULT_MASTER_SERVER_ADDRESS
    protocol: str = DEFAULT_PROTOCOL
    device_name: str = ""
    mode: MooncakeMode = "embedded"
    global_segment_size: int = DEFAULT_GLOBAL_SEGMENT_SIZE
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    prefer_alloc_in_same_node: bool = True
    preferred_segment: str | bool | None = None
    enable_offload: bool = False
    ssd_offload_path: str = ""
    offload_storage_backend_descriptor: str = ""
    tenant_id: str = DEFAULT_TENANT_ID
    enable_gds: bool = False
    gds_lib_path: str = ""
    gds_arena_bytes: int = 0
    gds_staging_bytes: int = 0
    gds_strict_direct: bool = True
    gds_require_available: bool = False
    gds_write_through: bool = False
    gds_read_workers: int = 0
    gds_write_workers: int = 0
    gds_fsync_policy: str = ""
    gds_bandwidth_limit_mibps: int = 0
    gds_read_coalesce_gap_bytes: int | None = None
    gds_peer_direct_read: bool | None = None
    mla_tp_allgather_load: bool = False

    def __post_init__(self) -> None:
        self.protocol = self.protocol.strip().lower()
        if not self.protocol:
            raise ValueError("Mooncake protocol cannot be empty.")
        if self.protocol not in SUPPORTED_PROTOCOLS:
            logger.warning(
                "Using non-standard Mooncake protocol %r; supported CoreX "
                "protocols are rdma, corex, tcp.",
                self.protocol,
            )
        elif self.protocol == "corex":
            logger.warning(
                "MooncakeDistributedStore pools Host DRAM segments across "
                "processes/nodes, while CoreX GPU-IPC ('corex') cannot address "
                "cross-process Host DRAM directly. Prefer protocol='rdma' "
                "(RoCE + itr_peer_mem_drv) or 'tcp' for 2P/xP DRAM offloading."
            )
        if self.mode not in ("embedded", "standalone-store"):
            raise ValueError(f"Unknown Mooncake mode: {self.mode!r}")
        if self.global_segment_size < 0:
            raise ValueError(
                f"global_segment_size must be >= 0, got {self.global_segment_size}"
            )
        if self.local_buffer_size < 0:
            raise ValueError(
                f"local_buffer_size must be >= 0, got {self.local_buffer_size}"
            )
        if self.mode == "embedded" and self.global_segment_size == 0:
            raise ValueError(
                "embedded mode requires global_segment_size > 0 "
                "(use mode='standalone-store' for zero-segment remote clients)"
            )
        if self.mode == "standalone-store" and self.global_segment_size != 0:
            raise ValueError("standalone-store mode requires global_segment_size == 0")
        if not self.master_server_address or not self.master_server_address.strip():
            raise ValueError("master_server_address must be non-empty.")
        if not self.metadata_server or not self.metadata_server.strip():
            raise ValueError("metadata_server must be non-empty.")
        if (
            self.enable_offload
            and self.ssd_offload_path
            and not os.path.isabs(self.ssd_offload_path)
        ):
            raise ValueError(
                f"ssd_offload_path must be an absolute path, got {self.ssd_offload_path!r}"
            )
        self.gds_lib_path = self.gds_lib_path.strip()
        self.offload_storage_backend_descriptor = (
            self.offload_storage_backend_descriptor.strip()
        )
        self.gds_fsync_policy = self.gds_fsync_policy.strip().lower()
        if self.gds_fsync_policy not in SUPPORTED_GDS_FSYNC_POLICIES:
            raise ValueError(
                f"gds_fsync_policy must be one of {sorted(SUPPORTED_GDS_FSYNC_POLICIES)}, "
                f"got {self.gds_fsync_policy!r}"
            )
        for field_name, val in (
            ("gds_arena_bytes", self.gds_arena_bytes),
            ("gds_staging_bytes", self.gds_staging_bytes),
            ("gds_read_workers", self.gds_read_workers),
            ("gds_write_workers", self.gds_write_workers),
            ("gds_bandwidth_limit_mibps", self.gds_bandwidth_limit_mibps),
        ):
            if val < 0:
                raise ValueError(f"{field_name} must be >= 0, got {val}")
        if self.gds_read_workers != 0 and not (
            1 <= self.gds_read_workers <= GDS_MAX_READ_WORKERS
        ):
            raise ValueError(
                f"gds_read_workers must be in [1, {GDS_MAX_READ_WORKERS}] "
                f"(or 0 for the Mooncake default), got {self.gds_read_workers}"
            )
        gap = self.gds_read_coalesce_gap_bytes
        if gap is not None and (
            type(gap) is not int or gap < 0 or gap % GDS_PAGE_SIZE_BYTES
        ):
            raise ValueError(
                f"gds_read_coalesce_gap_bytes must be a non-negative multiple "
                f"of {GDS_PAGE_SIZE_BYTES}, got {self.gds_read_coalesce_gap_bytes}"
            )
        if self.gds_peer_direct_read is not None and not isinstance(
            self.gds_peer_direct_read, bool
        ):
            raise ValueError(
                "gds_peer_direct_read must be a boolean or None, "
                f"got {self.gds_peer_direct_read!r}"
            )
        if self.gds_write_workers != 0 and not (
            1 <= self.gds_write_workers <= GDS_MAX_WRITE_WORKERS
        ):
            raise ValueError(
                f"gds_write_workers must be in [1, {GDS_MAX_WRITE_WORKERS}] "
                f"(or 0 for the Mooncake default), got {self.gds_write_workers}"
            )
        effective_read_workers = self.gds_read_workers or GDS_DEFAULT_READ_WORKERS
        effective_write_workers = self.gds_write_workers or GDS_DEFAULT_WRITE_WORKERS
        effective_staging_bytes = self.gds_staging_bytes or GDS_DEFAULT_STAGING_BYTES
        if self.gds_staging_bytes > 0:
            if self.gds_staging_bytes % GDS_PAGE_SIZE_BYTES != 0:
                raise ValueError(
                    f"gds_staging_bytes must be a multiple of {GDS_PAGE_SIZE_BYTES}, "
                    f"got {self.gds_staging_bytes}"
                )
            if self.gds_staging_bytes > GDS_MAX_STAGING_BYTES:
                raise ValueError(
                    f"gds_staging_bytes must be <= {GDS_MAX_STAGING_BYTES} bytes "
                    f"(1 GiB), got {self.gds_staging_bytes}"
                )
            worker_slots = effective_read_workers + effective_write_workers
            min_staging_bytes = worker_slots * GDS_PAGE_SIZE_BYTES
            if self.gds_staging_bytes < min_staging_bytes:
                raise ValueError(
                    f"gds_staging_bytes must be >= {min_staging_bytes} bytes "
                    f"for {worker_slots} GDS worker slots, "
                    f"got {self.gds_staging_bytes}"
                )
        if self.gds_arena_bytes > 0:
            if self.gds_arena_bytes % GDS_PAGE_SIZE_BYTES != 0:
                raise ValueError(
                    f"gds_arena_bytes must be a multiple of {GDS_PAGE_SIZE_BYTES}, "
                    f"got {self.gds_arena_bytes}"
                )
            if self.gds_arena_bytes < GDS_MIN_EXPLICIT_ARENA_BYTES:
                raise ValueError(
                    f"gds_arena_bytes must be >= {GDS_MIN_EXPLICIT_ARENA_BYTES} bytes "
                    f"(4 MiB), got {self.gds_arena_bytes}"
                )
            if (
                self.gds_arena_bytes >= GDS_LARGE_ARENA_THRESHOLD_BYTES
                and self.gds_arena_bytes < effective_staging_bytes
            ):
                raise ValueError(
                    f"gds_arena_bytes ({self.gds_arena_bytes}) must be >= effective "
                    f"gds_staging_bytes ({effective_staging_bytes}) when the arena "
                    "is >= 64 MiB"
                )
        if self.enable_gds and not self.enable_offload:
            raise ValueError("enable_gds=True requires enable_offload=True.")

    def resolve_rank_segment_size(
        self,
        *,
        participating_ranks: int,
        contribute_memory: bool,
        pool_dram_bytes: int | None = None,
        rank_weight: float | None = None,
        total_weight: float | None = None,
        min_weight: float | None = None,
    ) -> int:
        """Compute the DRAM segment bytes this worker rank mounts."""
        if not contribute_memory or self.mode == "standalone-store":
            return 0
        if pool_dram_bytes is not None:
            if pool_dram_bytes <= 0:
                raise ValueError(f"pool_dram_bytes must be > 0, got {pool_dram_bytes}")
            divisor = max(1, participating_ranks)
            uniform_per_rank = (
                (pool_dram_bytes // divisor)
                // MOONCAKE_SLAB_SIZE_BYTES
                * MOONCAKE_SLAB_SIZE_BYTES
            )
            if uniform_per_rank < MOONCAKE_SLAB_SIZE_BYTES:
                raise ValueError(
                    f"pool_dram_bytes ({pool_dram_bytes}) divided across "
                    f"{divisor} participating rank(s) is smaller than one "
                    f"Mooncake 16 MiB slab ({MOONCAKE_SLAB_SIZE_BYTES} bytes)."
                )
            if (
                rank_weight is not None
                and total_weight is not None
                and rank_weight > 0
                and total_weight > 0
            ):
                effective_min = (
                    rank_weight if min_weight is None else min(min_weight, rank_weight)
                )
                if effective_min > 0:
                    min_weighted = (
                        int(pool_dram_bytes * (effective_min / total_weight))
                        // MOONCAKE_SLAB_SIZE_BYTES
                        * MOONCAKE_SLAB_SIZE_BYTES
                    )
                    if min_weighted >= MOONCAKE_SLAB_SIZE_BYTES:
                        return (
                            int(pool_dram_bytes * (rank_weight / total_weight))
                            // MOONCAKE_SLAB_SIZE_BYTES
                            * MOONCAKE_SLAB_SIZE_BYTES
                        )
            return uniform_per_rank
        return self.global_segment_size

    def _uses_gds_arena_backend(self) -> bool:
        return self.enable_offload and (
            self.enable_gds
            or self.offload_storage_backend_descriptor == GDS_ARENA_STORAGE_BACKEND
        )

    def resolve_rank_gds_arena_bytes(
        self,
        *,
        participating_ranks: int,
        contribute_memory: bool,
        pool_gds_bytes: int | None = None,
        rank_weight: float | None = None,
        total_weight: float | None = None,
        min_weight: float | None = None,
    ) -> int:
        """Compute the 4 KiB-aligned GDS Arena bytes for this worker rank."""
        if not contribute_memory or not self._uses_gds_arena_backend():
            return 0
        if pool_gds_bytes is not None:
            if pool_gds_bytes <= 0:
                raise ValueError(f"pool_gds_bytes must be > 0, got {pool_gds_bytes}")
            divisor = max(1, participating_ranks)
            resolved: int | None = None
            if (
                rank_weight is not None
                and total_weight is not None
                and rank_weight > 0
                and total_weight > 0
            ):
                effective_min = (
                    rank_weight if min_weight is None else min(min_weight, rank_weight)
                )
                if effective_min > 0:
                    min_weighted = (
                        int(pool_gds_bytes * (effective_min / total_weight))
                        // GDS_PAGE_SIZE_BYTES
                        * GDS_PAGE_SIZE_BYTES
                    )
                    if min_weighted >= GDS_MIN_EXPLICIT_ARENA_BYTES:
                        resolved = (
                            int(pool_gds_bytes * (rank_weight / total_weight))
                            // GDS_PAGE_SIZE_BYTES
                            * GDS_PAGE_SIZE_BYTES
                        )
            if resolved is None:
                resolved = (
                    (pool_gds_bytes // divisor)
                    // GDS_PAGE_SIZE_BYTES
                    * GDS_PAGE_SIZE_BYTES
                )
            if resolved < GDS_MIN_EXPLICIT_ARENA_BYTES:
                raise ValueError(
                    f"pool_gds_bytes ({pool_gds_bytes}) resolves to {resolved} bytes "
                    f"for this rank across {divisor} participating rank(s), below the "
                    f"Mooncake GDS Arena minimum {GDS_MIN_EXPLICIT_ARENA_BYTES} bytes "
                    "(4 MiB)."
                )
            effective_staging = self.gds_staging_bytes or GDS_DEFAULT_STAGING_BYTES
            if (
                resolved >= GDS_LARGE_ARENA_THRESHOLD_BYTES
                and resolved < effective_staging
            ):
                raise ValueError(
                    f"pool_gds_bytes ({pool_gds_bytes}) resolves to {resolved} bytes "
                    f"for this rank across {divisor} participating rank(s), which is "
                    f">= {GDS_LARGE_ARENA_THRESHOLD_BYTES} bytes (64 MiB) but below "
                    f"effective gds_staging_bytes ({effective_staging} bytes)."
                )
            return resolved
        return self.gds_arena_bytes

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> IluMooncakeStoreConfig:
        mode_raw = str(raw.get("mode", "embedded")).strip()
        if mode_raw not in ("embedded", "standalone-store"):
            raise ValueError(f"Unknown Mooncake mode: {mode_raw!r}")
        mode: MooncakeMode = mode_raw  # type: ignore[assignment]

        enable_gds = parse_bool(raw.get("enable_gds", False), default=False)
        enable_offload = parse_bool(
            raw.get("enable_offload", raw.get("enable_ssd_offload", enable_gds)),
            default=enable_gds,
        )
        protocol_norm = str(raw.get("protocol") or DEFAULT_PROTOCOL).strip().lower()
        default_global = (
            0 if mode == "standalone-store" else DEFAULT_GLOBAL_SEGMENT_SIZE
        )
        if enable_offload:
            default_local = DEFAULT_OFFLOAD_LOCAL_BUFFER_SIZE
        elif protocol_norm == "tcp":
            default_local = DEFAULT_TCP_LOCAL_BUFFER_SIZE
        else:
            default_local = DEFAULT_LOCAL_BUFFER_SIZE

        global_seg = parse_byte_size(
            raw.get("global_segment_size", default_global),
            field_name="global_segment_size",
        )
        local_buf = parse_byte_size(
            raw.get("local_buffer_size", default_local),
            field_name="local_buffer_size",
        )

        pref_seg = raw.get("preferred_segment")
        if isinstance(pref_seg, str):
            pref_seg = normalize_optional_str(pref_seg)

        coalesce_gap = raw.get("gds_read_coalesce_gap_bytes")
        if coalesce_gap is not None and (
            type(coalesce_gap) not in (int, str) or "." in str(coalesce_gap)
        ):
            raise ValueError("gds_read_coalesce_gap_bytes must be an integer byte size")

        peer_direct_raw = raw.get("gds_peer_direct_read")
        if isinstance(peer_direct_raw, str) and not peer_direct_raw.strip():
            raise ValueError("gds_peer_direct_read cannot be an empty string")
        peer_direct_read = (
            None if peer_direct_raw is None else parse_bool(peer_direct_raw)
        )

        return cls(
            metadata_server=str(
                raw.get("metadata_server") or DEFAULT_METADATA_SERVER
            ).strip(),
            master_server_address=str(
                raw.get("master_server_address") or DEFAULT_MASTER_SERVER_ADDRESS
            ).strip(),
            protocol=str(raw.get("protocol") or DEFAULT_PROTOCOL).strip().lower(),
            device_name=str(
                raw.get("device_name", raw.get("rdma_devices", "")) or ""
            ).strip(),
            mode=mode,
            global_segment_size=global_seg,
            local_buffer_size=local_buf,
            prefer_alloc_in_same_node=parse_bool(
                raw.get("prefer_alloc_in_same_node", True), default=True
            ),
            preferred_segment=pref_seg,
            enable_offload=enable_offload,
            ssd_offload_path=str(raw.get("ssd_offload_path", "") or "").strip(),
            offload_storage_backend_descriptor=str(
                raw.get("offload_storage_backend_descriptor", "") or ""
            ).strip(),
            tenant_id=normalize_tenant_id(raw.get("tenant_id", DEFAULT_TENANT_ID)),
            enable_gds=enable_gds,
            gds_lib_path=str(raw.get("gds_lib_path", "") or "").strip(),
            gds_arena_bytes=parse_byte_size(
                raw.get("gds_arena_bytes", 0), field_name="gds_arena_bytes"
            ),
            gds_staging_bytes=parse_byte_size(
                raw.get("gds_staging_bytes", 0), field_name="gds_staging_bytes"
            ),
            gds_strict_direct=parse_bool(
                raw.get("gds_strict_direct", True), default=True
            ),
            gds_require_available=parse_bool(
                raw.get("gds_require_available", False), default=False
            ),
            gds_write_through=parse_bool(
                raw.get("gds_write_through", False), default=False
            ),
            gds_read_workers=int(raw.get("gds_read_workers", 0) or 0),
            gds_write_workers=int(raw.get("gds_write_workers", 0) or 0),
            gds_fsync_policy=str(raw.get("gds_fsync_policy", "") or "").strip(),
            gds_bandwidth_limit_mibps=int(raw.get("gds_bandwidth_limit_mibps", 0) or 0),
            gds_read_coalesce_gap_bytes=(
                None
                if coalesce_gap is None
                else parse_byte_size(
                    coalesce_gap, field_name="gds_read_coalesce_gap_bytes"
                )
            ),
            gds_peer_direct_read=peer_direct_read,
            mla_tp_allgather_load=parse_bool(
                raw.get("mla_tp_allgather_load", False), default=False
            ),
        )

    @classmethod
    def from_file(cls, file_path: str) -> IluMooncakeStoreConfig:
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(
                f"Mooncake config file {file_path!r} must contain a JSON object."
            )
        return cls.load(extra_config={"mooncake_config": data}, ignore_env_path=True)

    @classmethod
    def load(
        cls,
        extra_config: Mapping[str, Any] | None = None,
        *,
        ignore_env_path: bool = False,
    ) -> IluMooncakeStoreConfig:
        """Load configuration from file + extra_config + environment variables."""
        merged: dict[str, Any] = {}
        extra = extra_config or {}

        config_path = normalize_optional_str(
            extra.get("mooncake_config_path") or extra.get("config_path")
        )
        if config_path is None and not ignore_env_path:
            config_path = normalize_optional_str(os.getenv("MOONCAKE_CONFIG_PATH"))

        if config_path is not None:
            with open(config_path, encoding="utf-8") as f:
                file_cfg = json.load(f)
            if not isinstance(file_cfg, dict):
                raise ValueError(
                    f"Mooncake config file {config_path!r} must contain a JSON object."
                )
            merged.update(file_cfg)

        inline_cfg = extra.get("mooncake_config")
        if inline_cfg is not None:
            if not isinstance(inline_cfg, Mapping):
                raise TypeError(
                    "kv_connector_extra_config['mooncake_config'] must be a dict"
                )
            merged.update(inline_cfg)

        for key in (
            "metadata_server",
            "master_server_address",
            "protocol",
            "device_name",
            "rdma_devices",
            "mode",
            "global_segment_size",
            "local_buffer_size",
            "prefer_alloc_in_same_node",
            "preferred_segment",
            "enable_offload",
            "enable_ssd_offload",
            "ssd_offload_path",
            "offload_storage_backend_descriptor",
            "tenant_id",
            "enable_gds",
            "gds_lib_path",
            "gds_arena_bytes",
            "gds_staging_bytes",
            "gds_strict_direct",
            "gds_require_available",
            "gds_write_through",
            "gds_read_workers",
            "gds_write_workers",
            "gds_fsync_policy",
            "gds_bandwidth_limit_mibps",
            "gds_read_coalesce_gap_bytes",
            "gds_peer_direct_read",
            "mla_tp_allgather_load",
        ):
            if key in extra and extra[key] is not None:
                merged[key] = extra[key]

        # Environment variable overrides (highest precedence for per-node / per-P launch)
        env_overrides = {
            "MOONCAKE_MASTER": "master_server_address",
            "MOONCAKE_METADATA_SERVER": "metadata_server",
            "MOONCAKE_PROTOCOL": "protocol",
            "MOONCAKE_DEVICE_NAME": "device_name",
            "MOONCAKE_GLOBAL_SEGMENT_SIZE": "global_segment_size",
            "MOONCAKE_LOCAL_BUFFER_SIZE": "local_buffer_size",
            "MOONCAKE_MODE": "mode",
            "MOONCAKE_TENANT_ID": "tenant_id",
            "MOONCAKE_PREFERRED_SEGMENT": "preferred_segment",
            "MOONCAKE_SSD_OFFLOAD_PATH": "ssd_offload_path",
            "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": (
                "offload_storage_backend_descriptor"
            ),
            "MOONCAKE_GDS_LIB": "gds_lib_path",
            "MOONCAKE_GDS_ARENA_BYTES": "gds_arena_bytes",
            "MOONCAKE_GDS_STAGING_BYTES": "gds_staging_bytes",
            "MOONCAKE_GDS_READ_WORKERS": "gds_read_workers",
            "MOONCAKE_GDS_WRITE_WORKERS": "gds_write_workers",
            "MOONCAKE_GDS_FSYNC_POLICY": "gds_fsync_policy",
            "MOONCAKE_GDS_BANDWIDTH_LIMIT_MIBPS": "gds_bandwidth_limit_mibps",
        }
        for env_key, field_key in env_overrides.items():
            env_val = os.getenv(env_key)
            if env_val is not None and env_val.strip() != "":
                merged[field_key] = env_val.strip()

        gap_env = os.getenv(GDS_READ_COALESCE_GAP_ENV)
        if gap_env is not None:
            # Mooncake distinguishes a missing variable from an invalid value.
            merged["gds_read_coalesce_gap_bytes"] = gap_env

        for env_key, field_key in (
            ("MOONCAKE_PREFER_ALLOC_IN_SAME_NODE", "prefer_alloc_in_same_node"),
            ("MOONCAKE_ENABLE_OFFLOAD", "enable_offload"),
            ("MOONCAKE_GDS_ENABLE", "enable_gds"),
            ("MOONCAKE_GDS_STRICT_DIRECT", "gds_strict_direct"),
            ("MOONCAKE_GDS_REQUIRE_AVAILABLE", "gds_require_available"),
            ("MOONCAKE_GDS_WRITE_THROUGH", "gds_write_through"),
            (GDS_PEER_DIRECT_READ_ENV, "gds_peer_direct_read"),
            ("MOONCAKE_MLA_TP_ALLGATHER_LOAD", "mla_tp_allgather_load"),
        ):
            env_val = os.getenv(env_key)
            if env_val is not None and env_val.strip() != "":
                merged[field_key] = parse_bool(env_val)

        if (
            not merged
            and config_path is None
            and "pool_dram_bytes" not in extra
            and "dram_bytes_to_use" not in extra
            and "cpu_bytes_to_use" not in extra
        ):
            raise ValueError(
                "IluMooncakeStoreConnector requires configuration via "
                "MOONCAKE_CONFIG_PATH, MOONCAKE_* environment variables, or "
                "kv_connector_extra_config (e.g. 'master_server_address' / "
                "'mooncake_config' / 'pool_dram_bytes' / 'cpu_bytes_to_use')."
            )

        return cls.from_dict(merged)


def resolve_pool_dram_bytes(extra_config: Mapping[str, Any] | None) -> int | None:
    """Resolve optional per-engine DRAM pool budget from extra_config or env.

    Accepts ``pool_dram_bytes``, ``dram_bytes_to_use``, and
    ``OffloadingConnector``-compatible ``cpu_bytes_to_use``.
    """
    if extra_config:
        for key in ("pool_dram_bytes", "dram_bytes_to_use", "cpu_bytes_to_use"):
            if key in extra_config and extra_config[key] is not None:
                return parse_byte_size(extra_config[key], field_name=key)
    env_val = os.getenv("MOONCAKE_POOL_DRAM_BYTES")
    if env_val is not None and env_val.strip():
        return parse_byte_size(env_val, field_name="MOONCAKE_POOL_DRAM_BYTES")
    return None


def resolve_pool_gds_bytes(extra_config: Mapping[str, Any] | None) -> int | None:
    """Resolve optional per-engine NVMe GDS Arena pool budget."""
    if extra_config:
        for key in ("pool_gds_bytes", "gds_pool_bytes"):
            if key in extra_config and extra_config[key] is not None:
                return parse_byte_size(extra_config[key], field_name=key)
    env_val = os.getenv("MOONCAKE_GDS_POOL_BYTES")
    if env_val is not None and env_val.strip():
        return parse_byte_size(env_val, field_name="MOONCAKE_GDS_POOL_BYTES")
    return None


def build_gds_env(
    config: IluMooncakeStoreConfig,
    *,
    rank_arena_bytes: int | None = None,
) -> dict[str, str]:
    """Build Mooncake GDS environment variables for a worker process."""
    if not config.enable_gds:
        return {}
    env_map: dict[str, str] = {
        "MOONCAKE_GDS_ENABLE": "1",
        "MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR": GDS_ARENA_STORAGE_BACKEND,
        "MOONCAKE_GDS_STRICT_DIRECT": "1" if config.gds_strict_direct else "0",
        "MOONCAKE_GDS_REQUIRE_AVAILABLE": "1" if config.gds_require_available else "0",
        "MOONCAKE_GDS_WRITE_THROUGH": "1" if config.gds_write_through else "0",
        "MOONCAKE_GDS_STAGING_BYTES": str(
            config.gds_staging_bytes or GDS_DEFAULT_STAGING_BYTES
        ),
        "MOONCAKE_GDS_READ_WORKERS": str(
            config.gds_read_workers or GDS_DEFAULT_READ_WORKERS
        ),
        "MOONCAKE_GDS_WRITE_WORKERS": str(
            config.gds_write_workers or GDS_DEFAULT_WRITE_WORKERS
        ),
        "MOONCAKE_GDS_FSYNC_POLICY": config.gds_fsync_policy or "batch",
    }
    if config.gds_lib_path:
        env_map["MOONCAKE_GDS_LIB"] = config.gds_lib_path
    effective_arena = (
        config.gds_arena_bytes if rank_arena_bytes is None else rank_arena_bytes
    )
    if effective_arena > 0:
        env_map["MOONCAKE_GDS_ARENA_BYTES"] = str(effective_arena)
    if config.gds_bandwidth_limit_mibps > 0:
        env_map["MOONCAKE_GDS_BANDWIDTH_LIMIT_MIBPS"] = str(
            config.gds_bandwidth_limit_mibps
        )
    if config.gds_read_coalesce_gap_bytes is not None:
        env_map[GDS_READ_COALESCE_GAP_ENV] = str(config.gds_read_coalesce_gap_bytes)
    if config.gds_peer_direct_read is not None:
        env_map[GDS_PEER_DIRECT_READ_ENV] = "1" if config.gds_peer_direct_read else "0"
    return env_map


def build_offload_env(
    config: IluMooncakeStoreConfig,
    *,
    rank_arena_bytes: int | None = None,
) -> dict[str, str]:
    """Build env vars that keep host-only offload free of stale GDS flags."""
    env_map: dict[str, str] = {
        "MOONCAKE_GDS_ENABLE": "0",
        "MOONCAKE_GDS_WRITE_THROUGH": "0",
        GDS_PEER_DIRECT_READ_ENV: "0",
    }
    descriptor = config.offload_storage_backend_descriptor
    if descriptor:
        env_map["MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR"] = descriptor
    if descriptor == GDS_ARENA_STORAGE_BACKEND:
        env_map["MOONCAKE_GDS_STRICT_DIRECT"] = "1" if config.gds_strict_direct else "0"
        env_map["MOONCAKE_GDS_STAGING_BYTES"] = str(
            config.gds_staging_bytes or GDS_DEFAULT_STAGING_BYTES
        )
        env_map["MOONCAKE_GDS_READ_WORKERS"] = str(
            config.gds_read_workers or GDS_DEFAULT_READ_WORKERS
        )
        env_map["MOONCAKE_GDS_WRITE_WORKERS"] = str(
            config.gds_write_workers or GDS_DEFAULT_WRITE_WORKERS
        )
        env_map["MOONCAKE_GDS_FSYNC_POLICY"] = config.gds_fsync_policy or "batch"
        effective_arena = (
            config.gds_arena_bytes if rank_arena_bytes is None else rank_arena_bytes
        )
        if effective_arena > 0:
            env_map["MOONCAKE_GDS_ARENA_BYTES"] = str(effective_arena)
    return env_map


def _store_setup_accepts_kwarg(store: Any, kwarg: str) -> bool:
    setup = getattr(store, "setup", None)
    if setup is None:
        return False
    try:
        sig = inspect.signature(setup)
        if any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return True
        return kwarg in sig.parameters
    except (TypeError, ValueError):
        doc = getattr(setup, "__doc__", "") or ""
        return kwarg in doc


def setup_ilu_mooncake_store(
    store: Any,
    config: IluMooncakeStoreConfig,
    local_hostname: str,
    *,
    global_segment_size: int | None = None,
    local_buffer_size: int | None = None,
    rank_ssd_path: str | None = None,
    rank_gds_arena_bytes: int | None = None,
) -> None:
    """Initialize MooncakeDistributedStore for Iluvatar CoreX."""
    effective_global = (
        config.global_segment_size
        if global_segment_size is None
        else global_segment_size
    )
    effective_local = (
        config.local_buffer_size if local_buffer_size is None else local_buffer_size
    )

    setup_kwargs: dict[str, Any] = {}
    scoped_overrides: dict[str, str] = {}
    if config.tenant_id != DEFAULT_TENANT_ID and _store_setup_accepts_kwarg(
        store, "tenant_id"
    ):
        setup_kwargs["tenant_id"] = config.tenant_id

    if (
        config.enable_offload
        and effective_global > 0
        and _store_setup_accepts_kwarg(store, "enable_ssd_offload")
    ):
        setup_kwargs["enable_ssd_offload"] = True
        if rank_ssd_path or config.ssd_offload_path:
            setup_kwargs["ssd_offload_path"] = rank_ssd_path or config.ssd_offload_path
        # Apply GDS/offload env vars inside the worker process right before
        # store.setup() so cuFileDriverOpen never runs before process fork.
        offload_env = (
            build_gds_env(config, rank_arena_bytes=rank_gds_arena_bytes)
            if config.enable_gds
            else build_offload_env(config, rank_arena_bytes=rank_gds_arena_bytes)
        )
        scoped_overrides.update(offload_env)

    # Mooncake snapshots offload/GDS env vars during setup. Snapshot every
    # override before mutating os.environ and restore it in finally so one
    # connector cannot leak process env into subsequent load() or setup() calls.
    previous_scoped = {key: os.getenv(key) for key in scoped_overrides}
    os.environ.update(scoped_overrides)
    try:
        ret = store.setup(
            local_hostname,
            config.metadata_server,
            effective_global,
            effective_local,
            config.protocol,
            config.device_name,
            config.master_server_address,
            **setup_kwargs,
        )
    finally:
        for key, prev in previous_scoped.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
    if ret != 0:
        raise RuntimeError(
            f"Initialize MooncakeDistributedStore failed (ret={ret}, "
            f"local_hostname={local_hostname!r}, "
            f"metadata_server={config.metadata_server!r}, "
            f"master={config.master_server_address!r}, "
            f"protocol={config.protocol!r}, device_name={config.device_name!r}, "
            f"global_segment_size={effective_global}, "
            f"local_buffer_size={effective_local})."
        )
