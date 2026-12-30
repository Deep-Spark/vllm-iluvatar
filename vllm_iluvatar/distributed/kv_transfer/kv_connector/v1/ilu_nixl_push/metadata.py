# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Iluvatar extensions for the official NIXL push connector metadata."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorWorkerMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NIXL_CONNECTOR_VERSION,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    ReqId,
    _get_speculative_compatibility_factors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HeartbeatInfo as NixlHeartbeatInfo,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    ReqMeta as NixlReqMeta,
)

from ..ilu_nixl_common.types import (
    HmaTransferRoute as HmaTransferRoute,
)
from ..ilu_nixl_common.types import (
    RegionPairing as RegionPairing,
)
from ..ilu_nixl_common.types import (
    SemanticTransferRegion,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Preserve exact public type identity for msgspec serialization & external callers.
IluNixlPushTransferRegion = SemanticTransferRegion

# Single authoritative D-side registration / receive timeout configuration.
DEFAULT_PUSH_REGISTRATION_TIMEOUT_S = 480.0
PUSH_REGISTRATION_TIMEOUT_KEY = "push_registration_timeout"

# Router / Worker teardown control-plane protocol constants (vllm-router v1).
WORKER_CTRL_REGISTER_MSG = "worker_ctrl_register"
WORKER_CTRL_REGISTERED_REPLY = b"worker_registered"
TEARDOWN_COMPLETE_MSG = "teardown_complete"
TEARDOWN_RESULT_OK = b"teardown_complete"
TEARDOWN_RESULT_FAILED = b"teardown_failed"
# Wildcard sentinel used by ProxyRegistrationMixin on keepalive drop to
# symmetrically tear down all cached remote peer connections on local workers
# before re-registering with vllm-router.
DISCONNECT_ALL_ENGINE_ID = "*"


def resolve_push_registration_timeout(kv_transfer_config: Any) -> float:
    """Resolve ``push_registration_timeout`` without legacy alias fallbacks.

    Only ``push_registration_timeout`` is honoured; legacy ``recv_timeout`` and
    ``decoder_kv_blocks_ttl`` are intentionally ignored so deployment scripts
    have a single unambiguous knob (default: ``480.0`` seconds).
    """
    raw = None
    get_extra = getattr(kv_transfer_config, "get_from_extra_config", None)
    if callable(get_extra):
        raw = get_extra(PUSH_REGISTRATION_TIMEOUT_KEY, None)
    else:
        extra_cfg = getattr(kv_transfer_config, "kv_connector_extra_config", None)
        if isinstance(extra_cfg, dict):
            raw = extra_cfg.get(PUSH_REGISTRATION_TIMEOUT_KEY)
    if raw is not None:
        timeout = float(raw)
        if timeout <= 0:
            raise ValueError(
                f"{PUSH_REGISTRATION_TIMEOUT_KEY} must be > 0, got {timeout}"
            )
        return timeout
    return DEFAULT_PUSH_REGISTRATION_TIMEOUT_S


@dataclass
class PushObservabilityStats:
    """Lightweight observability counters for push overlap and control plane."""

    wait_push_reg_count: int = 0
    wait_push_reg_total_ms: float = 0.0
    wait_push_reg_max_ms: float = 0.0
    tail_chunk_exposed_count: int = 0
    tail_chunk_exposed_total_ms: float = 0.0
    tail_chunk_exposed_max_ms: float = 0.0
    compiled_xfer_submissions: int = 0
    fast_err_notifs_sent: int = 0
    duplicate_notifs_ignored: int = 0
    skipped_redundant_push_regs: int = 0
    completed_early_buffered: int = 0
    lease_renewal_capped: int = 0
    registration_acks: int = 0
    registration_retries: int = 0
    registration_relays: int = 0
    registration_cancels: int = 0

    def record_wait_push_reg(self, wait_ms: float) -> None:
        if wait_ms < 0.0:
            wait_ms = 0.0
        self.wait_push_reg_count += 1
        self.wait_push_reg_total_ms += wait_ms
        if wait_ms > self.wait_push_reg_max_ms:
            self.wait_push_reg_max_ms = wait_ms

    def record_tail_chunk_exposed(self, exposed_ms: float) -> None:
        if exposed_ms < 0.0:
            exposed_ms = 0.0
        self.tail_chunk_exposed_count += 1
        self.tail_chunk_exposed_total_ms += exposed_ms
        if exposed_ms > self.tail_chunk_exposed_max_ms:
            self.tail_chunk_exposed_max_ms = exposed_ms

    def snapshot(self) -> dict[str, int | float]:
        return {
            "registration_acks": self.registration_acks,
            "registration_retries": self.registration_retries,
            "registration_relays": self.registration_relays,
            "registration_cancels": self.registration_cancels,
            "wait_push_reg_count": self.wait_push_reg_count,
            "wait_push_reg_avg_ms": (
                self.wait_push_reg_total_ms / self.wait_push_reg_count
                if self.wait_push_reg_count
                else 0.0
            ),
            "wait_push_reg_max_ms": self.wait_push_reg_max_ms,
            "tail_chunk_exposed_count": self.tail_chunk_exposed_count,
            "tail_chunk_exposed_avg_ms": (
                self.tail_chunk_exposed_total_ms / self.tail_chunk_exposed_count
                if self.tail_chunk_exposed_count
                else 0.0
            ),
            "tail_chunk_exposed_max_ms": self.tail_chunk_exposed_max_ms,
            "compiled_xfer_submissions": self.compiled_xfer_submissions,
            "fast_err_notifs_sent": self.fast_err_notifs_sent,
            "duplicate_notifs_ignored": self.duplicate_notifs_ignored,
            "skipped_redundant_push_regs": self.skipped_redundant_push_regs,
            "completed_early_buffered": self.completed_early_buffered,
            "lease_renewal_capped": self.lease_renewal_capped,
        }


@dataclass
class RegistrationSafety(KVConnectorWorkerMetadata):
    # request, allocation epoch, decoder worker, confirmed drained
    events: set[tuple[str, str, int, bool]] = field(default_factory=set)
    # Producer request ids whose active D registration was cancelled/expired.
    cancelled_producers: set[str] = field(default_factory=set)
    expired_registrations: set[str] = field(default_factory=set)
    # (producer request, worker global rank) where the recovered guard fenced
    # the request before any WRITE was ever submitted.
    no_write_confirmations: set[tuple[str, int]] = field(default_factory=set)
    # D-side requests to mint one bounded successor transfer generation after
    # the previous generation drained: (request_id, old_epoch, decoder_rank).
    write_retry_requests: set[tuple[str, str, int]] = field(default_factory=set)
    # Typed failure reasons observed while handling a retry generation.
    write_failure_reasons: dict[str, str] = field(default_factory=dict)
    # Worker-reported Host Staging / WRITE drain gate states per request.
    staging_states: dict[str, str] = field(default_factory=dict)
    # (request, epoch, reg_seq, writer_rank, success) final-generation results.
    write_generation_results: set[tuple[str, str, int, int, bool]] = field(
        default_factory=set
    )
    # Producer ranks that reported each staging state in this output.
    staging_state_ranks: dict[str, set[int]] = field(default_factory=dict)
    # Per-rank probe fence/state entries: (request, rank, fence, state). A
    # report only counts for the scheduler's active probe fence of that rank.
    staging_state_entries: set[tuple[str, int, int, str]] = field(default_factory=set)
    # WRITE epoch that produced each typed failure reason.
    write_failure_epochs: dict[str, str] = field(default_factory=dict)
    # Per-rank local drain/isolation proof for a failed WRITE epoch:
    # (request, write_epoch, rank, state) with state terminated/isolated/unproven.
    write_drain_evidence: set[tuple[str, str, int, str]] = field(default_factory=set)
    # Multi-rank D gen=0 coordination: (request, epoch, decoder_rank) settled
    # OK waiting for scheduler commit, or terminal non-retryable failure.
    write_recv_settled: set[tuple[str, str, int]] = field(default_factory=set)
    write_recv_failed: set[tuple[str, str, int]] = field(default_factory=set)

    def aggregate(self, other):
        assert isinstance(other, RegistrationSafety)
        staging_ranks = {
            rid: set(ranks) for rid, ranks in self.staging_state_ranks.items()
        }
        for rid, ranks in other.staging_state_ranks.items():
            staging_ranks.setdefault(rid, set()).update(ranks)
        # Merge (reason, epoch) atomically per request so an empty string never
        # overwrites a valid reason and a reason from one rank is never paired
        # with an unrelated epoch from another rank.
        merged_reasons: dict[str, str] = {}
        merged_epochs: dict[str, str] = {}
        all_failure_rids = (
            set(self.write_failure_reasons)
            | set(other.write_failure_reasons)
            | set(self.write_failure_epochs)
            | set(other.write_failure_epochs)
        )
        for rid in all_failure_rids:
            s_reason = str(self.write_failure_reasons.get(rid) or "")
            s_epoch = str(self.write_failure_epochs.get(rid) or "")
            o_reason = str(other.write_failure_reasons.get(rid) or "")
            o_epoch = str(other.write_failure_epochs.get(rid) or "")
            if s_reason and o_reason:
                # Prefer the entry that carries both reason and epoch; if both
                # are complete (or both lack epoch), keep a deterministic pair
                # from one rank rather than cross-pairing.
                if o_epoch and not s_epoch:
                    chosen_reason, chosen_epoch = o_reason, o_epoch
                elif s_epoch and not o_epoch:
                    chosen_reason, chosen_epoch = s_reason, s_epoch
                else:
                    chosen_reason, chosen_epoch = o_reason, o_epoch
            elif o_reason:
                chosen_reason, chosen_epoch = o_reason, o_epoch
            elif s_reason:
                chosen_reason, chosen_epoch = s_reason, s_epoch
            else:
                chosen_reason = ""
                chosen_epoch = o_epoch or s_epoch
            if chosen_reason:
                merged_reasons[rid] = chosen_reason
            if chosen_epoch:
                merged_epochs[rid] = chosen_epoch
        return RegistrationSafety(
            self.events | other.events,
            self.cancelled_producers | other.cancelled_producers,
            self.expired_registrations | other.expired_registrations,
            self.no_write_confirmations | other.no_write_confirmations,
            self.write_retry_requests | other.write_retry_requests,
            merged_reasons,
            _merge_staging_states(self.staging_states, other.staging_states),
            self.write_generation_results | other.write_generation_results,
            staging_ranks,
            self.staging_state_entries | other.staging_state_entries,
            merged_epochs,
            self.write_drain_evidence | other.write_drain_evidence,
            self.write_recv_settled | other.write_recv_settled,
            self.write_recv_failed | other.write_recv_failed,
        )


_STAGING_STATE_RANK = {
    "safe": 0,
    "isolated": 1,
    "drained": 2,
    "pending": 3,
    "blocked_drained": 4,
    "blocked": 5,
}


def staging_state_severity(state: Any) -> int:
    return _STAGING_STATE_RANK.get(str(state).strip().lower(), 3)


def merge_staging_state(first: Any, second: Any) -> str:
    if staging_state_severity(second) > staging_state_severity(first):
        return str(second)
    return str(first)


def _merge_staging_states(
    first: dict[str, str], second: dict[str, str]
) -> dict[str, str]:
    merged = dict(first)
    for rid, state in second.items():
        old = merged.get(rid)
        if old is None or staging_state_severity(state) > staging_state_severity(old):
            merged[rid] = state
    return merged


@dataclass
class HeartbeatInfo(NixlHeartbeatInfo):
    # Remote P PP topology (from kv_transfer_params on decode requests).
    pp_size: int = 1
    pp_split: str = ""


@dataclass
class ReqMeta(NixlReqMeta):
    # Remote P PP topology (from kv_transfer_params pp_size / pp_split).
    remote_pp_size: int = 1
    remote_pp_split: str = ""
    # Per D-side transfer-group start offset in P's full prompt block list
    # (-1 for clipped groups such as SWA, CircularBuffer, or Mamba).
    remote_block_starts: list[int] | None = None
    # Per P-side transfer-group chunk offset (-1 for tail-only state/ring groups).
    chunk_block_offsets: list[int] | None = None
    # Prompt length used by E25 ConsumerPrefixState validation (-1 = unspecified).
    prompt_token_len: int = -1

    @property
    def engine_id(self) -> str | None:
        """Expose remote producer engine_id for E25 ConsumerPrefixState."""
        remote = getattr(self, "remote", None)
        return getattr(remote, "engine_id", None) if remote is not None else None


@dataclass
class IluNixlPushHandshakePayload(NixlHandshakePayload):
    agent_metadata_bytes: bytes | tuple[int, bytes]
    # Required on every PP rank, even when no local layer owns MTP state.
    mtp_depth: int
    main_kv_format: str = "none"
    indexer_kv_layout: str = "legacy"


@dataclass
class IluNixlPushAgentMetadata(NixlAgentMetadata):
    pp_split: str = ""
    pp_rank: int = 0
    tp_rank: int = 0
    layer_region_ids: dict[str, list[int]] | None = None
    region_ids_by_group: list[list[int]] | None = None
    transfer_regions: list[IluNixlPushTransferRegion] | None = None
    # Distance between consecutive blocks in one packed slab; 0 if unpacked.
    packed_block_stride: int = 0
    wire_cache_dtype: str = ""
    kv_buffer_memory_type: str = "VRAM"
    virtual_packed: bool = False
    kv_layer_end: int | None = None
    swa_bounded_replay: bool | None = None
    skip_layers: list[str] | None = None
    kv_source_layers: list[int] | None = None
    index_source_layers: list[int] | None = None
    compress_ratios: list[int] | None = None
    main_kv_format: str = "none"
    indexer_kv_layout: str = "legacy"
    supports_sequenced_registration_ack: bool = False
    supports_write_recovery: bool = False
    registration_writer: bool = True
    supports_remote_block_starts: bool = True
    group_is_ssm: list[bool] | None = None


def requires_glm_or_pp_topology_compat_hash(vllm_config: Any) -> bool:
    """Return True when PP/speculator-agnostic compat_hash must be computed and enforced."""
    if vllm_config is None:
        return False
    from vllm_iluvatar.models.glm_moe_dsa.kv_compatibility import (
        requires_glm_fp8_kv_compat_hash,
    )

    from ..ilu_nixl_common.pp_topology import resolve_pp_topology

    return resolve_pp_topology(vllm_config) is not None or (
        requires_glm_fp8_kv_compat_hash(vllm_config)
    )


def compute_ilu_push_compatibility_hash(
    vllm_config: "VllmConfig",
    transfer_mode: str = "push",
    *,
    include_dsv41_format_factors: bool = True,
) -> str:
    """Compute PP/speculator/backend-agnostic compatibility hash for PD handshake."""
    from vllm import __version__ as vllm_version
    from vllm.config.utils import hash_factors

    from vllm_iluvatar.models.glm_moe_dsa.kv_compatibility import (
        get_glm_kv_compatibility,
    )

    from ..ilu_nixl_common.pp_topology import resolve_pp_topology

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    hf_text = getattr(model_config, "hf_text_config", None)
    is_hma_enabled = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager

    factors: dict[str, Any] = {
        "vllm_version": vllm_version,
        "nixl_connector_version": NIXL_CONNECTOR_VERSION,
        "model": model_config.model,
        "dtype": str(model_config.dtype),
        "num_kv_heads": model_config.get_total_num_kv_heads(),
        "head_size": model_config.get_head_size(),
        "num_hidden_layers": model_config.get_total_num_hidden_layers(),
        "cache_dtype": str(cache_config.cache_dtype),
        "is_hma_enabled": is_hma_enabled,
        "transfer_mode": transfer_mode,
    }
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if (
        spec_cfg is not None
        and getattr(spec_cfg, "method", None) not in ("dspark", "mtp")
        and callable(getattr(spec_cfg, "use_eagle", None))
    ):
        spec_factors = _get_speculative_compatibility_factors(vllm_config)
        if spec_factors is not None:
            factors["speculative_config"] = spec_factors
    topo = resolve_pp_topology(vllm_config)
    if topo is not None:
        factors["pp_effective_layers"] = topo.effective_num_layers
        factors["pp_physical_layers"] = topo.physical_num_layers
        factors["loop_kv_cache_swa"] = bool(
            getattr(hf_text, "loop_kv_cache_swa", False)
        )
    if include_dsv41_format_factors:
        from ..ilu_nixl_common.dsv41 import resolve_compat_format_factors

        _, glm_factors = get_glm_kv_compatibility(vllm_config)
        if glm_factors:
            factors.update(glm_factors)
        factors.update(resolve_compat_format_factors(vllm_config, hetero_enabled=False))
    return hash_factors(factors)


@dataclass
class ChunkPushPlan:
    """Immutable, per-request chunked-bulk WRITE plan captured at arm time."""

    request_id: str
    # P local logical block ids, one list per transferable KV group.
    local_block_ids: list[list[int]]
    decode_engine_id: str
    remote_request_id: str
    prefill_tokens: int
    layer_start: int
    layer_end: int
    prefill_chunk_index: int = 0
    is_last_chunk: bool = True
    block_offsets: tuple[int, ...] = ()
    registration: dict[str, Any] = field(default_factory=dict)
    ordered_layers: list[str] = field(default_factory=list)
    armed_at: float = 0.0

    def key(self) -> tuple[str, int]:
        return self.request_id, self.prefill_chunk_index


@dataclass
class ChunkPushReqMeta:
    """P-side metadata for one prefill chunk of a non-layerwise push request."""

    local_block_ids: BlockIds
    decode_engine_id: str | None
    prefill_tokens: int
    block_offsets: tuple[int, ...] = ()
    chunk_index: int = 0
    is_last_chunk: bool = True
    protocol_version: int = 1
    # --- heterogeneous dtype (P BF16 -> D FP8) only --------------------- #
    quant_block_ids: BlockIds = ()
    quant_first_pages: tuple[int, ...] = ()
    num_valid_tokens: int = 0
    requantize_block_ids: BlockIds = ()


class IluNixlPushConnectorMetadata(NixlConnectorMetadata):
    """NIXL metadata carrying remote PP topology, chunked-bulk sends, and E25 receipts."""

    def __init__(self) -> None:
        super().__init__()
        self.reqs_to_send_chunked: dict[ReqId, ChunkPushReqMeta] = {}
        self.producer_peers: dict[ReqId, str] = {}
        # ``(engine_id, teardown_id)`` pairs so workers can ignore stale
        # disconnect metadata after a peer has already torn down / reconnected.
        self.disconnected_engines: tuple[tuple[str, int], ...] = ()
        self.expired_recv_reqs: tuple[str, ...] = ()
        self.failed_recv_reqs: tuple[str, ...] = ()
        self.aborted_recv_reqs: tuple[str, ...] = ()
        self.aborted_chunk_send_reqs: tuple[str, ...] = ()
        self.store_recovered_reqs: tuple[str, ...] = ()
        self.write_recovery_scopes: dict[str, Any] = {}
        self.write_recovery_scoped_reqs: tuple[str, ...] = ()
        self.write_retry_rejections: tuple[tuple[str, str, str], ...] = ()
        self.write_retry_sync_reqs: tuple[tuple[str, str], ...] = ()
        self.write_recv_commit_reqs: tuple[tuple[str, str], ...] = ()
        self.store_recovery_probes: tuple[str, ...] = ()
        self.store_recovery_probe_fences: dict[str, int] = {}
        self.write_recovery_evidence_probes: tuple[tuple[str, str], ...] = ()
        self.store_recovery_blocked_reqs: tuple[str, ...] = ()
        self.store_recovery_reset_reqs: tuple[str, ...] = ()
        self.write_recovery_release_reqs: tuple[str, ...] = ()
        self.source_full_ready_receipts: dict[str, Any] = {}
        self.source_state_endpoints: dict[str, Any] = {}
        self.all_remote_decode: bool = False

    def _add_new_req(
        self,
        local_block_ids,
        kv_transfer_params,
        local_num_computed_blocks: tuple[int, ...] = (),
        awaiting_kvs: bool = False,
        remote_block_starts: list[int] | None = None,
        prompt_token_len: int = -1,
    ) -> ReqMeta:
        return ReqMeta(
            local_block_ids=local_block_ids,
            local_physical_block_ids=local_block_ids,
            tp_size=kv_transfer_params.get("tp_size") or 1,
            dcp_size=kv_transfer_params.get("dcp_size") or 1,
            remote_block_size=kv_transfer_params.get("remote_block_size"),
            pp_size=kv_transfer_params.get("pp_size") or 1,
            local_num_computed_blocks=local_num_computed_blocks,
            awaiting_kvs=awaiting_kvs,
            remote_pp_size=kv_transfer_params.get("pp_size") or 1,
            remote_pp_split=kv_transfer_params.get("pp_split") or "",
            remote_block_starts=remote_block_starts,
            prompt_token_len=prompt_token_len,
        )

    def add_new_req_to_recv(
        self,
        request_id: ReqId,
        local_block_ids: BlockIds,
        kv_transfer_params: dict[str, Any],
        local_num_computed_blocks: tuple[int, ...] = (),
        awaiting_kvs: bool = False,
        remote_block_starts: list[int] | None = None,
        prompt_token_len: int = -1,
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
            RemoteMeta,
        )

        req = self._add_new_req(
            local_block_ids,
            kv_transfer_params,
            local_num_computed_blocks,
            awaiting_kvs,
            remote_block_starts=remote_block_starts,
            prompt_token_len=prompt_token_len,
        )
        req.remote = RemoteMeta(
            block_ids=kv_transfer_params["remote_block_ids"],
            engine_id=kv_transfer_params["remote_engine_id"],
            request_id=kv_transfer_params["remote_request_id"],
            host=kv_transfer_params["remote_host"],
            port=kv_transfer_params["remote_port"],
            blocks_expiry_time=kv_transfer_params.get("remote_blocks_expiry_time"),
            num_tokens=kv_transfer_params.get("remote_num_tokens"),
        )
        self.reqs_to_recv[request_id] = req

    def add_chunk_req(
        self,
        request_id: ReqId,
        chunk_meta: ChunkPushReqMeta,
    ) -> None:
        self.reqs_to_send_chunked[request_id] = chunk_meta
