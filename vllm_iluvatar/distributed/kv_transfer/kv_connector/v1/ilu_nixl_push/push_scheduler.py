# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push scheduler with PP topology, Write-Once chunked-bulk, and hybrid Mamba split-cadence push."""

import time
import uuid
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
)
from .proxy_registration import ProxyRegistrationMixin
from .recovery import recovery_config
from .store_recovery_gate_controller import StoreRecoveryGateController
from .write_recovery import (
    recovery_router_url,
    redact_router_url,
    write_recovery_enabled,
    write_recovery_topology_supported,
)
from .write_recovery_scheduler_controller import WriteRecoverySchedulerController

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
        self._write_recovery_enabled = write_recovery_enabled(
            transfer_cfg
        ) and write_recovery_topology_supported(vllm_config)
        self._producer_peers = {}
        self._reg_isolated = {}
        self._requantize_pending: dict[str, tuple[tuple[int, ...], ...]] = {}
        self._hit_prefix: dict[str, tuple[int, ...]] = {}
        self._immediate_failed_recv_reqs: set[str] = set()
        self._aborted_recv_reqs: set[str] = set()
        self._aborted_chunk_send_reqs: set[str] = set()
        self._aborted_chunk_send_inflight: set[str] = set()
        self._producer_admitted_at: dict[str, float] = {}
        self._store_recovery_gate = StoreRecoveryGateController(self)
        self._write_recovery = WriteRecoverySchedulerController(
            self, enabled=self._write_recovery_enabled
        )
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

    def _now(self) -> float:
        return time.perf_counter()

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
        wr = getattr(self, "_write_recovery", None)
        if wr is not None:
            wr.shutdown()
        self._stop_proxy_registration()
        super().shutdown()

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
        wr = getattr(self, "_write_recovery", None)
        if params and wr is not None and wr.enabled:
            wr.parse_and_remember_scope(request.request_id, params)
        if params and params.get("do_remote_decode"):
            if not hasattr(self, "_producer_admitted_at"):
                self._producer_admitted_at = {}
            self._producer_admitted_at.setdefault(
                request.request_id, time.perf_counter()
            )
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
        if wr is not None:
            wr.record_allocation_epoch(
                request.request_id,
                allocation_epoch,
                self._reg_allocations[request.request_id][1],
            )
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
        if wr is not None and wr.enabled:
            wr.remember_registration_template(request.request_id, pending)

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

    # --- Narrow public recovery interfaces (delegated to controllers) --- #

    def has_active_request_state(self, req_id: str) -> bool:
        """True when this NIXL scheduler tracks any live state for ``req_id``."""
        gate = getattr(self, "_store_recovery_gate", None)
        if gate is not None and gate.is_blocked(req_id):
            return True
        return (
            req_id in self._chunk_candidates
            or req_id in self._chunk_committed
            or req_id in self._reqs_need_send
            or req_id in self._reqs_need_recv
            or req_id in self._push_registration_deadlines
            or req_id in self._push_pending_registrations
            or req_id in self._reg_allocations
            or req_id in self._finished_request_blocks
            or req_id in self._newly_finished_push_blocks
            or req_id in self._chunk_blocks
            or req_id in self._aborted_chunk_send_reqs
            or req_id in self._reqs_not_processed
        )

    def has_delayed_release(self, req_id: str) -> bool:
        """True when this NIXL scheduler owns delayed KV block release for ``req_id``."""
        return (
            req_id in self._aborted_chunk_send_inflight
            or req_id in self._aborted_chunk_send_reqs
            or req_id in self._reqs_need_send
        )

    def is_store_recovered_request(self, req_id: str) -> bool:
        gate = getattr(self, "_store_recovery_gate", None)
        return gate is not None and gate.is_recovered(req_id)

    def note_store_recovery_blocked(self, req_ids) -> None:
        gate = getattr(self, "_store_recovery_gate", None)
        if gate is not None:
            gate.note_blocked(req_ids)

    def note_store_recovery_no_write(self, ranks_by_req) -> None:
        gate = getattr(self, "_store_recovery_gate", None)
        if gate is not None:
            gate.note_no_write(ranks_by_req)

    def can_recover_store_load(self, req_id: str) -> bool:
        gate = getattr(self, "_store_recovery_gate", None)
        return gate is not None and gate.can_recover_store_load(req_id)

    def on_store_load_recovered(self, req_id: str) -> None:
        gate = getattr(self, "_store_recovery_gate", None)
        if gate is not None:
            gate.on_recovered(req_id)

    def store_load_recovery_gate(
        self, req_id: str, *, for_cancel_drain: bool = False
    ) -> str:
        gate = getattr(self, "_store_recovery_gate", None)
        if gate is None:
            return "blocked"
        return gate.gate(req_id, for_cancel_drain=for_cancel_drain)

    def on_store_load_recovery_blocked(self, req_id: str) -> None:
        gate = getattr(self, "_store_recovery_gate", None)
        if gate is not None:
            gate.on_blocked(req_id)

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
        gate = getattr(self, "_store_recovery_gate", None)
        if gate is not None:
            if gate.is_fenced(request_id):
                return
            if gate.is_recovered(request_id) and (
                gate.is_blocked(request_id) or not gate.budget_ok(request_id)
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
        gate = getattr(self, "_store_recovery_gate", None)
        wr = getattr(self, "_write_recovery", None)
        return bool(
            super().has_pending_push_work()
            or self._aborted_chunk_send_reqs
            or self._aborted_chunk_send_inflight
            or self._aborted_recv_reqs
            or (gate is not None and gate.has_pending_work())
            or (wr is not None and wr.has_pending_work())
        )

    def _apply_registration_safety(self, output):
        meta = getattr(output, "kv_connector_worker_meta", None)
        wr = getattr(self, "_write_recovery", None)
        by_epoch = wr.reg_allocations_by_epoch if wr is not None else None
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
                        if by_epoch is not None:
                            by_epoch.pop(key, None)
                        logger.info(
                            "PUSH_REG released isolated KV req=%s epoch=%s", rid, epoch
                        )
                continue
            if key not in self._reg_isolated:
                alloc = self._reg_allocations.get(rid)
                if alloc is not None and alloc[0] == epoch:
                    blocks = alloc[1]
                else:
                    blocks = by_epoch.get(key) if by_epoch is not None else None
                    if blocks is None:
                        raise RuntimeError("PUSH_REG stale isolation event")
                # Hold one additional reference before the scheduler can free
                # or reuse the failed request's destination pages.
                self._reg_block_pool.touch(blocks)
                self._reg_isolated[key] = (blocks, set())
            self._reg_isolated[key][1].add(rank)
        finished = set(getattr(output, "finished_recving", None) or ())
        if wr is not None and wr.enabled:
            wr.apply_safety(output, meta, finished)
        gate = getattr(self, "_store_recovery_gate", None)
        for rid in finished:
            self._reg_allocations.pop(rid, None)
            if wr is not None and not (gate is not None and gate.is_gate_active(rid)):
                wr.clear_request(rid)

    def update_connector_output(self, connector_output) -> None:
        if hasattr(self, "_reg_allocations"):
            self._apply_registration_safety(connector_output)
        super().update_connector_output(connector_output)
        staged_map = getattr(self, "_pending_reg_staged_at", None)
        failed_recving_set = set(
            getattr(connector_output, "failed_recving", None) or ()
        )
        for req_id in failed_recving_set:
            is_d_side = (
                req_id in self._push_registration_deadlines
                or req_id in self._push_pending_registrations
                or (isinstance(staged_map, dict) and req_id in staged_map)
            )
            if not is_d_side:
                continue
            self._push_registration_deadlines.pop(req_id, None)
            self._push_pending_registrations.pop(req_id, None)
            if isinstance(staged_map, dict):
                staged_map.pop(req_id, None)
        finished_sending_set = set(
            getattr(connector_output, "finished_sending", None) or ()
        )
        finished_recving_set = set(
            getattr(connector_output, "finished_recving", None) or ()
        )
        for req_id in finished_sending_set:
            self._aborted_chunk_send_inflight.discard(req_id)
        wr = getattr(self, "_write_recovery", None)
        if wr is not None and wr.enabled:
            wr.on_connector_output_done(
                finished_sending_set, finished_recving_set, failed_recving_set
            )

    def build_connector_meta(self, scheduler_output):
        prev_deadlines = set(self._push_registration_deadlines)
        meta = super().build_connector_meta(scheduler_output)
        wr = getattr(self, "_write_recovery", None)
        if wr is not None and wr.enabled:
            wr.note_inflight_sends(getattr(meta, "reqs_to_send", None))
            wr.populate_meta(meta)
        gate = getattr(self, "_store_recovery_gate", None)
        if gate is not None:
            gate.populate_meta(meta)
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
        gate = getattr(self, "_store_recovery_gate", None)
        is_recovered = bool(
            is_p_node and gate is not None and gate.is_recovered(request.request_id)
        )
        is_blocked_store = bool(
            gate is not None and gate.is_blocked(request.request_id)
        )
        no_write_confirmed = bool(
            is_blocked_store
            and gate is not None
            and gate.no_write_confirmed(request.request_id)
        )
        fast_recovered_abort = is_recovered and (
            not was_chunk_committed or no_write_confirmed
        )
        interrupted_recovery = is_recovered and (
            request.request_id in self._chunk_candidates or is_blocked_store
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
        preserve_gate = bool(
            gate is not None and gate.is_gate_active(request.request_id)
        )
        wr = getattr(self, "_write_recovery", None)
        if wr is not None:
            wr.clear_request(
                request.request_id,
                preserve_generation_results=bool(is_p_node and delay_free_blocks),
            )
        if gate is not None:
            gate.clear_on_request_finished(
                request.request_id, preserve_gate=preserve_gate
            )
        self._remote_block_starts.pop(request.request_id, None)
        admitted = getattr(self, "_producer_admitted_at", None)
        if isinstance(admitted, dict):
            admitted.pop(request.request_id, None)
        self._immediate_failed_recv_reqs.discard(request.request_id)
        derived_ids = getattr(self, "_derived_remote_request_ids", None)
        if isinstance(derived_ids, set):
            derived_ids.discard(request.request_id)
        return delay_free_blocks, params
