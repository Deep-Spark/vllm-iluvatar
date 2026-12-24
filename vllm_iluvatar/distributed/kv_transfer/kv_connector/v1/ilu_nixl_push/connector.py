# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Iluvatar NIXL push connector facade (chunked-bulk / non-layerwise)."""

from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlBaseConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)
from vllm.forward_context import ForwardContext

from .push_scheduler import IluNixlPushConnectorScheduler
from .push_worker import IluNixlPushConnectorWorker

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


class IluNixlPushBaseConnector(NixlBaseConnector):
    prefix_state: Any = None
    supports_batch_remote_decode_metadata: bool = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        self.prefix_state = None

    @property
    def prefix_replay_alignment(self) -> int | None:
        """Optional token alignment for complete remote-prefix replay (V4.1 CR2)."""
        if self.connector_scheduler is None:
            return None
        return getattr(self.connector_scheduler, "prefix_replay_alignment", None)

    def attach_prefix_state(self, context: Any) -> None:
        """Attach DeepSeek-V4.1 E25 ProducerPrefixState / ConsumerPrefixState."""
        self.prefix_state = context

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        worker = getattr(self, "connector_worker", None)
        if worker is not None:
            worker.bind_connector_metadata(connector_metadata)
        if self.prefix_state is not None:
            self.prefix_state.bind_metadata(connector_metadata)

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        assert self.connector_worker is not None
        if hasattr(self.connector_worker, "get_transfer_results"):
            result = self.connector_worker.get_transfer_results()
            if (
                getattr(self, "kv_transfer_config", None) is not None
                and self.kv_transfer_config.kv_role == "kv_producer"
                and getattr(self.connector_worker, "pcp_rank", 0) > 0
                and not getattr(self.connector_worker, "pcp_dcp_sharded", False)
            ):
                result.finished_sending.clear()
        else:
            result = super().get_transfer_results(finished_req_ids)
        if self.prefix_state is not None:
            self.prefix_state.receive_results(result)
        return result

    def get_finished_count(self) -> int | None:
        kv_transfer_config = getattr(self, "kv_transfer_config", None) or getattr(
            self, "_kv_transfer_config", None
        )
        kv_role = getattr(kv_transfer_config, "kv_role", None)
        parallel_config = getattr(
            getattr(self, "_vllm_config", None), "parallel_config", None
        )
        if parallel_config is None:
            return None
        pcp_size = int(
            getattr(parallel_config, "prefill_context_parallel_size", 1) or 1
        )
        dcp_size = int(getattr(parallel_config, "decode_context_parallel_size", 1) or 1)
        pcp_dcp_sharded = pcp_size > 1 and dcp_size > 1
        if kv_role == "kv_producer" and pcp_size > 1 and not pcp_dcp_sharded:
            tp_size = int(getattr(parallel_config, "tensor_parallel_size", 1) or 1)
            pp_size = int(getattr(parallel_config, "pipeline_parallel_size", 1) or 1)
            return tp_size * pp_size
        return None

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
        kv_cache_scales: dict[str, torch.Tensor] | None = None,
    ) -> None:
        assert self.connector_worker is not None
        if kv_cache_scales is not None:
            self.connector_worker.register_kv_caches(kv_caches, kv_cache_scales)
        else:
            self.connector_worker.register_kv_caches(kv_caches)

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_xfer_handshake_metadata(metadata)

    def set_xfer_handshake_metadata_pp_aware(
        self, metadata: dict[tuple[int, int], KVConnectorHandshakeMetadata]
    ) -> None:
        if "set_xfer_handshake_metadata_pp_aware" in NixlBaseConnector.__dict__:
            return super().set_xfer_handshake_metadata_pp_aware(metadata)

        tp_size = self._vllm_config.parallel_config.tensor_parallel_size
        global_rank_metadata = {
            pp_rank * tp_size + tp_rank: rank_metadata
            for (pp_rank, tp_rank), rank_metadata in metadata.items()
        }
        self.set_xfer_handshake_metadata(global_rank_metadata)


class IluNixlPushConnector(IluNixlPushBaseConnector):
    """Push-based Iluvatar NIXL connector (chunked-bulk / non-layerwise)."""

    @property
    def watermark_inflight_loads(self) -> bool:
        return self._kv_transfer_config.is_kv_consumer

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        if vllm_config.parallel_config.decode_context_parallel_size > 1:
            raise ValueError(
                "IluNixlPushConnector does not support decode_context_parallel_size > 1."
            )
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = IluNixlPushConnectorScheduler(
                vllm_config, self.engine_id, kv_cache_config
            )
            self.connector_worker = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = IluNixlPushConnectorWorker(
                vllm_config, self.engine_id, kv_cache_config
            )
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def bind_gpu_block_pool(self, gpu_block_pool) -> None:
        super().bind_gpu_block_pool(gpu_block_pool)
        if self.connector_scheduler is not None:
            self.connector_scheduler._reg_block_pool = gpu_block_pool

    def build_connector_worker_meta(self):
        from .metadata import RegistrationSafety, merge_staging_state

        worker = self.connector_worker
        recovery = getattr(worker, "_recovery", None)
        events = set()
        if recovery is not None:
            while not recovery.safety.empty():
                rid, epoch, safe = recovery.safety.get_nowait()
                events.add((rid, epoch, worker._worker_global_rank, safe))
        drain = getattr(worker, "_drain_store_recovery_signals", None)
        if callable(drain):
            drained = drain()
            cancelled, expired = drained[0], drained[1]
            unsubmitted = drained[2] if len(drained) > 2 else set()
        else:
            cancelled = set(
                getattr(worker, "_store_recovery_cancelled_producers", ()) or ()
            )
            expired = set(
                getattr(worker, "_store_recovery_expired_registrations", ()) or ()
            )
            unsubmitted = set(
                getattr(worker, "_store_recovery_no_write_signals", ()) or ()
            )
        rank = getattr(worker, "_worker_global_rank", 0)
        if getattr(worker, "pcp_dcp_sharded", False):
            rank = rank * worker.pcp_size + worker.pcp_rank
        no_write = {(rid, rank) for rid in unsubmitted if isinstance(rid, str) and rid}
        retry_requests: set[tuple[str, str, int]] = set()
        failure_reasons: dict[str, str] = {}
        failure_epochs: dict[str, str] = {}
        staging_states: dict[str, str] = {}
        staging_state_ranks: dict[str, set[int]] = {}
        staging_state_entries: set[tuple[str, int, int, str]] = set()
        drain_evidence: set[tuple[str, str, int, str]] = set()
        generation_results: set[tuple[str, str, int, int, bool]] = set()
        recv_settled: set[tuple[str, str, int]] = set()
        recv_failed: set[tuple[str, str, int]] = set()
        worker_rank = int(getattr(worker, "_worker_global_rank", 0) or 0)
        retry_queue = getattr(recovery, "retry_requests", None)
        failure_queue = getattr(recovery, "retry_failures", None)
        settled_queue = getattr(recovery, "recv_settled", None)
        recv_failed_queue = getattr(recovery, "recv_failed", None)
        staging_queue = getattr(recovery, "staging_states", None)
        result_queue = getattr(worker, "_wr_results", None)
        if retry_queue is not None:
            while not retry_queue.empty():
                item = retry_queue.get_nowait()
                rid, epoch = item[0], item[1]
                rank = int(item[2]) if len(item) > 2 else 0
                if isinstance(rid, str) and rid and isinstance(epoch, str) and epoch:
                    retry_requests.add((rid, epoch, rank))
        if settled_queue is not None:
            while not settled_queue.empty():
                item = settled_queue.get_nowait()
                if isinstance(item, tuple) and len(item) >= 3:
                    rid, epoch, rank = item[0], item[1], int(item[2])
                    if (
                        isinstance(rid, str)
                        and rid
                        and isinstance(epoch, str)
                        and epoch
                    ):
                        recv_settled.add((rid, epoch, rank))
        if recv_failed_queue is not None:
            while not recv_failed_queue.empty():
                item = recv_failed_queue.get_nowait()
                if isinstance(item, tuple) and len(item) >= 3:
                    rid, epoch, rank = item[0], item[1], int(item[2])
                    if (
                        isinstance(rid, str)
                        and rid
                        and isinstance(epoch, str)
                        and epoch
                    ):
                        recv_failed.add((rid, epoch, rank))
        note_failed = getattr(worker, "_wr_note_failed_epoch", None)
        if failure_queue is not None:
            while not failure_queue.empty():
                item = failure_queue.get_nowait()
                if not isinstance(item, tuple) or len(item) < 3:
                    continue
                rid, _epoch, reason = item[0], item[1], item[2]
                if isinstance(rid, str) and rid:
                    failure_reasons[rid] = str(reason or "")
                    failure_epochs[rid] = str(_epoch or "")
                    if callable(note_failed):
                        note_failed(rid, str(_epoch or ""), str(reason or ""))
        if staging_queue is not None:
            while not staging_queue.empty():
                item = staging_queue.get_nowait()
                if not isinstance(item, tuple) or len(item) < 2:
                    continue
                rid, state = item[0], item[1]
                fence = item[2] if len(item) > 2 else 0
                if not isinstance(rid, str) or not rid:
                    continue
                if isinstance(fence, bool) or not isinstance(fence, int):
                    fence = 0
                norm_state = str(state or "blocked")
                old = staging_states.get(rid)
                staging_states[rid] = (
                    norm_state if old is None else merge_staging_state(old, norm_state)
                )
                staging_state_ranks.setdefault(rid, set()).add(worker_rank)
                staging_state_entries.add((rid, worker_rank, fence, norm_state))
        if result_queue is not None:
            while not result_queue.empty():
                item = result_queue.get_nowait()
                if isinstance(item, tuple) and len(item) == 5:
                    generation_results.add(item)
        ensure = getattr(worker, "_wr_ensure", None)
        if callable(ensure):
            ensure()
        snapshot_fn = getattr(worker, "_wr_failed_epochs_snapshot", None)
        state_fn = getattr(worker, "_wr_failed_epoch_state", None)
        if callable(snapshot_fn):
            failed_entries = snapshot_fn()
        else:
            failed_entries = []
            failed_epochs = getattr(worker, "_wr_failed_epochs", None)
            if isinstance(failed_epochs, dict):
                for rid, entry in failed_epochs.items():
                    if not isinstance(rid, str) or not rid:
                        continue
                    if not isinstance(entry, dict):
                        continue
                    failed_entries.append(
                        (
                            rid,
                            str(entry.get("epoch") or ""),
                            str(entry.get("reason") or ""),
                        )
                    )
        for rid, epoch, reason in failed_entries:
            if not isinstance(rid, str) or not rid:
                continue
            if reason:
                failure_reasons[rid] = reason
            if epoch:
                failure_epochs[rid] = epoch
            if callable(state_fn) and epoch:
                drain_evidence.add((rid, epoch, worker_rank, str(state_fn(rid, epoch))))
        if (
            not events
            and not cancelled
            and not expired
            and not no_write
            and not retry_requests
            and not failure_reasons
            and not staging_states
            and not generation_results
            and not staging_state_entries
            and not failure_epochs
            and not drain_evidence
            and not recv_settled
            and not recv_failed
        ):
            return None
        return RegistrationSafety(
            events,
            cancelled,
            expired,
            no_write,
            retry_requests,
            failure_reasons,
            staging_states,
            generation_results,
            staging_state_ranks,
            staging_state_entries,
            failure_epochs,
            drain_evidence,
            recv_settled,
            recv_failed,
        )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self.connector_worker, IluNixlPushConnectorWorker)
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_save(self) -> None:
        # vLLM calls this after model.forward has enqueued the entire prefill
        # chunk. Use that boundary as chunked-bulk's readiness fence.
        worker = self.connector_worker
        if worker is None:
            return
        if not worker._host_staging_producer:
            super().wait_for_save()
        worker.finish_chunked_bulk_forward()
