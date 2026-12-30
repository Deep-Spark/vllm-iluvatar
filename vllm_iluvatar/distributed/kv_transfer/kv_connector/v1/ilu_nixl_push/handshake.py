# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-phase Single-Owner NIXL handshake, leader PUSH_REG election, and peer replacement."""

from __future__ import annotations

import contextlib
import threading
import time
from concurrent.futures import Future, InvalidStateError
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
from typing import Any

import msgspec
import zmq
from vllm.distributed.kv_transfer.kv_connector.utils import EngineTransferInfo
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    PUSH_REG_NOTIF_PREFIX,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import zmq_ctx
from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_path

from vllm_iluvatar.models.glm5next.state_layout import (
    decode_state_metadata,
    is_glm5next_config,
)

from ..ilu_nixl_common.dsv41 import (
    pp_leader_for_remote_stage,
    resolve_wire_format_tags,
    tp_leader_for_remote,
    validate_producer_kv_bound,
    validate_wire_format_tags,
    wire_dsv41_layout,
)
from ..ilu_nixl_common.handshake_validation import validate_remote_num_blocks
from ..ilu_nixl_common.types import encode_push_reg_wire
from .lifecycle import PEER_ROUTE_TABLES, RemoteEngineSession, RemoteSessionState
from .metadata import (
    IluNixlPushAgentMetadata,
    IluNixlPushHandshakePayload,
    requires_glm_or_pp_topology_compat_hash,
)

logger = init_logger(__name__)
_PENDING_HANDSHAKE_LOCK_INIT = threading.Lock()


def is_nixl_peer_invalid_error(exc: BaseException) -> bool:
    """Return True when NIXL indicates a remote peer/agent is disconnected or invalidated."""
    cls_name = type(exc).__name__
    if cls_name in ("nixlRemoteDisconnectError", "nixlNotFoundError"):
        return True
    msg = str(exc)
    return "NIXL_ERR_REMOTE_DISCONNECT" in msg or "NIXL_ERR_NOT_FOUND" in msg


@dataclass
class _HandshakeInstallTask:
    """Phase-2 NIXL agent/dlist installation executed exclusively on ``nixl-push-writer``."""

    engine_id: str
    host: str
    port: int
    remote_tp_size: int
    remote_pp_size: int
    remote_pp_split: str
    notif_agents_only: bool
    fetched_ranks: list[tuple[int, int, int, IluNixlPushAgentMetadata]]
    done_future: Future[dict[int, str]]
    generation: int = 0


class _PeerInstall:
    """Undo one single-writer install, including allocations made by its failing rank."""

    # Tables touched by add_remote_agent before the rank map is published.
    engine_tables = (
        *PEER_ROUTE_TABLES,
        "dst_xfer_side_handles",
        "kv_caches_base_addr",
        "dst_num_blocks",
        "dst_region_num_blocks",
        "dst_region_group_ids",
        "dst_uses_region_group_mapping",
        "dst_region_mem_types",
        "tp_mappings",
    )

    def __init__(self, worker, engine_id):
        self.worker = worker
        self.engine_id = engine_id
        self.before = {}
        for name in self.engine_tables:
            table = getattr(worker, name, {})
            if engine_id in table:
                entry = table[engine_id]
                self.before[name] = (
                    copy(entry) if isinstance(entry, (dict, set)) else entry
                )
        self.source_block_sizes = set(
            getattr(worker, "src_xfer_handles_by_block_size", {})
        )
        self.source_splits = set(getattr(worker, "src_xfer_handles_by_tp_ratio", {}))
        self.dram_block_sizes = set(
            getattr(worker, "_dram_src_handles_by_block_size", {})
        )
        self.source_metadata_keys = {
            name: set(getattr(worker, name, {}))
            for name in (
                "src_blocks_data_by_block_size",
                "_desc_is_dram_by_block_size",
                "_desc_pos_by_block_size",
            )
        }
        self.installed_peers = set()
        self.published_peers = {
            peer for ranks in worker._remote_agents.values() for peer in ranks.values()
        }
        self.had_topology = False
        topology = getattr(worker, "transfer_topo", None)
        if topology is not None:
            try:
                topology.get_engine_info(engine_id)
                self.had_topology = True
            except KeyError:
                pass

    def rollback(self):
        w = self.worker
        engine_id = self.engine_id
        with ExitStack() as cleanup:
            # Run all dlist releases before removing peers, even when one release fails.
            for peer in self.installed_peers - self.published_peers:
                cleanup.callback(w.nixl_wrapper.remove_remote_agent, peer)
            old_dst = set(self.before.get("dst_xfer_side_handles", {}).values())
            for handle in (
                getattr(w, "dst_xfer_side_handles", {}).get(engine_id, {}).values()
            ):
                if handle not in old_dst and handle is not None:
                    cleanup.callback(w.nixl_wrapper.release_dlist_handle, handle)
            # Local handles are shared across engines. This single writer can only
            # remove keys created during its own install. A split may be half built.
            splits = getattr(w, "src_xfer_handles_by_tp_ratio", {})
            for key in splits.keys() - self.source_splits:
                for handle in splits.pop(key):
                    cleanup.callback(w.nixl_wrapper.release_dlist_handle, handle)
            blocks = getattr(w, "src_xfer_handles_by_block_size", {})
            for key in blocks.keys() - self.source_block_sizes:
                cleanup.callback(w.nixl_wrapper.release_dlist_handle, blocks.pop(key))
            dram = getattr(w, "_dram_src_handles_by_block_size", {})
            for key in dram.keys() - self.dram_block_sizes:
                cleanup.callback(w.nixl_wrapper.release_dlist_handle, dram.pop(key))
            for name, previous_keys in self.source_metadata_keys.items():
                table = getattr(w, name, {})
                for key in table.keys() - previous_keys:
                    del table[key]
            for name in self.engine_tables:
                table = getattr(w, name, None)
                if table is not None:
                    if name in self.before:
                        table[engine_id] = self.before[name]
                    else:
                        table.pop(engine_id, None)
            if not self.had_topology and getattr(w, "transfer_topo", None) is not None:
                w.transfer_topo.unregister_remote_engine(engine_id)


class HandshakeMixin:
    """Two-phase Single-Owner handshake, leader-only PUSH_REG/HB, and peer eviction."""

    def _writer_is_live(self) -> bool:
        t = getattr(self, "_push_writer_thread", None)
        return isinstance(t, threading.Thread) and t.is_alive()

    # --- P0-2 Leader Election for D -> P Control Plane (PUSH_REG & HB) - #

    def _is_tp_leader_for_remote(
        self, remote_tp_size: int, remote_dcp_size: int = 1
    ) -> bool:
        """Return True iff this D TP rank is the unique sender for its target P TP slice."""
        return tp_leader_for_remote(
            int(getattr(self, "tp_rank", 0)),
            int(getattr(self, "world_size", 1)),
            int(remote_tp_size),
            int(remote_dcp_size),
        )

    def _is_pp_leader_for_remote_stage(
        self, remote_pp_rank: int, remote_pp_split: str
    ) -> bool:
        """When a P PP stage straddles multiple D PP stages, only the first D stage sends."""
        if getattr(self, "pp_world_size", 1) <= 1 or not self.pp_split:
            return True
        if not remote_pp_split:
            return self.pp_rank == 0
        return pp_leader_for_remote_stage(
            self.pp_split,
            int(getattr(self, "pp_rank", 0)),
            remote_pp_split,
            int(remote_pp_rank),
            dsv41_layout=getattr(self, "dsv41_layout", None),
        )

    def _registration_stages(self, remote_pp_size, remote_pp_split):
        dsv41 = getattr(self, "dsv41_layout", None)
        kv_layer_end = getattr(dsv41, "kv_layer_end", None)
        if remote_pp_size == 1:
            # A control-only producer may still be explicitly asked to
            # handshake. Check MTP and codec compatibility on every TP peer
            # even though this rank owns no data-transfer edges.
            if getattr(self, "_empty_producer_rank", False):
                return [0]
            if remote_pp_split and dsv41 is not None:
                remote_pp_ranks = self._target_pp_ranks(
                    self.pp_split,
                    self.pp_rank,
                    remote_pp_split,
                    getattr(self, "layer_region_ids", None),
                    dsv41_layout=dsv41,
                    kv_layer_end=kv_layer_end,
                )
            else:
                remote_pp_ranks = [0]
        elif remote_pp_split:
            remote_pp_ranks = self._target_pp_ranks(
                self.pp_split,
                self.pp_rank,
                remote_pp_split,
                getattr(self, "layer_region_ids", None),
                dsv41_layout=dsv41,
                kv_layer_end=kv_layer_end,
            )
        elif remote_pp_size == self.pp_world_size:
            remote_pp_ranks = [self.pp_rank]
        else:
            raise RuntimeError(
                "IluNixlPush heterogeneous PP handshake requires "
                "the remote pp_split metadata."
            )
        return remote_pp_ranks

    def _registration_has_other_sender(self, data):
        try:
            leader = self._is_tp_leader_for_remote(
                int(data["remote_tp_size"]), int(data.get("remote_dcp_size", 1))
            )
        except ValueError:
            return False
        if not leader:
            return True
        if getattr(self, "pp_world_size", 1) <= 1 or not self.pp_split:
            return False
        # This is only a pre-handshake safety check on the model thread.
        # Leave invalid topology to the per-request async handshake failure.
        split = data.get("remote_pp_split", "")
        if not isinstance(split, str):
            return True
        if not split:
            cached = getattr(self, "_remote_pp_split_by_engine", {}).get(
                data.get("remote_engine_id", ""), ""
            )
            split = cached if isinstance(cached, str) else ""
        try:
            stages = self._registration_stages(
                int(data.get("remote_pp_size", 1)), split
            )
            return any(
                not self._is_pp_leader_for_remote_stage(stage, split)
                for stage in stages
            )
        except (RuntimeError, ValueError, TypeError, IndexError):
            return True

    # --- D-side PUSH_REG & Heartbeat (Single-Owner Writer Thread) ------ #

    def _send_registration_to_p(
        self,
        req_id: str,
        reg_data: dict[str, Any],
    ) -> None:
        recovery = getattr(self, "_recovery", None)
        if recovery is not None and not recovery.registration_current(reg_data):
            return
        remote_tp_size = int(reg_data["remote_tp_size"])
        remote_dcp_size = int(reg_data.get("remote_dcp_size", 1))
        try:
            is_tp_leader = self._is_tp_leader_for_remote(
                remote_tp_size, remote_dcp_size
            )
        except ValueError as exc:
            logger.error(
                "Rejecting unsupported heterogeneous PUSH_REG TP for %s: %s",
                req_id,
                exc,
            )
            if not (
                reg_data.get("cancel_active_recv")
                or reg_data.get("notify_release_only")
            ):
                self._failed_recv_reqs.put(req_id)
            return
        if not is_tp_leader and (
            recovery is None or recovery._allocation_epoch(reg_data) is None
        ):
            self._push_obs_stats().skipped_redundant_push_regs += 1
            return

        remote_engine_id = reg_data["remote_engine_id"]
        is_cancel_or_release = bool(
            reg_data.get("cancel_active_recv") or reg_data.get("notify_release_only")
        )
        session_check = getattr(self, "_session_accepts_work", None)
        if callable(session_check) and not session_check(remote_engine_id):
            with self._handshake_lock:
                retried = getattr(self, "_push_reg_retried_reqs", None)
                if isinstance(retried, set):
                    retried.discard(req_id)
            logger.warning(
                "Dropping PUSH_REG for request %s: remote engine %s is disconnecting.",
                req_id,
                remote_engine_id,
            )
            if not is_cancel_or_release:
                self._failed_recv_reqs.put(req_id)
            return
        remote_pp_size = int(reg_data.get("remote_pp_size", 1))
        remote_pp_split = reg_data.get("remote_pp_split", "") or ""
        fut = self._ensure_handshake(
            remote_engine_id,
            reg_data["remote_host"],
            int(reg_data["remote_port"]),
            remote_tp_size,
            remote_pp_size,
            remote_pp_split,
            notif_agents_only=True,
        )
        if fut is None:
            self._do_send_reg_notif(req_id, reg_data)
            return

        def _on_handshake(
            f,
            rid: str = req_id,
            rd: dict[str, Any] = reg_data,
            skip_fail_recv: bool = is_cancel_or_release,
        ):
            if recovery is not None and not recovery.registration_current(rd):
                return
            try:
                f.result()
            except Exception as e:
                with self._handshake_lock:
                    retried = getattr(self, "_push_reg_retried_reqs", None)
                    if isinstance(retried, set):
                        retried.discard(rid)
                self._log_failure(
                    failure_type="push_reg_handshake_failed",
                    req_id=rid,
                    error=e,
                )
                if not skip_fail_recv:
                    self._failed_recv_reqs.put(rid)
                return
            self._reg_send_inbox.put((rid, rd))
            self._push_writer_wake.set()

        fut.add_done_callback(_on_handshake)

    def _evict_invalidated_remote_engine(
        self,
        engine_id: str,
        *,
        exclude_req_id: str | None = None,
    ) -> bool:
        """Drop stale Python-side agent state after NIXL reports disconnect/not-found.

        Returns True if the stale state was evicted synchronously and the caller
        may immediately re-handshake; returns False if the session is already
        draining/stuck or eviction had to be deferred while live work drains.
        """
        if not engine_id:
            return False
        sessions = getattr(self, "_remote_sessions", None)
        if isinstance(sessions, dict):
            with getattr(self, "_session_lock", None) or contextlib.nullcontext():
                cur = sessions.get(engine_id)
                if cur is not None and cur.is_draining_or_stuck:
                    return False

        is_consumer = bool(getattr(self, "_is_consumer_role", False))
        has_live_work = False
        if not is_consumer:
            has_inflight_fn = getattr(self, "_has_inflight_sends_for_engine", None)
            if callable(has_inflight_fn) and bool(has_inflight_fn(engine_id)):
                has_live_work = True
        if not has_live_work:
            has_recvs_fn = getattr(self, "_has_pending_recvs_for_engine", None)
            if callable(has_recvs_fn):
                has_live_work = (
                    bool(has_recvs_fn(engine_id, exclude_req_id=exclude_req_id))
                    if exclude_req_id is not None
                    else bool(has_recvs_fn(engine_id))
                )
        if has_live_work:
            mark_inv = getattr(self, "_mark_remote_engine_invalidated", None)
            if callable(mark_inv):
                mark_inv(engine_id)
            return False

        self._cleanup_remote_engine(engine_id, log_eviction=False)
        if isinstance(sessions, dict):
            with getattr(self, "_session_lock", None) or contextlib.nullcontext():
                cur = sessions.get(engine_id)
                if cur is not None and cur.accepts_work:
                    cur.state = RemoteSessionState.CLOSED
        return True

    def _retry_invalidated_registration(self, req_id, reg_data) -> bool:
        """Re-handshake once, only before any address has been published."""
        if not self._evict_invalidated_remote_engine(
            reg_data["remote_engine_id"], exclude_req_id=req_id
        ):
            return False
        with self._handshake_lock:
            retried = self._push_reg_retried_reqs
            if req_id in retried:
                return False
            if len(retried) >= 4096:
                retried.clear()
            retried.add(req_id)
        self._send_registration_to_p(req_id, reg_data)
        return True

    def _do_send_reg_notif(self, req_id: str, reg_data: dict[str, Any]) -> None:
        engine_id = reg_data["remote_engine_id"]
        remote_tp_size = int(reg_data["remote_tp_size"])
        remote_pp_split = (
            reg_data.get("remote_pp_split", "")
            or getattr(self, "_remote_pp_split_by_engine", {}).get(engine_id, "")
            or ""
        )
        is_cancel_or_release = bool(
            reg_data.get("cancel_active_recv") or reg_data.get("notify_release_only")
        )
        with self._handshake_lock:
            retried_reqs = getattr(self, "_push_reg_retried_reqs", None)
            if not isinstance(retried_reqs, set):
                retried_reqs = set()
                self._push_reg_retried_reqs = retried_reqs
            agents = dict(self._remote_agents.get(engine_id) or {})
            if not agents:
                retried_reqs.discard(req_id)
        recovery = getattr(self, "_recovery", None)
        if recovery is not None:
            remote_dcp_size = int(reg_data.get("remote_dcp_size", 1))
            try:
                leader = self._is_tp_leader_for_remote(remote_tp_size, remote_dcp_size)
                send_ranks = {
                    key
                    for key in agents
                    if leader
                    and self._is_pp_leader_for_remote_stage(
                        key // max(remote_tp_size, 1), remote_pp_split
                    )
                }
            except (TypeError, ValueError, IndexError) as exc:
                logger.error(
                    "Rejecting unsupported heterogeneous PUSH_REG topology for %s: %s",
                    req_id,
                    exc,
                )
                with self._handshake_lock:
                    retried_reqs.discard(req_id)
                if not is_cancel_or_release:
                    self._failed_recv_reqs.put(req_id)
                return
            if recovery.start(reg_data, agents, send_ranks):
                return
        if not agents:
            logger.error(
                "No remote agents for engine %s; cannot send registration for %s",
                engine_id,
                req_id,
            )
            self.xfer_stats.record_failed_notification()
            if not is_cancel_or_release:
                self._failed_recv_reqs.put(req_id)
            return
        targets_to_send: list[tuple[int, str]] = []
        skipped_redundant = 0
        try:
            for remote_key, agent_name in agents.items():
                remote_pp_rank = remote_key // max(remote_tp_size, 1)
                if self._is_pp_leader_for_remote_stage(remote_pp_rank, remote_pp_split):
                    targets_to_send.append((remote_key, agent_name))
                else:
                    skipped_redundant += 1
        except (TypeError, ValueError, IndexError) as exc:
            logger.error(
                "Rejecting unsupported heterogeneous PUSH_REG topology for %s: %s",
                req_id,
                exc,
            )
            with self._handshake_lock:
                retried_reqs.discard(req_id)
            if not is_cancel_or_release:
                self._failed_recv_reqs.put(req_id)
            return
        if skipped_redundant:
            self._push_obs_stats().skipped_redundant_push_regs += skipped_redundant
        notif_msg = PUSH_REG_NOTIF_PREFIX + encode_push_reg_wire(reg_data)
        sent_any = False
        for remote_key, agent_name in targets_to_send:
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
                sent_any = True
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_notif_failed",
                    req_id=req_id,
                    error=e,
                    remote_rank=remote_key,
                )
                self.xfer_stats.record_failed_notification()
                can_fast_fail = not sent_any and not is_cancel_or_release
                if is_nixl_peer_invalid_error(e):
                    if can_fast_fail:
                        logger.warning(
                            "Evicting invalidated remote engine %s after PUSH_REG "
                            "send_notif failure for request %s: %s",
                            engine_id,
                            req_id,
                            e,
                        )
                        if self._retry_invalidated_registration(req_id, reg_data):
                            return
                    else:
                        logger.warning(
                            "Scheduling disconnect drain for invalidated remote "
                            "engine %s after partial/control PUSH_REG failure "
                            "for request %s (sent_any=%s, cancel_or_release=%s): %s",
                            engine_id,
                            req_id,
                            sent_any,
                            is_cancel_or_release,
                            e,
                        )
                        mark_inv = getattr(
                            self, "_mark_remote_engine_invalidated", None
                        )
                        if callable(mark_inv):
                            mark_inv(engine_id)
                with self._handshake_lock:
                    retried_reqs.discard(req_id)
                if can_fast_fail:
                    self._failed_recv_reqs.put(req_id)
                return
        with self._handshake_lock:
            retried_reqs.discard(req_id)

    def _send_heartbeats(self, metadata) -> None:
        """P1-2 Single-Owner: enqueue heartbeats for ``nixl-push-writer`` (zero main-thread NIXL calls)."""
        hb_map = getattr(metadata, "heartbeat_by_engine", None)
        if not hb_map:
            return
        if not self._writer_is_live():
            for engine_id, hb_info in hb_map.items():
                self._writer_send_heartbeat(engine_id, hb_info)
            return
        for engine_id, hb_info in hb_map.items():
            try:
                is_leader = self._is_tp_leader_for_remote(
                    int(hb_info.tp_size), int(getattr(hb_info, "dcp_size", 1))
                )
            except ValueError as exc:
                logger.error(
                    "Rejecting unsupported heterogeneous heartbeat TP for %s: %s",
                    engine_id,
                    exc,
                )
                continue
            if not is_leader:
                continue
            self._hb_send_inbox.put((engine_id, hb_info))
        self._push_writer_wake.set()

    def _writer_send_heartbeat(self, engine_id: str, hb_info: Any) -> None:
        if not hb_info.req_ids:
            return
        session_check = getattr(self, "_session_accepts_work", None)
        if callable(session_check) and not session_check(engine_id):
            return
        try:
            is_leader = self._is_tp_leader_for_remote(
                int(hb_info.tp_size), int(getattr(hb_info, "dcp_size", 1))
            )
        except ValueError as exc:
            logger.error(
                "Rejecting unsupported heterogeneous heartbeat TP for %s: %s",
                engine_id,
                exc,
            )
            return
        if not is_leader:
            return
        fut = self._ensure_handshake(
            engine_id,
            hb_info.host,
            int(hb_info.port),
            int(hb_info.tp_size),
            int(getattr(hb_info, "pp_size", 1)),
            getattr(hb_info, "pp_split", "") or "",
            notif_agents_only=True,
        )
        if fut is not None:
            # Re-deliver first heartbeat immediately upon handshake completion
            # instead of dropping it until the next 5s heartbeat tick!
            def _on_hb_hs(f, eid: str = engine_id, info: Any = hb_info) -> None:
                if f.exception() is not None:
                    return
                if hasattr(self, "_hb_send_inbox") and self._writer_is_live():
                    self._hb_send_inbox.put((eid, info))
                    self._push_writer_wake.set()

            fut.add_done_callback(_on_hb_hs)
            return

        hb_msg = ("HB:" + ",".join(hb_info.req_ids)).encode()
        remote_tp_size = int(hb_info.tp_size)
        remote_pp_split = (
            getattr(hb_info, "pp_split", "")
            or getattr(self, "_remote_pp_split_by_engine", {}).get(engine_id, "")
            or ""
        )
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        targets_to_send: list[str] = []
        try:
            for remote_key, agent_name in agents.items():
                remote_pp_rank = remote_key // max(remote_tp_size, 1)
                if self._is_pp_leader_for_remote_stage(remote_pp_rank, remote_pp_split):
                    targets_to_send.append(agent_name)
        except (TypeError, ValueError, IndexError) as exc:
            logger.error(
                "Rejecting unsupported heterogeneous heartbeat topology for %s: %s",
                engine_id,
                exc,
            )
            return
        for agent_name in targets_to_send:
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=hb_msg)
            except Exception as e:
                logger.debug(
                    "Failed to send heartbeat to engine %s",
                    engine_id,
                    exc_info=True,
                )
                if is_nixl_peer_invalid_error(e):
                    logger.warning(
                        "Evicting invalidated remote engine %s after heartbeat "
                        "send_notif failure: %s",
                        engine_id,
                        e,
                    )
                    self._evict_invalidated_remote_engine(engine_id)
                    break

    def _send_pending_recv_notifs(self, req_id: str) -> None:
        """Route any deferred recv notifications through ``nixl-push-writer``."""
        pending = self._pending_recv_notifs.pop(req_id, None)
        if not pending:
            return
        if self._writer_is_live() and hasattr(self, "_raw_notif_send_inbox"):
            for agent_name, notif_id in pending:
                self._raw_notif_send_inbox.put((agent_name, notif_id))
            self._push_writer_wake.set()
            return
        for agent_name, notif_id in pending:
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    req_id=req_id,
                    error=e,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()

    # --- Two-Phase Handshake (ZMQ on Initiator -> NIXL Install on Writer) #

    def _fetch_and_validate_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
        remote_pp_size: int = 1,
        *,
        remote_pp_split: str = "",
    ) -> list[tuple[int, int, int, IluNixlPushAgentMetadata]]:
        """Phase 1 (pure ZMQ + msgpack + validation): zero ``nixl_wrapper`` C++ calls."""
        assert self.transfer_topo is not None
        remote_tp_ranks = self.transfer_topo.handshake_target_ranks(remote_tp_size)
        remote_pp_ranks = self._registration_stages(remote_pp_size, remote_pp_split)

        fetched: list[tuple[int, int, int, IluNixlPushAgentMetadata]] = []
        path = make_zmq_path("tcp", host, port)
        assert isinstance(self.xfer_handshake_metadata, IluNixlPushHandshakePayload)
        local_depth = self.xfer_handshake_metadata.mtp_depth
        handshake_decoder = msgspec.msgpack.Decoder(IluNixlPushHandshakePayload)
        metadata_decoder = msgspec.msgpack.Decoder(IluNixlPushAgentMetadata)

        with zmq_ctx(zmq.REQ, path) as sock:
            for remote_pp_rank in remote_pp_ranks:
                for remote_tp_rank in remote_tp_ranks:
                    remote_key = remote_pp_rank * remote_tp_size + remote_tp_rank
                    if self._handshake_uses_pp_tuple_protocol:
                        msg = msgspec.msgpack.encode(
                            (GET_META_MSG, remote_pp_rank, remote_tp_rank)
                        )
                    else:
                        msg = msgspec.msgpack.encode((GET_META_MSG, remote_key))
                    sock.setsockopt(zmq.RCVTIMEO, 5000)
                    sock.send(msg)
                    if self._handshake_uses_pp_tuple_protocol:
                        reply_parts = sock.recv_multipart()
                        if len(reply_parts) != 2:
                            raise RuntimeError(
                                "Expected NIXL metadata and clock-offset reply, "
                                f"received {len(reply_parts)} frame(s)."
                            )
                        handshake_bytes = reply_parts[0]
                        msgspec.msgpack.decode(reply_parts[1], type=float)
                    else:
                        handshake_bytes = sock.recv()

                    try:
                        handshake_payload = handshake_decoder.decode(handshake_bytes)
                    except (msgspec.DecodeError, msgspec.ValidationError) as e:
                        raise RuntimeError(
                            "Failed to decode IluNixlPushHandshakePayload. This "
                            "likely indicates an incompatible connector version. "
                            f"Error: {e}"
                        ) from e

                    # Heterogeneous PP may bypass the hash, never the MTP check.
                    if handshake_payload.mtp_depth != local_depth:
                        raise RuntimeError(
                            f"IluNixlPush MTP depth mismatch: local={local_depth}, "
                            f"remote={handshake_payload.mtp_depth} "
                            f"(engine={expected_engine_id}, pp={remote_pp_rank}, "
                            f"tp={remote_tp_rank}). Set the same MTP depth on "
                            "prefill and decode (0 means disabled)."
                        )

                    host_staging = getattr(self, "_host_staging_producer", False)
                    hetero_enabled = bool(
                        getattr(
                            getattr(self, "_hetero_cfg", None),
                            "enabled",
                            False,
                        )
                    )
                    local_layout = getattr(self, "dsv41_layout", None)
                    local_main_fmt, local_idx_layout = resolve_wire_format_tags(
                        local_layout,
                        host_staging_producer=host_staging,
                        hetero_enabled=hetero_enabled,
                        vllm_config=getattr(self, "vllm_config", None),
                    )
                    requires_compat = validate_wire_format_tags(
                        wire_dsv41_layout(
                            local_layout,
                            host_staging_producer=host_staging,
                            hetero_enabled=hetero_enabled,
                        ),
                        remote_engine_id=expected_engine_id,
                        remote_main_kv_format=handshake_payload.main_kv_format,
                        remote_indexer_kv_layout=handshake_payload.indexer_kv_layout,
                        local_main_kv_format=local_main_fmt,
                        local_indexer_kv_layout=local_idx_layout,
                        vllm_config=getattr(self, "vllm_config", None),
                    )

                    assert self.compat_hash is not None
                    strict_pp_agnostic_compat = (
                        not self._hetero_cfg.enabled
                        and requires_glm_or_pp_topology_compat_hash(
                            getattr(self, "vllm_config", None)
                        )
                    )
                    heterogeneous_pp_hma = (
                        getattr(self, "_is_hma_required", False)
                        and bool(remote_pp_split)
                        and remote_pp_split != self.pp_split
                    ) or self._hetero_cfg.enabled
                    if (
                        (
                            self.enforce_compat_hash
                            or requires_compat
                            or strict_pp_agnostic_compat
                        )
                        and handshake_payload.compatibility_hash != self.compat_hash
                        and (
                            not heterogeneous_pp_hma
                            or requires_compat
                            or strict_pp_agnostic_compat
                        )
                    ):
                        raise RuntimeError(
                            "NIXL compatibility hash mismatch. "
                            f"Local: {self.compat_hash}, "
                            f"Remote: {handshake_payload.compatibility_hash}."
                        )

                    try:
                        metadata = metadata_decoder.decode(
                            decode_state_metadata(
                                self.vllm_config, handshake_payload.agent_metadata_bytes
                            )
                        )
                    except (msgspec.DecodeError, msgspec.ValidationError) as e:
                        raise RuntimeError(
                            f"Failed to decode IluNixlPushAgentMetadata. Error: {e}"
                        ) from e

                    if metadata.main_kv_format != handshake_payload.main_kv_format:
                        raise RuntimeError(
                            "Remote NIXL main KV format tag disagrees with "
                            f"agent metadata for engine {expected_engine_id}: "
                            f"envelope={handshake_payload.main_kv_format}, "
                            f"agent={metadata.main_kv_format}"
                        )
                    if metadata.engine_id != expected_engine_id:
                        raise RuntimeError(
                            "Remote NIXL agent engine ID mismatch. "
                            f"Expected {expected_engine_id}, "
                            f"received {metadata.engine_id}."
                        )
                    if hasattr(self, "_validate_remote_parallel_config"):
                        self._validate_remote_parallel_config(metadata)
                    self._validate_wire_compatibility(metadata)
                    fetched.append(
                        (remote_key, remote_pp_rank, remote_tp_rank, metadata)
                    )
        return fetched

    def _install_fetched_handshake(
        self,
        *,
        engine_id: str,
        host: str,
        port: int,
        remote_tp_size: int,
        remote_pp_size: int,
        notif_agents_only: bool,
        fetched_ranks: list[tuple[int, int, int, IluNixlPushAgentMetadata]],
        generation: int = 0,
    ) -> dict[int, str]:
        """Phase 2: register NIXL remote agents & prepped dlists (runs on writer when live)."""
        if generation > 0:
            sessions = getattr(self, "_remote_sessions", None)
            session_lock = getattr(self, "_session_lock", None)
            if isinstance(sessions, dict):
                if session_lock is not None:
                    with session_lock:
                        cur = sessions.get(engine_id)
                        stale = (
                            cur is None
                            or cur.generation != generation
                            or not cur.accepts_work
                        )
                else:
                    cur = sessions.get(engine_id)
                    stale = (
                        cur is None
                        or cur.generation != generation
                        or not cur.accepts_work
                    )
                if stale:
                    raise RuntimeError(
                        f"Aborted stale handshake install for engine {engine_id} "
                        f"(generation={generation}); peer disconnected during handshake."
                    )

        # Rank-local state layouts can differ even when the envelope agrees.
        # Preflight the complete batch before any rank installs a native peer.
        if (
            is_glm5next_config(getattr(self, "vllm_config", None))
            and not notif_agents_only
            and not getattr(self, "_empty_producer_rank", False)
        ):
            expected_blocks = getattr(self, "dst_num_blocks", {}).get(engine_id)
            for _, pp_rank, _, metadata in fetched_ranks:
                expected_blocks = validate_remote_num_blocks(
                    expected_blocks, metadata.num_blocks
                )
                self._preflight_glm_peer_regions(metadata, pp_rank, remote_tp_size)

        install = _PeerInstall(self, engine_id)
        existing = self._remote_agents.get(engine_id, {})
        remote_rank_to_agent_name = {}
        try:
            for remote_key, remote_pp_rank, remote_tp_rank, metadata in fetched_ranks:
                if remote_key in existing:
                    remote_rank_to_agent_name[remote_key] = existing[remote_key]
                    continue
                if notif_agents_only:
                    name = self._add_notif_only_remote_agent(
                        metadata,
                        remote_tp_size,
                        getattr(metadata, "dcp_size", 1),
                    )
                else:
                    name = self.add_remote_agent(
                        metadata,
                        remote_tp_rank,
                        remote_tp_size,
                        remote_pp_rank,
                        remote_pp_size,
                        install.installed_peers.add,
                    )
                install.installed_peers.add(name)
                remote_rank_to_agent_name[remote_key] = name
        except Exception:
            install.rollback()
            raise

        with self._handshake_lock:
            recovery = getattr(self, "_recovery", None)
            if recovery is not None:
                capabilities = recovery.peers.setdefault(engine_id, {})
                writers = recovery.peer_writers.setdefault(engine_id, set())
                supports_write_recovery = bool(
                    getattr(self, "_write_recovery_enabled", False)
                    and fetched_ranks
                    and all(
                        getattr(meta, "supports_write_recovery", False)
                        for _, _, _, meta in fetched_ranks
                    )
                )
                if supports_write_recovery:
                    recovery.write_recovery_peers[engine_id] = True
                else:
                    recovery.write_recovery_peers.pop(engine_id, None)
                for key, _, _, meta in fetched_ranks:
                    writer = getattr(meta, "registration_writer", True)
                    if getattr(meta, "supports_sequenced_registration_ack", False):
                        capabilities[key] = writer
                    else:
                        capabilities.pop(key, None)
                    if writer and not (
                        getattr(meta, "swa_bounded_replay", False)
                        and not meta.block_lens
                    ):
                        writers.add(key)
                    else:
                        writers.discard(key)
                logger.info(
                    "PUSH_REG peer=%s generation=%d ranks=%s capability=%s",
                    engine_id,
                    generation,
                    sorted(remote_rank_to_agent_name),
                    recovery.peers[engine_id],
                )
            self._remote_agents[engine_id] = {**existing, **remote_rank_to_agent_name}
            self._engine_last_active[engine_id] = time.perf_counter()
            self._track_remote_engine_replacement(
                engine_id,
                host,
                port,
                notif_agents_only=notif_agents_only,
            )

        sessions = getattr(self, "_remote_sessions", None)
        session_lock = getattr(self, "_session_lock", None)
        if isinstance(sessions, dict):
            if session_lock is not None:
                with session_lock:
                    cur = sessions.get(engine_id)
                    if (
                        cur is not None
                        and (generation == 0 or cur.generation == generation)
                        and cur.accepts_work
                    ):
                        cur.activate()
            else:
                cur = sessions.get(engine_id)
                if (
                    cur is not None
                    and (generation == 0 or cur.generation == generation)
                    and cur.accepts_work
                ):
                    cur.activate()
        return remote_rank_to_agent_name

    def _get_pending_handshake_install_state(
        self,
    ) -> tuple[threading.Lock, set[Future[dict[int, str]]]]:
        lock = getattr(self, "_pending_handshake_install_lock", None)
        futures = getattr(self, "_pending_handshake_install_futures", None)
        if lock is None or futures is None:
            with _PENDING_HANDSHAKE_LOCK_INIT:
                lock = getattr(self, "_pending_handshake_install_lock", None)
                if lock is None:
                    lock = threading.Lock()
                    self._pending_handshake_install_lock = lock
                futures = getattr(self, "_pending_handshake_install_futures", None)
                if futures is None:
                    futures = set()
                    self._pending_handshake_install_futures = futures
        return lock, futures

    def _track_pending_handshake_future(self, fut: Future[dict[int, str]]) -> None:
        lock, futures = self._get_pending_handshake_install_state()
        with lock:
            futures.add(fut)

    def _untrack_pending_handshake_future(self, fut: Future[dict[int, str]]) -> None:
        lock, futures = self._get_pending_handshake_install_state()
        with lock:
            futures.discard(fut)

    def _resolve_handshake_install_future(
        self,
        fut: Future[dict[int, str]],
        *,
        result: dict[int, str] | None = None,
        exc: BaseException | None = None,
    ) -> bool:
        try:
            if fut.done():
                return False
            try:
                if exc is not None:
                    fut.set_exception(exc)
                else:
                    assert result is not None
                    fut.set_result(result)
                return True
            except InvalidStateError:
                return False
        finally:
            self._untrack_pending_handshake_future(fut)

    def _fail_pending_handshake_futures(self, exc: BaseException) -> None:
        lock, futures = self._get_pending_handshake_install_state()
        with lock:
            pending = list(futures)
            futures.clear()
        for fut in pending:
            if not fut.done():
                with contextlib.suppress(InvalidStateError):
                    fut.set_exception(exc)

    def _nixl_handshake(
        self,
        host: str,
        port: int,
        remote_tp_size: int,
        expected_engine_id: str,
        remote_pp_size: int = 1,
        notif_agents_only: bool = False,
        *,
        remote_pp_split: str = "",
        generation: int = 0,
    ) -> dict[int, str]:
        if getattr(self, "_nixl_shutting_down", False):
            raise RuntimeError(
                f"Aborted handshake for engine {expected_engine_id}: "
                "NIXL shutdown in progress."
            )
        fetched = self._fetch_and_validate_handshake(
            host,
            port,
            remote_tp_size,
            expected_engine_id,
            remote_pp_size=remote_pp_size,
            remote_pp_split=remote_pp_split,
        )
        lock = (
            self._get_nixl_lifecycle_lock()
            if hasattr(self, "_get_nixl_lifecycle_lock")
            else contextlib.nullcontext()
        )
        done_fut: Future[dict[int, str]] | None = None
        with lock:
            if getattr(self, "_nixl_shutting_down", False):
                raise RuntimeError(
                    f"Aborted handshake install for engine {expected_engine_id}: "
                    "NIXL shutdown in progress."
                )
            if self._writer_is_live() and hasattr(self, "_handshake_install_inbox"):
                done_fut = Future()
                self._track_pending_handshake_future(done_fut)
                self._handshake_install_inbox.put(
                    _HandshakeInstallTask(
                        engine_id=expected_engine_id,
                        host=host,
                        port=port,
                        remote_tp_size=remote_tp_size,
                        remote_pp_size=remote_pp_size,
                        remote_pp_split=remote_pp_split,
                        notif_agents_only=notif_agents_only,
                        fetched_ranks=fetched,
                        done_future=done_fut,
                        generation=generation,
                    )
                )
                self._push_writer_wake.set()
            else:
                return self._install_fetched_handshake(
                    engine_id=expected_engine_id,
                    host=host,
                    port=port,
                    remote_tp_size=remote_tp_size,
                    remote_pp_size=remote_pp_size,
                    notif_agents_only=notif_agents_only,
                    fetched_ranks=fetched,
                    generation=generation,
                )
        # Wait outside _nixl_lifecycle_lock so shutdown() can pass its barrier
        # and fail any queued or in-flight task without deadlocking.
        try:
            return done_fut.result()
        finally:
            self._untrack_pending_handshake_future(done_fut)

    def _complete_handshake(
        self,
        engine_id: str,
        host: str,
        port: int,
        tp_size: int,
        pp_size: int,
        pp_split: str,
        notif_agents_only: bool,
        generation: int = 0,
    ) -> dict[int, str]:
        return self._nixl_handshake(
            host,
            port,
            tp_size,
            engine_id,
            remote_pp_size=pp_size,
            remote_pp_split=pp_split,
            notif_agents_only=notif_agents_only,
            generation=generation,
        )

    def _ensure_handshake(
        self,
        engine_id: str,
        host: str,
        port: int,
        tp_size: int,
        pp_size: int = 1,
        pp_split: str = "",
        notif_agents_only: bool = False,
    ):
        self._evict_stale_engines()
        generation = 0
        sessions = getattr(self, "_remote_sessions", None)
        session_lock = getattr(self, "_session_lock", None)
        if isinstance(sessions, dict):

            def _acquire_session() -> tuple[int, RemoteEngineSession | None]:
                cur = sessions.get(engine_id)
                if cur is not None and cur.is_draining_or_stuck:
                    return -1, cur
                if cur is None or cur.state == RemoteSessionState.CLOSED:
                    gens = getattr(self, "_engine_generations", None)
                    if not isinstance(gens, dict):
                        gens = {}
                        self._engine_generations = gens
                    gen = gens.get(engine_id, 0) + 1
                    gens[engine_id] = gen
                    role = getattr(self, "_session_role", "producer")
                    cur = RemoteEngineSession(
                        engine_id=engine_id,
                        generation=gen,
                        role=role,
                    )
                    sessions[engine_id] = cur
                return cur.generation, cur

            if session_lock is not None:
                with session_lock:
                    generation, cur_session = _acquire_session()
            else:
                generation, cur_session = _acquire_session()

            if generation < 0 and cur_session is not None:
                logger.warning(
                    "Rejecting handshake for engine %s while generation %s is %s",
                    engine_id,
                    cur_session.generation,
                    cur_session.state.name,
                )
                rejected_fut: Future[dict[int, str]] = Future()
                rejected_fut.set_exception(
                    RuntimeError(
                        f"Remote engine {engine_id} generation "
                        f"{cur_session.generation} is {cur_session.state.name}"
                    )
                )
                return rejected_fut

        with self._handshake_lock:
            if engine_id in self._remote_agents:
                if isinstance(sessions, dict):
                    if session_lock is not None:
                        with session_lock:
                            cur = sessions.get(engine_id)
                            if cur is not None and cur.accepts_work:
                                cur.activate()
                    else:
                        cur = sessions.get(engine_id)
                        if cur is not None and cur.accepts_work:
                            cur.activate()
                return None
            fut = self._handshake_futures.get(engine_id)
            fut_gens = getattr(self, "_handshake_future_gens", None)
            if not isinstance(fut_gens, dict):
                fut_gens = {}
                self._handshake_future_gens = fut_gens
            if fut is not None and (
                generation == 0 or fut_gens.get(engine_id) == generation
            ):
                return fut
            fut = self._handshake_initiation_executor.submit(
                self._complete_handshake,
                engine_id,
                host,
                port,
                tp_size,
                pp_size,
                pp_split,
                notif_agents_only,
                generation,
            )
            self._handshake_futures[engine_id] = fut
            fut_gens[engine_id] = generation

            def done_callback(f, eid=engine_id):
                with self._handshake_lock:
                    if self._handshake_futures.get(eid) is f:
                        self._handshake_futures.pop(eid, None)
                        fut_gens.pop(eid, None)
                if (error := f.exception()) is not None:
                    self._log_failure(
                        failure_type="handshake_setup_failed",
                        req_id=None,
                        error=error,
                        remote_engine_id=eid,
                    )
                    if hasattr(self.xfer_stats, "record_failed_handshake"):
                        self.xfer_stats.record_failed_handshake()

            fut.add_done_callback(done_callback)
            return fut

    def _add_notif_only_remote_agent(
        self,
        metadata: IluNixlPushAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
    ) -> str:
        assert self.transfer_topo is not None
        remote_block_len = (
            metadata.block_lens[0]
            if metadata.block_lens
            else (self.block_len_per_layer[0] if self.block_len_per_layer else 0)
        )
        self.transfer_topo.register_remote_engine(
            metadata.engine_id,
            EngineTransferInfo(
                remote_tp_size=remote_tp_size,
                remote_block_size=metadata.block_size,
                remote_block_len=remote_block_len,
                remote_physical_blocks_per_logical=(
                    metadata.physical_blocks_per_logical_kv_block
                ),
                remote_dcp_size=remote_dcp_size,
            ),
        )
        if hasattr(self, "_remote_pp_split_by_engine"):
            self._remote_pp_split_by_engine.setdefault(
                metadata.engine_id, metadata.pp_split
            )
        if not hasattr(self, "_remote_kv_layer_end_by_engine"):
            self._remote_kv_layer_end_by_engine = {}
        self._remote_kv_layer_end_by_engine.setdefault(
            metadata.engine_id, getattr(metadata, "kv_layer_end", None)
        )
        if not hasattr(self, "_remote_supports_block_starts"):
            self._remote_supports_block_starts = {}
        self._remote_supports_block_starts.setdefault(
            metadata.engine_id,
            bool(getattr(metadata, "supports_remote_block_starts", False)),
        )
        return self.nixl_wrapper.add_remote_agent(metadata.agent_metadata)

    def _validate_wire_compatibility(
        self, nixl_agent_meta: IluNixlPushAgentMetadata
    ) -> None:
        validate_producer_kv_bound(
            getattr(self, "dsv41_layout", None),
            getattr(nixl_agent_meta, "kv_layer_end", None),
        )
        if not self._hetero_cfg.enabled:
            return
        expected_dtype = self._hetero_cfg.decode_cache_dtype
        if nixl_agent_meta.wire_cache_dtype != expected_dtype:
            raise RuntimeError(
                "Heterogeneous dtype wire mismatch: host pool is laid out for "
                f"{expected_dtype!r} but remote {nixl_agent_meta.engine_id} "
                f"reports {nixl_agent_meta.wire_cache_dtype!r}"
            )

    # --- Peer Replacement & Single-Owner Engine Teardown --------------- #

    def _track_remote_engine_replacement(
        self,
        engine_id: str,
        host: str,
        port: int,
        *,
        notif_agents_only: bool = False,
    ) -> None:
        if not hasattr(self, "_push_engine_by_address"):
            self._push_engine_by_address = {}
        key = (host, int(port), bool(notif_agents_only))
        previous = self._push_engine_by_address.get(key)
        self._push_engine_by_address[key] = engine_id
        if hasattr(self, "_engine_by_address"):
            self._engine_by_address[(host, int(port))] = engine_id
        if previous is None or previous == engine_id:
            return
        logger.info(
            "Remote push peer at %s:%d (notif_only=%s) changed from %s to %s.",
            host,
            int(port),
            notif_agents_only,
            previous,
            engine_id,
        )

    def _engines_with_inflight_transfers(self) -> set[str]:
        busy: set[str] = {
            meta.remote.engine_id
            for meta in getattr(self, "_recving_metadata", {}).values()
            if meta.remote is not None
        }
        reg_inbox = getattr(self, "_reg_send_inbox", None)
        def_inbox = getattr(self, "_deferred_push_inbox", None)
        if (reg_inbox is not None and not reg_inbox.empty()) or (
            def_inbox is not None and not def_inbox.empty()
        ):
            with self._handshake_lock:
                busy.update(self._remote_agents.keys())
            return busy

        send_lock = getattr(self, "_sending_transfers_lock", None)
        if send_lock is not None:
            with send_lock:
                for eid in getattr(self, "_inflight_send_engines", {}).values():
                    if eid:
                        busy.add(eid)

        for reg in list(getattr(self, "_pending_d_registrations", {}).values()):
            if isinstance(reg, dict) and (eid := reg.get("decode_engine_id")):
                busy.add(eid)

        chunk_lock = getattr(self, "_chunk_lock", None)
        if chunk_lock is not None:
            with chunk_lock:
                for cm in self._chunk_pending.values():
                    if cm.decode_engine_id:
                        busy.add(cm.decode_engine_id)
                for plan in self._chunk_plans.values():
                    if plan.decode_engine_id:
                        busy.add(plan.decode_engine_id)
                for reg in getattr(self, "_chunk_registrations", {}).values():
                    if isinstance(reg, dict) and (eid := reg.get("decode_engine_id")):
                        busy.add(eid)
        return busy

    def _schedule_or_run_engine_eviction(
        self, engine_id: str, *, log_eviction: bool
    ) -> None:
        if self._writer_is_live() and hasattr(self, "_evict_engine_inbox"):
            pending = getattr(self, "_pending_engine_evictions", None)
            if pending is not None:
                if engine_id in pending:
                    return
                pending.add(engine_id)
            self._evict_engine_inbox.put((engine_id, log_eviction))
            self._push_writer_wake.set()
            return
        self._cleanup_remote_engine(engine_id, log_eviction=log_eviction)
        if not log_eviction:
            logger.info(
                "Released NIXL state for replaced remote engine %s.",
                engine_id,
            )

    def _evict_stale_engines(self) -> None:
        """P1-2 Single-Owner: route TTL eviction onto ``nixl-push-writer`` when live."""
        ttl = getattr(self, "_engine_ttl", 0.0)
        if ttl <= 0:
            return
        now = time.perf_counter()
        busy = self._engines_with_inflight_transfers()
        for eid, last_active in list(self._engine_last_active.items()):
            if now - last_active > ttl and eid not in busy:
                self._schedule_or_run_engine_eviction(eid, log_eviction=True)

    def _cleanup_replaced_remote_engines(self) -> None:
        push_by_addr = getattr(self, "_push_engine_by_address", None)
        if not push_by_addr:
            return
        with self._handshake_lock:
            if getattr(self, "_handshake_futures", None):
                return
            replaced = set(self._remote_agents.keys()) - set(push_by_addr.values())
        if not replaced:
            return
        busy = self._engines_with_inflight_transfers()
        for engine_id in replaced - busy:
            self._schedule_or_run_engine_eviction(engine_id, log_eviction=False)
