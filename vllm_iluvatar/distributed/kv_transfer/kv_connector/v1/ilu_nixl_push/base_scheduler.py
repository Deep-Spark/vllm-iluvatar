# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side PP and DeepSeek-V4.1 extensions for the Ilu NIXL Push connector."""

import contextlib
import queue
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import msgspec
import zmq
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import zmq_ctx
from vllm.logger import init_logger
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    UniformTypeKVCacheSpecs,
)

from ..ilu_nixl_common.dsv41 import (
    compute_prefix_replay_alignment,
    resolve_dsv41_layout,
    validate_decode_pp_split,
)
from ..ilu_nixl_common.pd_handoff import check_pd_connector_support
from ..ilu_nixl_common.remote_decode import (
    compute_batch_all_remote_decode,
    discard_request_remote_decode,
    record_request_remote_decode,
)
from .lifecycle import MAX_OBSERVED_TEARDOWN_IDS
from .metadata import (
    DISCONNECT_ALL_ENGINE_ID,
    TEARDOWN_COMPLETE_MSG,
    TEARDOWN_RESULT_FAILED,
    TEARDOWN_RESULT_OK,
    WORKER_CTRL_REGISTER_MSG,
    WORKER_CTRL_REGISTERED_REPLY,
    HeartbeatInfo,
    IluNixlPushConnectorMetadata,
)
from .recovery import REG_RELAY, forward_registration

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

_TEARDOWN_RESULT_OK = TEARDOWN_RESULT_OK
_TEARDOWN_RESULT_FAILED = TEARDOWN_RESULT_FAILED


def _parse_disconnect_payload(payload: object) -> tuple[str, int]:
    """Accept ``vllm-router`` v1 ``[engine_id, teardown_id]`` or a bare engine id."""
    if isinstance(payload, (list, tuple)) and payload:
        engine_id = str(payload[0])
        teardown_id = int(payload[1]) if len(payload) > 1 else 0
        return engine_id, teardown_id
    return str(payload) if payload else "", 0


def _encode_disconnect_push(
    dead_eid: str,
    tid: int,
    superseded_tids: list[int] | tuple[int, ...] | None = None,
) -> bytes:
    """Encode scheduler->worker disconnect control message (backwards-compatible)."""
    if superseded_tids:
        return msgspec.msgpack.encode(
            ("disconnect", [dead_eid, tid], list(superseded_tids))
        )
    return msgspec.msgpack.encode(("disconnect", [dead_eid, tid]))


class IluNixlPushBaseConnectorScheduler(NixlBaseConnectorScheduler):
    """Base scheduler propagating PP, V4.1 topology, and E25 prefix state."""

    prefix_state: Any = None

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        connector_name = (
            getattr(
                getattr(vllm_config, "kv_transfer_config", None),
                "kv_connector",
                None,
            )
            or "IluNixlPushConnector"
        )
        check_pd_connector_support(
            vllm_config,
            connector_name=str(connector_name),
            supports_keep_alignment=False,
            supports_aux_mamba_states=True,
        )
        self.dsv41_layout = resolve_dsv41_layout(vllm_config)
        validate_decode_pp_split(vllm_config, self.dsv41_layout)
        is_consumer = (
            getattr(vllm_config.kv_transfer_config, "kv_role", None) == "kv_consumer"
        )
        self.prefix_replay_alignment = compute_prefix_replay_alignment(
            vllm_config,
            kv_cache_config,
            is_consumer=is_consumer,
            has_mamba=self._has_mamba,
        )
        self._remote_block_starts: dict[str, list[int]] = {}
        self._init_ilu_transfer_clip_rules()

        transfer_cfg = getattr(vllm_config, "kv_transfer_config", None)
        get_extra = getattr(transfer_cfg, "get_from_extra_config", None)
        self._teardown_timeout = float(
            get_extra("reconnect_teardown_timeout", 330.0)
            if callable(get_extra)
            else 330.0
        )
        if callable(get_extra):
            c_grace = float(get_extra("consumer_disconnect_grace", 30.0))
            p_drain = float(get_extra("producer_disconnect_drain_timeout", 300.0))
            max_worker_drain = max(c_grace, p_drain)
            if self._teardown_timeout <= max_worker_drain:
                logger.warning(
                    "reconnect_teardown_timeout (%.1fs) <= max("
                    "consumer_disconnect_grace=%.1fs, "
                    "producer_disconnect_drain_timeout=%.1fs); scheduler may "
                    "time out before workers finish draining.",
                    self._teardown_timeout,
                    c_grace,
                    p_drain,
                )

        # Optional E25 DeepSeek-V4.1 prefix-state reuse (attached when platform initialized session).
        self.prefix_state = None
        try:
            from vllm_iluvatar.v1.worker.prefill_state.configuration import (
                SESSION_KEY,
                prefix_transfer_config,
            )
            from vllm_iluvatar.v1.worker.prefill_state.scheduler_state import (
                PrefixSchedulerState,
            )

            transfer = prefix_transfer_config(vllm_config)
            extra_cfg = getattr(transfer, "kv_connector_extra_config", None)
            if isinstance(extra_cfg, dict) and SESSION_KEY in extra_cfg:
                self.prefix_state = PrefixSchedulerState.create(
                    vllm_config, self.kv_cache_config
                )
        except Exception:
            logger.debug(
                "PrefixSchedulerState unavailable; skipping E25 attach",
                exc_info=True,
            )

    def shutdown(self) -> None:
        prefix_state = getattr(self, "prefix_state", None)
        if prefix_state is not None:
            prefix_state.shutdown()
            self.prefix_state = None
        super().shutdown()

    def update_connector_output(self, connector_output) -> None:
        super().update_connector_output(connector_output)
        prefix_state = getattr(self, "prefix_state", None)
        if prefix_state is not None:
            prefix_state.completed(connector_output)

    def _init_ilu_transfer_clip_rules(self) -> None:
        """Compute per-transfer-group V4.1 clip slices while keeping group seats."""
        transfer_groups = getattr(
            self.kv_cache_config,
            "transfer_groups",
            self.kv_cache_config.kv_cache_groups,
        )
        v41_bounded_replay = bool(
            self.dsv41_layout is not None and self.dsv41_layout.swa_bounded_replay
        )
        self._ilu_group_clips: list[slice | None] = []
        for idx, group in enumerate(transfer_groups):
            spec = group.kv_cache_spec
            specs = (
                tuple(spec.kv_cache_specs.values())
                if isinstance(spec, UniformTypeKVCacheSpecs)
                else (spec,)
            )
            is_ssm = (
                idx < len(self._ssm_spec_blocks)
                and self._ssm_spec_blocks[idx] is not None
            )
            if isinstance(spec, CircularBufferSpec):
                # Compressor ring: bounded replay rebuilds it on D; otherwise
                # a single block holds the whole open-group ring state.
                self._ilu_group_clips.append(
                    slice(0, 0) if v41_bounded_replay else slice(0, 1)
                )
            elif not is_ssm and all(
                getattr(s, "bounded_replay", False)
                or (v41_bounded_replay and not getattr(s, "prefix_cacheable", True))
                for s in specs
            ):
                # Bounded-replay SWA groups are rebuilt locally on D; keep an
                # empty list at this group's seat without dropping KpoolTailSpec.
                self._ilu_group_clips.append(slice(0, 0))
            else:
                self._ilu_group_clips.append(None)

    def _is_group_clipped(self, transfer_group_idx: int) -> bool:
        ilu_clips = getattr(self, "_ilu_group_clips", ())
        if (
            transfer_group_idx < len(ilu_clips)
            and ilu_clips[transfer_group_idx] is not None
        ):
            return True
        blocks_per_sw = getattr(self, "blocks_per_sw", ())
        if (
            transfer_group_idx < len(blocks_per_sw)
            and blocks_per_sw[transfer_group_idx]
        ):
            return True
        ssm_blocks = getattr(self, "_ssm_spec_blocks", ())
        return (
            transfer_group_idx < len(ssm_blocks)
            and ssm_blocks[transfer_group_idx] is not None
        )

    def compute_remote_block_starts(self, blocks) -> list[int]:
        """Per D transfer group, index in P's block list of the first block D asks for.

        Under SWA bounded replay, D rounds ``ext_tokens`` down to a block
        multiple and replays the tail locally, while local prefix cache hits
        consume the head. Thus D's unhashed block list sits in the middle of
        P's full prompt list. ``-1`` marks clipped groups (SWA, CircularBuffer,
        Mamba) that keep their existing head/tail alignment.
        """
        if hasattr(blocks, "get_block_ids") and hasattr(
            blocks, "get_unhashed_block_ids_all_groups"
        ):
            full_all = blocks.get_block_ids()
            unhashed_all = blocks.get_unhashed_block_ids_all_groups()
        else:
            raw_groups = getattr(blocks, "blocks", ())
            full_all = [
                [
                    getattr(b, "block_id", i)
                    for i, b in enumerate(grp)
                    if not getattr(b, "is_null", False)
                ]
                for grp in raw_groups
            ]
            unhashed_all = [
                [
                    getattr(b, "block_id", i)
                    for i, b in enumerate(grp)
                    if getattr(b, "block_hash", None) is None
                    and not getattr(b, "is_null", False)
                ]
                for grp in raw_groups
            ]

        full_transfer = self.kv_cache_config.select_transfer_block_ids(full_all)
        unhashed_transfer = self.kv_cache_config.select_transfer_block_ids(unhashed_all)
        starts: list[int] = []
        for idx, (full_grp, unhashed_grp) in enumerate(
            zip(full_transfer, unhashed_transfer)
        ):
            if self._is_group_clipped(idx):
                starts.append(-1)
            else:
                starts.append(max(0, len(full_grp) - len(unhashed_grp)))
        return starts

    def get_exchange_clipped_blocks(
        self, block_ids: BlockIds, clip_ssm: bool = True
    ) -> BlockIds:
        clipped = super().get_exchange_clipped_blocks(block_ids, clip_ssm=clip_ssm)
        if not clipped:
            return clipped
        ilu_clips = getattr(self, "_ilu_group_clips", ())
        if not ilu_clips or not any(c is not None for c in ilu_clips):
            return clipped
        out = list(clipped)
        for idx, group_slice in enumerate(ilu_clips):
            if group_slice is not None and idx < len(out):
                out[idx] = out[idx][group_slice]
        return tuple(out)

    def _remote_decode_tracker(self) -> set[str]:
        tracker = getattr(self, "_remote_decode_req_ids", None)
        if not isinstance(tracker, set):
            tracker = set()
            self._remote_decode_req_ids = tracker
        return tracker

    def _record_remote_decode(self, request) -> None:
        record_request_remote_decode(self._remote_decode_tracker(), request)

    def _discard_remote_decode(self, request) -> None:
        discard_request_remote_decode(self._remote_decode_tracker(), request)

    def on_new_request(self, request) -> None:
        # Keep in sync with vLLM v0.31.0 NixlBaseConnectorScheduler.on_new_request:
        # truncate prefill requests on P, and carry remote P dcp/pp/pp_split in
        # heartbeat metadata on D.
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode"):
            self._truncate_request_for_prefill(request)
        # Record skip-local-decode eligibility *after* prefill truncation so
        # effective ``request.max_tokens`` reflects any backoff truncation.
        self._record_remote_decode(request)

        if params is None or not params.get("do_remote_prefill"):
            return

        remote_engine_id = params.get("remote_engine_id")
        remote_request_id = params.get("remote_request_id")
        host = params.get("remote_host")
        port = params.get("remote_port")
        # Remote prefill (P) topology — stock NIXL field names on decode requests.
        tp_size = params.get("tp_size")
        dcp_size = params.get("dcp_size", 1)
        pp_size = params.get("pp_size", 1)
        pp_split = params.get("pp_split", "")
        if (
            remote_engine_id is None
            or remote_request_id is None
            or host is None
            or port is None
            or tp_size is None
        ):
            return

        if remote_engine_id not in self._heartbeat_by_engine:
            self._heartbeat_by_engine[remote_engine_id] = HeartbeatInfo(
                req_ids=set(),
                host=host,
                port=int(port),
                tp_size=int(tp_size),
                dcp_size=int(dcp_size),
                pp_size=int(pp_size),
                pp_split=pp_split or "",
            )
        self._heartbeat_by_engine[remote_engine_id].req_ids.add(remote_request_id)
        self._heartbeat_req_engine[request.request_id] = (
            remote_engine_id,
            remote_request_id,
        )

    def _nixl_handshake_listener(
        self,
        encoded_data: dict[tuple[int, int], Any],
        ready_event: threading.Event,
        stop_event: threading.Event,
        host: str,
        port: int,
    ) -> None:
        """Serve PP-aware NIXL handshakes, disconnect ACKs, and E25 prefix state."""
        path = make_zmq_path("tcp", host, port)
        logger.debug("Starting push handshake listener on path: %s", path)
        get_state_tag = None
        serve_state_fn = None
        try:
            from vllm_iluvatar.v1.worker.prefill_state.source_state import (
                GET_STATE,
                serve_state,
            )

            get_state_tag = GET_STATE
            serve_state_fn = serve_state
        except Exception:
            logger.debug("E25 serve_state import skipped", exc_info=True)

        if encoded_data:
            expected_workers = len(encoded_data)
        else:
            parallel_cfg = getattr(
                getattr(self, "vllm_config", None), "parallel_config", None
            )
            tp_size = int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1)
            pp_size = int(getattr(parallel_cfg, "pipeline_parallel_size", 1) or 1)
            expected_workers = max(1, tp_size * pp_size)

        teardown_timeout = float(getattr(self, "_teardown_timeout", 330.0))
        teardown_retry_interval = float(
            getattr(self, "_teardown_retry_interval_s", 1.0)
        )
        worker_identities: dict[int, bytes] = {}
        pending_teardowns: dict[int, dict[str, Any]] = {}
        completed_teardowns: dict[int, tuple[str, bytes]] = {}
        completed_ids = getattr(self, "_completed_teardown_ids", None)
        if not isinstance(completed_ids, dict):
            completed_ids = {}
            self._completed_teardown_ids = completed_ids
        completed_engine_ts = getattr(self, "_completed_teardown_engine_ts", None)
        if not isinstance(completed_engine_ts, dict):
            completed_engine_ts = {}
            self._completed_teardown_engine_ts = completed_engine_ts
        completed_engine_seq = getattr(self, "_completed_teardown_engine_seq", None)
        if not isinstance(completed_engine_seq, dict):
            completed_engine_seq = {}
            self._completed_teardown_engine_seq = completed_engine_seq
        completed_lock = getattr(self, "_completed_teardown_lock", None)
        if completed_lock is None:
            completed_lock = threading.Lock()
            self._completed_teardown_lock = completed_lock
        disconnect_seq = 0

        def _remember_completed(
            tid: int, eid: str, result: bytes, seq: int = 0
        ) -> None:
            # Never cache teardown_failed: retries (with the same or a fresh
            # teardown_id) must re-query workers once STUCK sessions close.
            if result == _TEARDOWN_RESULT_OK:
                completed_teardowns[tid] = (eid, result)
                if len(completed_teardowns) > 4096:
                    completed_teardowns.pop(next(iter(completed_teardowns)))
            if result == _TEARDOWN_RESULT_OK or (
                eid == DISCONNECT_ALL_ENGINE_ID and tid < 0
            ):
                done_ts = time.monotonic()
                with completed_lock:
                    completed_ids[tid] = eid
                    if len(completed_ids) > 4096:
                        completed_ids.pop(next(iter(completed_ids)))
                    if result == _TEARDOWN_RESULT_OK and eid:
                        completed_engine_ts[eid] = done_ts
                        if len(completed_engine_ts) > 4096:
                            completed_engine_ts.pop(next(iter(completed_engine_ts)))
                        if seq > 0:
                            prev_seq = completed_engine_seq.get(eid, 0)
                            if seq > prev_seq:
                                completed_engine_seq[eid] = seq
                            if len(completed_engine_seq) > 4096:
                                completed_engine_seq.pop(
                                    next(iter(completed_engine_seq))
                                )

        def _retire_other_pending_for_engine(
            sock_obj: zmq.Socket, target_eid: str, keep_tid: int
        ) -> list[int]:
            if not target_eid or not pending_teardowns:
                return []
            retired: dict[int, None] = {}
            collect_superseded = target_eid != DISCONNECT_ALL_ENGINE_ID and keep_tid > 0
            for old_tid, old_state in list(pending_teardowns.items()):
                if old_tid == keep_tid or old_state["engine_id"] != target_eid:
                    continue
                logger.warning(
                    "Retiring superseded pending teardown id=%s for %s "
                    "(replaced by id=%s)",
                    old_tid,
                    target_eid,
                    keep_tid,
                )
                if collect_superseded:
                    for prev_tid in old_state.get("superseded_tids") or ():
                        if (
                            not isinstance(prev_tid, bool)
                            and isinstance(prev_tid, int)
                            and prev_tid > 0
                            and prev_tid != keep_tid
                        ):
                            retired.pop(prev_tid, None)
                            retired[prev_tid] = None
                    if (
                        not isinstance(old_tid, bool)
                        and isinstance(old_tid, int)
                        and old_tid > 0
                    ):
                        retired.pop(old_tid, None)
                        retired[old_tid] = None
                    while len(retired) > MAX_OBSERVED_TEARDOWN_IDS:
                        retired.pop(next(iter(retired)))
                del pending_teardowns[old_tid]
                for waiter in old_state["waiters"]:
                    try:
                        sock_obj.send_multipart((waiter, b"", _TEARDOWN_RESULT_FAILED))
                    except Exception:
                        logger.debug(
                            "Failed to notify retired teardown waiter id=%s engine=%s",
                            old_tid,
                            target_eid,
                            exc_info=True,
                        )
            return list(retired)

        def _push_disconnect_to_workers(
            sock_obj: zmq.Socket,
            dead_eid: str,
            tid: int,
            acked_ranks: dict[int, str] | None = None,
            superseded_tids: list[int] | tuple[int, ...] | None = None,
        ) -> None:
            if not worker_identities or not dead_eid:
                return
            fwd_payload = _encode_disconnect_push(dead_eid, tid, superseded_tids)
            for w_rank, w_ident in list(worker_identities.items()):
                if acked_ranks is not None and w_rank in acked_ranks:
                    continue
                try:
                    sock_obj.send_multipart((w_ident, b"", fwd_payload))
                except Exception:
                    logger.debug(
                        "Failed to push disconnect %s to worker rank %d",
                        dead_eid,
                        w_rank,
                        exc_info=True,
                    )

        def _expire_teardowns(sock_obj: zmq.Socket) -> None:
            if not pending_teardowns:
                return
            now_mono = time.monotonic()
            for tid, state in list(pending_teardowns.items()):
                if now_mono < state["deadline"]:
                    if (
                        teardown_retry_interval > 0.0
                        and (now_mono - state["last_push"]) >= teardown_retry_interval
                    ):
                        _push_disconnect_to_workers(
                            sock_obj,
                            state["engine_id"],
                            tid,
                            state["acks"],
                            superseded_tids=state.get("superseded_tids"),
                        )
                        state["last_push"] = now_mono
                    continue
                logger.error(
                    "NIXL push teardown %s timed out for %s: %d/%d worker ACKs",
                    tid,
                    state["engine_id"],
                    len(state["acks"]),
                    expected_workers,
                )
                _remember_completed(tid, state["engine_id"], _TEARDOWN_RESULT_FAILED)
                del pending_teardowns[tid]
                for waiter in state["waiters"]:
                    try:
                        sock_obj.send_multipart((waiter, b"", _TEARDOWN_RESULT_FAILED))
                    except Exception:
                        logger.debug(
                            "Failed to notify timed-out teardown waiter id=%s "
                            "engine=%s",
                            tid,
                            state["engine_id"],
                            exc_info=True,
                        )

        with zmq_ctx(zmq.ROUTER, path) as sock:
            sock.setsockopt(zmq.RCVTIMEO, 100)
            if hasattr(zmq, "ROUTER_HANDOVER"):
                sock.setsockopt(zmq.ROUTER_HANDOVER, 1)
            ready_event.set()
            while True:
                _expire_teardowns(sock)
                try:
                    frames = sock.recv_multipart()
                except zmq.Again:
                    if stop_event.is_set():
                        break
                    continue

                if len(frames) < 2:
                    continue
                identity, raw = frames[0], frames[-1]

                try:
                    decoded = msgspec.msgpack.decode(raw)
                except Exception:
                    logger.warning(
                        "Push handshake listener failed to decode ZMQ payload",
                        exc_info=True,
                    )
                    continue

                if (
                    isinstance(decoded, (list, tuple))
                    and decoded
                    and decoded[0] == REG_RELAY
                ):
                    forward_registration(
                        sock, identity, decoded, self.engine_id, worker_identities
                    )
                    continue

                # Optional E25 DSv4.1 prefix-state query on the shared side-channel socket.
                if (
                    serve_state_fn is not None
                    and isinstance(decoded, (list, tuple))
                    and decoded
                    and decoded[0] == get_state_tag
                ):
                    prefix_state = getattr(self, "prefix_state", None)
                    prefix_wire = (
                        prefix_state.wire
                        if prefix_state is not None and not prefix_state.consumer
                        else None
                    )
                    state_reply, state_payload = serve_state_fn(
                        prefix_wire,
                        getattr(self, "engine_id", ""),
                        decoded,
                    )
                    sock.send_multipart(
                        (
                            identity,
                            b"",
                            msgspec.msgpack.encode(state_reply),
                            state_payload,
                        )
                    )
                    continue

                # Worker control-plane registration (DEALER -> ROUTER) so
                # disconnect notifications reach workers even when the engine is idle.
                if (
                    isinstance(decoded, (list, tuple))
                    and len(decoded) >= 2
                    and decoded[0]
                    in (WORKER_CTRL_REGISTER_MSG, WORKER_CTRL_REGISTER_MSG.encode())
                ):
                    worker_rank = int(decoded[1])
                    if 0 <= worker_rank < expected_workers:
                        worker_identities[worker_rank] = identity
                    sock.send_multipart((identity, b"", WORKER_CTRL_REGISTERED_REPLY))
                    # Replay any in-flight teardowns not yet ACKed by this worker.
                    if 0 <= worker_rank < expected_workers and pending_teardowns:
                        for tid, state in pending_teardowns.items():
                            if worker_rank not in state["acks"]:
                                sock.send_multipart(
                                    (
                                        identity,
                                        b"",
                                        _encode_disconnect_push(
                                            state["engine_id"],
                                            tid,
                                            state.get("superseded_tids"),
                                        ),
                                    )
                                )
                    continue

                # Worker teardown ACK:
                # ["teardown_complete", [engine_id, generation, teardown_id, rank, status]]
                if (
                    isinstance(decoded, (list, tuple))
                    and len(decoded) >= 2
                    and decoded[0]
                    in (TEARDOWN_COMPLETE_MSG, TEARDOWN_COMPLETE_MSG.encode())
                ):
                    sock.send_multipart((identity, b"", b""))
                    try:
                        (
                            remote_engine_id,
                            _generation,
                            tid,
                            rank,
                            status,
                        ) = decoded[1]
                        remote_engine_id = str(remote_engine_id)
                        tid_int = int(tid)
                        rank_int = int(rank)
                        status_str = str(status)
                    except Exception:
                        logger.warning(
                            "Malformed teardown_complete payload: %r", decoded
                        )
                        continue
                    state = pending_teardowns.get(tid_int)
                    if (
                        state is None
                        or state["engine_id"] != remote_engine_id
                        or not 0 <= rank_int < expected_workers
                    ):
                        continue
                    state["acks"][rank_int] = status_str
                    logger.info(
                        "NIXL push teardown ACK id=%s engine=%s rank=%s "
                        "status=%s (%d/%d)",
                        tid_int,
                        remote_engine_id,
                        rank_int,
                        status_str,
                        len(state["acks"]),
                        expected_workers,
                    )
                    if len(state["acks"]) >= expected_workers:
                        result = (
                            _TEARDOWN_RESULT_OK
                            if all(item == "closed" for item in state["acks"].values())
                            else _TEARDOWN_RESULT_FAILED
                        )
                        _remember_completed(
                            tid_int,
                            remote_engine_id,
                            result,
                            seq=int(state.get("seq", 0)),
                        )
                        del pending_teardowns[tid_int]
                        if result == _TEARDOWN_RESULT_OK:
                            _retire_other_pending_for_engine(
                                sock, remote_engine_id, tid_int
                            )
                        for waiter in state["waiters"]:
                            try:
                                sock.send_multipart((waiter, b"", result))
                            except Exception:
                                logger.debug(
                                    "Failed to send teardown result id=%s engine=%s",
                                    tid_int,
                                    remote_engine_id,
                                    exc_info=True,
                                )
                    continue

                # ``vllm-router --opt-nixl-proxy`` sends 2-element
                # ``["disconnect", [engine_id, teardown_id]]`` to surviving
                # peers when a registered engine drops its keepalive.
                if (
                    isinstance(decoded, (list, tuple))
                    and decoded
                    and decoded[0] in ("disconnect", b"disconnect")
                ):
                    arg = decoded[1] if len(decoded) > 1 else ""
                    dead_eid, teardown_id = _parse_disconnect_payload(arg)
                    # Replay completed (E, T) BEFORE any cache / worker side
                    # effects so a proxy retry cannot drain a reconnected gen.
                    if teardown_id in completed_teardowns:
                        completed_engine, result = completed_teardowns[teardown_id]
                        sock.send_multipart(
                            (
                                identity,
                                b"",
                                result
                                if completed_engine == dead_eid
                                else _TEARDOWN_RESULT_FAILED,
                            )
                        )
                        continue
                    existing = pending_teardowns.get(teardown_id)
                    if existing is not None:
                        if existing["engine_id"] != dead_eid:
                            sock.send_multipart(
                                (identity, b"", _TEARDOWN_RESULT_FAILED)
                            )
                            continue
                        if identity not in existing["waiters"]:
                            existing["waiters"].append(identity)
                        if dead_eid and worker_identities:
                            _push_disconnect_to_workers(
                                sock,
                                dead_eid,
                                teardown_id,
                                existing["acks"],
                                superseded_tids=existing.get("superseded_tids"),
                            )
                            existing["last_push"] = time.monotonic()
                        continue
                    superseded_tids: list[int] = []
                    if dead_eid and teardown_id != 0:
                        superseded_tids = _retire_other_pending_for_engine(
                            sock, dead_eid, teardown_id
                        )
                    disc_seq = 0
                    if dead_eid:
                        disconnect_seq += 1
                        disc_seq = disconnect_seq
                        cache = getattr(self, "_proxy_meta_cache", None)
                        if isinstance(cache, dict):
                            with (
                                getattr(self, "_proxy_meta_cache_lock", None)
                                or contextlib.nullcontext()
                            ):
                                if dead_eid == DISCONNECT_ALL_ENGINE_ID:
                                    cache.clear()
                                else:
                                    cache.pop(dead_eid, None)
                        sink = getattr(self, "_disconnected_peer_engines", None)
                        if sink is not None:
                            sink.put(
                                (dead_eid, teardown_id, time.monotonic(), disc_seq)
                            )
                        if worker_identities:
                            _push_disconnect_to_workers(
                                sock,
                                dead_eid,
                                teardown_id,
                                superseded_tids=superseded_tids,
                            )
                    if teardown_id == 0:
                        # Legacy bare-engine disconnect: fire-and-forget ACK.
                        sock.send_multipart((identity, b"", b""))
                        continue
                    now_mono = time.monotonic()
                    pending_teardowns[teardown_id] = {
                        "engine_id": dead_eid,
                        "acks": {},
                        "waiters": [identity],
                        "deadline": now_mono + teardown_timeout,
                        "last_push": now_mono,
                        "seq": disc_seq,
                        "superseded_tids": superseded_tids,
                    }
                    continue

                if not isinstance(decoded, (list, tuple)) or len(decoded) != 3:
                    logger.warning(
                        "Connection listener got unexpected message %r", decoded
                    )
                    continue

                msg_type, target_pp_rank, target_tp_rank = decoded
                if msg_type != GET_META_MSG:
                    logger.warning(
                        "Connection listener got unexpected message %s",
                        msg_type,
                    )
                    continue
                rank_payload = encoded_data.get((target_pp_rank, target_tp_rank))
                if rank_payload is None:
                    logger.warning(
                        "Connection listener has no metadata for pp=%s tp=%s",
                        target_pp_rank,
                        target_tp_rank,
                    )
                    continue
                ts = msgspec.msgpack.encode(time.perf_counter())
                sock.send_multipart((identity, b"", rank_payload, ts))

    def _resolve_prefix_state_peers(self, meta) -> dict[str, Any]:
        """Resolve producer ``host:port`` side-channel endpoints for E25 state pulls."""
        prefix_state = getattr(self, "prefix_state", None)
        if prefix_state is None:
            return {}
        peers: dict[str, Any] = {}
        heartbeat_by_engine = getattr(self, "_heartbeat_by_engine", None) or {}
        proxy_cache = getattr(self, "_proxy_meta_cache", None) or {}
        peer_node_metas = getattr(self, "peer_node_metas", None) or {}
        query_proxy = getattr(self, "_query_proxy_node_meta", None)

        for rid, rec in prefix_state.requests.items():
            r_eid = rec.get("remote_engine_id")
            if not r_eid or r_eid in peers:
                continue
            req_obj = rec.get("request")
            params = getattr(req_obj, "kv_transfer_params", None) or {}
            r_host = params.get("remote_host")
            r_port = params.get("remote_port")
            if r_host and r_port is not None and str(r_port) != "":
                peers[r_eid] = SimpleNamespace(addr=f"{r_host}:{r_port}")
                continue
            hb = heartbeat_by_engine.get(r_eid)
            if (
                hb is not None
                and getattr(hb, "host", None)
                and getattr(hb, "port", None)
            ):
                peers[r_eid] = SimpleNamespace(addr=f"{hb.host}:{hb.port}")
                continue
            peer = peer_node_metas.get(r_eid)
            if peer is not None and getattr(peer, "addr", None):
                peers[r_eid] = peer
                continue
            p_meta = proxy_cache.get(r_eid)
            if p_meta is None and rid in meta.reqs_to_recv and callable(query_proxy):
                p_meta = query_proxy(r_eid)
            side_addr = (
                str(p_meta.get("side_channel_addr") or "")
                if isinstance(p_meta, dict)
                else ""
            )
            if side_addr:
                peers[r_eid] = SimpleNamespace(addr=side_addr)
        return peers

    def build_connector_meta(self, scheduler_output):
        # Keep in sync with vLLM v0.31.0 NixlBaseConnectorScheduler.build_connector_meta.
        meta = IluNixlPushConnectorMetadata()

        disconnect_q = getattr(self, "_disconnected_peer_engines", None)
        if disconnect_q is not None:
            disconnected: list[tuple[str, int]] = []
            cache = getattr(self, "_proxy_meta_cache", None)
            cache_lock = getattr(self, "_proxy_meta_cache_lock", None)
            pending_regs = getattr(self, "_push_pending_registrations", None)
            staged_at_map = getattr(self, "_pending_reg_staged_at", None)
            completed_ids = getattr(self, "_completed_teardown_ids", None)
            completed_engine_ts = getattr(self, "_completed_teardown_engine_ts", None)
            completed_engine_seq = getattr(self, "_completed_teardown_engine_seq", None)
            completed_lock = getattr(self, "_completed_teardown_lock", None)
            active_recv_eids = {
                req.kv_transfer_params.get("remote_engine_id")
                for req, *_ in self._reqs_need_recv.values()
                if isinstance(getattr(req, "kv_transfer_params", None), dict)
            }
            while True:
                try:
                    item = disconnect_q.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, tuple):
                    dead_eid = item[0]
                    teardown_id = int(item[1]) if len(item) >= 2 and item[1] else 0
                    disc_ts = float(item[2]) if len(item) >= 3 else None
                    disc_seq = int(item[3]) if len(item) >= 4 and item[3] else None
                else:
                    dead_eid = item
                    teardown_id = 0
                    disc_ts = None
                    disc_seq = None
                if not dead_eid:
                    continue
                already_acked = False
                if teardown_id != 0 and isinstance(completed_ids, dict):
                    with completed_lock or contextlib.nullcontext():
                        already_acked = teardown_id in completed_ids
                        if (
                            not already_acked
                            and disc_seq is not None
                            and isinstance(completed_engine_seq, dict)
                        ):
                            done_seq = completed_engine_seq.get(dead_eid)
                            if done_seq is not None and disc_seq <= done_seq:
                                already_acked = True
                        elif (
                            not already_acked
                            and disc_seq is None
                            and disc_ts is not None
                            and isinstance(completed_engine_ts, dict)
                        ):
                            done_ts = completed_engine_ts.get(dead_eid)
                            if done_ts is not None and disc_ts < done_ts:
                                already_acked = True
                # Do not replay an already-ACKed teardown into
                # meta.disconnected_engines: on an idle DP rank, the worker
                # already closed the old generation via the ZMQ control plane,
                # so replaying it on a later step would falsely kill a newly
                # arrived request from the reconnected engine.
                if not already_acked:
                    disconnected.append((dead_eid, teardown_id))
                is_disconnect_all = dead_eid == DISCONNECT_ALL_ENGINE_ID
                if isinstance(cache, dict) and not (
                    already_acked
                    and (is_disconnect_all or dead_eid in active_recv_eids)
                ):
                    with cache_lock or contextlib.nullcontext():
                        if is_disconnect_all:
                            cache.clear()
                        else:
                            cache.pop(dead_eid, None)
                if not (
                    already_acked
                    and (is_disconnect_all or dead_eid in active_recv_eids)
                ):
                    if is_disconnect_all:
                        self._heartbeat_by_engine.clear()
                    else:
                        self._heartbeat_by_engine.pop(dead_eid, None)
                    hb_req_map = getattr(self, "_heartbeat_req_engine", None)
                    if isinstance(hb_req_map, dict):
                        if is_disconnect_all:
                            hb_req_map.clear()
                        else:
                            for req_id, (eng_id, _) in list(hb_req_map.items()):
                                if eng_id == dead_eid:
                                    hb_req_map.pop(req_id, None)
                if isinstance(pending_regs, dict):
                    for req_id, reg in list(pending_regs.items()):
                        if not is_disconnect_all and not (
                            isinstance(reg, dict)
                            and reg.get("remote_engine_id") == dead_eid
                        ):
                            continue
                        if disc_ts is not None and isinstance(staged_at_map, dict):
                            staged_ts = staged_at_map.get(req_id)
                            if staged_ts is not None and staged_ts > disc_ts:
                                continue
                        elif already_acked and req_id in self._reqs_need_recv:
                            continue
                        pending_regs.pop(req_id, None)
                        if isinstance(staged_at_map, dict):
                            staged_at_map.pop(req_id, None)
            if disconnected:
                meta.disconnected_engines = tuple(dict.fromkeys(disconnected))

        for req_id, (
            req,
            block_ids,
            cached,
            awaiting_kvs,
        ) in self._reqs_need_recv.items():
            assert req.kv_transfer_params is not None
            prompt_len = getattr(req, "num_prompt_tokens", None)
            if not isinstance(prompt_len, int):
                ptoks = getattr(req, "prompt_token_ids", None)
                prompt_len = len(ptoks) if ptoks is not None else -1
            meta.add_new_req_to_recv(
                request_id=req_id,
                local_block_ids=block_ids,
                kv_transfer_params=req.kv_transfer_params,
                local_num_computed_blocks=cached,
                awaiting_kvs=awaiting_kvs,
                remote_block_starts=self._remote_block_starts.pop(req_id, None),
                prompt_token_len=prompt_len,
            )

        if self.use_host_buffer:
            self._build_save_meta(meta, scheduler_output)

        meta.reqs_to_send = self._reqs_need_send
        meta.scheduler_clock = time.perf_counter()
        meta.reqs_in_batch = self._reqs_in_batch
        meta.reqs_not_processed = self._reqs_not_processed
        meta.all_remote_decode = compute_batch_all_remote_decode(
            self._remote_decode_tracker(), scheduler_output
        )

        if self._heartbeat_by_engine:
            now = time.perf_counter()
            if now - self._last_heartbeat_time >= self._heartbeat_interval:
                self._last_heartbeat_time = now
                meta.heartbeat_by_engine = self._heartbeat_by_engine

        prefix_state = getattr(self, "prefix_state", None)
        if prefix_state is not None:
            peers = self._resolve_prefix_state_peers(meta)
            prefix_state.add_metadata(meta, scheduler_output, peers)

        self._reqs_need_recv.clear()
        self._remote_block_starts.clear()
        self._reqs_in_batch = set()
        self._reqs_not_processed = set()
        self._reqs_need_send = {}

        return meta
