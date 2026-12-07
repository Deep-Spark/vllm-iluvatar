# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side logic for the NIXL connector."""

import asyncio
import threading
import time
import traceback
from collections import defaultdict
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import msgspec
import uvloop
import zmq
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KpoolTailSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.addrs import (
    require_proxy_zmq_path,
    resolve_scheduler_addr,
    resolve_server_addr,
    warn_if_server_addr_missing,
)
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_nixl_common.dsv41 import (
    is_dsv41_config,
    prefix_replay_alignment_for_specs,
)
from vllm_iluvatar.v1.worker.prefill_state.configuration import (
    config_pipeline_bounds,
)
from vllm_iluvatar.v1.worker.prefill_state.scheduler_state import PrefixSchedulerState

from .metadata import (
    CANCEL_RECEIVE_MSG,
    DISCONNECT_MSG,
    GET_NODE_META_MSG,
    PUT_NODE_META_MSG,
    QUEUED_RECEIVE_MSG,
    TEARDOWN_COMPLETE_MSG,
    TEARDOWN_RESULT_FAILED,
    TEARDOWN_RESULT_OK,
    IluNixlReceiveWorkerMetadata,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
    NodeMeta,
    PeerMeta,
    ReqId,
    ReqMeta,
    TransferIntent,
    parse_disconnect_payload,
)
from .utils import (
    NodeError,
    dp_scoped_addr,
    zmq_comm2proxy,
    zmq_ctx,
)

_KEEPALIVE_RETRY_INTERVAL_S = 5.0
_FORCE_PER_RANK_SEND = ilu_envs.VLLM_ILU_NIXL_FORCE_PER_RANK_SEND

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import KVConnectorBlockState
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger("vllm." + __name__)


def resolve_prefix_replay_alignment(
    vllm_config: "VllmConfig",
    *,
    all_specs: set,
    is_consumer: bool,
    has_mamba: bool,
) -> int | None:
    """Even-align remote prefix hits for V4.1 D-side CR2 bounded replay.

    Same gate as push/pull ``compute_prefix_replay_alignment``: ALIGN2
    defaults ON; explicit ``0`` disables.
    """
    return prefix_replay_alignment_for_specs(
        all_specs,
        is_consumer=is_consumer,
        has_mamba=has_mamba,
        is_dsv41=is_dsv41_config(vllm_config),
    )


def transfer_slice(spec: "KVCacheSpec") -> slice | None:
    """The part of a group's block list P has to hand over, or None for all.

    Three groups are clipped:

    * sliding window: the KV cache manager allocates the whole sequence and
      frees the blocks that drop out of the window before the
      ``request_finished_all_groups`` hook, so only the last n survive.
    * SSM/Mamba and the DeepSeek compressor ring: one block holds the whole
      state. For align-mode Mamba the producer selects the current state
      from the live block table in `update_prefill_req`. The ring is not
      prefix-cacheable, but with bounded replay off the decoder does not
      rebuild it.
    * outside prefix caching (DeepSeek-V4.1 SWA under bounded replay, HiSparse
      replicas): D rebuilds the group locally, so nothing has to travel.

    An empty slice keeps the group's seat in the block-id tuple -- P and D
    index that tuple by KV cache group id -- it does not drop the group.
    """
    if isinstance(spec, (CircularBufferSpec, KpoolTailSpec)):
        return slice(0, 1)
    if not spec.prefix_cacheable:
        return slice(0, 0)
    if isinstance(spec, SlidingWindowSpec):
        return slice(
            -(
                cdiv(spec.sliding_window + spec.extra_retained_tokens, spec.block_size)
                + 1
            ),
            None,
        )
    if isinstance(spec, MambaSpec):
        return slice(0, 1)
    return None


class NixlConnectorScheduler:
    """Implementation of Scheduler side methods"""

    # Shutdown and the endpoint loop may run before optional state is ready.
    prefix_state: PrefixSchedulerState | None = None

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        engine_id: str,
    ):
        # ---- config ----
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.engine_id: EngineId = engine_id
        self.kv_cache_config = kv_cache_config
        self.side_channel_host = envs.VLLM_NIXL_SIDE_CHANNEL_HOST
        dp_index = vllm_config.parallel_config.data_parallel_index
        self.side_channel_port = envs.VLLM_NIXL_SIDE_CHANNEL_PORT + dp_index
        # Each DP rank binds its own scheduler->worker publisher.
        self.scheduler_addr = dp_scoped_addr(
            resolve_scheduler_addr(),
            vllm_config.parallel_config.data_parallel_index,
        )
        assert vllm_config.kv_transfer_config is not None
        if current_platform.device_type == "cpu":
            raise AssertionError("iluvatar nixl only support cuda device")
        logger.info("Initializing NIXL Scheduler %s", engine_id)

        # ---- hybrid kv ----
        if not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            logger.info("Hybrid Memory Allocator is enabled with NIXL")

        self.kv_group_infos = []
        self._all_specs = set()
        self.kv_group_nums = len(kv_cache_config.kv_cache_groups)
        self.group_block_sizes = []
        for group in kv_cache_config.kv_cache_groups:
            if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs):
                self._all_specs.update(set(group.kv_cache_spec.kv_cache_specs.values()))
                specs = next(iter(group.kv_cache_spec.kv_cache_specs.values()))
            else:
                self._all_specs.add(group.kv_cache_spec)
                specs = group.kv_cache_spec
            self.group_block_sizes.append(specs.block_size)

            self.kv_group_infos.append(specs.__class__.__name__)

        self._has_multi_size = len(set(self.group_block_sizes)) > 1
        # The page the workers negotiated and registered with NIXL. Specs are
        # cut from that page, so the widest group is it. ``cache_config
        # .block_size`` is not: the engine core lowers it to the smallest
        # prefix-cacheable group (V4.1 INT8 gives the ratio-1 indexer its own
        # 64-token page), and that rewrite happens in this process only.
        self.registered_block_size = max(
            self.group_block_sizes, default=self.block_size
        )
        self._has_mamba = any(isinstance(spec, MambaSpec) for spec in self._all_specs)
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._force_rank_wise_sends = (
            str(extra_config.get("enable_cross_layers_blocks", "False")).lower()
            == "true"
        )

        self._apply_block_id_preprocess = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            # Also handle unlikely SW-only model case instead of checking num_groups>1.
            and any(
                not isinstance(g.kv_cache_spec, FullAttentionSpec)
                for g in kv_cache_config.kv_cache_groups
            )
        )
        if (
            self._has_mamba
            and len(self._all_specs) != 1
            and not self._apply_block_id_preprocess
        ):
            raise RuntimeError(
                "For model with mamba but not only with mamba, do not support disable_hybrid_kv_cache_manager is True"
            )

        # Per KV cache group, the slice of a request's block list that P has
        # to transfer.  ``None`` means the whole list; see ``transfer_slice``.
        self.transfer_slices: list[slice | None] = [None] * self.kv_group_nums
        if self._apply_block_id_preprocess:
            self.transfer_slices = [
                transfer_slice(g.kv_cache_spec) for g in kv_cache_config.kv_cache_groups
            ]
        self._aligned_mamba_block_sizes = {
            group_id: spec.block_size
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if isinstance(spec := group.kv_cache_spec, MambaSpec)
            and spec.mamba_cache_mode == "align"
        }

        is_bidirectional_kv_xfer_enabled = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "bidirectional_kv_xfer", False
            )
        )
        assert not is_bidirectional_kv_xfer_enabled, (
            "iluvatar not support Bi-directional KV transfer"
        )

        # ---- Metadata ----
        assert vllm_config.kv_transfer_config.kv_role in [
            "kv_producer",
            "kv_consumer",
        ], f"Unsupported kv role: {vllm_config.kv_transfer_config.kv_role}"
        self.is_consumer = vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        require_proxy_zmq_path(connector="opt_nixl")
        warn_if_server_addr_missing(connector="opt_nixl")
        # Partial prompt blocks are private receive destinations; the even hit
        # keeps CR2 replay aligned and its first SWA block live.
        self.prefix_replay_alignment = resolve_prefix_replay_alignment(
            vllm_config,
            all_specs=self._all_specs,
            is_consumer=self.is_consumer,
            has_mamba=self._has_mamba,
        )
        logger.info("Remote-prefix replay alignment: %s", self.prefix_replay_alignment)
        self.pp_split = [start for start, _ in config_pipeline_bounds(vllm_config)]
        self._kv_lease_duration: int = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "kv_lease_duration", 480
            )
        )
        # Match the router default (330s) so a late worker drain can still ACK.
        self._teardown_timeout = float(
            vllm_config.kv_transfer_config.get_from_extra_config(
                "reconnect_teardown_timeout", 330.0
            )
        )
        self.local_addr = f"{self.side_channel_host}:{self.side_channel_port}"
        self.node_info = {
            "server_addr": resolve_server_addr(),  # vllm openai server ip:port
            "side_channel_addr": self.local_addr,  # p/d direct information exchange ip:port
            "pp_size": vllm_config.parallel_config.pipeline_parallel_size,
            "tp_size": vllm_config.parallel_config.tensor_parallel_size,
            "engine_id": self.engine_id,
            "pp_split": self.pp_split,
            "dp_rank": vllm_config.parallel_config.data_parallel_rank,
            "kv_role": vllm_config.kv_transfer_config.kv_role,
            # Router (tp1 SWAPP-1825) rejects registration unless this is 1.
            "teardown_protocol_version": 1,
            "kv_group_infos": self.kv_group_infos,  # the p/d kv group must be the same
        }
        self._refresh_kv_offload_node_info()

        # ---- transferring ----
        # Background thread for handling new handshake requests.
        self.ctx = zmq.asyncio.Context()
        self._async_loop = uvloop.new_event_loop()
        self._scheduler_loop_t: threading.Thread | None = None
        self._encoded_xfer_handshake_metadata: dict[int, Any] = {}
        self._stop_event = threading.Event()
        # a socket connect to remote prefill node, use this socket to send local block ids to remote[D use]
        self.peer_node_metas: dict[str, PeerMeta] = {}
        # the block infos will be send to remote[D use]
        # for now, "Any" could be: 1:(req_id, list[int]) for block_ids, 2: NodeMeta for connect
        self.send_to_peer_infos: asyncio.Queue[tuple[str, tuple[str, Any]]] = (
            asyncio.Queue()
        )

        # recv/send used
        self._reqs_to_recv: dict[ReqId, tuple[Request, list[list[int]]]] = {}
        self._reqs_to_send: dict[ReqId, tuple[int, bool, str, str | None]] = {}
        # Reqs to send and their expiration time
        self._reqs_to_send_time_record: dict[ReqId, float] = {}
        # The block info of local requests
        self._reqs_blocks: dict[ReqId, list[list[int]]] = {}
        # Reqs to remove from processed set because they're not to send after
        # remote prefill or aborted.
        self._reqs_not_processed_recv: set[ReqId] = set()
        # Receive leases begin at allocation and end at worker acknowledgement,
        # including cancellation. A completed receive needs no second ack.
        self._pending_worker_receives: dict[ReqId, EngineId] = {}
        self._cancelled_receives: set[ReqId] = set()
        self._queued_receives: dict[ReqId, EngineId] = {}
        self._next_queue_heartbeat = 0.0
        self._queue_heartbeat_interval = min(30.0, self._kv_lease_duration / 3)
        # Requests whose blocks are owned by the connector until workers
        # report finished_sending.  This keeps a producer-only engine stepping
        # even after its local prefill request has left the scheduler.
        self._pending_worker_sends: set[ReqId] = set()
        # Both halves of the release handshake, each a subset of
        # ``_pending_worker_sends``.  The send is registered when the final
        # prefill chunk is scheduled, several engine steps before
        # ``update_from_output`` finishes the request, so a worker completion
        # can arrive while the scheduler would still refuse to free the
        # blocks.  Park such a completion rather than reporting it.
        self._sends_completed_early: set[ReqId] = set()
        self._sends_awaiting_release: set[ReqId] = set()

        # Stateful layers do not all emit save_kv_layer hooks. Publish their
        # complete local state from the runner's end-of-forward rank fence.
        self.prefer_layer_wise = not (
            self._has_mamba or _FORCE_PER_RANK_SEND or self._force_rank_wise_sends
        )

        self.prefix_state = PrefixSchedulerState.create(vllm_config, kv_cache_config)

    def bind_kv_cache_manager(self, manager: "KVCacheManager") -> None:
        """Extension point for connector policies that certify received state."""

    def shutdown(self):
        if self.prefix_state is not None:
            self.prefix_state.shutdown()
        self._stop_event.set()
        if self._scheduler_loop_t is not None:
            self._scheduler_loop_t.join()
            self._scheduler_loop_t = None

    def on_new_request(self, request: "Request") -> None:
        """Keep producer KV alive while this decoder waits to allocate slots."""
        params = request.kv_transfer_params
        if (
            self.is_consumer
            and params
            and params.get("do_remote_prefill")
            and (peer := params.get("remote_engine_id"))
        ):
            self._queued_receives[request.request_id] = peer

    def _renew_queued_receives(self, now: float) -> None:
        if not self._queued_receives or now < self._next_queue_heartbeat:
            return
        self._next_queue_heartbeat = now + self._queue_heartbeat_interval
        by_peer: dict[EngineId, list[ReqId]] = defaultdict(list)
        for req_id, peer in self._queued_receives.items():
            by_peer[peer].append(req_id)
        for peer, req_ids in by_peer.items():
            try:
                self._get_or_connect_peer(peer)
            except NodeError as exc:
                logger.warning(
                    "Cannot renew queued NIXL receives for %s: %s", peer, exc
                )
                continue
            self._async_loop.call_soon_threadsafe(
                self.send_to_peer_infos.put_nowait,
                (peer, (QUEUED_RECEIVE_MSG, (self.engine_id, req_ids))),
            )

    def get_sw_clipped_blocks(self, block_ids: BlockIds) -> BlockIds:
        """Clip every group's block list down to what P actually has to send.

        See ``transfer_slice`` for the three clipped cases.  Groups that D
        rebuilds locally come back empty; any other group stays non-empty,
        which is what downstream reads as "this group is covered".
        """
        if len(block_ids) == 0:
            # No blocks to clip, eg a full prefix cache hit.
            return block_ids
        # NOTE (NickLucche) This logic is currently handled at the connector level
        # because offloading connectors might want to receive the whole sequence even
        # for SWA groups. We will abstract this logic once the interface is more stable
        assert len(block_ids) == len(self.transfer_slices), (
            "Number of KV cache groups must match"
        )
        return tuple(
            blocks if (clip := self.transfer_slices[i]) is None else blocks[clip]
            for i, blocks in enumerate(block_ids)
        )

    def _remote_block_starts(self, blocks: "KVCacheBlocks") -> list[int]:
        """Per group, index in the prompt's block list of the first block D asks for.

        D's list is neither a prefix nor a suffix of P's: the head is a prefix
        hit, and under SWA bounded replay the scheduler aligns the external
        token count down to a block multiple and replays the tail itself.  So
        P cannot align on either end of its own list and needs the offset.
        -1 marks the groups whose lists are clipped (sliding window, Mamba) or
        empty; those keep the old tail/head alignment.
        """
        starts: list[int] = []
        for i, group in enumerate(blocks.blocks):
            if self.transfer_slices[i] is not None:
                starts.append(-1)
                continue
            starts.append(
                next(
                    (
                        j
                        for j, block in enumerate(group)
                        if block.block_hash is None and not block.is_null
                    ),
                    len(group),
                )
            )
        return starts

    def set_xfer_handshake_metadata(
        self, metadata: dict[int, KVConnectorHandshakeMetadata]
    ) -> None:
        """
        Set the KV connector handshake metadata for this connector.

        Args:
            metadata (dict): the handshake metadata to set.
        """
        encoded_data: dict[int, bytes] = {}
        decoder = msgspec.msgpack.Decoder(NixlAgentMetadata)
        physical_block_size = getattr(
            self, "registered_block_size", getattr(self, "block_size", None)
        )
        for global_rank, rank_metadata in metadata.items():
            if not isinstance(rank_metadata, NixlHandshakePayload):
                raise ValueError(
                    "NixlConnectorScheduler expects NixlHandshakePayload for "
                    "handshake metadata."
                )
            nixl_meta: NixlAgentMetadata = decoder.decode(
                rank_metadata.agent_metadata_bytes
            )
            # Our workers register scheduler blocks, so a kernel block lives
            # inside a registered block and block ids travel unmodified.
            if nixl_meta.physical_blocks_per_logical_kv_block != 1:
                raise ValueError(
                    f"rank {global_rank} reports "
                    f"{nixl_meta.physical_blocks_per_logical_kv_block} physical "
                    "blocks per logical KV block; NIXL registers scheduler "
                    "blocks and only supports 1"
                )
            # Hybrid groups carry their own token widths and kernel splits.
            # EngineCore may change its global prefix-cache width after workers
            # were spawned; that scalar is not the geometry of every group.
            if (
                not getattr(self, "_has_multi_size", False)
                and nixl_meta.physical_block_size != physical_block_size
            ):
                raise ValueError(
                    f"rank {global_rank} block size "
                    f"{nixl_meta.physical_block_size} != {physical_block_size}; "
                    "all ranks of an engine must agree"
                )
            encoded_data[global_rank] = rank_metadata.agent_metadata_bytes
            logger.info(
                "global rank %d: encoded NixlHandshakePayload size: %s bytes",
                global_rank,
                str(len(encoded_data[global_rank])),
            )

        logger.info("the block size for each group are: %s", self.group_block_sizes)
        self.node_info["physical_block_size"] = physical_block_size

        # Only start the listener when we have metadata to serve.
        if self._scheduler_loop_t is None:
            self._scheduler_loop_t = threading.Thread(
                target=self.scheduler_loop,
                args=(metadata,),
                daemon=True,
                name="nixl_handshake_listener",
            )
            self._scheduler_loop_t.start()

    def _mamba_prefill_token_count(self, num_prompt_tokens: int) -> int:
        """D-side only. Returns N-1 for Mamba models since the decoder
        always recomputes the last token and must start from h(N-1)."""
        if self._has_mamba and num_prompt_tokens > 1:
            return num_prompt_tokens - 1
        return num_prompt_tokens

    def _truncate_mamba_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the last prompt token so the prefiller computes
        h(N-1) instead of h(N). The decoder recomputes the last token to
        derive h(N) correctly.

        Guarded by ``_p_side_truncated`` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        params = request.kv_transfer_params
        if (
            params is not None
            # Guard against repeated truncation after preemption/reschedule.
            and not params.get("_p_side_truncated")
            and request.num_prompt_tokens > 1
        ):
            if request.prompt_token_ids is not None:
                request.prompt_token_ids.pop()
            elif request.prompt_embeds is not None:
                request.prompt_embeds = request.prompt_embeds[:-1]
            else:
                return

            request._all_token_ids.pop()
            request.num_prompt_tokens -= 1
            request.max_tokens = 1
            params["_p_side_truncated"] = True

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
        """
        For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).
        """

        params = request.kv_transfer_params

        # D side
        if self.is_consumer:
            if params is not None and params.get("do_remote_prefill"):
                if not (params.get("transfer_id") or params.get("remote_request_id")):
                    logger.warning(
                        "PD request %s is missing transfer_id; P/D request IDs "
                        "may diverge and KV notifications may not match",
                        request.request_id,
                    )
                # Remote prefill: get all prompt blocks from remote.
                token_ids = request.prompt_token_ids or []
                actual = self._mamba_prefill_token_count(len(token_ids))
                count = actual - num_computed_tokens
                if count > 0:
                    return count, True
                return 0, False
            else:
                return 0, False
        # P side
        else:
            if params is not None and params.get("do_remote_decode"):
                if not (params.get("transfer_id") or params.get("remote_request_id")):
                    logger.warning(
                        "PD request %s is missing transfer_id; P/D request IDs "
                        "may diverge and KV notifications may not match",
                        request.request_id,
                    )
                if self._has_mamba:
                    self._truncate_mamba_request_for_prefill(request)
                # Remote prefill: get all prompt blocks from remote.
                token_ids = request.prompt_token_ids or []
                layerwise = self.prefer_layer_wise
                self._reqs_to_send[request.request_id] = (
                    len(token_ids),
                    layerwise,
                    params.get("remote_engine_id"),
                    params.get("transfer_id"),
                )
                # The producer computes KV locally. The async-load flag is only
                # for consumers waiting on remote KV and would make vLLM assert
                # that the producer has external cached tokens.
                return 0, False
            return 0, False

    def _get_or_connect_peer(self, remote_engine_id: str) -> PeerMeta:
        """Resolve one remote engine and enqueue CONNECT before block commands."""

        if peer_meta := self.peer_node_metas.get(remote_engine_id):
            return peer_meta

        proxy = require_proxy_zmq_path(connector="opt_nixl")
        with zmq_ctx(zmq.REQ, proxy) as sock:
            sock.setsockopt(zmq.RCVTIMEO, 5000)
            peer_info_bytes = zmq_comm2proxy(
                sock,
                msgspec.msgpack.encode((GET_NODE_META_MSG, remote_engine_id)),
                need_recv=True,
                logger=logger,
            )
        if peer_info_bytes is None:
            raise NodeError(
                f"NIXL proxy did not return metadata for {remote_engine_id}"
            )
        peer_infos: dict[str, Any] = msgspec.msgpack.decode(peer_info_bytes)

        # Both workers register scheduler blocks (kernel blocks live inside a
        # registered block), so destination ids travel unmodified and the two
        # engines must agree on the block size.  Multi-size groups are checked
        # per pointer by the worker handshake (layer_block_tokens_mapping).
        remote_physical_block_size = peer_infos["physical_block_size"]
        if (
            not getattr(self, "_has_multi_size", False)
            and remote_physical_block_size != self.block_size
        ):
            raise ValueError(
                f"remote engine {remote_engine_id} block size "
                f"{remote_physical_block_size} != local block size "
                f"{self.block_size}; P and D must use the same block size"
            )

        remote_addr = peer_infos["side_channel_addr"]
        assert remote_addr != f"{self.side_channel_host}:{self.side_channel_port}"
        peer_socket = make_zmq_socket(
            path=make_zmq_path("tcp", remote_addr),
            ctx=self.ctx,
            socket_type=zmq.REQ,
            bind=False,
        )
        node_meta = NodeMeta(
            pp_size=self.node_info["pp_size"],
            tp_size=self.node_info["tp_size"],
            engine_id=self.engine_id,
            dp_rank=self.node_info["dp_rank"],
            pp_split=self.node_info["pp_split"],
            expire_time=self._kv_lease_duration,
            kv_group_infos=self.kv_group_infos,
        )
        peer_meta = PeerMeta(
            addr=remote_addr,
            pp_size=peer_infos["pp_size"],
            tp_size=peer_infos["tp_size"],
            pp_split=peer_infos["pp_split"],
            dp_rank=peer_infos.get("dp_rank", 0),
            socket=peer_socket,
        )
        self.peer_node_metas[remote_engine_id] = peer_meta
        self._async_loop.call_soon_threadsafe(
            self.send_to_peer_infos.put_nowait,
            (remote_engine_id, ("connect", node_meta)),
        )
        return peer_meta

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        if self.prefix_state is not None:
            self.prefix_state.allocated(request, blocks, num_external_tokens)
        params = request.kv_transfer_params

        if not params:
            return

        # D side
        if self.is_consumer:
            if params.get("do_remote_prefill"):
                remote_engine_id = params.get("remote_engine_id")
                if not remote_engine_id:
                    raise ValueError(
                        f"request {request.request_id} is missing remote_engine_id"
                    )
                self._get_or_connect_peer(remote_engine_id)
                self._queued_receives.pop(request.request_id, None)
                block_ids_send_to_remote = [[] for _ in range(self.kv_group_nums)]
                block_starts = [-1] * self.kv_group_nums
                intent = TransferIntent.NO_TRANSFER

                # Remote P writes KV only when D actually allocated external-token
                # destinations. NO_TRANSFER still travels to P so it can release
                # its send/block ownership without emitting a NIXL notification.
                if num_external_tokens > 0:
                    intent = TransferIntent.RECEIVE_KV
                    unhashed_local_block_ids = (
                        blocks.get_unhashed_block_ids_all_groups()
                    )
                    block_ids_send_to_remote = self.get_sw_clipped_blocks(
                        unhashed_local_block_ids
                    )
                    block_starts = self._remote_block_starts(blocks)
                    self._reqs_to_recv[request.request_id] = (
                        request,
                        block_ids_send_to_remote,
                    )
                    self._pending_worker_receives[request.request_id] = remote_engine_id
                    # Replay groups are deliberately empty; a request with no
                    # destination at all would leave P nothing to write.
                    assert any(
                        len(block_id) for block_id in block_ids_send_to_remote
                    ), "D allocated external tokens but no KV group has blocks"

                logger.debug(
                    "Sending transfer request_id %s intent %s with block ids %s",
                    request.request_id,
                    intent.value,
                    block_ids_send_to_remote,
                )
                self._async_loop.call_soon_threadsafe(
                    self.send_to_peer_infos.put_nowait,
                    (
                        remote_engine_id,
                        (
                            "block_ids",
                            (
                                request.request_id,
                                intent.value,
                                block_ids_send_to_remote,
                                self.engine_id,
                                block_starts,
                            ),
                        ),
                    ),
                )
                # Only trigger 1 KV transfer per request.
                params["do_remote_prefill"] = False
        # P side
        else:
            if params.get("do_remote_decode"):
                params["do_remote_decode"] = False

    def update_prefill_req_chunk(
        self,
        meta: NixlConnectorMetadata,
        request_id: ReqId,
        num_scheduled_tokens: int,
        num_computed_tokens: int,
        new_block_ids: tuple[list[int], ...],
    ):
        pass

    def update_prefill_req(
        self,
        meta: NixlConnectorMetadata,
        request_id: ReqId,
        num_scheduled_tokens: int,
        num_computed_tokens: int,
        new_block_ids: BlockIds | None,
        block_state: "KVConnectorBlockState | None",
    ):
        # Plain requests served by the producer itself have nothing to send.
        if request_id not in self._reqs_to_send:
            return

        if new_block_ids is not None and not self._aligned_mamba_block_sizes:
            for index, new_block_id in enumerate(new_block_ids):
                if request_id not in self._reqs_blocks:
                    self._reqs_blocks[request_id] = [
                        [] for _ in range(self.kv_group_nums)
                    ]
                self._reqs_blocks[request_id][index].extend(
                    new_block_id if new_block_id is not None else []
                )

        prefill_tokens, layer_wise, remote_engine_id, transfer_id = self._reqs_to_send[
            request_id
        ]

        if num_computed_tokens + num_scheduled_tokens < prefill_tokens:
            return

        send_dst = meta.reqs_to_send if not layer_wise else meta.reqs_to_send_layerwise
        if self._aligned_mamba_block_sizes:
            if (
                block_state is None
                or (live_blocks := block_state.get_block_ids(request_id)) is None
            ):
                raise RuntimeError(f"Missing live KV block table for {request_id}")
            clipped = list(self.get_sw_clipped_blocks(live_blocks))
            # Align checkpoints can leave null gaps or move during CoW.
            # D replays the final prompt token from the state at prefill_tokens.
            for group_id, block_size in self._aligned_mamba_block_sizes.items():
                state_index = cdiv(prefill_tokens, block_size) - 1
                group = live_blocks[group_id]
                if (
                    not 0 <= state_index < len(group)
                    or group[state_index] == NULL_BLOCK_ID
                ):
                    raise RuntimeError(
                        f"Missing Mamba state for {request_id} in group {group_id} "
                        f"at {prefill_tokens} tokens"
                    )
                clipped[group_id] = [group[state_index]]
            block_ids = tuple(clipped)
        else:
            block_ids = self.get_sw_clipped_blocks(self._reqs_blocks[request_id])

        logger.debug("block ids send to local worker is: %s", block_ids)
        # Replay groups are deliberately empty; a request with no source at all
        # would mean P holds no KV for it.
        assert any(len(block_id) for block_id in block_ids), (
            "no KV group has blocks to send"
        )
        # P only need local block and remote_engine_id
        send_dst[request_id] = ReqMeta(
            block_ids,
            None,
            remote_engine_id,
            False,
            prefill_tokens,
            transfer_id=transfer_id,
        )
        self._pending_worker_sends.add(request_id)
        # Preemption can re-register a request; a half-handshake from the run
        # it invalidated must not resolve this one.
        self._sends_completed_early.discard(request_id)
        self._sends_awaiting_release.discard(request_id)
        # for write, start time record after schedule
        self._reqs_to_send_time_record[request_id] = (
            time.perf_counter() + self._kv_lease_duration
        )
        self._reqs_blocks.pop(request_id, None)
        self._reqs_to_send.pop(request_id)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = NixlConnectorMetadata()

        # D side
        if self.is_consumer:
            self._renew_queued_receives(time.perf_counter())
            # Loop through _reqs_to_recv and convert to ReqMeta.
            for req_id, (req, block_ids) in self._reqs_to_recv.items():
                assert req.kv_transfer_params is not None
                meta._add_new_req(
                    request_id=req_id,
                    local_block_ids=block_ids,
                    engine_id=req.kv_transfer_params.get("remote_engine_id"),
                )
            # Clear need recv
            self._reqs_to_recv.clear()
            meta.reqs_to_abort = self._reqs_not_processed_recv
            self._reqs_not_processed_recv = set()
        # P side
        else:
            # A new/resumed request carries its complete current block table.
            # Preemption invalidates the previously accumulated physical IDs.
            for new_req in scheduler_output.scheduled_new_reqs:
                self._reqs_blocks.pop(new_req.req_id, None)
                self.update_prefill_req(
                    meta,
                    new_req.req_id,
                    scheduler_output.num_scheduled_tokens[new_req.req_id],
                    new_req.num_computed_tokens,
                    new_req.block_ids,
                    scheduler_output.kv_connector_block_state,
                )

            # add chunked done requests
            scheduled_cached_reqs = scheduler_output.scheduled_cached_reqs
            for idx, request_id in enumerate(scheduled_cached_reqs.req_ids):
                if request_id in scheduled_cached_reqs.resumed_req_ids:
                    logger.info(
                        "NIXL rebuilt resumed send blocks req=%s old_sizes=%s new_sizes=%s",
                        request_id,
                        [len(x) for x in self._reqs_blocks.get(request_id, [])],
                        [
                            len(x or [])
                            for x in scheduled_cached_reqs.new_block_ids[idx]
                        ],
                    )
                    self._reqs_blocks.pop(request_id, None)
                self.update_prefill_req(
                    meta,
                    request_id,
                    scheduler_output.num_scheduled_tokens[request_id],
                    scheduled_cached_reqs.num_computed_tokens[idx],
                    scheduled_cached_reqs.new_block_ids[idx],
                    scheduler_output.kv_connector_block_state,
                )

            meta.reqs_to_send_time_record = self._reqs_to_send_time_record
            self._reqs_to_send_time_record = {}

        if self.prefix_state is not None:
            self.prefix_state.add_metadata(meta, scheduler_output, self.peer_node_metas)
        return meta

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        """Release scheduler-side ownership after worker WRITE completion.

        Also drops completions for sends this engine is not waiting on.  The
        worker reports one no matter how a send ends, including a lease that
        expires long after the request left the scheduler, and the scheduler
        then does ``assert req_id in self.requests`` and kills the engine.  A
        send is in ``_pending_worker_sends`` from the moment it is handed to the
        worker, so anything outside that set is a completion whose blocks are
        already freed and must not be reported again.
        """
        if self.prefix_state is not None:
            self.prefix_state.completed(connector_output)
        if self.is_consumer:
            for req_id in connector_output.finished_recving or ():
                self._pending_worker_receives.pop(req_id, None)
                self._cancelled_receives.discard(req_id)
            worker_meta = connector_output.kv_connector_worker_meta
            if isinstance(worker_meta, IluNixlReceiveWorkerMetadata):
                for req_id in worker_meta.cancellations:
                    self._cancel_active_receive(req_id)
        finished = connector_output.finished_sending
        if not finished:
            return
        stale = finished - self._pending_worker_sends
        if stale:
            # A leak would show up here as a request that is never freed, so
            # this is loud rather than silent.
            logger.warning(
                "Ignoring send completion for %d request(s) this engine no "
                "longer owns: %s",
                len(stale),
                sorted(stale),
            )
            finished -= stale

        # The scheduler frees blocks only for a request it has finished, so a
        # completion that overtakes the finish would trip its
        # ``assert request.is_finished()``.  ``request_finished_all_groups``
        # releases these instead, once the finish actually lands.
        early = finished - self._sends_awaiting_release
        if early:
            logger.info(
                "Withholding send completion for %d unfinished request(s): %s",
                len(early),
                sorted(early),
            )
            self._sends_completed_early |= early
            finished -= early

        self._sends_awaiting_release -= finished
        self._pending_worker_sends -= finished

    def _await_send_release(self, req_id: ReqId) -> None:
        """Record that the scheduler is holding blocks for a worker send."""
        if req_id in self._pending_worker_sends:
            self._sends_awaiting_release.add(req_id)

    def _cancel_active_receive(self, req_id: ReqId) -> None:
        peer = self._pending_worker_receives.get(req_id)
        if peer is None or req_id in self._cancelled_receives:
            return
        try:
            self._get_or_connect_peer(peer)
        except NodeError as exc:
            logger.warning("Cannot cancel active NIXL receive %s: %s", req_id, exc)
            return
        self._cancelled_receives.add(req_id)
        self._async_loop.call_soon_threadsafe(
            self.send_to_peer_infos.put_nowait,
            (peer, (CANCEL_RECEIVE_MSG, (req_id, self.engine_id))),
        )

    def has_pending_push_work(self) -> bool:
        """Keep the engine loop alive while push work can still make progress."""
        return bool(
            self._reqs_to_send
            or self._reqs_blocks
            or self._reqs_to_send_time_record
            or self._pending_worker_sends
        )

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """
        from vllm.v1.request import RequestStatus

        params = request.kv_transfer_params
        logger.debug(
            "NIXLConnector request_finished(%s), request_status=%s, "
            "kv_transfer_params=%s",
            request.request_id,
            request.status,
            params,
        )
        if self.is_consumer:
            self._queued_receives.pop(request.request_id, None)
        if not params:
            return False, None

        # D side
        if self.is_consumer:
            if params.get("do_remote_prefill"):
                # If do_remote_prefill is still True when the request is finished,
                # update_state_after_alloc must not have been called (the request
                # must have been aborted before it was scheduled).
                remote_engine_id = params.get("remote_engine_id")
                if not remote_engine_id:
                    return False, {}
                try:
                    self._get_or_connect_peer(remote_engine_id)
                except NodeError:
                    return False, {}
                empty_block_ids = [[] for _ in range(self.kv_group_nums)]
                self._async_loop.call_soon_threadsafe(
                    self.send_to_peer_infos.put_nowait,
                    (
                        remote_engine_id,
                        (
                            "block_ids",
                            (
                                request.request_id,
                                TransferIntent.CANCEL.value,
                                empty_block_ids,
                                self.engine_id,
                            ),
                        ),
                    ),
                )
                params["do_remote_prefill"] = False
                return False, None

            if request.request_id in self._pending_worker_receives:
                self._reqs_not_processed_recv.add(request.request_id)
                self._cancel_active_receive(request.request_id)
                return True, {}
            return False, None
        # P side
        else:
            if params.get("do_remote_decode") or (
                request.request_id in self._reqs_to_send
                and request.request_id not in self._pending_worker_sends
            ):
                params["do_remote_decode"] = False
                # Allocation clears the routing flag before the final prefill
                # chunk hands source blocks to the workers. A request finished
                # in that interval has no local WRITE to wait for.
                self._reqs_to_send.pop(request.request_id, None)
                self._reqs_blocks.pop(request.request_id, None)
                return False, None

            if request.request_id in self._sends_completed_early:
                # The worker proved this send terminal while the request was
                # still running, so the completion was withheld. The caller
                # has asserted the request is finished, so release it here.
                self._sends_completed_early.discard(request.request_id)
                self._pending_worker_sends.discard(request.request_id)
                return False, {}

            if (
                request.status
                not in (
                    RequestStatus.FINISHED_LENGTH_CAPPED,
                    RequestStatus.FINISHED_STOPPED,
                )
                and params.get("do_remote_decode") is not None
            ):
                assert not params.get("do_remote_decode")
                # for P, when P send info to worker then aborted, all we can do is wait kv write(may write) done
                self._await_send_release(request.request_id)
                return True, {}

            delay_free = any(len(block_id) for block_id in block_ids)
            if delay_free:
                self._await_send_release(request.request_id)
            return delay_free, {}

    def scheduler_loop(self, metadata: dict[int, KVConnectorHandshakeMetadata]):
        asyncio.set_event_loop(self._async_loop)

        async def tasks():
            background_tasks = {
                asyncio.create_task(self._worker_data_forward()),
                asyncio.create_task(self._run_send_infos()),
                asyncio.create_task(self._proxy_connector(metadata)),
            }
            done, pending = await asyncio.wait(
                background_tasks,
                return_when=asyncio.FIRST_EXCEPTION,
            )
            try:
                for task in done:
                    if error := task.exception():
                        raise error
            finally:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

        try:
            self._async_loop.run_until_complete(tasks())
        except Exception:
            logger.fatal("An exception occurred in the scheduler background thread")
            traceback.print_exc()

    def _refresh_kv_offload_node_info(self) -> None:
        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is None:
            return
        from ..ilu_nixl_common import update_kv_offload_node_info

        server_addr = str(self.node_info.get("server_addr", resolve_server_addr()))
        update_kv_offload_node_info(self.node_info, vllm_config, server_addr)

    async def _proxy_connector(self, metadata: dict[int, KVConnectorHandshakeMetadata]):
        """
        TODO(gyf): add a zmq based to keep alive
        """
        connect_failures = 0
        disconnect_failures = 0
        proxy = require_proxy_zmq_path(connector="opt_nixl")
        while not self._stop_event.is_set():
            self._refresh_kv_offload_node_info()
            addr = proxy.replace("tcp://", "")
            host, port = addr.rsplit(":", 1)
            keepalive_port = int(port) + 1
            # this port is used for keep alive
            addr = f"{host}:{keepalive_port}"
            writer = None
            connected = False
            connected_at = 0.0
            try:
                reader, writer = await asyncio.open_connection(host, keepalive_port)
                writer.write(
                    msgspec.msgpack.encode(
                        (PUT_NODE_META_MSG, self.node_info, metadata)
                    )
                )
                writer.write(b"info_done\0")
                await writer.drain()
                connected = True
                connected_at = time.monotonic()
                if connect_failures > 0:
                    logger.info(
                        "Connected to proxy keepalive %s after %d retry attempt(s)",
                        addr,
                        connect_failures,
                    )
                    connect_failures = 0
                await reader.readexactly(1)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self._stop_event.is_set():
                    break
                if connected:
                    if time.monotonic() - connected_at >= 1.0:
                        disconnect_failures = 0
                    disconnect_failures += 1
                    if disconnect_failures == 1:
                        logger.warning(
                            "Proxy keepalive connection to %s closed (%s); "
                            "reconnecting...",
                            addr,
                            e,
                        )
                    else:
                        logger.debug(
                            "Proxy keepalive connection to %s closed (attempt %d): %s",
                            addr,
                            disconnect_failures,
                            e,
                        )
                else:
                    disconnect_failures = 0
                    connect_failures += 1
                    if connect_failures == 1:
                        logger.warning(
                            "Cannot connect to: %s(use PORT+1 to keep alive): %s; "
                            "waiting for proxy...",
                            addr,
                            e,
                        )
                    else:
                        logger.debug(
                            "Cannot connect to: %s(use PORT+1 to keep alive) "
                            "(attempt %d): %s",
                            addr,
                            connect_failures,
                            e,
                        )
                await asyncio.sleep(_KEEPALIVE_RETRY_INTERVAL_S)
            finally:
                if writer is not None:
                    writer.close()
                    with suppress(Exception):
                        await writer.wait_closed()

    async def _worker_data_forward(
        self,
    ):
        """Forward peer control messages and ACK router teardown on this loop."""
        # a socket publish infos to workers, tcp://ip:port
        scheduler_addr = self.scheduler_addr
        path = make_zmq_path("tcp", self.local_addr)
        with (
            make_zmq_socket(
                path=path,
                ctx=self.ctx,
                socket_type=zmq.ROUTER,
                bind=True,
            ) as recv_from,
            make_zmq_socket(
                path=scheduler_addr,
                ctx=self.ctx,
                socket_type=zmq.XPUB,
                bind=True,
            ) as publish_to_connector,
        ):
            # get sub from worker
            expected_workers = self.node_info["tp_size"] * self.node_info["pp_size"]
            for _ in range(expected_workers):
                if await publish_to_connector.recv() != b"\x01":
                    raise RuntimeError(
                        "NIXL handshake listener failed to connect to connector"
                    )
            await publish_to_connector.send(b"READY")
            recv_from.setsockopt(zmq.RCVTIMEO, 100)
            pending: dict[int, dict[str, Any]] = {}
            completed: dict[int, tuple[str, bytes]] = {}

            async def reply(identity: bytes, payload: bytes) -> None:
                await recv_from.send_multipart((identity, b"", payload))

            def remember_completed(
                teardown_id: int, engine_id: str, result: bytes
            ) -> None:
                completed[teardown_id] = (engine_id, result)
                if len(completed) > 4096:
                    completed.pop(next(iter(completed)))

            async def expire_teardowns() -> None:
                now = time.monotonic()
                for teardown_id, state in list(pending.items()):
                    if now < state["deadline"]:
                        continue
                    logger.error(
                        "NIXL teardown %s timed out for %s: %d/%d worker ACKs",
                        teardown_id,
                        state["engine_id"],
                        len(state["acks"]),
                        expected_workers,
                    )
                    for waiter in state["waiters"]:
                        await reply(waiter, TEARDOWN_RESULT_FAILED)
                    remember_completed(
                        teardown_id, state["engine_id"], TEARDOWN_RESULT_FAILED
                    )
                    del pending[teardown_id]

            while True:
                try:
                    await expire_teardowns()
                    identity, _, data = await recv_from.recv_multipart()
                    # E25 uses this existing P/D endpoint. State messages are
                    # handled locally and never published as worker commands.
                    from vllm_iluvatar.v1.worker.prefill_state.source_state import (
                        GET_STATE,
                        serve_state,
                    )

                    try:
                        message = msgspec.msgpack.decode(data)
                    except Exception:
                        message = None
                    if (
                        isinstance(message, (tuple, list))
                        and message
                        and message[0] == GET_STATE
                    ):
                        state_reply, state_payload = serve_state(
                            self.prefix_state.wire
                            if self.prefix_state is not None and not self.is_consumer
                            else None,
                            self.engine_id,
                            message,
                        )
                        await recv_from.send_multipart(
                            (
                                identity,
                                b"",
                                msgspec.msgpack.encode(state_reply),
                                state_payload,
                            )
                        )
                        continue

                    if (
                        isinstance(message, (tuple, list))
                        and len(message) >= 2
                        and message[0] == TEARDOWN_COMPLETE_MSG
                    ):
                        (
                            remote_engine_id,
                            _generation,
                            teardown_id,
                            rank,
                            status,
                        ) = message[1]
                        await reply(identity, b"")
                        state = pending.get(int(teardown_id))
                        if (
                            state is None
                            or state["engine_id"] != remote_engine_id
                            or not 0 <= int(rank) < expected_workers
                        ):
                            continue
                        state["acks"][int(rank)] = str(status)
                        logger.info(
                            "NIXL teardown ACK id=%s engine=%s rank=%s "
                            "status=%s (%d/%d)",
                            teardown_id,
                            remote_engine_id,
                            rank,
                            status,
                            len(state["acks"]),
                            expected_workers,
                        )
                        if len(state["acks"]) >= expected_workers:
                            result = (
                                TEARDOWN_RESULT_OK
                                if all(
                                    item == "closed" for item in state["acks"].values()
                                )
                                else TEARDOWN_RESULT_FAILED
                            )
                            for waiter in state["waiters"]:
                                await reply(waiter, result)
                            remember_completed(
                                int(teardown_id), remote_engine_id, result
                            )
                            del pending[int(teardown_id)]
                        continue

                    if (
                        isinstance(message, (tuple, list))
                        and message
                        and message[0] == "disconnect"
                    ):
                        remote_engine_id, teardown_id = parse_disconnect_payload(
                            message[1] if len(message) > 1 else ""
                        )
                        self.send_to_peer_infos.put_nowait((remote_engine_id, None))
                        await publish_to_connector.send(data)
                        if teardown_id == 0:
                            await reply(identity, b"")
                            continue
                        if teardown_id in completed:
                            completed_engine, result = completed[teardown_id]
                            await reply(
                                identity,
                                result
                                if completed_engine == remote_engine_id
                                else TEARDOWN_RESULT_FAILED,
                            )
                            continue
                        state = pending.setdefault(
                            teardown_id,
                            {
                                "engine_id": remote_engine_id,
                                "acks": {},
                                "waiters": [],
                                "deadline": time.monotonic() + self._teardown_timeout,
                            },
                        )
                        if state["engine_id"] != remote_engine_id:
                            await reply(identity, TEARDOWN_RESULT_FAILED)
                            continue
                        state["waiters"].append(identity)
                        continue

                    # Prefix match covers a raw disconnect that failed decode.
                    if (
                        message is None
                        and len(data) >= len(DISCONNECT_MSG)
                        and data[: len(DISCONNECT_MSG)] == DISCONNECT_MSG
                    ):
                        self.send_to_peer_infos.put_nowait(("", None))
                    await reply(identity, b"")
                    await publish_to_connector.send(data)
                except zmq.Again:
                    await expire_teardowns()
                    if self._stop_event.is_set():
                        break
                    continue
                except Exception as e:
                    logger.warning("NIXL scheduler forward failed: %r", e)

    async def _run_send_infos(self):
        while not self._stop_event.is_set():
            remote_engine_id, send_infos = await self.send_to_peer_infos.get()
            if send_infos is None:
                # A producer never opens a peer socket to its decoders, so the
                # disconnect of one may have nothing to close.
                peer_meta = self.peer_node_metas.pop(remote_engine_id, None)
                if peer_meta is not None:
                    with suppress(BaseException):
                        peer_meta.socket.close()
                continue
            # when remote disconnect, send_to_peer_infos may still have some infos to send, we drop these infos.
            peer_meta: PeerMeta = self.peer_node_metas.get(remote_engine_id, None)
            if peer_meta is not None:
                await peer_meta.socket.send(msgspec.msgpack.encode(send_infos))
                with suppress(BaseException):
                    # remote may closed when before get disconnect msg, recv msg form a closed remote socket will
                    # get a error
                    await peer_meta.socket.recv()
