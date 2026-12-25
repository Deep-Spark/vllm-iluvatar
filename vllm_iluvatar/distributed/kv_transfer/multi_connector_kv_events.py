# SPDX-License-Identifier: Apache-2.0
"""MultiConnector KV cache event aggregation and Mooncake KV-event discovery.

Bridges three gaps for multi-node Prefill sharing Mooncake KVCacheStorage:
  1. Wraps per-child ``KVConnectorKVEvents`` inside ``MultiKVConnectorEvents``
     so ``MultiConnector([IluNixlPushConnector, IluMooncakeStoreConnector])``
     forwards ``IluMooncakeStoreKVEvents`` through ``KVOutputAggregator`` to
     ``Scheduler`` / ``ZmqEventPublisher``.
  2. Supports ``tcp://0.0.0.0:0`` ephemeral all-interface ZMQ PUB binding and
     records the OS-assigned port per ``KVEventsConfig`` / ``dp_rank`` so
     multiple Prefill engines on the same host never collide on port 5557.
  3. Auto-populates PD proxy ``node_info`` with Mooncake store locality and the
     reachable ``kv_events_endpoint`` so ``vllm-router`` subscribes
     automatically upon Prefill registration.
"""

from __future__ import annotations

import copy
import os
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import zmq
from vllm.config.kv_events import KVEventsConfig
from vllm.distributed.kv_events import KVCacheEvent, KVConnectorKVEvents
from vllm.logger import init_logger
from vllm.utils.network_utils import get_ip, split_zmq_path

from vllm_iluvatar import envs as ilu_envs
from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.ilu_mooncake.config import (
    IluMooncakeStoreConfig,
    get_requester_local_hostname,
    normalize_optional_str,
    parse_bool,
)

logger = init_logger(__name__)

_MOONCAKE_CONNECTOR_NAMES = frozenset({"IluMooncakeStoreConnector"})
_WILDCARD_HOSTS = frozenset({"*", "0.0.0.0", "::", "[::]"})
_PARENT_KV_TRANSFER_CONFIG_ATTR = "_ilu_parent_kv_transfer_config"

_BOUND_PUBLISHER_LOCK = threading.Lock()
_BOUND_BY_CONFIG: weakref.WeakKeyDictionary[
    Any, dict[int, tuple[str, str | None, str]]
] = weakref.WeakKeyDictionary()
_LAST_BOUND_BY_DP_RANK: dict[int, tuple[str, str | None, str]] = {}


@dataclass(frozen=True)
class TaggedChildKVEvent:
    """Associates a child connector index with one KVCacheEvent across IPC."""

    child_idx: int
    event: KVCacheEvent
    child_template: KVConnectorKVEvents | None = field(
        default=None, compare=False, hash=False, repr=False
    )


class MultiKVConnectorEvents(KVConnectorKVEvents):
    """Composite ``KVConnectorKVEvents`` container for ``MultiConnector``."""

    def __init__(
        self,
        children: Sequence[KVConnectorKVEvents | None],
        num_workers: int = 1,
    ) -> None:
        if num_workers <= 0:
            raise ValueError("num_workers must be greater than zero.")
        self._children: list[KVConnectorKVEvents | None] = list(children)
        self._num_workers = num_workers

    def child_events(self, index: int) -> KVConnectorKVEvents | None:
        if 0 <= index < len(self._children):
            return self._children[index]
        return None

    def add_events(self, events: list[KVCacheEvent]) -> None:
        if not isinstance(events, list):
            raise TypeError("events must be a list of KVCacheEvent.")
        if not events:
            return
        per_child: dict[int, list[KVCacheEvent]] = {}
        child_templates: dict[int, KVConnectorKVEvents] = {}
        untagged: list[KVCacheEvent] = []
        for item in events:
            if isinstance(item, TaggedChildKVEvent):
                per_child.setdefault(item.child_idx, []).append(item.event)
                if item.child_template is not None:
                    child_templates.setdefault(item.child_idx, item.child_template)
            else:
                untagged.append(item)

        for child_idx, child_batch in per_child.items():
            if 0 <= child_idx < len(self._children):
                target = self._children[child_idx]
                if target is None and child_idx in child_templates:
                    cloned = copy.deepcopy(child_templates[child_idx])
                    counter = getattr(cloned, "_event_counter", None)
                    if counter is not None and hasattr(counter, "clear"):
                        counter.clear()
                    else:
                        cloned.clear_events()
                    target = cloned
                    self._children[child_idx] = target
                if target is not None:
                    target.add_events(child_batch)

        if untagged:
            for child in self._children:
                if child is not None:
                    child.add_events(list(untagged))

    def aggregate(self) -> MultiKVConnectorEvents:
        for idx, child in enumerate(self._children):
            if child is not None:
                self._children[idx] = child.aggregate()
        return self

    def increment_workers(self, count: int = 1) -> None:
        if count <= 0:
            raise ValueError("count must be positive.")
        self._num_workers += count
        for child in self._children:
            if child is not None:
                child.increment_workers(count)

    def get_all_events(self) -> list[KVCacheEvent]:
        tagged: list[Any] = []
        for idx, child in enumerate(self._children):
            if child is None:
                continue
            for ev in child.get_all_events():
                tagged.append(
                    TaggedChildKVEvent(
                        child_idx=idx,
                        event=ev,
                        child_template=child,
                    )
                )
        return tagged

    def get_number_of_workers(self) -> int:
        return self._num_workers

    def clear_events(self) -> None:
        for child in self._children:
            if child is not None:
                child.clear_events()
        self._num_workers = 1

    def __bool__(self) -> bool:
        return any(child is not None for child in self._children)

    def __repr__(self) -> str:
        return (
            f"<MultiKVConnectorEvents workers={self._num_workers} "
            f"children={self._children!r}>"
        )


def multi_get_kv_connector_kv_cache_events(
    multi_connector: Any,
) -> MultiKVConnectorEvents | None:
    """Collect ``KVConnectorKVEvents`` from all sub-connectors."""
    children = [
        conn.get_kv_connector_kv_cache_events() for conn in multi_connector._connectors
    ]
    if all(child is None for child in children):
        return None
    return MultiKVConnectorEvents(children=children, num_workers=1)


def multi_update_connector_output(
    multi_connector: Any,
    connector_output: Any,
) -> None:
    """Unwrap both ``MultiKVConnectorWorkerMetadata`` and ``MultiKVConnectorEvents``."""
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorWorkerMetadata,
    )

    multi_worker_meta: MultiKVConnectorWorkerMetadata | None = None
    if connector_output.kv_connector_worker_meta is not None:
        assert isinstance(
            connector_output.kv_connector_worker_meta,
            MultiKVConnectorWorkerMetadata,
        )
        multi_worker_meta = connector_output.kv_connector_worker_meta

    orig_kv_events = connector_output.kv_cache_events
    multi_kv_events = (
        orig_kv_events if isinstance(orig_kv_events, MultiKVConnectorEvents) else None
    )

    try:
        for i, conn in enumerate(multi_connector._connectors):
            if multi_worker_meta is not None:
                connector_output.kv_connector_worker_meta = multi_worker_meta.metadata[
                    i
                ]
            if multi_kv_events is not None:
                connector_output.kv_cache_events = multi_kv_events.child_events(i)
            conn.update_connector_output(connector_output)
    finally:
        connector_output.kv_connector_worker_meta = multi_worker_meta
        connector_output.kv_cache_events = orig_kv_events


def offset_kv_event_endpoint_port(
    endpoint: str | None,
    data_parallel_rank: int,
    origin_fn: Any,
) -> str | None:
    """Keep ephemeral port 0 intact when offsetting endpoints for ``dp_rank > 0``."""
    if endpoint and endpoint.startswith("tcp://"):
        _, _, port = split_zmq_path(endpoint)
        if port == "0":
            return endpoint
    return origin_fn(endpoint, data_parallel_rank)


def is_bind_kv_event_endpoint(endpoint: str, origin_fn: Any) -> bool:
    """Treat ``tcp://0.0.0.0:*`` as a local bind endpoint in addition to ``*``."""
    if endpoint.startswith("tcp://0.0.0.0:"):
        return True
    return bool(origin_fn(endpoint))


def bind_kv_event_socket(
    sock: zmq.Socket,
    endpoint: str,
    origin_fn: Any,
) -> str:
    """Support ``tcp://0.0.0.0:0`` ephemeral port binding across all NICs."""
    if endpoint == "tcp://0.0.0.0:0":
        sock.bind(endpoint)
        _, _, port = split_zmq_path(sock.getsockopt_string(zmq.LAST_ENDPOINT))
        return f"tcp://0.0.0.0:{int(port)}"
    return str(origin_fn(sock, endpoint))


def record_bound_kv_event_publisher(
    config: KVEventsConfig | None,
    dp_rank: int,
    publisher: Any,
) -> None:
    """Record the runtime-resolved ZMQ endpoint after ``EventPublisherFactory.create``."""
    if config is None:
        return
    get_pub_cfg = getattr(publisher, "get_publisher_config", None)
    if not callable(get_pub_cfg):
        return
    pub_cfg = get_pub_cfg()
    if pub_cfg is None or not getattr(pub_cfg, "enable_kv_cache_events", False):
        return
    entry = (
        str(pub_cfg.endpoint),
        str(pub_cfg.replay_endpoint) if pub_cfg.replay_endpoint else None,
        str(pub_cfg.topic or ""),
    )
    with _BOUND_PUBLISHER_LOCK:
        try:
            per_dp = _BOUND_BY_CONFIG.setdefault(config, {})
            per_dp[int(dp_rank)] = entry
        except TypeError:
            pass
        _LAST_BOUND_BY_DP_RANK[int(dp_rank)] = entry


def multi_get_connector_classes_and_configs(
    cls: type[Any],
    vllm_config: Any,
    origin_fn: Any,
) -> list[tuple[type[Any], Any]]:
    """Preserve parent ``MultiConnector`` ``kv_transfer_config`` on child configs.

    Upstream ``MultiConnector._get_connector_classes_and_configs`` creates a
    shallow copy of ``vllm_config`` per child and overwrites its
    ``kv_transfer_config`` with the single child connector's config. Attaching
    the enclosing parent ``kv_transfer_config`` allows sibling connectors (such
    as ``IluNixlPushConnector``) to inspect Mooncake offload topology metadata.
    """
    result = origin_fn(vllm_config)
    parent_kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    if parent_kv_cfg is not None:
        for _, child_config in result:
            setattr(child_config, _PARENT_KV_TRANSFER_CONFIG_ATTR, parent_kv_cfg)
    return result


def _find_mooncake_in_kv_transfer_config(
    kv_cfg: Any,
) -> tuple[bool, dict[str, Any] | None, str | None]:
    from vllm_iluvatar.distributed.kv_transfer import iter_configured_kv_connectors

    for connector_name, extra_cfg, effective_role in iter_configured_kv_connectors(
        kv_cfg
    ):
        if connector_name in _MOONCAKE_CONNECTOR_NAMES:
            return True, extra_cfg, effective_role
    return False, None, None


def find_mooncake_store_extra_config(
    vllm_config: Any,
) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Return ``(enabled, extra_config, effective_kv_role)`` for Mooncake store."""
    for kv_cfg in (
        getattr(vllm_config, "kv_transfer_config", None),
        getattr(vllm_config, _PARENT_KV_TRANSFER_CONFIG_ATTR, None),
    ):
        found = _find_mooncake_in_kv_transfer_config(kv_cfg)
        if found[0]:
            return found
    return False, None, None


def enable_ephemeral_kv_events_for_producer(
    vllm_config: Any,
    *,
    extra_config: Mapping[str, Any] | None = None,
    kv_role: str | None = None,
) -> None:
    """Auto-enable ephemeral ZMQ KV events on Prefill KV-offload producers."""
    if not ilu_envs.VLLM_ILU_MOONCAKE_AUTO_KV_EVENTS:
        return

    kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
    is_producer = bool(getattr(kv_cfg, "is_kv_producer", False)) or kv_role in (
        "kv_producer",
        "kv_both",
    )
    if not is_producer:
        return

    resolved_extra = extra_config
    if resolved_extra is None and kv_cfg is not None:
        _, resolved_extra, _ = _find_mooncake_in_kv_transfer_config(kv_cfg)

    if (
        resolved_extra is not None
        and normalize_optional_str(resolved_extra.get("logical_store_id")) is not None
    ):
        logger.info(
            "Skipping auto-enabled ZMQ KV cache events for logical Mooncake "
            "Store (logical_store_id=%r does not support KV events)",
            resolved_extra.get("logical_store_id"),
        )
        return

    if (
        resolved_extra is not None
        and "enable_kv_events" in resolved_extra
        and not parse_bool(resolved_extra.get("enable_kv_events"), default=True)
    ):
        return

    kv_events_cfg = getattr(vllm_config, "kv_events_config", None)
    if kv_events_cfg is not None and getattr(
        kv_events_cfg, "enable_kv_cache_events", False
    ):
        return

    # Only auto-populate when the user has not explicitly customized KVEventsConfig.
    if kv_events_cfg is not None:
        custom_endpoint = getattr(kv_events_cfg, "endpoint", "tcp://*:5557")
        if custom_endpoint != "tcp://*:5557":
            return

    default_endpoint = (
        ilu_envs.VLLM_ILU_MOONCAKE_KV_EVENTS_ENDPOINT or "tcp://0.0.0.0:0"
    )
    default_topic = ilu_envs.VLLM_ILU_MOONCAKE_KV_EVENTS_TOPIC or ""
    vllm_config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="zmq",
        endpoint=default_endpoint,
        topic=default_topic,
    )
    logger.info(
        "Auto-enabled ZMQ KV cache events (%s) for KV-offload Prefill producer",
        default_endpoint,
    )


def _extract_server_host(server_addr: str) -> str:
    addr = server_addr.strip()
    for prefix in ("http://", "https://", "tcp://"):
        if addr.startswith(prefix):
            addr = addr[len(prefix) :]
            break
    addr = addr.split("/", 1)[0]
    if addr.startswith("[") and "]" in addr:
        return addr[1 : addr.index("]")]
    if ":" in addr:
        return addr.rsplit(":", 1)[0]
    return addr


def _rewrite_wildcard_zmq_endpoint(
    endpoint: str | None, server_host: str
) -> str | None:
    if not endpoint:
        return None
    if not endpoint.startswith("tcp://"):
        return endpoint
    rest = endpoint[len("tcp://") :]
    if ":" not in rest:
        return endpoint
    host_part, port_part = rest.rsplit(":", 1)
    try:
        port_num = int(port_part)
    except ValueError:
        return endpoint
    if port_num <= 0:
        return None
    if (
        host_part in _WILDCARD_HOSTS
        and server_host
        and server_host not in _WILDCARD_HOSTS
    ):
        formatted_host = f"[{server_host}]" if ":" in server_host else server_host
        return f"tcp://{formatted_host}:{port_num}"
    return endpoint


def resolve_advertised_kv_events_endpoint(
    vllm_config: Any,
    server_addr: str,
) -> tuple[str | None, str | None, str]:
    """Resolve reachable ``(endpoint, replay_endpoint, topic)`` for Router SUB."""
    kv_events_cfg = getattr(vllm_config, "kv_events_config", None)
    if kv_events_cfg is None or not getattr(
        kv_events_cfg, "enable_kv_cache_events", False
    ):
        return None, None, ""
    if getattr(kv_events_cfg, "publisher", "null") != "zmq":
        return None, None, ""

    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    dp_index = int(getattr(parallel_cfg, "data_parallel_index", 0) or 0)

    bound: tuple[str, str | None, str] | None = None
    with _BOUND_PUBLISHER_LOCK:
        try:
            per_dp = _BOUND_BY_CONFIG.get(kv_events_cfg)
            if per_dp is not None:
                bound = per_dp.get(dp_index)
        except TypeError:
            bound = None
        if bound is None:
            bound = _LAST_BOUND_BY_DP_RANK.get(dp_index)

    if bound is not None:
        raw_ep, raw_replay, topic = bound
    else:
        from vllm.distributed.kv_events import ZmqEventPublisher

        raw_ep = (
            ZmqEventPublisher.offset_endpoint_port(
                getattr(kv_events_cfg, "endpoint", None), dp_index
            )
            or ""
        )
        raw_replay = ZmqEventPublisher.offset_endpoint_port(
            getattr(kv_events_cfg, "replay_endpoint", None), dp_index
        )
        topic = str(getattr(kv_events_cfg, "topic", "") or "")

    server_host = _extract_server_host(server_addr)
    adv_ep = _rewrite_wildcard_zmq_endpoint(raw_ep, server_host)
    adv_replay = _rewrite_wildcard_zmq_endpoint(raw_replay, server_host)
    return adv_ep, adv_replay, topic


_DEFAULT_MOONCAKE_METRICS_PORT = 9003
_VALID_OFFLOAD_SHARED_MODES = frozenset({"worker", "node", "cluster"})


def _normalize_offload_shared_mode(raw: str, default: str) -> str:
    mode = raw.strip().lower()
    if not mode:
        return default
    if mode not in _VALID_OFFLOAD_SHARED_MODES:
        logger.warning(
            "Invalid kv_offload_shared=%r (expected worker|node|cluster); falling back to %r",
            raw,
            default,
        )
        return default
    return mode


def _resolve_mooncake_metrics_url(
    master_addr: str | None,
    mc_extra: Mapping[str, Any] | None,
    server_host: str = "",
) -> str | None:
    explicit = (
        str(mc_extra.get("metrics_url", "")).strip() if mc_extra is not None else ""
    ) or (ilu_envs.VLLM_ILU_KV_POOL_METRICS_URL or "")
    if explicit:
        return explicit

    if not master_addr:
        return None
    host = _extract_server_host(master_addr)
    if host in _WILDCARD_HOSTS:
        host = server_host if server_host and server_host not in _WILDCARD_HOSTS else ""
    if not host:
        return None

    raw_port = (
        mc_extra.get("metrics_port")
        if mc_extra is not None and "metrics_port" in mc_extra
        else os.getenv("MOONCAKE_MASTER_METRICS_PORT")
    )
    if raw_port is not None and str(raw_port).strip() != "":
        try:
            port = int(str(raw_port).strip())
        except ValueError:
            port = _DEFAULT_MOONCAKE_METRICS_PORT
    else:
        port = _DEFAULT_MOONCAKE_METRICS_PORT
    if port <= 0:
        return None

    formatted = f"[{host}]" if ":" in host else host
    return f"http://{formatted}:{port}/metrics"


def build_mooncake_node_info(
    vllm_config: Any,
    server_addr: str,
) -> dict[str, Any]:
    """Build optional KV-offload sharing & KV-event fields for PD ``PUT_NODE_META_MSG``.

    Publishes the unified ``kv_offload_shared`` scope (``"worker"``, ``"node"``,
    or ``"cluster"``) alongside ``shared_kv_pool_*`` fields.
    """
    info: dict[str, Any] = {}
    server_host = _extract_server_host(server_addr)
    usable_host = server_host if server_host not in _WILDCARD_HOSTS else ""
    has_mc, mc_extra, _ = find_mooncake_store_extra_config(vllm_config)
    env_shared = ilu_envs.VLLM_ILU_KV_OFFLOAD_SHARED or ""
    if has_mc:
        raw_shared = (
            str(mc_extra.get("kv_offload_shared", "")).strip().lower()
            if mc_extra is not None
            else ""
        ) or env_shared
        info["kv_offload_shared"] = _normalize_offload_shared_mode(
            raw_shared, "cluster"
        )
        fallback_ip = usable_host or get_ip()
        seg_host = get_requester_local_hostname(fallback_ip, mc_extra)
        master_addr: str | None = None
        try:
            store_cfg = IluMooncakeStoreConfig.load(mc_extra)
            if (
                isinstance(store_cfg.preferred_segment, str)
                and store_cfg.preferred_segment
            ):
                seg_host = store_cfg.preferred_segment
            info["shared_kv_pool_prefer_same_node"] = bool(
                store_cfg.prefer_alloc_in_same_node
            )
            master_addr = store_cfg.master_server_address
        except Exception:
            prefer_env = os.getenv("MOONCAKE_PREFER_ALLOC_IN_SAME_NODE")
            info["shared_kv_pool_prefer_same_node"] = (
                parse_bool(prefer_env, default=True)
                if prefer_env is not None and prefer_env.strip()
                else True
            )
            master_env = os.getenv("MOONCAKE_MASTER", "").strip()
            if master_env:
                master_addr = master_env
        metrics_url = _resolve_mooncake_metrics_url(
            master_addr, mc_extra, server_host=usable_host
        )
        if metrics_url:
            info["shared_kv_pool_metrics_url"] = metrics_url
        if seg_host:
            info["shared_kv_pool_host"] = _extract_server_host(seg_host)
    else:
        info["kv_offload_shared"] = _normalize_offload_shared_mode(env_shared, "worker")
        if info["kv_offload_shared"] in ("node", "cluster"):
            if usable_host:
                info["shared_kv_pool_host"] = usable_host
            metrics_url = _resolve_mooncake_metrics_url(
                None, None, server_host=usable_host
            )
            if metrics_url:
                info["shared_kv_pool_metrics_url"] = metrics_url

    adv_ep, adv_replay, topic = resolve_advertised_kv_events_endpoint(
        vllm_config, server_addr
    )
    if adv_ep:
        info["kv_events_endpoint"] = adv_ep
        info["kv_events_topic"] = topic
        if adv_replay:
            info["kv_events_replay_endpoint"] = adv_replay
    return info


def update_kv_offload_node_info(
    node_info: dict[str, Any],
    vllm_config: Any,
    server_addr: str | None = None,
) -> dict[str, Any]:
    """Update ``node_info`` with shared KV-offload topology and KV-event fields.

    Shared entry point for all PD proxy registration paths (e.g.
    ``IluNixlPushConnector`` and future connectors).
    Updates ``node_info`` in place and returns it.
    """
    raw_addr = server_addr if server_addr is not None else node_info.get("server_addr")
    resolved_addr = str(raw_addr or "")
    node_info.update(build_mooncake_node_info(vllm_config, resolved_addr))
    return node_info
