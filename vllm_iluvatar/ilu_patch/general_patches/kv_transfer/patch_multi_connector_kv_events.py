# SPDX-License-Identifier: Apache-2.0
"""Enable MultiConnector KV cache events and ephemeral ZMQ endpoint tracking.

Target   : vllm.distributed.kv_transfer.kv_connector.v1.multi_connector.MultiConnector
           vllm.distributed.kv_events.{ZmqEventPublisher,EventPublisherFactory}
Baseline : v0.31.0
Why      : Upstream MultiConnector leaves ``get_kv_connector_kv_cache_events``
           unimplemented and does not unwrap per-child ``kv_cache_events`` in
           ``update_connector_output``, silently dropping ``IluMooncakeStoreKVEvents``
           when ``MultiConnector([IluNixlPushConnector, IluMooncakeStoreConnector])``
           is used on Prefill nodes. In addition, ``ZmqEventPublisher._bind``
           only resolves port 0 on ``get_ip()`` (single NIC), whereas
           ``tcp://0.0.0.0:0`` binds all interfaces cleanly for multi-NIC /
           same-host multi-Prefill deployments.
How      : Wire ``MultiConnector`` event collection/dispatch to
           ``MultiKVConnectorEvents`` and record resolved ``ZmqEventPublisher``
           endpoints for PD proxy scheduler registration metadata.
"""

from __future__ import annotations

from vllm_iluvatar.ilu_patch import general_patch as p


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="forward MultiConnector KV events and track ZMQ publisher endpoints",
    )


def _apply() -> None:
    from vllm.distributed import kv_events
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    from vllm_iluvatar.distributed.kv_transfer.multi_connector_kv_events import (
        bind_kv_event_socket,
        is_bind_kv_event_endpoint,
        multi_get_connector_classes_and_configs,
        multi_get_kv_connector_kv_cache_events,
        multi_update_connector_output,
        offset_kv_event_endpoint_port,
        record_bound_kv_event_publisher,
    )

    origin_get_classes_and_configs = MultiConnector._get_connector_classes_and_configs

    @classmethod
    def _ilu_get_connector_classes_and_configs(cls, vllm_config):
        return multi_get_connector_classes_and_configs(
            cls, vllm_config, origin_get_classes_and_configs
        )

    MultiConnector._get_connector_classes_and_configs = (
        _ilu_get_connector_classes_and_configs
    )
    MultiConnector.get_kv_connector_kv_cache_events = (
        multi_get_kv_connector_kv_cache_events
    )
    MultiConnector.update_connector_output = multi_update_connector_output

    origin_offset_port = kv_events.ZmqEventPublisher.offset_endpoint_port
    origin_is_bind = kv_events.ZmqEventPublisher._is_bind_endpoint
    origin_bind = kv_events.ZmqEventPublisher._bind
    origin_create = kv_events.EventPublisherFactory.create

    @staticmethod
    def _ilu_offset_endpoint_port(
        endpoint: str | None, data_parallel_rank: int
    ) -> str | None:
        return offset_kv_event_endpoint_port(
            endpoint, data_parallel_rank, origin_offset_port
        )

    @staticmethod
    def _ilu_is_bind_endpoint(endpoint: str) -> bool:
        return is_bind_kv_event_endpoint(endpoint, origin_is_bind)

    @staticmethod
    def _ilu_bind(sock, endpoint: str) -> str:
        return bind_kv_event_socket(sock, endpoint, origin_bind)

    @classmethod
    def _ilu_create_publisher(cls, config, data_parallel_rank: int = 0):
        publisher = origin_create(config, data_parallel_rank)
        record_bound_kv_event_publisher(config, data_parallel_rank, publisher)
        return publisher

    kv_events.ZmqEventPublisher.offset_endpoint_port = _ilu_offset_endpoint_port
    kv_events.ZmqEventPublisher._is_bind_endpoint = _ilu_is_bind_endpoint
    kv_events.ZmqEventPublisher._bind = _ilu_bind
    kv_events.EventPublisherFactory.create = _ilu_create_publisher
