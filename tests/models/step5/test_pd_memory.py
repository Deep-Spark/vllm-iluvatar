# SPDX-License-Identifier: Apache-2.0
"""Reclaim inactive Torch segments before external ixmm scratch can exhaust HBM."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_iluvatar.models.step5.ilu_pd import memory
from vllm_iluvatar.models.step5.ilu_pd.connector import IluStep5ProducerNixlWorker


@pytest.mark.parametrize(
    "inactive,expected", [(0, False), (1 << 30, False), ((1 << 30) + 1, True)]
)
def test_reclaims_only_excess_inactive_memory(monkeypatch, inactive, expected):
    release = Mock()
    monkeypatch.setattr(memory.torch.cuda, "memory_allocated", lambda: 10 << 30)
    monkeypatch.setattr(
        memory.torch.cuda, "memory_reserved", lambda: (10 << 30) + inactive
    )
    monkeypatch.setattr(memory.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(memory.torch.cuda, "empty_cache", release)
    assert memory.release_inactive_producer_cache() is expected
    assert release.call_count == int(expected)


def test_does_not_release_graph_owned_allocator_pool(monkeypatch):
    release = Mock()
    monkeypatch.setattr(memory.torch.cuda, "memory_allocated", lambda: 10 << 30)
    monkeypatch.setattr(memory.torch.cuda, "memory_reserved", lambda: 14 << 30)
    monkeypatch.setattr(memory.torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(memory.torch.cuda, "empty_cache", release)
    assert not memory.release_inactive_producer_cache()
    release.assert_not_called()


def test_release_runs_after_rank_readiness_even_without_pending_sends(monkeypatch):
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
        NixlConnectorWorker,
    )

    order = []
    monkeypatch.setattr(
        NixlConnectorWorker,
        "complete_model_forward",
        lambda self: order.append("forward_complete"),
    )

    def reclaim(**kwargs):
        order.append("reclaim")
        return True

    monkeypatch.setattr(memory, "release_inactive_producer_cache", reclaim)
    engine = IluStep5ProducerNixlWorker.__new__(IluStep5ProducerNixlWorker)
    engine.complete_model_forward()
    assert order == ["forward_complete", "reclaim"]
    engine.complete_model_forward()
    assert order == ["forward_complete", "reclaim"] * 2


@pytest.mark.parametrize(
    "step5,role,protected",
    [
        (True, "kv_producer", True),
        (True, "kv_consumer", False),
        (False, "kv_producer", False),
    ],
)
def test_worker_selection_limits_reclamation_to_step5_producer(
    monkeypatch, step5, role, protected
):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorRole,
    )

    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.connector import (
        NixlConnector,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.worker import (
        NixlConnectorWorker,
    )
    from vllm_iluvatar.models.step5.ilu_pd import configuration

    monkeypatch.setattr(KVConnectorBase_V1, "__init__", lambda *args: None)
    monkeypatch.setattr(NixlConnectorWorker, "__init__", lambda *args: None)
    monkeypatch.setattr(configuration, "is_step5_pd", lambda config: step5)
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(engine_id="engine", kv_role=role)
    )
    connector = NixlConnector(config, KVConnectorRole.WORKER, None)
    assert (
        isinstance(connector.connector_worker, IluStep5ProducerNixlWorker) is protected
    )
