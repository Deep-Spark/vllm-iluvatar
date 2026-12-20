# SPDX-License-Identifier: Apache-2.0
"""Verify checkpoint ordering and rollback without pinning any host memory."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import engram


@pytest.mark.parametrize(
    "enabled,peer_enabled,failed_rank",
    [
        (False, True, None),
        (True, False, None),
        (True, True, None),
        (True, True, 0),
        (True, True, 1),
    ],
)
def test_serial_checkpoint_consensus_and_rollback(
    monkeypatch, enabled, peer_enabled, failed_rank
):
    layer = object.__new__(engram.EngramEmbedding)
    torch.nn.Module.__init__(layer)
    group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group=object())
    layer._shared_group = group
    layer.dp_shared_memory = True
    layer._regions = []
    layer.weight = layer.scale = layer._dev_weight = layer._dev_scale = None
    monkeypatch.setattr(engram.settings, "DSV41_SERIAL_ENGRAM", enabled)

    def vote(tensor, *, op, group):
        if not peer_enabled:
            tensor.zero_()

    calls = []

    def exchange(errors, value, *, group):
        errors[0] = value
        if len(calls) == 1 and failed_rank == 1:
            errors[1] = "peer failure"
        calls.append(value)

    def load(local, path, prefix):
        assert local._shared_group is None
        local.weight = local._dev_weight = "weight"
        local._regions.append(1)
        if failed_rank == 0:
            raise RuntimeError("local failure")
        local.scale = local._dev_scale = "scale"
        return 32, 8

    monkeypatch.setattr(engram.EngramEmbedding, "load_from_checkpoint", load)
    monkeypatch.setattr(engram.dist, "all_reduce", vote)
    monkeypatch.setattr(engram.dist, "all_gather_object", exchange)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    engram.bind_shared_load(layer)
    if not (enabled and peer_enabled):
        assert layer.load_from_checkpoint.__func__ is load
        return
    if failed_rank is None:
        assert layer.load_from_checkpoint("path", "prefix") == (32, 8)
        assert layer._regions == [1]
        assert layer._dev_weight == "weight" and layer._dev_scale == "scale"
        assert len(calls) == 2
    else:
        with pytest.raises(RuntimeError, match=f"rank {failed_rank}"):
            layer.load_from_checkpoint("path", "prefix")
        assert len(calls) == failed_rank + 1
        assert layer._regions == []
        assert layer.weight is layer._dev_weight is None
    assert layer._shared_group is group
