# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
"""Exercise the HT manager without allocating a distributed process group."""

import sys
from types import SimpleNamespace

import pytest

from vllm_iluvatar.distributed.device_communicators import all2all


@pytest.mark.parametrize(
    ("sms", "internode", "force_intra", "expected_qps"),
    [
        (16, True, False, 16),  # EP32 on BI-V150
        (20, True, False, 20),
        (8, True, False, 8),
        (16, False, False, 1),
        (16, True, True, 1),
    ],
)
def test_ht_queue_pairs(monkeypatch, sms, internode, force_intra, expected_qps):
    buffer = SimpleNamespace(num_sms=sms)
    monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(Buffer=buffer))
    monkeypatch.setattr(
        all2all.envs, "VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE", force_intra
    )
    manager = object.__new__(all2all.DeepEPHTAll2AllManager)
    manager.internode = internode
    manager.world_size = 32 if internode else 16
    manager.num_sms = 20
    manager.cpu_group = object()

    kwargs = manager._make_all2all_kwargs()
    assert kwargs["num_qps_per_rank"] == expected_qps
    if internode and not force_intra:
        assert kwargs["num_rdma_bytes"] == kwargs["num_nvl_bytes"] > 0
    else:
        assert kwargs["num_rdma_bytes"] == 0
