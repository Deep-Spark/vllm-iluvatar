# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch

from vllm_iluvatar.distributed.device_communicators import ilu_communicator


@pytest.mark.parametrize("use_vllm_comm", [True, False])
def test_preallocated_all_gather_uses_configured_group(monkeypatch, use_vllm_comm):
    comm = object.__new__(ilu_communicator.IluCommunicator)
    comm.use_vllm_comm = use_vllm_comm
    comm.ixfd_group = object()
    comm.device_group = object()
    native, c10d = Mock(), Mock()
    monkeypatch.setattr(ilu_communicator.ixfd, "all_gather_into_tensor", native)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", c10d)
    local = torch.arange(4)
    output = torch.empty(8, dtype=local.dtype)

    comm.all_gather_into_tensor(output, local)

    if use_vllm_comm:
        native.assert_called_once_with(
            output, local, group=comm.ixfd_group, async_op=True
        )
        c10d.assert_not_called()
    else:
        c10d.assert_called_once_with(output, local, group=comm.device_group)
        native.assert_not_called()
