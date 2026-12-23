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


@pytest.mark.parametrize("return_none", [False, True])
def test_compact_reduce_scatter_preserves_contiguous_input(monkeypatch, return_none):
    sizes = [256, 1, 1, 1]
    x = torch.ones(sum(sizes), 4096, dtype=torch.bfloat16)
    comm = object.__new__(ilu_communicator.IluCommunicator)
    comm.world_size = len(sizes)
    comm.rank_in_group = 1
    comm._compact_ragged_gather = True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def reduce_in_place(buf):
        buf.add_(2)
        return None if return_none else buf

    comm.all_reduce = Mock(side_effect=reduce_in_place)
    out = comm.reduce_scatterv(x, dim=0, sizes=sizes)
    comm.all_reduce.assert_called_once()
    torch.testing.assert_close(out, torch.full_like(x[:1], 3))
    assert out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    torch.testing.assert_close(x, torch.ones_like(x))


@pytest.mark.parametrize("capturing", [False, True])
def test_reduce_scatterv_respects_tile_budget_and_capture(monkeypatch, capturing):
    # The uneven input also qualifies for compact all-reduce. A requested
    # tile limit must take precedence, and neither eager path can run in capture.
    sizes = [65, 2, 0, 0, 0, 0, 0, 0]
    x = torch.arange(sum(sizes) * 1024, dtype=torch.float32).reshape(-1, 1024)
    comm = object.__new__(ilu_communicator.IluCommunicator)
    comm.world_size = len(sizes)
    comm.rank_in_group = 1
    comm.device_group = object()
    comm.use_vllm_comm = False
    comm._compact_ragged_gather = True
    comm.all_reduce = Mock(side_effect=AssertionError("unexpected compact reduction"))
    extension = Mock(tile_mb=1)
    extension.rows_per_tile.return_value = 32
    expected = x[sizes[0] :].clone()
    extension.reduce_scatter.return_value = expected
    monkeypatch.setattr(ilu_communicator, "get_ragged_extension", lambda: extension)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    def copy_local(out, padded, group):
        assert group is comm.device_group
        out.copy_(padded.view(len(sizes), max(sizes), -1)[comm.rank_in_group])

    padded_rs = Mock(side_effect=copy_local)
    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", padded_rs)
    result = comm.reduce_scatterv(x, dim=0, sizes=sizes)
    torch.testing.assert_close(result, expected)
    assert extension.reduce_scatter.call_count == int(not capturing)
    assert padded_rs.call_count == int(capturing)


def test_multinode_graph_isolated_comm_lifecycle(monkeypatch):
    """Verify ixfd_group capture switching and profile_cudagraph_memory teardown."""
    from vllm_iluvatar.v1.worker.gpu import cudagraph_utils

    comm = object.__new__(ilu_communicator.IluCommunicator)
    comm._eager_ixfd_group = "eager_comm"
    comm._capture_ixfd_group = None
    comm._graph_ixfd_groups = []
    comm._throwaway_graph_ixfd_groups = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    capturing = {"val": False}
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing["val"]
    )
    created = iter(["iso_throwaway_1", "iso_perm_1"])
    monkeypatch.setattr(comm, "_create_isolated_ixfd_group", lambda: next(created))
    destroyed = []
    monkeypatch.setattr(
        ilu_communicator.ixfd,
        "destroy_process_group",
        lambda g: destroyed.append(g),
    )

    assert comm.ixfd_group == "eager_comm"
    comm.prepare_isolated_graph_comm(throwaway=True)
    assert comm.ixfd_group == "eager_comm"  # outside capture
    capturing["val"] = True
    assert comm.ixfd_group == "iso_throwaway_1"  # during capture
    comm.clear_active_capture_comm()
    assert comm.ixfd_group == "eager_comm"

    # Profile wrapper must keep throwaway comms alive until outer finally block.
    monkeypatch.setattr(
        ilu_communicator.envs, "VLLM_ILU_MULTINODE_GRAPH_ISOLATED_COMM", True
    )
    monkeypatch.setattr(
        ilu_communicator,
        "_MULTINODE_CAPTURE_COMMS",
        [ilu_communicator.weakref.ref(comm)],
    )
    seen_inside = []

    def fake_profile(_self):
        seen_inside.append(
            (cudagraph_utils._IN_PROFILE_CUDAGRAPH_MEMORY, list(destroyed))
        )
        return 123

    wrapped = cudagraph_utils.make_profile_cudagraph_memory(fake_profile)
    assert wrapped(object()) == 123
    assert seen_inside == [(True, [])]
    assert cudagraph_utils._IN_PROFILE_CUDAGRAPH_MEMORY is False
    assert destroyed == ["iso_throwaway_1"]
    assert comm._throwaway_graph_ixfd_groups == []
