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


def _make_comm(*, world_size: int = 2, use_vllm_comm: bool = True, det_ar=None):
    comm = object.__new__(ilu_communicator.IluCommunicator)
    comm.world_size = world_size
    comm.use_vllm_comm = use_vllm_comm
    comm.ixfd_group = object()
    comm.device_group = object()
    if det_ar is not None:
        comm._deterministic_ar = det_ar
    return comm


@pytest.mark.parametrize("use_vllm_comm", [True, False])
@pytest.mark.parametrize("det_ar", [None, False])
def test_all_reduce_default_and_non_opt_in_ignore_env(
    monkeypatch, use_vllm_comm, det_ar
):
    monkeypatch.setenv("VLLM_ILU_DETERMINISTIC_AR", "1")
    comm = _make_comm(world_size=2, use_vllm_comm=use_vllm_comm, det_ar=det_ar)
    native_ar, c10d_ar = Mock(), Mock()
    monkeypatch.setattr(ilu_communicator.ixfd, "all_reduce", native_ar)
    monkeypatch.setattr(torch.distributed, "all_reduce", c10d_ar)
    monkeypatch.setattr(
        comm,
        "all_gather_into_tensor",
        Mock(side_effect=AssertionError("must not enter deterministic AR")),
    )
    x = torch.ones(4, dtype=torch.bfloat16)

    out = comm.all_reduce(x)

    assert out is x
    if use_vllm_comm:
        native_ar.assert_called_once_with(x, group=comm.ixfd_group, async_op=True)
        c10d_ar.assert_not_called()
    else:
        c10d_ar.assert_called_once_with(x, group=comm.device_group)
        native_ar.assert_not_called()


def test_deterministic_all_reduce_context_restores_on_exit_and_error(monkeypatch):
    comm = _make_comm(world_size=2, use_vllm_comm=True, det_ar=False)
    assert comm._deterministic_ar is False
    with comm.deterministic_all_reduce(True):
        assert comm._deterministic_ar is True
        with comm.deterministic_all_reduce(False):
            assert comm._deterministic_ar is False
        assert comm._deterministic_ar is True
    assert comm._deterministic_ar is False

    with (
        pytest.raises(RuntimeError, match="boom"),
        comm.deterministic_all_reduce(True),
    ):
        assert comm._deterministic_ar is True
        raise RuntimeError("boom")
    assert comm._deterministic_ar is False


def test_deterministic_all_reduce_world_size_one_and_empty(monkeypatch):
    comm_ws1 = _make_comm(world_size=1, det_ar=True)
    monkeypatch.setattr(
        comm_ws1,
        "all_gather_into_tensor",
        Mock(side_effect=AssertionError("world_size=1 must skip collective")),
    )
    x = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    assert comm_ws1.all_reduce(x) is x

    comm_ws2 = _make_comm(world_size=2, det_ar=True)
    monkeypatch.setattr(
        comm_ws2,
        "all_gather_into_tensor",
        Mock(side_effect=AssertionError("empty tensor must skip collective")),
    )
    empty = torch.empty(0, dtype=torch.bfloat16)
    assert comm_ws2.all_reduce(empty) is empty


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_deterministic_all_reduce_preserves_non_bf16_path(monkeypatch, dtype):
    comm = _make_comm(world_size=2, use_vllm_comm=True, det_ar=True)
    native_ar = Mock()
    monkeypatch.setattr(ilu_communicator.ixfd, "all_reduce", native_ar)
    monkeypatch.setattr(
        comm,
        "all_gather_into_tensor",
        Mock(side_effect=AssertionError("non-bf16 must keep default AR")),
    )
    x = torch.ones(4, dtype=dtype)
    assert comm.all_reduce(x) is x
    native_ar.assert_called_once()


@pytest.mark.parametrize("use_vllm_comm", [True, False])
@pytest.mark.parametrize("n", [7, 8, 9, 19])
def test_deterministic_all_reduce_chunk_boundaries_and_rank_order(
    monkeypatch, use_vllm_comm, n
):
    chunk = 8
    world_size = 4
    comm = _make_comm(world_size=world_size, use_vllm_comm=use_vllm_comm, det_ar=True)
    monkeypatch.setattr(comm, "_DET_AR_CHUNK_ELEMS", chunk)
    # Construct values where BF16 sequential rounding differs from FP32 sum:
    # large cancellation across ranks 0 and 2 around a small value on rank 1.
    torch.manual_seed(0)
    rank_inputs = [
        torch.full((n,), 1024.0, dtype=torch.bfloat16),
        torch.linspace(0.25, 1.75, n, dtype=torch.bfloat16),
        torch.full((n,), -1024.0, dtype=torch.bfloat16),
        torch.linspace(-0.5, 0.5, n, dtype=torch.bfloat16),
    ]
    call_slices: list[tuple[int, int]] = []
    offset = 0

    def fake_gather(output, sub):
        nonlocal offset
        assert output.is_contiguous(), "all_gather output buffer must be contiguous"
        assert sub.is_contiguous(), "all_gather input buffer must be contiguous"
        cur_len = sub.numel()
        assert output.shape == (world_size * cur_len,)
        rows = output.view(world_size, cur_len)
        for r in range(world_size):
            rows[r].copy_(rank_inputs[r][offset : offset + cur_len])
        call_slices.append((offset, offset + cur_len))
        offset += cur_len

    native_ar = Mock(side_effect=AssertionError("must not call ixfd.all_reduce"))
    c10d_ar = Mock(side_effect=AssertionError("must not call dist.all_reduce"))
    monkeypatch.setattr(ilu_communicator.ixfd, "all_reduce", native_ar)
    monkeypatch.setattr(torch.distributed, "all_reduce", c10d_ar)
    if use_vllm_comm:
        monkeypatch.setattr(
            ilu_communicator.ixfd,
            "all_gather_into_tensor",
            lambda out, sub, group, async_op: fake_gather(out, sub),
        )
    else:
        monkeypatch.setattr(
            torch.distributed,
            "all_gather_into_tensor",
            lambda out, sub, group: fake_gather(out, sub),
        )

    expected = rank_inputs[0].float()
    for r in range(1, world_size):
        expected.add_(rank_inputs[r])
    expected_bf16 = expected.to(torch.bfloat16)

    x = rank_inputs[0].clone()
    out = comm.all_reduce(x)

    assert out is x
    assert out.dtype == torch.bfloat16 and out.shape == (n,)
    assert offset == n
    assert len(call_slices) == (n + chunk - 1) // chunk
    assert torch.equal(out, expected_bf16)


def test_deterministic_all_reduce_non_contiguous_updates_in_place(monkeypatch):
    comm = _make_comm(world_size=2, use_vllm_comm=True, det_ar=True)
    monkeypatch.setattr(comm, "_DET_AR_CHUNK_ELEMS", 3)
    base = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    view = base.t()
    assert not view.is_contiguous()
    r0 = view.clone()
    r1 = (view * 2).to(torch.bfloat16)
    flat_r0, flat_r1 = r0.contiguous().view(-1), r1.contiguous().view(-1)
    offset = 0

    def fake_gather(output, sub):
        nonlocal offset
        assert output.is_contiguous() and sub.is_contiguous()
        k = sub.numel()
        rows = output.view(2, k)
        rows[0].copy_(flat_r0[offset : offset + k])
        rows[1].copy_(flat_r1[offset : offset + k])
        offset += k

    monkeypatch.setattr(comm, "all_gather_into_tensor", fake_gather)
    out = comm.all_reduce(view)
    expected = (r0.float() + r1.float()).to(torch.bfloat16)
    assert out is view
    assert not out.is_contiguous()
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
@pytest.mark.parametrize(
    "chunks,tail,expected_slices",
    [
        (1, 0, [8_388_608]),
        (2, 0, [8_388_608, 8_388_608]),
        (2, 3, [8_388_608, 8_388_608, 3]),
    ],
)
def test_deterministic_all_reduce_real_chunk_peak_memory_cuda(
    monkeypatch, chunks, tail, expected_slices
):
    world_size = 8
    comm = _make_comm(world_size=world_size, use_vllm_comm=True, det_ar=True)
    chunk = comm._DET_AR_CHUNK_ELEMS
    n = chunks * chunk + tail
    x = torch.ones(n, dtype=torch.bfloat16, device="cuda")
    if tail > 0:
        x[-tail:] = torch.tensor(
            [float(i + 2) for i in range(tail)], dtype=torch.bfloat16, device="cuda"
        )
    seen_lengths: list[int] = []

    def fake_gather(output, sub):
        assert output.is_contiguous() and sub.is_contiguous()
        cur_len = sub.numel()
        assert output.shape == (world_size * cur_len,)
        seen_lengths.append(cur_len)
        rows = output.view(world_size, cur_len)
        # Strictly in-place ops so the mock itself adds zero temporary buffers.
        for r in range(world_size):
            rows[r].copy_(sub)
            if r > 0:
                rows[r].mul_(float(r + 1))

    monkeypatch.setattr(comm, "all_gather_into_tensor", fake_gather)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    out = comm.all_reduce(x)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - base_alloc

    # Sum across ranks 0..7 with multipliers 1..8 is 36.
    assert out is x
    assert seen_lengths == expected_slices
    assert torch.equal(
        out[:2], torch.tensor([36.0, 36.0], dtype=torch.bfloat16, device="cuda")
    )
    if tail > 0:
        expected_tail = torch.tensor(
            [36.0 * (i + 2) for i in range(tail)], dtype=torch.bfloat16, device="cuda"
        )
        assert torch.equal(out[-tail:], expected_tail)
    # Contiguous input working-buffer bound: (world_size * 2 + 4) * chunk = 160 MiB.
    expected_work_bytes = (world_size * 2 + 4) * chunk
    assert peak_delta <= expected_work_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
def test_deterministic_all_reduce_non_contiguous_cuda_inplace_and_copy_cost(
    monkeypatch,
):
    world_size = 2
    comm = _make_comm(world_size=world_size, use_vllm_comm=True, det_ar=True)
    chunk = comm._DET_AR_CHUNK_ELEMS
    # Non-contiguous transpose of [chunk // 4, 8] -> 2 * chunk elements.
    base = torch.arange(chunk * 2, dtype=torch.bfloat16, device="cuda").reshape(
        chunk // 4, 8
    )
    # Keep values bounded to avoid BF16 overflow while testing non-contiguous copy.
    base.fmod_(7.0).add_(1.0)
    view = base.t()
    assert not view.is_contiguous()
    expected = (view.float() * 3.0).to(torch.bfloat16)

    def fake_gather(output, sub):
        cur_len = sub.numel()
        rows = output.view(world_size, cur_len)
        rows[0].copy_(sub)
        rows[1].copy_(sub)
        rows[1].mul_(2.0)

    monkeypatch.setattr(comm, "all_gather_into_tensor", fake_gather)
    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    out = comm.all_reduce(view)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - base_alloc

    assert out is view
    assert not out.is_contiguous()
    assert torch.equal(out, expected)
    # Non-contiguous input includes one contiguous input copy (view.numel() * 2 B)
    # on top of the explicit working buffers.
    expected_work_plus_copy = (world_size * 2 + 4) * chunk + view.numel() * 2
    assert peak_delta <= expected_work_plus_copy
    assert peak_delta > (world_size * 2 + 4) * chunk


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
