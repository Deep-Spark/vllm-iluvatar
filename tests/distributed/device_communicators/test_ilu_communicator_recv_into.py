# SPDX-License-Identifier: Apache-2.0
"""PP receives preserve backend selection and global peer numbering."""

from unittest.mock import MagicMock

import pytest
import torch

from vllm_iluvatar.distributed.device_communicators import ilu_communicator as module


@pytest.mark.parametrize("use_ixfd", [True, False])
@pytest.mark.parametrize("src", [None, 0])
def test_recv_into_uses_selected_backend_and_existing_buffer(
    monkeypatch, use_ixfd, src
):
    ixfd_recv = MagicMock()
    torch_recv = MagicMock()
    monkeypatch.setattr(module.ixfd, "recv", ixfd_recv)
    monkeypatch.setattr(torch.distributed, "recv", torch_recv)
    comm = object.__new__(module.IluCommunicator)
    comm.rank_in_group, comm.world_size = 0, 2
    comm.ranks = [10, 14]
    comm.use_vllm_comm = use_ixfd
    comm.ixfd_group, comm.device_group = "ixfd", "torch"
    tensor = torch.empty(4)

    comm.recv_into(tensor, src)

    peer = 14 if src is None else 10
    if use_ixfd:
        ixfd_recv.assert_called_once_with(tensor, peer, "ixfd")
        torch_recv.assert_not_called()
    else:
        torch_recv.assert_called_once_with(tensor, peer, "torch")
        ixfd_recv.assert_not_called()


def test_allocating_recv_delegates_without_an_extra_buffer(monkeypatch):
    comm = object.__new__(module.IluCommunicator)
    comm.device = torch.device("cpu")
    comm.recv_into = MagicMock()
    result = comm.recv(torch.Size([2, 3]), torch.float32, src=1)
    assert result.shape == (2, 3)
    comm.recv_into.assert_called_once_with(result, 1)


@pytest.mark.parametrize("use_ixfd", [True, False])
@pytest.mark.parametrize("strided", [True, False])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_pp_roundtrip_preserves_bits_and_destination(
    monkeypatch, use_ixfd, strided, dtype
):
    backend = module.ixfd if use_ixfd else torch.distributed
    comm = object.__new__(module.IluCommunicator)
    comm.rank_in_group, comm.world_size = 0, 2
    comm.ranks = [10, 14]
    comm.use_vllm_comm = use_ixfd
    comm.ixfd_group, comm.device_group = "ixfd", "torch"
    bits = torch.tensor([[0, 127], [128, 255]], dtype=torch.uint8)
    source = bits.view(dtype) if dtype.itemsize == 1 else bits.to(dtype)
    wire_dtype = torch.uint8 if dtype.itemsize == 1 else dtype
    destination = torch.empty_like(source)
    if strided:
        source, destination = source.T, destination.T
    sent = []

    def send(buf, peer, group):
        assert buf.dtype == wire_dtype and buf.is_contiguous()
        assert peer == 14 and group == ("ixfd" if use_ixfd else "torch")
        sent.append(buf.clone())

    def recv(buf, peer, group):
        assert buf.dtype == wire_dtype and buf.is_contiguous()
        if not strided:
            assert buf.data_ptr() == destination.data_ptr()
        buf.copy_(sent.pop())

    monkeypatch.setattr(backend, "send", send)
    monkeypatch.setattr(backend, "recv", recv)
    comm.send(source)
    comm.recv_into(destination)
    assert torch.equal(
        destination.contiguous().view(torch.uint8),
        source.contiguous().view(torch.uint8),
    )
