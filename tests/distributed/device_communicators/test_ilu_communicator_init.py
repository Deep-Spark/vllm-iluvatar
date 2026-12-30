# SPDX-License-Identifier: Apache-2.0
"""CPU-only contract tests for ``IluCommunicator.__init__`` and on-demand PyNCCL."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.distributed.device_communicators.cuda_communicator import (
    CudaCommunicator,
)

from vllm_iluvatar.distributed.device_communicators import ilu_communicator


@pytest.fixture(autouse=True)
def _restore_env():
    """Restore any env vars touched during communicator/CQ tests."""
    with patch.dict(os.environ, clear=False):
        yield


class _FakePyNccl:
    def __init__(self, *, group, device):
        self.group = group
        self.device = device
        self.disabled = False
        self.suspended = 0
        self.resumed = 0
        self.destroyed = 0

    def suspend(self):
        self.suspended += 1

    def resume(self):
        self.resumed += 1

    def destroy(self):
        self.destroyed += 1


class _FakeCpuGroup:
    def __init__(self, *, rank: int, world_size: int):
        self._rank = rank
        self._world_size = world_size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._world_size


def _make_init_env(
    monkeypatch,
    *,
    world_size: int = 8,
    rank: int = 0,
    stateless: bool = False,
    all2all_backend: str | None = None,
):
    cpu_group = _FakeCpuGroup(rank=rank, world_size=world_size)
    device_group = None if stateless else object()
    tcp_store_group = object() if stateless else None

    if not stateless:
        monkeypatch.setitem(
            ilu_communicator._world.pg_map,
            cpu_group,
            ("gloo", None),
        )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: world_size
    )
    monkeypatch.setattr(
        torch.distributed,
        "get_process_group_ranks",
        lambda group: list(range(world_size)),
    )
    monkeypatch.setattr(
        torch.distributed, "get_group_rank", lambda group, global_rank: global_rank
    )
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none",
        lambda: (
            SimpleNamespace(
                parallel_config=SimpleNamespace(all2all_backend=all2all_backend)
            )
            if all2all_backend is not None
            else None
        ),
    )

    ixfd_calls: list[object] = []
    destroyed_ixfd: list[object] = []

    class _FakeIxfd:
        @staticmethod
        def init_comm_with_store(group):
            token = ("ixfd", len(ixfd_calls), group)
            ixfd_calls.append(token)
            return token

        @staticmethod
        def destroy_process_group(group):
            destroyed_ixfd.append(group)

    monkeypatch.setattr(ilu_communicator, "ixfd", _FakeIxfd)

    pynccl_calls: list[_FakePyNccl] = []

    def _fake_pynccl_ctor(*, group, device):
        inst = _FakePyNccl(group=group, device=device)
        pynccl_calls.append(inst)
        return inst

    monkeypatch.setattr(
        "vllm.distributed.device_communicators.pynccl.PyNcclCommunicator",
        _fake_pynccl_ctor,
    )
    monkeypatch.setenv("VLLM_ILU_FORCE_NCCL_COMM", "0")
    monkeypatch.setenv("VLLM_FORCE_NCCL_COMM", "0")
    monkeypatch.setenv("VLLM_ILU_MULTINODE_GRAPH_ISOLATED_COMM", "0")

    return SimpleNamespace(
        cpu_group=cpu_group,
        device_group=device_group,
        tcp_store_group=tcp_store_group,
        device=torch.device("cpu"),
        global_ranks=list(range(world_size)),
        global_world_size=world_size,
        ixfd_calls=ixfd_calls,
        destroyed_ixfd=destroyed_ixfd,
        pynccl_calls=pynccl_calls,
    )


@pytest.mark.parametrize("unique_name", ["tp:0", "pp:0", "dp:0", "edp:0", "ep:0"])
def test_non_eplb_groups_skip_pynccl_and_preserve_cuda_contract(
    monkeypatch, unique_name
):
    env = _make_init_env(monkeypatch, world_size=16)

    comm = ilu_communicator.IluCommunicator(
        cpu_group=env.cpu_group,
        device=env.device,
        device_group=env.device_group,
        unique_name=unique_name,
    )

    assert isinstance(comm, CudaCommunicator)
    assert env.pynccl_calls == []
    assert comm.pynccl_comm is None
    assert comm.ca_comm is None
    assert comm.qr_comm is None
    assert comm.symm_mem_comm is None
    assert comm.fi_ar_comm is None
    assert comm.fi_pcie_ipc_ar_comm is None
    assert comm.aiter_ar_comm is None
    assert comm.use_custom_allreduce is False
    assert comm.use_aiter_ag_rs is False
    assert comm.ixfd_group == env.ixfd_calls[0]

    # Lifecycle methods must remain safe no-ops without instantiating PyNCCL.
    comm.suspend()
    comm.resume()
    comm.destroy()
    assert env.pynccl_calls == []
    assert comm.pynccl_comm is None
    assert env.destroyed_ixfd == [env.ixfd_calls[0]]


@pytest.mark.parametrize("stateless", [False, True])
def test_eplb_group_initializes_pynccl_regular_and_stateless(monkeypatch, stateless):
    env = _make_init_env(monkeypatch, world_size=8, stateless=stateless)

    comm = ilu_communicator.IluCommunicator(
        cpu_group=env.cpu_group,
        device=env.device,
        device_group=env.device_group,
        unique_name="eplb:0",
        global_ranks=env.global_ranks if stateless else None,
        global_world_size=env.global_world_size if stateless else None,
        tcp_store_group=env.tcp_store_group,
    )

    assert len(env.pynccl_calls) == 1
    expected_group = env.tcp_store_group if stateless else env.cpu_group
    assert comm.pynccl_comm is env.pynccl_calls[0]
    assert comm.pynccl_comm.group is expected_group
    assert comm.pynccl_comm.device == env.device

    pynccl = comm.pynccl_comm
    comm.suspend()
    comm.resume()
    comm.destroy()
    assert pynccl.suspended == 1
    assert pynccl.resumed == 1
    assert pynccl.destroyed == 1
    assert comm.pynccl_comm is None


def test_ensure_pynccl_comm_is_idempotent_and_skips_world_size_one(monkeypatch):
    env = _make_init_env(monkeypatch, world_size=8)
    comm = ilu_communicator.IluCommunicator(
        cpu_group=env.cpu_group,
        device=env.device,
        device_group=env.device_group,
        unique_name="ep:0",
    )
    assert comm.pynccl_comm is None

    first = comm.ensure_pynccl_comm()
    second = comm.ensure_pynccl_comm()
    assert first is second
    assert len(env.pynccl_calls) == 1
    assert first.group is env.cpu_group

    env_single = _make_init_env(monkeypatch, world_size=1)
    comm_single = ilu_communicator.IluCommunicator(
        cpu_group=env_single.cpu_group,
        device=env_single.device,
        device_group=env_single.device_group,
        unique_name="ep:0",
    )
    assert comm_single.ensure_pynccl_comm() is None
    assert env_single.pynccl_calls == []


def test_use_all2all_constructs_iluvatar_manager_and_rejects_unknown_backend(
    monkeypatch,
):
    env = _make_init_env(
        monkeypatch, world_size=8, all2all_backend="allgather_reducescatter"
    )
    created = []

    class _FakeAgRsManager:
        def __init__(self, cpu_group, tcp_store_group):
            created.append((cpu_group, tcp_store_group))

    monkeypatch.setattr(
        "vllm_iluvatar.distributed.device_communicators.all2all.AgRsAll2AllManager",
        _FakeAgRsManager,
    )

    comm = ilu_communicator.IluCommunicator(
        cpu_group=env.cpu_group,
        device=env.device,
        device_group=env.device_group,
        unique_name="ep:0",
        use_all2all=True,
    )
    assert isinstance(comm.all2all_manager, _FakeAgRsManager)
    assert created == [(env.cpu_group, None)]
    assert env.pynccl_calls == []

    env_bad = _make_init_env(
        monkeypatch, world_size=8, all2all_backend="unsupported_backend"
    )
    with pytest.raises(ValueError, match="Unknown all2all backend"):
        ilu_communicator.IluCommunicator(
            cpu_group=env_bad.cpu_group,
            device=env_bad.device,
            device_group=env_bad.device_group,
            unique_name="ep:0",
            use_all2all=True,
        )


def _make_cq_vllm_config(*, world_size: int):
    from vllm.config.compilation import CUDAGraphMode

    return SimpleNamespace(
        use_v2_model_runner=True,
        parallel_config=SimpleNamespace(
            data_parallel_size=world_size,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            enable_expert_parallel=True,
            enable_elastic_ep=False,
            enable_eplb=False,
            use_ubatching=False,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[96, 144, 192],
            max_cudagraph_capture_size=192,
        ),
        model_config=SimpleNamespace(
            enable_sleep_mode=False,
            enable_cumem_allocator=False,
            hf_text_config=SimpleNamespace(model_type="deepseek_v41"),
        ),
        cache_config=None,
        offload_config=None,
        weight_transfer_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
    )


@pytest.mark.parametrize(
    "world_size,ep_swap_env,online_eplb_env,remote_vote,expect_ensure,expect_swap",
    [
        # EP8 default auto-swap initializes EP pynccl before can_swap().
        (8, None, None, None, True, True),
        # EP16 explicit online EPLB initializes EP pynccl.
        (16, "0", "1", None, True, False),
        # EP16 with both swap and online EPLB disabled skips EP pynccl.
        (16, "0", "0", None, False, False),
        # Asymmetric rank env: remote rank votes 1 -> local rank still calls ensure().
        (16, "0", "0", 1, True, False),
    ],
)
def test_cq_worker_state_ensures_ep_pynccl_only_when_needed(
    monkeypatch,
    world_size,
    ep_swap_env,
    online_eplb_env,
    remote_vote,
    expect_ensure,
    expect_swap,
):
    import sys

    from vllm import envs as vllm_envs

    from vllm_iluvatar.models.deepseek_v41.perf import ivcore30 as perf_pkg
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import (
        ep_swap,
        online_eplb,
    )

    fake_ep_p2p = SimpleNamespace(close_group_contexts=Mock())
    monkeypatch.setitem(
        sys.modules,
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.ep_p2p",
        fake_ep_p2p,
    )
    monkeypatch.setattr(perf_pkg, "ep_p2p", fake_ep_p2p, raising=False)
    monkeypatch.setitem(vars(vllm_envs), "VLLM_ILU_DSV41_PERF", True)
    monkeypatch.setitem(vars(vllm_envs), "VLLM_ENABLE_STARTUP_PLAN", False)

    monkeypatch.delenv("VLLM_ILU_DSV41_EP_P2P", raising=False)
    if ep_swap_env is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_EP_SWAP", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_EP_SWAP", ep_swap_env)
    if online_eplb_env is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_ONLINE_EPLB", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", online_eplb_env)

    class _FakeEpComm:
        def __init__(self):
            self.pynccl_comm = None
            self.ensure_calls = 0

        def ensure_pynccl_comm(self):
            self.ensure_calls += 1
            self.pynccl_comm = SimpleNamespace(
                disabled=False, rank=0, world_size=world_size
            )
            return self.pynccl_comm

    ep_comm = _FakeEpComm()
    dp_group = SimpleNamespace(
        world_size=world_size, rank_in_group=0, cpu_group=object()
    )
    ep_group = SimpleNamespace(device_communicator=ep_comm)

    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: dp_group)
    monkeypatch.setattr("vllm.distributed.get_ep_group", lambda: ep_group)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        ep_swap.torch,
        "empty",
        lambda *a, **kw: torch.zeros(*a, dtype=kw.get("dtype")),
    )

    if remote_vote is not None:
        monkeypatch.setattr(online_eplb.dist, "is_initialized", lambda: True)

        def _fake_vote(tensor, *, op, group):
            if op == online_eplb.dist.ReduceOp.MAX:
                tensor.fill_(max(int(tensor.item()), remote_vote))

        monkeypatch.setattr(online_eplb.dist, "all_reduce", _fake_vote)
    else:
        monkeypatch.setattr(online_eplb.dist, "is_initialized", lambda: False)
        monkeypatch.setattr(ep_swap.dist, "all_reduce", lambda t, **kw: t)

    ws = online_eplb._CQWorkerState(_make_cq_vllm_config(world_size=world_size))
    try:
        assert ep_comm.ensure_calls == int(expect_ensure)
        assert (ep_comm.pynccl_comm is not None) == expect_ensure
        assert (ws.swap is not None) == expect_swap
    finally:
        ws.close()


def test_ivcore30_one_time_pynccl_runtime_warmup_destroys_comm(monkeypatch):
    env = _make_init_env(monkeypatch, world_size=4)
    monkeypatch.setattr(ilu_communicator, "_IVCORE30_PYNCCL_RUNTIME_WARMED_UP", False)
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: True)

    comm1 = ilu_communicator.IluCommunicator(
        cpu_group=env.cpu_group,
        device=torch.device("cuda:0"),
        device_group=env.device_group,
        unique_name="pcp:0",
    )
    comm2 = ilu_communicator.IluCommunicator(
        cpu_group=env.cpu_group,
        device=torch.device("cuda:0"),
        device_group=env.device_group,
        unique_name="pp:0",
    )

    assert len(env.pynccl_calls) == 1
    assert env.pynccl_calls[0].destroyed == 1
    assert comm1.pynccl_comm is None
    assert comm2.pynccl_comm is None


def test_ivcore11_skips_one_time_pynccl_runtime_warmup(monkeypatch):
    env = _make_init_env(monkeypatch, world_size=4)
    monkeypatch.setattr(ilu_communicator, "_IVCORE30_PYNCCL_RUNTIME_WARMED_UP", False)
    monkeypatch.setattr("vllm_iluvatar.ilu_util.arch.is_ivcore30", lambda: False)

    comm = ilu_communicator.IluCommunicator(
        cpu_group=env.cpu_group,
        device=torch.device("cuda:0"),
        device_group=env.device_group,
        unique_name="pcp:0",
    )

    assert env.pynccl_calls == []
    assert comm.pynccl_comm is None
