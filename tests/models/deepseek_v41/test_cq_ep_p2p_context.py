from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def test_context_ownership_retry_and_teardown(monkeypatch, require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p, online_eplb

    group_a = SimpleNamespace(cpu_group=object())
    group_b = SimpleNamespace(cpu_group=object())
    device = 0
    monkeypatch.setattr(ep_p2p, "_STATES", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)

    def context(group, index):
        ctx = ep_p2p.EpP2PContext.__new__(ep_p2p.EpP2PContext)
        ctx.pg, ctx.dev_idx, ctx.device = group.cpu_group, index, index
        ctx.local_experts, ctx.top_k = 24, 6
        ctx._closed = False
        ctx._alloc_records = []
        return ctx

    a0, a1, b0 = context(group_a, 0), context(group_a, 1), context(group_b, 0)
    create = Mock(side_effect=[None, a0, b0, a1])
    monkeypatch.setattr(ep_p2p.EpP2PContext, "try_create", create)
    get = ep_p2p.get_ep_p2p_context
    monkeypatch.delenv("VLLM_ILU_DSV41_EP_P2P", raising=False)
    assert get(group_a, 24, 6) is None
    assert create.call_count == 0
    monkeypatch.setenv("VLLM_ILU_DSV41_EP_P2P", "1")
    assert get(group_a, 24, 6) is None
    assert get(group_a, 24, 6) is a0
    assert get(group_a, 24, 6) is a0
    assert get(group_b, 24, 6) is b0
    device = 1
    assert get(group_a, 24, 6) is a1
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group_a)
    reset_eplb = Mock()
    monkeypatch.setattr(online_eplb, "reset_eplb_state", reset_eplb)
    device = 0
    worker_state = online_eplb.CQWorkerState(
        SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=8))
    )
    device = 1
    worker_state.close()
    reset_eplb.assert_not_called()
    assert a0._closed and not b0._closed and not a1._closed
    device = 0
    assert ep_p2p.cached_context(group_a, 24, 6) is None
    assert ep_p2p.cached_context(group_b, 24, 6) is b0
    assert create.call_count == 4


def test_invalid_world_size_never_allocates(monkeypatch, require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    ops = Mock()
    monkeypatch.setattr(ep_p2p, "load_ep_p2p_ops", lambda: ops)
    for size in (1, 17):
        group = SimpleNamespace(world_size=size, rank_in_group=0)
        assert ep_p2p.EpP2PContext.try_create(group, 24, 6) is None
        with pytest.raises(ValueError, match="world_size"):
            ep_p2p.EpP2PContext(group, 24, 6)
    ops.alloc_cumem_slab.assert_not_called()


@pytest.mark.parametrize(
    "phase", ["veto", "alloc", "import", "table", "register", None]
)
@pytest.mark.parametrize("direct", [True, False])
def test_peer_init_faults_release_each_resource_once(
    monkeypatch, require_dsv41_kernels, phase, direct
):
    import threading
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_p2p

    local = threading.local()

    class Settings:
        @property
        def DSV41_FORCE_COLLECTIVE_EP(self):
            return phase == "veto" and local.rank == 2

    monkeypatch.setattr(ep_p2p, "settings", Settings())
    size = 3
    group = SimpleNamespace(cpu_group=object(), world_size=size)
    barrier = threading.Barrier(size, timeout=5)
    exchange = [None] * size
    zeros = torch.zeros

    def gather(out, value, **kwargs):
        exchange[local.rank] = value
        barrier.wait()
        out[:] = exchange
        barrier.wait()

    register = ep_p2p.atexit.register

    def register_callback(callback):
        if phase == "register" and local.rank == 2:
            raise RuntimeError("register")
        return register(callback)

    monkeypatch.setattr(ep_p2p.atexit, "register", register_callback)
    monkeypatch.setattr(ep_p2p.dist, "all_gather_object", gather)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: local.rank)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, **kw: zeros(*a, **{**kw, "device": "cpu"}),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.in_the_same_node_as",
        lambda pg: [True] * size,
    )

    acquired = []
    released = []

    def alloc(world, rank):
        if phase == "alloc" and rank == 2:
            raise RuntimeError("alloc")
        rec = (100 + rank, 4096, 200 + rank, 10 + rank)
        acquired.append(rec)
        ptr, sz, handle, fd = rec
        return ptr, fd, sz, handle

    def import_peer(pid, fd, sz, rank):
        if phase == "import" and rank == 2 and fd == 11:
            raise RuntimeError("import")
        ptr = 1000 + 100 * rank + fd
        acquired.append((ptr, sz, ptr + 1000, -1))
        return ptr, ptr + 1000

    def table(*args):
        if phase == "table" and local.rank == 2:
            raise RuntimeError("table")

    ops = SimpleNamespace(
        alloc_cumem_slab=alloc,
        import_cumem_slab=import_peer,
        init_peer_table_from_slabs=table,
        peer_table_bytes=lambda: 10,
        release_cumem_slab=lambda *rec: released.append(rec),
    )
    monkeypatch.setattr(ep_p2p, "load_ep_p2p_ops", lambda: ops)

    def run(rank):
        local.rank = rank
        peer = SimpleNamespace(**vars(group), rank_in_group=rank)
        ctor = ep_p2p.EpP2PContext
        try:
            context = ctor(peer, 24, 6) if direct else ctor.try_create(peer, 24, 6)
        except ep_p2p._PeerInitializationError:
            return False
        if context is None:
            return False
        context.close()
        context.close()
        return True

    with ThreadPoolExecutor(size) as pool:
        assert list(pool.map(run, range(size))) == [phase is None] * size
    assert acquired
    assert Counter(released) == Counter(acquired)
