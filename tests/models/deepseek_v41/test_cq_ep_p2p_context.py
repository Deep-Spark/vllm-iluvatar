from types import SimpleNamespace
from unittest.mock import Mock

import torch


def test_context_ownership_retry_and_teardown(monkeypatch, require_dsv41_kernels):
    from vllm_iluvatar.models.deepseek_v41.perf import ep_p2p, online_eplb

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
