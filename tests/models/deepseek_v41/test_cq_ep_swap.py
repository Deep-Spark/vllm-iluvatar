# SPDX-License-Identifier: Apache-2.0
"""CPU tests for CQ Target swaps. They do not need model weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import ep_swap as swap


@pytest.mark.parametrize("world", [8, 16])
def test_disjoint_moves_require_stable_improvement(world):
    n = 384 // world
    hist = np.full((3, 1, 384), 8, dtype=np.int32)
    assert not list(swap.swaps(hist, world, 2, 1.15))
    hist[:, 0, :6] = 200
    hist[:, 0, n : n + 6] = 180
    two = list(swap.swaps(hist, world, 2, 1.15))
    assert len(two) == 2
    assert len({i for _, a, b in two for i in (a, b)}) == 4
    for _, a, b in two:
        hist[:, :, [a, b]] = hist[:, :, [b, a]]
    # The average suggests another swap but one sample would regress.
    hist[0] = 8
    assert not list(swap.swaps(hist, world, 2, 1.15))


@pytest.fixture
def balancer(monkeypatch):
    group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group=None)
    obj = swap.SwapBalancer(group, "cpu", 4)
    obj._agree = Mock()
    obj.exchange = Mock()

    def gather(outputs, data, group):
        for out in outputs:
            out.copy_(data)

    monkeypatch.setattr(swap.dist, "all_gather", gather)
    return obj


def test_schedule_uses_only_complete_windows(monkeypatch, balancer):
    obj = balancer
    obj.policy = swap.SwapPolicy(3, 7, 1, 5, 1.2)
    span = torch.zeros(48, 2, dtype=torch.int32)
    obj.layouts = {96: [(None, span)]}
    obj._schedule(7)
    planner = Mock(return_value=[])
    monkeypatch.setattr(swap, "swaps", planner)
    for _ in range(7):
        obj.update(96)
    planner.assert_not_called()
    span[:, 1] = 12
    for _ in range(10):
        obj.update(96)
    assert [call.args[2:] for call in planner.call_args_list] == [(3, 1.2), (1, 1.2)]


@pytest.mark.parametrize("world", [8, 16])
def test_exchange_moves_all_panels_and_gate_rows(monkeypatch, world):
    n = 384 // world
    plan = [(0, 1, n + 2), (0, 3, 2 * n), (0, 3 * n, 4 * n)]
    groups = swap.batches(plan, n)
    order = torch.arange(384)
    for _, a, b in plan:
        order[a], order[b] = b, a
    full = torch.arange(384 * 4, dtype=torch.int32).reshape(384, 4)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(swap.dist, "barrier", Mock())

    def gather(recv, stage, stream):
        group = next(calls)
        for peer, (_, slot, _) in group.items():
            recv[peer].copy_(full[peer * n + slot])

    for rank in range(world):
        group = SimpleNamespace(world_size=world, rank_in_group=rank, cpu_group=None)
        obj = swap.SwapBalancer(group, "cpu", 4)
        obj.comm = SimpleNamespace(all_gather=gather)
        calls = iter(groups)
        part = slice(rank * n, (rank + 1) * n)
        w, s, v, t = [row.clone() for row in full[part].unbind(1)]
        layer = SimpleNamespace(
            local_num_experts=n,
            w13_weight=w.view(torch.int8),
            w13_weight_scale=s.view(torch.float32),
            w2_weight=v.view(torch.int8),
            w2_weight_scale=t.view(torch.float32),
        )
        ids = torch.arange(384)
        runner = SimpleNamespace(
            routed_experts=layer,
            gate=SimpleNamespace(weight=ids.clone()),
            router=SimpleNamespace(
                e_score_correction_bias=ids.clone(),
                bias_vl=ids.clone(),
                _hash_indices_table=None,
            ),
        )
        obj.exchange([(runner, None)], groups, plan)
        assert torch.equal(torch.cat(swap.panels(runner), dim=1), full[order[part]])
        assert all(torch.equal(t, order) for t in swap.gate_rows(runner))


def test_swap_excludes_target_replicas_only(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb as eplb

    monkeypatch.setattr(eplb, "_INITIALIZED", False)
    monkeypatch.setattr(eplb, "_LAYERS", [])
    monkeypatch.setattr(eplb, "_DRAFT_LAYERS", [])
    monkeypatch.setattr(eplb.settings, "VLLM_ILU_DSV41_EP_SWAP", True)
    target = SimpleNamespace(top_k=6, global_num_experts=384, local_num_experts=24)
    draft = SimpleNamespace(top_k=3, global_num_experts=128, local_num_experts=8)
    eplb.register_layer(target)
    eplb.register_layer(draft)
    assert not eplb._LAYERS and [draft] == eplb._DRAFT_LAYERS


def test_transient_small_batch_and_minor_padding(monkeypatch, balancer):
    obj = balancer
    obj.policy = swap.SwapPolicy(3, 7, 1, 5, 1.2)
    span = torch.zeros(48, 2, dtype=torch.int32)
    # 95% full (minor DP padding, e.g. non-multiple-of-8 concurrency): 48*11.5 ~= 547/576 per rank
    span[:45, 1] = 12
    span[45:, 1] = 3
    obj.layouts = {96: [(None, span)]}
    obj._schedule(7)
    planner = Mock(return_value=[])
    monkeypatch.setattr(swap, "swaps", planner)
    for step in range(7):
        if step == 4:
            # Untracked small batch must not clear history or push due out.
            obj.update(6)
        obj.update(96)
    assert planner.call_count == 1


def test_early_install_cleanup_on_empty_layouts(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb as eplb

    group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group=None)
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(eplb, "cq_online_eplb_eligible", lambda cfg, swap=False: swap)
    monkeypatch.setattr(swap, "can_swap", lambda g: True)
    monkeypatch.setattr(
        swap.torch, "empty", lambda *a, **kw: torch.zeros(*a, dtype=kw.get("dtype"))
    )
    monkeypatch.delenv("VLLM_ILU_DSV41_EP_SWAP", raising=False)

    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[96, 144, 192],
            max_cudagraph_capture_size=192,
        ),
    )

    ws = eplb._CQWorkerState(cfg)
    assert ws.swap is not None
    # Early return when no layouts captured must release self.swap and group._cq_swap.
    assert ws.install_replay_hooks(SimpleNamespace()) is None
    assert ws.swap is None and not hasattr(group, "_cq_swap")
    ws.check_weight_reload()


def test_observe_profile_graphs_blocks_swap_captures_and_clears_layouts(monkeypatch):
    import sys

    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf import ivcore30 as perf_pkg
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb as eplb

    close_contexts = Mock()
    fake_ep_p2p = SimpleNamespace(close_group_contexts=close_contexts)
    monkeypatch.setitem(
        sys.modules,
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.ep_p2p",
        fake_ep_p2p,
    )
    monkeypatch.setattr(perf_pkg, "ep_p2p", fake_ep_p2p, raising=False)

    group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group=None)
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(eplb, "cq_online_eplb_eligible", lambda cfg, swap=False: swap)
    monkeypatch.setattr(swap, "can_swap", lambda g: True)
    monkeypatch.setattr(
        swap.torch, "empty", lambda *a, **kw: torch.zeros(*a, dtype=kw.get("dtype"))
    )
    monkeypatch.delenv("VLLM_ILU_DSV41_EP_SWAP", raising=False)

    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[96, 144, 192],
            max_cudagraph_capture_size=192,
        ),
    )

    ws = eplb._CQWorkerState(cfg)
    assert ws.swap is not None and not ws._eplb_registered
    assert ws.swap.accept_captures is True
    # Seed a stale layout before profiling to verify cleanup on exit too.
    ws.swap.capture(192, object(), torch.zeros(48, 2, dtype=torch.int32))
    assert 192 in ws.swap.layouts

    runner = SimpleNamespace()
    with ws.observe_profile_graphs(runner):
        assert ws.swap.accept_captures is False
        ws.swap.capture(144, object(), torch.zeros(48, 2, dtype=torch.int32))
        assert 144 not in ws.swap.layouts

    assert ws.swap.accept_captures is True
    assert not ws.swap.layouts
    # Real graph capture after profiling succeeds normally.
    layout = torch.zeros(48, 2, dtype=torch.int32)
    ws.swap.capture(192, object(), layout)
    assert 192 in ws.swap.layouts and len(ws.swap.layouts[192]) == 1
    ws.close()
    close_contexts.assert_called_once_with(group, 0)


@pytest.mark.parametrize(
    "ep_swap_env,online_eplb_env,expect_swap,expect_target_eplb,expect_draft_eplb",
    [
        (None, None, True, False, True),
        (None, "1", False, True, True),
        ("1", "1", True, False, True),
        ("0", "1", False, True, True),
    ],
)
def test_ep8_auto_swap_and_explicit_online_eplb_precedence(
    monkeypatch,
    ep_swap_env,
    online_eplb_env,
    expect_swap,
    expect_target_eplb,
    expect_draft_eplb,
):
    import sys

    from vllm import envs
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.models.deepseek_v41.perf import ivcore30 as perf_pkg
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb as eplb

    fake_ep_p2p = SimpleNamespace(close_group_contexts=Mock())
    monkeypatch.setitem(
        sys.modules,
        "vllm_iluvatar.models.deepseek_v41.perf.ivcore30.ep_p2p",
        fake_ep_p2p,
    )
    monkeypatch.setattr(perf_pkg, "ep_p2p", fake_ep_p2p, raising=False)
    monkeypatch.setitem(vars(envs), "VLLM_ILU_DSV41_PERF", True)
    monkeypatch.setitem(vars(envs), "VLLM_ENABLE_STARTUP_PLAN", False)

    if ep_swap_env is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_EP_SWAP", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_EP_SWAP", ep_swap_env)
    if online_eplb_env is None:
        monkeypatch.delenv("VLLM_ILU_DSV41_ONLINE_EPLB", raising=False)
    else:
        monkeypatch.setenv("VLLM_ILU_DSV41_ONLINE_EPLB", online_eplb_env)

    group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group=object())
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(swap, "_aligned_comm", lambda w, r: object())
    monkeypatch.setattr(swap.dist, "all_reduce", lambda t, **kw: t)
    monkeypatch.setattr(
        swap.torch, "empty", lambda *a, **kw: torch.zeros(*a, dtype=kw.get("dtype"))
    )
    monkeypatch.setattr(eplb, "_INITIALIZED", False)
    monkeypatch.setattr(eplb, "_LAYERS", [])
    monkeypatch.setattr(eplb, "_DRAFT_LAYERS", [])

    cfg = SimpleNamespace(
        use_v2_model_runner=True,
        parallel_config=SimpleNamespace(
            data_parallel_size=8,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            enable_expert_parallel=True,
            enable_elastic_ep=False,
            enable_eplb=False,
            use_ubatching=False,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[96, 144, 192, 240],
            max_cudagraph_capture_size=240,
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

    ws = eplb._CQWorkerState(cfg)
    try:
        assert (ws.swap is not None) == expect_swap
        target = SimpleNamespace(top_k=6, global_num_experts=384, local_num_experts=48)
        draft = SimpleNamespace(top_k=3, global_num_experts=128, local_num_experts=16)
        eplb.register_layer(target)
        eplb.register_layer(draft)
        assert (target in eplb._LAYERS) == expect_target_eplb
        assert (draft in eplb._DRAFT_LAYERS) == expect_draft_eplb
    finally:
        ws.close()
    assert not eplb._ACTIVE_SWAPS


def test_can_swap_votes_down_when_any_rank_ineligible(monkeypatch):
    group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group=object())
    monkeypatch.setattr(swap, "_aligned_comm", lambda w, r: object())
    seen = []

    def fake_reduce(t, *, op, group):
        seen.append(int(t.item()))

    monkeypatch.setattr(swap.dist, "all_reduce", fake_reduce)
    assert swap.can_swap(group, True) is True
    assert swap.can_swap(group, False) is False
    assert seen == [1, 0]


@pytest.mark.parametrize("world", [8, 16])
def test_draft_swaps_and_exchange_128_experts(monkeypatch, world):
    n = 128 // world
    hist = np.full((3, 3, 128), 6, dtype=np.int32)
    assert not list(swap.swaps(hist, world, 2, 1.08, num_experts=128))
    hist[:, 1, :3] = 120
    hist[:, 1, n : n + 3] = 90
    plan = list(swap.swaps(hist, world, 2, 1.08, num_experts=128))
    assert plan and all(layer == 1 for layer, _, _ in plan)
    groups = swap.batches(plan, n)
    order = torch.arange(128)
    for _, a, b in plan:
        order[a], order[b] = b, a
    full = torch.arange(128 * 4, dtype=torch.int32).reshape(128, 4)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(swap.dist, "barrier", Mock())

    def gather(recv, stage, stream):
        group = next(calls)
        for peer, (_, slot, _) in group.items():
            recv[peer].copy_(full[peer * n + slot])

    for rank in range(world):
        group = SimpleNamespace(world_size=world, rank_in_group=rank, cpu_group=None)
        obj = swap.SwapBalancer(group, "cpu", 4)
        obj.comm = SimpleNamespace(all_gather=gather)
        calls = iter(groups)
        part = slice(rank * n, (rank + 1) * n)
        w, s, v, t = [row.clone() for row in full[part].unbind(1)]
        layer = SimpleNamespace(
            local_num_experts=n,
            w13_weight=w.view(torch.int8),
            w13_weight_scale=s.view(torch.float32),
            w2_weight=v.view(torch.int8),
            w2_weight_scale=t.view(torch.float32),
        )
        ids = torch.arange(128)
        runner = SimpleNamespace(
            routed_experts=layer,
            gate=SimpleNamespace(weight=ids.clone()),
            router=SimpleNamespace(
                e_score_correction_bias=ids.clone(),
                bias_vl=None,
                _hash_indices_table=None,
            ),
        )
        entries = [(None, None), (runner, None), (None, None)]
        obj.exchange(entries, groups, plan, num_experts=128)
        assert torch.equal(torch.cat(swap.panels(runner), dim=1), full[order[part]])
        assert all(
            torch.equal(x, order) for x in swap.gate_rows(runner, num_experts=128)
        )


def test_draft_capture_and_schedule(monkeypatch, balancer):
    obj = balancer
    obj.policy = swap.SwapPolicy(4, 7, 2, 5, 1.08)
    obj.capture(48, object(), torch.zeros(48, 2, dtype=torch.int32))
    assert 48 in obj.layouts
    obj.capture_draft(35, object(), torch.zeros(16, 2, dtype=torch.int32))
    assert 35 not in obj.draft_layouts
    span = torch.zeros(16, 2, dtype=torch.int32)
    obj.capture_draft(40, object(), span)
    assert 40 in obj.draft_layouts
    obj._schedule_draft(7)
    planner = Mock(return_value=[])
    monkeypatch.setattr(swap, "swaps", planner)
    for _ in range(7):
        obj.update_draft(40)
    planner.assert_not_called()
    span[:8, 1] = 8
    span[8:, 1] = 7
    for _ in range(15):
        obj.update_draft(40)
    # After first empty plan, draft schedule backs off to 2 * interval (10 steps).
    assert [call.args[2:] for call in planner.call_args_list] == [(4, 1.08), (2, 1.08)]
    assert all(call.kwargs.get("num_experts") == 128 for call in planner.call_args_list)


def _make_fake_moe_runner(name, local_experts, num_experts, words=4):
    layer = SimpleNamespace(
        layer_name=name,
        local_num_experts=local_experts,
        _eplb_meta=None,
        w13_weight=torch.zeros((local_experts, 4), dtype=torch.int8),
        w13_weight_scale=torch.zeros((local_experts, 1), dtype=torch.float32),
        w2_weight=torch.zeros((local_experts, 4), dtype=torch.int8),
        w2_weight_scale=torch.zeros((local_experts, 1), dtype=torch.float32),
    )
    ids = torch.zeros((num_experts,), dtype=torch.float32)
    return SimpleNamespace(
        routed_experts=layer,
        gate=SimpleNamespace(weight=ids.clone()),
        router=SimpleNamespace(
            e_score_correction_bias=ids.clone(),
            bias_vl=None,
            _hash_indices_table=None,
        ),
    )


def test_install_replay_hooks_asymmetric_draft_layouts_no_deadlock(monkeypatch):
    import threading

    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb as eplb

    world = 2
    barrier = threading.Barrier(world, timeout=5.0)
    slot = [None] * world
    thread_rank = threading.local()

    def sync_all_gather_object(out, obj, group=None):
        r = thread_rank.rank
        slot[r] = obj
        barrier.wait()
        out[:] = list(slot)
        barrier.wait()

    monkeypatch.setattr(swap.dist, "all_gather_object", sync_all_gather_object)
    monkeypatch.setattr(swap, "_aligned_comm", lambda w, r: object())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(eplb, "cq_online_eplb_eligible", lambda cfg, swap=False: swap)
    monkeypatch.setattr(swap, "can_swap", lambda g: True)
    monkeypatch.setattr(
        swap.torch, "empty", lambda *a, **kw: torch.zeros(*a, dtype=kw.get("dtype"))
    )
    monkeypatch.delenv("VLLM_ILU_DSV41_EP_SWAP", raising=False)

    target_n, draft_n = 384 // world, 128 // world
    results = {}
    errors = []

    def run_rank(rank):
        try:
            thread_rank.rank = rank
            group = SimpleNamespace(
                world_size=world, rank_in_group=rank, cpu_group=object()
            )
            ws = eplb._CQWorkerState.__new__(eplb._CQWorkerState)
            ws.group = group
            ws.device_index = 0
            ws.active = False
            ws._target_range = None
            ws._draft_range = None
            ws._hooks = []
            ws._eplb_registered = False
            ws.swap = swap.SwapBalancer(group, "cpu", 4)
            for i in range(40):
                r = _make_fake_moe_runner(f"t.{i}", target_n, 384)
                ws.swap.capture(192, r, torch.zeros((target_n, 2), dtype=torch.int32))
            if rank == 0:
                # Only rank 0 captured Draft layouts; rank 1 has empty draft_layouts.
                for i in range(3):
                    r = _make_fake_moe_runner(f"d.{i}", draft_n, 128)
                    ws.swap.capture_draft(
                        160, r, torch.zeros((draft_n, 2), dtype=torch.int32)
                    )
            target_mgr = SimpleNamespace(run_fullgraph=lambda desc: None)
            draft_mgr = SimpleNamespace(run_fullgraph=lambda desc: None)
            runner = SimpleNamespace(
                cudagraph_manager=target_mgr,
                speculator=SimpleNamespace(query_cudagraph_manager=draft_mgr),
            )
            ws.install_replay_hooks(runner)
            results[rank] = (len(ws._hooks), dict(ws.swap.draft_layouts))
        except BaseException as exc:
            errors.append((rank, exc))

    threads = [threading.Thread(target=run_rank, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), (
            "install_replay_hooks deadlocked on asymmetric draft_layouts"
        )
    assert not errors, f"Unexpected thread errors: {errors}"
    assert results == {0: (1, {}), 1: (1, {})}


def test_install_replay_hooks_clears_draft_layouts_when_draft_eplb_active(monkeypatch):
    from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import online_eplb as eplb

    group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group=object())
    monkeypatch.setattr(swap, "_aligned_comm", lambda w, r: object())
    monkeypatch.setattr(
        swap.dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
    )
    ws = eplb._CQWorkerState.__new__(eplb._CQWorkerState)
    ws.group = group
    ws.device_index = 0
    ws.active = True
    ws._target_range = None
    ws._draft_range = (192, 256)
    ws._hooks = []
    ws._eplb_registered = True
    ws.swap = swap.SwapBalancer(group, "cpu", 4)
    for i in range(40):
        r = _make_fake_moe_runner(f"t.{i}", 48, 384)
        ws.swap.capture(192, r, torch.zeros((48, 2), dtype=torch.int32))
    for i in range(3):
        r = _make_fake_moe_runner(f"d.{i}", 16, 128)
        ws.swap.capture_draft(160, r, torch.zeros((16, 2), dtype=torch.int32))
    assert ws.swap.draft_layouts

    target_mgr = SimpleNamespace(run_fullgraph=lambda desc: None)
    draft_mgr = SimpleNamespace(run_fullgraph=lambda desc: None)
    runner = SimpleNamespace(
        cudagraph_manager=target_mgr,
        speculator=SimpleNamespace(query_cudagraph_manager=draft_mgr),
    )
    assert ws.install_replay_hooks(runner) is ws
    assert not ws.swap.draft_layouts
    with pytest.raises(RuntimeError, match="CQ online EPLB"):
        ws.check_weight_reload(draft=True)
    with pytest.raises(
        RuntimeError, match="Restart the worker to reload swapped experts"
    ):
        ws.check_weight_reload(draft=False)


def test_draft_packet_sets_swap_layout_for_agrs_non_eplb_only(monkeypatch):
    import sys
    from importlib import import_module
    from importlib.util import find_spec

    pkg_name = "vllm_iluvatar.models.deepseek_v41.perf.ivcore30"
    re_name = f"{pkg_name}.routed_experts"
    stubbed = re_name not in sys.modules and find_spec("dsv41_kernels") is None
    if stubbed:
        stub = SimpleNamespace(ep_comm=None, routed_expert=None)
        monkeypatch.setitem(
            sys.modules, "dsv41_kernels", SimpleNamespace(ivcore30=stub)
        )
        monkeypatch.setitem(sys.modules, "dsv41_kernels.ivcore30", stub)
    re_mod = import_module(re_name)
    if stubbed:
        sys.modules.pop(re_name, None)
        pkg_mod = sys.modules.get(pkg_name)
        if pkg_mod is not None and hasattr(pkg_mod, "routed_experts"):
            delattr(pkg_mod, "routed_experts")

    method = re_mod.CQOnlineW4A8.__new__(re_mod.CQOnlineW4A8)
    group = SimpleNamespace(world_size=8, rank_in_group=0, cpu_group=None)
    bal = swap.SwapBalancer(group, "cpu", 4)
    group._cq_swap = bal

    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: group)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(re_mod.settings, "VLLM_ILU_DSV41_EP_SWAP", True)
    monkeypatch.setattr(re_mod, "_get_ilu_output_scale", lambda layer: 1.0)
    monkeypatch.setattr(
        re_mod,
        "routed_expert",
        SimpleNamespace(
            draft_moe_prepare_16_top3=Mock(),
            draft_grouped_w13_16=Mock(),
            draft_routed_swiglu_2304=Mock(),
            draft_grouped_w2_16=Mock(),
            draft_weighted_reduce_bf16=Mock(),
        ),
    )
    monkeypatch.setattr(re_mod, "_call_grouped_16", Mock())

    tokens, n = 40, 16
    pkt = torch.zeros((tokens, 5184), dtype=torch.int8)
    weights = torch.zeros((tokens, 3), dtype=torch.float32)
    ids = torch.zeros((tokens, 3), dtype=torch.int32)
    layer = SimpleNamespace(
        local_num_experts=n,
        global_num_experts=128,
        _eplb_meta=None,
        w13_weight=torch.zeros((n, 4), dtype=torch.int8),
        w13_weight_scale=torch.zeros((n, 4608), dtype=torch.float32),
        w2_weight=torch.zeros((n, 4), dtype=torch.int8),
        w2_weight_scale=torch.zeros((n, 5120), dtype=torch.float32),
    )
    method._draft_packet(layer, pkt, weights, ids, 0)
    layout = vars(layer).pop("_cq_swap_layout", None)
    assert layout is not None and layout.shape == (n, 2)

    # When EPLB is active on Draft, _draft_packet must NOT record _cq_swap_layout.
    layer._eplb_meta = torch.zeros((1,), dtype=torch.int32)
    layer._eplb_hist = torch.zeros((1,), dtype=torch.int32)
    layer._eplb_w13 = layer.w13_weight
    layer._eplb_s13 = layer.w13_weight_scale
    layer._eplb_w2 = layer.w2_weight
    layer._eplb_s2 = layer.w2_weight_scale
    monkeypatch.setattr(re_mod, "ep_comm", SimpleNamespace(prepare_moe_eplb=Mock()))
    monkeypatch.setattr(re_mod, "_prepare_eplb_packet", lambda p, w, i, k: p)
    monkeypatch.setattr(re_mod, "_eplb_hist_for_call", lambda p, h: h)
    monkeypatch.setattr(
        re_mod,
        "_prepare_draft_eplb",
        lambda p, m, h, s, r: (
            torch.zeros((r, 5120), dtype=torch.int8),
            torch.zeros((r,), dtype=torch.float32),
            torch.zeros((s, 2), dtype=torch.int32),
            torch.zeros((tokens + 1,), dtype=torch.int32),
            torch.zeros((r,), dtype=torch.int32),
            torch.zeros((r,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int32),
        ),
    )
    method._draft_packet(layer, pkt, weights, ids, 0)
    assert "_cq_swap_layout" not in vars(layer)
