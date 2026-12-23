# SPDX-License-Identifier: Apache-2.0
"""Standalone unit tests for neutral instance-scoped worker/capture/speculator callbacks.

Verifies every optional callback hook in its three lifecycle phases:
1. Unbound (default): original behavior preserved identically, zero overhead.
2. Bound on target instance: callback fires strictly for the bound instance;
   unrelated peer instances in the same process remain unaffected.
3. Unbound / removed: original behavior restored identically.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist


def test_worker_post_weight_reload_callback_lifecycle(monkeypatch):
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_iluvatar.model_executor.layers import utils as layer_utils
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as ll_mod,
    )
    from vllm_iluvatar.v1.worker.gpu_worker import IluWorker

    events: list[tuple[str, object]] = []
    monkeypatch.setattr(Worker, "reload_weights", lambda self, *a, **kw: None)
    monkeypatch.setattr(Worker, "finish_weight_update", lambda self: None)
    monkeypatch.setattr(
        layer_utils,
        "invalidate_fp8_weight_cache",
        lambda m: events.append(("inv_fp8", m)),
    )
    monkeypatch.setattr(
        ll_mod,
        "refresh_model_decode_scales",
        lambda m: events.append(("refresh_scales", m)),
    )

    m_plain = SimpleNamespace(name="plain")
    m_bound = SimpleNamespace(name="bound")

    worker = object.__new__(IluWorker)
    worker._cq_worker_state = None
    worker._weight_update_is_draft = False
    worker.get_model = lambda: m_plain
    worker.get_draft_model = lambda: m_bound

    # 1. Unbound: only generic invalidation + decode scale refresh run.
    worker.reload_weights()
    assert events == [("inv_fp8", m_plain), ("refresh_scales", m_plain)]

    # 2. Bound strictly on m_bound: fires in exact order after generic refresh;
    #    m_plain remains unaffected.
    events.clear()
    m_bound._ilu_post_weight_reload = lambda: events.append(("post_reload", m_bound))
    worker.reload_weights()
    assert events == [("inv_fp8", m_plain), ("refresh_scales", m_plain)]

    events.clear()
    worker._weight_update_is_draft = True
    worker.finish_weight_update()
    assert events == [
        ("inv_fp8", m_bound),
        ("refresh_scales", m_bound),
        ("post_reload", m_bound),
    ]

    # 3. Unbound: reverts cleanly to original path.
    events.clear()
    delattr(m_bound, "_ilu_post_weight_reload")
    worker.finish_weight_update()
    assert events == [("inv_fp8", m_bound), ("refresh_scales", m_bound)]


def test_cudagraph_capture_hook_lifecycle(monkeypatch):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_iluvatar.v1.worker.gpu import cudagraph_utils as ilu_cg

    monkeypatch.setattr(
        "vllm_iluvatar.distributed.device_communicators.ilu_communicator.begin_multinode_graph_capture",
        lambda throwaway=False: False,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.distributed.device_communicators.ilu_communicator.end_multinode_graph_capture",
        lambda: None,
    )
    monkeypatch.setattr(
        "vllm_iluvatar.v1.worker.dp_utils.set_last_all_ranks_decode_only",
        lambda _flag: None,
    )

    desc = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, num_tokens=12, uniform_token_count=6
    )

    def _raw_capture(self, create_forward_fn, progress_bar_desc="Capturing"):
        fn = create_forward_fn(desc, warmup=False)
        return fn(CUDAGraphMode.FULL)

    wrapped = ilu_cg.make_capture(_raw_capture)
    mgr_a = SimpleNamespace(decode_query_len=6)
    mgr_b = SimpleNamespace(decode_query_len=6)
    log: list[str] = []

    def _create(d, warmup=False):
        return lambda mode: log.append("orig_fwd")

    # 1. Unbound.
    wrapped(mgr_a, _create)
    assert log == ["orig_fwd"]

    # 2. Bound on mgr_a only; mgr_b stays untouched.
    def _hook(mgr, create_fn):
        def _wrapped_create(d, warmup=False):
            log.append("hook_create")
            orig_fn = create_fn(d, warmup=warmup)
            return lambda mode: (log.append("hook_pre"), orig_fn(mode))

        return _wrapped_create

    mgr_a._ilu_cg_capture_hook = _hook
    log.clear()
    wrapped(mgr_b, _create)
    assert log == ["orig_fwd"]

    log.clear()
    wrapped(mgr_a, _create)
    assert log == ["hook_create", "hook_pre", "orig_fwd"]

    # 3. Unbound restores original path.
    delattr(mgr_a, "_ilu_cg_capture_hook")
    log.clear()
    wrapped(mgr_a, _create)
    assert log == ["orig_fwd"]


def test_model_runner_pre_execute_model_callback_lifecycle():
    from vllm_iluvatar.v1.worker.gpu import model_runner as ilu_mr

    calls: list[str] = []
    wrapped = ilu_mr.make_idle_dummy_short_circuit_execute_model(
        lambda self, sched, *a, **kw: calls.append(f"orig:{sched}") or "ok"
    )
    r_a = SimpleNamespace(execute_model_state="live")
    r_b = SimpleNamespace(execute_model_state="live")

    # 1. Unbound.
    assert wrapped(r_a, "s0") == "ok"
    assert calls == ["orig:s0"]

    # 2. Bound on r_a only; r_b untouched.
    r_a._ilu_pre_execute_model = lambda self, sched: calls.append(f"pre:{sched}")
    calls.clear()
    wrapped(r_b, "s1")
    assert calls == ["orig:s1"]

    calls.clear()
    wrapped(r_a, "s2")
    assert calls == ["pre:s2", "orig:s2"]

    # 3. Unbound restores original path.
    delattr(r_a, "_ilu_pre_execute_model")
    calls.clear()
    wrapped(r_a, "s3")
    assert calls == ["orig:s3"]


def test_dspark_propose_and_sample_sequential_callback_lifecycle():
    from vllm_iluvatar.v1.worker.gpu.spec_decode.dspark import speculator as ilu_spec

    events: list[Any] = []

    class _StubSpec:
        def __init__(self, *, fail: bool = False):
            self._fail = fail
            self._draft_topk = None
            self.model = SimpleNamespace()

        def _ilu_community_propose(self, ib, am, sm, lhs, ahs, *a, **kw):
            events.append("community_propose")
            if self._fail:
                raise RuntimeError("propose boom")
            return "draft_out"

        def _ilu_community_sample_sequential(self, num_reqs, head_hidden):
            events.append(("community_seq", num_reqs))

    s_a = _StubSpec()
    s_b = _StubSpec()
    ib = SimpleNamespace(num_reqs=2, num_tokens=12)

    # 1. Unbound.
    assert ilu_spec.propose(s_a, ib, None, None, None, None) == "draft_out"
    ilu_spec.sample_sequential(s_a, 2, torch.zeros(2, 4))
    assert events == ["community_propose", ("community_seq", 2)]

    # 2. Bound on s_a only (both success and exception paths); s_b untouched.
    s_a._ilu_pre_propose = lambda self, b: events.append("pre")
    s_a._ilu_post_propose = lambda self, b, out, ok: events.append(("post", out, ok))
    s_a._ilu_sample_sequential_override = lambda self, n, h: (
        events.append(("override_seq", n)) or True
    )

    events.clear()
    ilu_spec.propose(s_b, ib, None, None, None, None)
    ilu_spec.sample_sequential(s_b, 2, torch.zeros(2, 4))
    assert events == ["community_propose", ("community_seq", 2)]

    events.clear()
    assert ilu_spec.propose(s_a, ib, None, None, None, None) == "draft_out"
    ilu_spec.sample_sequential(s_a, 2, torch.zeros(2, 4))
    assert events == [
        "pre",
        "community_propose",
        ("post", "draft_out", True),
        ("override_seq", 2),
    ]

    # Exception path still runs post_propose with succeeded=False.
    s_a._fail = True
    events.clear()
    with pytest.raises(RuntimeError, match="propose boom"):
        ilu_spec.propose(s_a, ib, None, None, None, None)
    assert events == ["pre", "community_propose", ("post", None, False)]
    s_a._fail = False

    # Override returning False falls through cleanly to stock sample_sequential.
    s_a._ilu_sample_sequential_override = lambda self, n, h: (
        events.append("override_decline") or False
    )
    events.clear()
    ilu_spec.sample_sequential(s_a, 2, torch.zeros(2, 4))
    assert events == ["override_decline", ("community_seq", 2)]

    # 3. Unbound restores original paths.
    for attr in (
        "_ilu_pre_propose",
        "_ilu_post_propose",
        "_ilu_sample_sequential_override",
    ):
        delattr(s_a, attr)
    events.clear()
    assert ilu_spec.propose(s_a, ib, None, None, None, None) == "draft_out"
    ilu_spec.sample_sequential(s_a, 2, torch.zeros(2, 4))
    assert events == ["community_propose", ("community_seq", 2)]


def test_prepare_model_decode_optional_extra_vote_lifecycle(monkeypatch):
    from vllm_iluvatar.model_executor.layers.fused_moe import (
        ilu_ixmm_ll_decode as ll_mod,
    )

    monkeypatch.setenv("VLLM_ILU_V41_IXMM_LL_DECODE", "0")
    ep_group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group="EP_CPU")
    seen_payloads: list[Any] = []

    def _gather(out_list, payload, group=None):
        seen_payloads.append(payload)
        out_list[:] = [payload, payload]

    monkeypatch.setattr(dist, "all_gather_object", _gather)

    # 1. Unbound: exact 2-tuple payload preserved, no _ilu_decode_prepare_votes set.
    m_plain = SimpleNamespace(named_modules=lambda: [])
    ll_mod.prepare_model_decode(m_plain, ep_group, None)
    assert seen_payloads == [(False, ())]
    assert not hasattr(m_plain, "_ilu_decode_prepare_votes")

    # 2. Bound: extra vote piggybacked on the SAME single all_gather_object call.
    seen_payloads.clear()
    m_bound = SimpleNamespace(
        named_modules=lambda: [], _ilu_decode_prepare_vote=lambda: ("tok", True)
    )
    ll_mod.prepare_model_decode(m_bound, ep_group, None)
    assert seen_payloads == [(False, (), ("tok", True))]
    assert m_bound._ilu_decode_prepare_votes == [("tok", True), ("tok", True)]

    # 3. Unbound restores exact 2-tuple behavior.
    delattr(m_bound, "_ilu_decode_prepare_vote")
    delattr(m_bound, "_ilu_decode_prepare_votes")
    seen_payloads.clear()
    ll_mod.prepare_model_decode(m_bound, ep_group, None)
    assert seen_payloads == [(False, ())]
    assert not hasattr(m_bound, "_ilu_decode_prepare_votes")
