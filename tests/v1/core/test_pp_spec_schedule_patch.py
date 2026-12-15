# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the PP+spec schedule bonus-slot / negative-budget guards."""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest

from vllm_iluvatar.ilu_patch.general_patches import patch_pp_spec_schedule as patch


def test_patched_schedule_source_widens_idle_check():
    source = """\
def schedule(self, throttle_prefills=False):
    while True:
        if num_new_tokens == 0:
            continue
        if num_new_tokens == 0:
            break
"""
    patched = patch._patched_schedule_source(source)
    assert "if num_new_tokens == 0:" not in patched
    assert patched.count("if num_new_tokens <= 0:") == 2
    assert "num_new_tokens += self.num_sampled_tokens_per_step" not in patched


def test_equal_computed_with_inflight_drops_drafts():
    """In-flight sample already covers this position; do not rewind."""
    req = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=0,
        num_computed_tokens=10,
        num_in_flight_tokens=6,
        spec_token_ids=[1, 2, 3, 4, 5],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r0": req})
    drafts = SimpleNamespace(req_ids=["r0"])
    patch._align_computed_for_drafts(scheduler, drafts)
    assert req.num_computed_tokens == 10
    assert req.spec_token_ids == []


def test_equal_computed_rolls_back_one_for_bonus_row():
    """Idle computed == tokens: restore tokens-1 so schedule yields drafts+bonus."""
    req = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=0,
        num_computed_tokens=10,
        num_in_flight_tokens=0,
        spec_token_ids=[1, 2, 3, 4, 5],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r0": req})
    drafts = SimpleNamespace(req_ids=["r0"])
    patch._align_computed_for_drafts(scheduler, drafts)
    assert req.num_computed_tokens == 9
    assert req.spec_token_ids == [1, 2, 3, 4, 5]


def test_drop_drafts_when_pp_ahead():
    req = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=0,
        num_computed_tokens=15,
        num_in_flight_tokens=0,
        spec_token_ids=[1, 2, 3, 4, 5],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r0": req})
    drafts = SimpleNamespace(req_ids=["r0"])
    patch._align_computed_for_drafts(scheduler, drafts)
    assert req.spec_token_ids == []
    assert req.num_computed_tokens == 15


def test_behind_computed_unchanged():
    req = SimpleNamespace(
        num_tokens=10,
        num_output_placeholders=0,
        num_computed_tokens=9,
        num_in_flight_tokens=0,
        spec_token_ids=[1, 2, 3, 4, 5],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r0": req})
    drafts = SimpleNamespace(req_ids=["r0"])
    patch._align_computed_for_drafts(scheduler, drafts)
    assert req.num_computed_tokens == 9
    assert req.spec_token_ids == [1, 2, 3, 4, 5]


def test_schedule_patch_installs_on_community_scheduler():
    from vllm.v1.core.sched.scheduler import Scheduler

    patch.register()
    patch._apply()

    assert getattr(Scheduler.schedule, "_ilu_pp_spec_schedule_patched", False)
    source = Scheduler.schedule._ilu_pp_spec_schedule_source
    assert "if num_new_tokens <= 0:" in source
    assert "if num_new_tokens == 0:" not in source
    assert "num_new_tokens += self.num_sampled_tokens_per_step" not in source
    assert getattr(
        Scheduler.update_draft_token_ids, "_ilu_pp_spec_draft_patched", False
    )


@pytest.mark.parametrize("partition", [None, "1,1"])
def test_schedule_and_prefill_cleanup_share_one_install(monkeypatch, partition):
    from vllm.v1.core.sched import scheduler as community

    from vllm_iluvatar.v1.core.sched import prefill_supply

    # Other tests may already have installed an exec-generated schedule.
    # Start with the actual pinned source without mutating the live class.
    source = inspect.getsource(community)
    cls = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "Scheduler"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "schedule"
    )
    original = ast.get_source_segment(source, method, padded=True)
    events = []

    class Scheduler:
        def schedule(self):
            pass

        def update_draft_token_ids(self, drafts):
            pass

        def _free_request(self, request, *, token):
            events.append("free")
            return token

    free = Scheduler._free_request
    monkeypatch.setattr(community, "Scheduler", Scheduler)
    for name in (
        "_ilu_prefill_supply",
        "_ilu_align_prefix_replay_ext_tokens",
        "_ilu_waiting_kv_budget",
    ):
        monkeypatch.setattr(community, name, None, raising=False)
    if partition is None:
        monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    else:
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
    monkeypatch.setattr(
        patch, "inspect", SimpleNamespace(getsource=lambda fn: original)
    )
    monkeypatch.setattr(prefill_supply, "finish", lambda s, r: events.append("finish"))
    patch._apply()
    installed = Scheduler.schedule
    cleanup = Scheduler._free_request
    patch._apply()
    assert Scheduler.schedule is installed
    assert Scheduler._free_request is cleanup
    assert (cleanup is free) == (partition is None)
    rewritten = installed._ilu_pp_spec_schedule_source
    for hook in (
        "_ilu_prefill_supply.plan(",
        "supply_plan.limit(",
        "supply_plan.consume(",
    ):
        assert rewritten.count(hook) == int(bool(partition))

    scheduler = Scheduler()
    for finished in (False, True):
        request = SimpleNamespace(is_finished=lambda done=finished: done)
        assert scheduler._free_request(request, token=42) == 42
    assert events == (["free", "finish", "free"] if partition else ["free", "free"])


def test_prefill_budget_rejects_missing_or_duplicate_anchor():
    anchor = "    # First, schedule the RUNNING requests.\n"
    for count in (0, 2):
        with pytest.raises(RuntimeError, match="re-sync prefill budget hook"):
            patch._patch_prefill_budget_source("def schedule(self):\n" + anchor * count)
