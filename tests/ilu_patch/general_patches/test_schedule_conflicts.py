# SPDX-License-Identifier: Apache-2.0
"""Check every discovered schedule rule against the installed vLLM source."""

import sys
import textwrap
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_iluvatar import ilu_patch
from vllm_iluvatar.ilu_patch.general_patches.kv_transfer import (
    patch_push_watermark as watermark,
)
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
    patch_prefill_budget as budget,
)
from vllm_iluvatar.ilu_patch.general_patches.models.deepseek_v41 import (
    patch_prefix_replay_alignment as replay,
)
from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
    ScheduleTransform,
    SourceEdit,
)
from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
    patch_dp_ready_replay as ready,
)
from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
    patch_pp_spec_schedule as draft,
)
from vllm_iluvatar.ilu_patch.general_patches.scheduler import (
    patch_schedule as patch,
)


@pytest.fixture(scope="module")
def schedule_rules():
    installer, rules = ilu_patch._discover_patches(register_patches=False)
    assert installer is patch.register_schedule
    assert rules, "No Scheduler.schedule transforms discovered"
    assert all(isinstance(rule, ScheduleTransform) for rule in rules)
    return rules


@pytest.fixture
def isolated_scheduler(monkeypatch, upstream_schedule):
    """Install only into a temporary module, even if the live class was patched."""
    from vllm.v1.core import sched
    from vllm.v1.core.sched import scheduler as community

    from vllm_iluvatar.ilu_patch import general_patch

    isolated = ModuleType(community.__name__)
    vars(isolated).update(vars(community))
    isolated.Scheduler = SimpleNamespace(
        schedule=object(), update_draft_token_ids=object()
    )
    monkeypatch.setitem(sys.modules, community.__name__, isolated)
    monkeypatch.setattr(sched, "scheduler", isolated)
    monkeypatch.setattr(general_patch, "_APPLIED", set())
    monkeypatch.setattr(ilu_patch, "_applied", False)
    monkeypatch.setattr(
        patch, "inspect", SimpleNamespace(getsource=lambda fn: upstream_schedule)
    )
    return isolated


def test_discovery_does_not_call_registration_hooks(monkeypatch):
    hook = Mock()
    module = SimpleNamespace(register=hook)
    monkeypatch.setattr(ilu_patch, "_iter_patch_modules", lambda: [("other", module)])
    assert ilu_patch._discover_patches(register_patches=False) == (None, ())
    hook.assert_not_called()


def test_discovered_rules_are_compatible(upstream_schedule, schedule_rules):
    # Bypass runtime enablement so optional rules cannot escape conflict checks.
    source = textwrap.dedent(upstream_schedule)
    for rule in schedule_rules:
        single = patch._compose(source, (rule,))
        compile(single, rule.plan.__module__, "exec")

    combined = patch._compose(source, schedule_rules)
    compile(combined, "<Scheduler.schedule>", "exec")
    assert patch._compose(source, schedule_rules[::-1]) == combined


def _rule(owner, *edits):
    def plan(source):
        return edits

    plan.__module__ = owner
    return ScheduleTransform(plan=plan, validate=lambda source: None)


@pytest.mark.parametrize(
    "left,right",
    [
        ((2, 5), (4, 6)),
        ((2, 6), (3, 4)),
        ((2, 5), (2, 5)),
        ((2, 2), (2, 2)),
        ((2, 5), (2, 2)),
        ((2, 5), (4, 4)),
    ],
)
def test_conflict_identifies_both_modules_and_line(left, right):
    rules = (
        _rule("alpha", SourceEdit(*left, "a")),
        _rule("beta", SourceEdit(*right, "b")),
    )
    for order in (rules, rules[::-1]):
        with pytest.raises(RuntimeError, match="conflict at method line 2") as exc:
            patch._compose("x\n12345", order)
        assert "alpha" in str(exc.value) and "beta" in str(exc.value)


@pytest.mark.parametrize("start,end", [(-1, 0), (2, 1), (0, 4)])
def test_invalid_edit_bounds(start, end):
    with pytest.raises(RuntimeError, match="Invalid Scheduler.schedule edit"):
        patch._compose("abc", (_rule("bad", SourceEdit(start, end, "")),))


def test_adjacent_edits_keep_original_offsets():
    rule = _rule(
        "adjacent",
        SourceEdit(3, 3, "!"),
        SourceEdit(1, 3, ""),
        SourceEdit(0, 1, "long"),
    )
    assert patch._compose("abcd", (rule,)) == "long!d"


def test_conflict_prevents_install(monkeypatch, isolated_scheduler):
    community = isolated_scheduler
    original = community.Scheduler.schedule
    execute = Mock()
    monkeypatch.setattr(patch, "exec", execute, raising=False)
    edit = SourceEdit(0, 1, "x")
    first = replace(_rule("first", edit), helper_name="_test_helper", helper=len)
    duplicate = _rule("duplicate", edit)
    with pytest.raises(RuntimeError, match="conflict"):
        patch._apply((first, duplicate))
    execute.assert_not_called()
    assert community.Scheduler.schedule is original
    assert "_test_helper" not in vars(community)


@pytest.mark.parametrize("existing", [None, len])
def test_helper_collision_prevents_install(isolated_scheduler, existing):
    community = isolated_scheduler
    original = community.Scheduler.schedule
    community._test_helper = existing
    rule = replace(_rule("new"), helper_name="_test_helper", helper=sum)
    with pytest.raises(RuntimeError, match="conflicts with .*_test_helper"):
        patch._apply((rule,))
    assert community._test_helper is existing
    assert community.Scheduler.schedule is original


def test_duplicate_helper_prevents_install(isolated_scheduler):
    rule = replace(_rule("test"), helper_name="_test_helper", helper=sum)
    with pytest.raises(RuntimeError, match="Duplicate schedule helper"):
        patch._apply((rule, rule))
    assert "_test_helper" not in vars(isolated_scheduler)


def test_all_helpers_install_once(isolated_scheduler, schedule_rules):
    # Include optional features even when their runtime environment is disabled.
    rules = tuple(replace(rule, enabled=None) for rule in schedule_rules)
    scheduler = isolated_scheduler.Scheduler
    before = scheduler.update_draft_token_ids
    patch.register_schedule(rules)
    installed = scheduler.schedule
    patch.register_schedule(rules)
    patch._apply(rules)
    assert scheduler.schedule is installed
    assert installed._ilu_schedule_patched
    assert scheduler.update_draft_token_ids is before
    for rule in rules:
        if rule.helper_name is not None:
            assert getattr(isolated_scheduler, rule.helper_name) is rule.helper


def test_identical_helper_is_safe(isolated_scheduler):
    isolated_scheduler._test_helper = sum
    rule = replace(_rule("test"), helper_name="_test_helper", helper=sum)
    patch._apply((rule,))
    assert isolated_scheduler._test_helper is sum


@pytest.mark.parametrize(
    "replacement", ["", "has_scheduled_reqs = bool(self.running),"]
)
def test_watermark_rejects_missing_or_changed_anchor(upstream_schedule, replacement):
    rule = watermark.SCHEDULE_TRANSFORM
    source = textwrap.dedent(upstream_schedule).replace(
        watermark._WATERMARK_ARG, replacement
    )
    with pytest.raises(RuntimeError, match="anchor"):
        rule.plan(source)
    with pytest.raises(RuntimeError, match="push watermark"):
        rule.validate(source)


def test_schedule_skips_nonpositive_token_budgets(upstream_schedule, schedule_rules):
    source = textwrap.dedent(upstream_schedule)
    old = "if num_new_tokens == 0:"
    fixed = "if num_new_tokens <= 0:"
    count = source.count(old) + source.count(fixed)
    assert count > 0 and draft.SCHEDULE_TRANSFORM in schedule_rules

    patched = patch._compose(source, schedule_rules)
    assert old not in patched and patched.count(fixed) == count
    assert draft.SCHEDULE_TRANSFORM.plan(patched) == ()
    assert patch._compose(source.replace(old, fixed), schedule_rules) == patched
    with pytest.raises(RuntimeError, match="nonpositive token budget"):
        patch._compose(
            patched.replace(fixed, "if num_new_tokens < 1:"),
            (draft.SCHEDULE_TRANSFORM,),
        )


def test_no_transforms_leave_schedule_untouched(isolated_scheduler):
    scheduler = isolated_scheduler.Scheduler
    original = scheduler.schedule
    patch._apply(())
    assert scheduler.schedule is original


@pytest.mark.parametrize(
    "rule", [ready.SCHEDULE_TRANSFORM, watermark.SCHEDULE_TRANSFORM]
)
def test_admission_rule_is_independent(isolated_scheduler, rule):
    community = isolated_scheduler
    vars(community).pop("_ilu_waiting_kv_budget", None)
    patch._apply((rule,))
    installed = community.Scheduler.schedule
    patch._apply((rule,))
    assert community.Scheduler.schedule is installed
    rewritten = installed._ilu_schedule_source
    is_ready = rule is ready.SCHEDULE_TRANSFORM
    assert rewritten.count("_ilu_ready_replay_throttle") == int(is_ready)
    assert rewritten.count("_ilu_waiting_kv_budget(") == int(not is_ready)
    assert getattr(community, "_ilu_waiting_kv_budget", None) is rule.helper
    assert rule.plan(rewritten) == ()
    with pytest.raises(RuntimeError):
        rule.validate(rewritten + rewritten)


@pytest.mark.parametrize(
    "flag,capacity,expected",
    [(True, True, True), (False, True, False), (False, False, True)],
)
def test_ready_replay_preserves_local_throttle(flag, capacity, expected):
    state = SimpleNamespace(
        prefill_capacity_bound=capacity,
        running=[SimpleNamespace(is_prefill_chunk=False)],
    )
    if flag:
        state._ilu_ready_replay_throttle = True
    namespace = {"self": state, "throttle_prefills": True}
    exec(
        textwrap.dedent(
            patch._compose(ready._READY_GATE_OLD, (ready.SCHEDULE_TRANSFORM,))
        ),
        namespace,
    )
    assert namespace["defer_prefills"] is expected


def test_watermark_capability_fallback():
    scheduler = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(watermark_blocks=1),
        connector=SimpleNamespace(),
        running=[object()],
        _spec_decode_step_blocks=lambda: 2,
        _inflight_prefill_reserved_blocks=lambda: 5,
    )
    assert watermark._waiting_kv_budget(scheduler, object(), True) == (7, True)
    assert watermark._waiting_kv_budget(scheduler, object(), False) == (0, True)
    scheduler.connector.sub_connectors = [
        SimpleNamespace(watermark_inflight_loads=True)
    ]
    scheduler._inflight_prefills = set()
    assert watermark._waiting_kv_budget(scheduler, object(), True) == (2, True)
    scheduler.kv_cache_manager.watermark_blocks = 0
    assert watermark._waiting_kv_budget(scheduler, object(), True) == (7, True)


@pytest.mark.parametrize("partition", [None, "1,1"])
@pytest.mark.parametrize("order", ["model_first", "scheduler_first", "no_model"])
def test_schedule_and_prefill_cleanup_share_one_install(
    monkeypatch, partition, order, upstream_schedule, isolated_scheduler, schedule_rules
):
    from vllm_iluvatar.models.deepseek_v41 import prefill_supply

    community = isolated_scheduler
    original = upstream_schedule
    events = []

    class Scheduler:
        def schedule(self):
            pass

        def update_draft_token_ids(self, drafts):
            pass

        def _free_request(self, request, *, token):
            events.append("free")
            return token

    execute = Mock(wraps=exec)
    monkeypatch.setattr(patch, "exec", execute, raising=False)
    free = Scheduler._free_request
    community.Scheduler = Scheduler
    if partition is None:
        monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    else:
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
    monkeypatch.setattr(prefill_supply, "finish", lambda s, r: events.append("finish"))
    modules = [
        SimpleNamespace(__name__=rule.plan.__module__, SCHEDULE_TRANSFORM=rule)
        for rule in schedule_rules
        if order != "no_model" or ".models." not in rule.plan.__module__
    ]
    if order == "model_first":
        modules.sort(key=lambda m: ".models." not in m.__name__)
        modules = [draft, *modules, patch]
    elif order == "scheduler_first":
        modules = [patch, *reversed(modules), *modules, draft, draft]
    else:
        modules.append(patch)
    monkeypatch.setattr(
        ilu_patch, "_iter_patch_modules", lambda: ((m.__name__, m) for m in modules)
    )
    ilu_patch.apply_general_patches()
    installed_draft = Scheduler.update_draft_token_ids
    installed = Scheduler.schedule
    cleanup = Scheduler._free_request
    ilu_patch.apply_general_patches()
    execute.assert_called_once()
    assert Scheduler.schedule is installed
    assert Scheduler.update_draft_token_ids is installed_draft
    assert getattr(installed_draft, "_ilu_pp_spec_draft_patched", False) == (
        order != "no_model"
    )
    assert Scheduler._free_request is cleanup
    assert cleanup is free
    rewritten = installed._ilu_schedule_source
    old = "if num_new_tokens == 0:"
    fixed = "if num_new_tokens <= 0:"
    assert old not in rewritten
    assert rewritten.count(fixed) == original.count(old) + original.count(fixed)
    assert rewritten.count("_ilu_ready_replay_throttle") == 1
    assert rewritten.count("_ilu_waiting_kv_budget(") == 1
    if order == "no_model":
        assert replay._REPLAY_HELPER not in rewritten
        assert replay._REPLAY_OLD_BLOCK in rewritten
    else:
        assert rewritten.count(replay._REPLAY_HELPER) == 1
        assert (
            getattr(community, replay._REPLAY_HELPER)
            is replay.align_prefix_replay_ext_tokens
        )
    for hook in (
        "_ilu_prefill_plan(",
        "supply_plan.limit(",
        "supply_plan.consume(",
    ):
        assert rewritten.count(hook) == int(bool(partition) and order != "no_model")

    scheduler = Scheduler()
    scheduler.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        ),
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
    )
    if order != "no_model":
        budget.configure_prefill_budget(scheduler)
        budget.configure_prefill_budget(scheduler)
    for finished in (False, True):
        request = SimpleNamespace(is_finished=lambda done=finished: done)
        assert scheduler._free_request(request, token=42) == 42
    assert events == (
        ["free", "finish", "free"]
        if partition and order != "no_model"
        else ["free", "free"]
    )
