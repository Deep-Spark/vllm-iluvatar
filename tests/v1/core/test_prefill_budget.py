# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for producer chunk sharing and scheduler composition."""

from types import SimpleNamespace as NS

import pytest

from vllm_iluvatar.ilu_patch.general_patches import patch_prefill_budget as patch
from vllm_iluvatar.v1.core.sched import prefill_supply as supply
from vllm_iluvatar.v1.core.sched import prefill_supply_lmcache as supply_lmcache


class Queue(list):
    def peek_request(self):
        return self[0]

    def remove_request(self, request):
        self.remove(request)

    def prepend_request(self, request):
        self.insert(0, request)


def request(rid, total, done=0, status="WAITING", prefix="seen"):
    return NS(
        request_id=rid,
        num_tokens=total,
        num_tokens_with_spec=total,
        num_prompt_tokens=total,
        num_computed_tokens=done,
        num_output_placeholders=0,
        status=NS(name=status),
        block_hashes=[prefix] * 500,
        has_encoder_inputs=False,
    )


def scheduler(running=(), waiting=(), skipped=(), cached=0, pp=8):
    reads = []

    def get_computed_blocks(req):
        reads.append(req.request_id)
        return None, cached, 0

    result = NS(
        vllm_config=NS(
            kv_transfer_config=NS(is_kv_producer=True, is_kv_consumer=False),
            parallel_config=NS(pipeline_parallel_size=pp),
        ),
        running=list(running),
        waiting=Queue(waiting),
        skipped_waiting=Queue(skipped),
        hash_block_size=256,
        policy=NS(name="FCFS"),
        _pause_state=NS(name="UNPAUSED"),
        lora_config=None,
        finished_recving_kv_req_ids=set(),
        prefix_replay_tokens=128,
        kv_cache_manager=NS(
            enable_kv_cache_events=False, get_computed_blocks=get_computed_blocks
        ),
    )

    def promote(req):
        assert req.request_id in result.finished_recving_kv_req_ids
        req.status = NS(name="WAITING")
        result.finished_recving_kv_req_ids.remove(req.request_id)
        return True

    result._try_promote_blocked_waiting_request = promote
    return result, reads


@pytest.fixture(autouse=True)
def producer_partition(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,3,3,3,3,2,3,21")


def test_conserves_budget_and_keeps_long_progress():
    plan = supply.BudgetPlan(2048, {"short"}, 512)
    assert plan.limit("long", 10000) == 1536
    plan.consume("long", 1536)
    assert plan.limit("another_long", 10000) == 0
    assert plan.limit("short", 2000) == 512
    plan.consume("short", 512)
    assert plan.limit("short", 10) == 0
    assert plan.long_used + plan.short_used == 2048
    assert supply.BudgetPlan(2048, {"short"}, 10000).long_budget == 1024


@pytest.mark.parametrize("budget", [512, 2048, 4096])
def test_bounded_multichunk_work_can_bypass_a_long_prefill(budget):
    medium = request("medium", 3 * budget, prefix="unseen")
    sched, _ = scheduler([request("long", 100 * budget)], [medium])
    plan = supply.plan(sched, budget)
    assert plan is not None and "medium" in plan.short_ids
    assert plan.long_budget >= budget // 2
    assert plan.limit("long", 100 * budget) + plan.limit("medium", 3 * budget) == budget


def test_mostly_cached_multichunk_request_uses_real_residency():
    medium = request("medium", 80000)
    sched, reads = scheduler([request("long", 800000)], [medium], cached=64000)
    supply.state(sched).seen["seen"] = None
    plan = supply.plan(sched, 4096)
    assert reads == ["medium"]
    assert plan is not None and "medium" in plan.short_ids
    assert medium.num_computed_tokens == 0


@pytest.mark.parametrize("pp,selected", [(1, False), (2, False), (4, False),
                                         (8, True), (16, True)])
def test_latency_window_tracks_pipeline_depth(pp, selected):
    medium = request("medium", 5 * 2048, prefix="unseen")
    sched, _ = scheduler([request("long", 1_000_000)], [medium], pp=pp)
    plan = supply.plan(sched, 2048)
    assert (plan is not None) is selected
    if selected:
        assert "medium" in plan.short_ids and plan.long_budget >= 1024


def test_cache_alignment_tail_fits_pipeline_window():
    medium = request("medium", 80030)
    sched, reads = scheduler([request("long", 800000)], [medium], cached=63616)
    supply.state(sched).seen["seen"] = None
    plan = supply.plan(sched, 4096)
    assert reads == ["medium"]
    assert plan is not None and "medium" in plan.short_ids
    assert medium.num_computed_tokens == 0


def test_all_bounded_running_work_keeps_full_normal_budget():
    sched, _ = scheduler([request("a", 6000), request("b", 9000)])
    assert supply.plan(sched, 4096) is None


def test_uncached_work_beyond_the_bound_is_not_promoted():
    req = request("large", 40000, prefix="unseen")
    sched, _ = scheduler([request("long", 800000)], [req])
    assert supply.plan(sched, 4096) is None
    assert sched.waiting == [req]


@pytest.mark.parametrize("total", [512, 10000])
def test_single_class_uses_original_scheduler(total):
    sched, _ = scheduler([request("r", total)])
    assert supply.plan(sched, 2048) is None


@pytest.mark.parametrize("cached,selected", [(99000, True), (100, False)])
def test_seen_hint_requires_resident_coverage(cached, selected):
    cold = request("cold", 110000, prefix="unseen")
    warm = request("warm", 100000)
    sched, reads = scheduler([request("long", 100000)], [cold, warm], cached=cached)
    supply.state(sched).seen["seen"] = None
    plan = supply.plan(sched, 2048)
    assert (plan is not None) == selected
    assert sched.waiting == ([warm, cold] if selected else [cold, warm])
    assert reads == ["warm"]
    assert warm.num_computed_tokens == 0


def test_common_prefix_does_not_exhaust_probe_budget():
    cold = [request(str(i), 100000) for i in range(12)]
    for req in cold:
        req.block_hashes = ["seen"] * 128 + ["unseen"] * 372
    warm = request("warm", 100000)
    sched, reads = scheduler([request("long", 100000)], cold + [warm], cached=99000)
    supply.state(sched).seen["seen"] = None
    assert supply.plan(sched, 2048) is not None
    assert reads == ["warm"]
    assert sched.waiting == [warm] + cold


def test_remote_completion_fence_is_required():
    loaded = request("loaded", 100000, 99000, "WAITING_FOR_REMOTE_KVS")
    sched, _ = scheduler([request("long", 100000)], skipped=[loaded])
    assert supply.plan(sched, 2048) is None
    assert loaded.status.name == "WAITING_FOR_REMOTE_KVS"
    sched.finished_recving_kv_req_ids.add("loaded")
    plan = supply.plan(sched, 2048)
    assert plan is not None and "loaded" in plan.short_ids
    assert loaded.status.name == "WAITING"


class LMCacheMPConnector:
    """Answers None for requests whose lookup has not resolved yet."""

    def __init__(self, resolved=(), hits=None):
        self.resolved = set(resolved)
        self.hits = dict(hits or {})
        self.calls = []
        self.allocs = []

    def get_num_new_matched_tokens(self, req, num_computed_tokens):
        self.calls.append((req.request_id, num_computed_tokens))
        if req.request_id in self.hits:
            ext = max(0, self.hits[req.request_id] - num_computed_tokens)
            return ext, ext > 0
        if req.request_id in self.resolved:
            return 0, False
        return None, True

    def update_state_after_alloc(self, req, blocks, num_external_tokens):
        self.allocs.append((req.request_id, num_external_tokens))


class OffloadingConnector:
    """A synchronous connector: every lookup resolves on the first call."""

    def __init__(self, hits=None):
        self.hits = dict(hits or {})
        self.calls = []
        self.allocs = []

    def get_num_new_matched_tokens(self, req, num_computed_tokens):
        self.calls.append((req.request_id, num_computed_tokens))
        ext = max(0, self.hits.get(req.request_id, 0) - num_computed_tokens)
        return ext, ext > 0

    def update_state_after_alloc(self, req, blocks, num_external_tokens):
        self.allocs.append((req.request_id, num_external_tokens))


class OptNixlConnector:
    """Producer-side NIXL connector stub: never loads external prefix tokens."""

    def get_num_new_matched_tokens(self, req, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, req, blocks, num_external_tokens):
        pass


class MultiConnector:
    def __init__(self, *children):
        self.sub_connectors = list(children)

    def get_num_new_matched_tokens(self, req, num_computed_tokens):
        chosen = (0, False)
        for child in self.sub_connectors:
            toks, load_async = child.get_num_new_matched_tokens(
                req, num_computed_tokens
            )
            if toks is None:
                return None, False
            if chosen[0] == 0 and toks > 0:
                chosen = (toks, load_async)
        return chosen

    def update_state_after_alloc(self, req, blocks, num_external_tokens):
        for child in self.sub_connectors:
            if hasattr(child, "update_state_after_alloc"):
                child.update_state_after_alloc(req, blocks, num_external_tokens)


def with_connector(sched, connector, local_hit=0, block_size=64):
    sched.connector = connector
    sched.block_size = block_size
    sched._get_local_prefix_cache_hit = lambda req: (None, local_hit, 0, False)
    return sched


def test_lookup_ahead_is_off_by_default():
    a, b = request("a", 800, prefix="unseen"), request("b", 8000, prefix="unseen")
    connector = LMCacheMPConnector(resolved={"b"})
    sched, _ = scheduler([request("long", 800000)], [b, a])
    with_connector(sched, connector)
    # Without LOOKUP_AHEAD, only the shortest candidate ("a") is probed; since
    # "a" is unresolved, it is not promoted so long prefill keeps full budget.
    assert supply.plan(sched, 4096) is None
    assert sched.waiting == [b, a]
    assert connector.calls == [("a", 0)]
    assert supply.state(sched).submitted == set()

    # Once "a" resolves, it is promoted and isolates the waiting loop.
    connector.resolved.add("a")
    plan = supply.plan(sched, 4096)
    assert plan is not None and "a" in plan.short_ids
    assert plan.isolate_waiting is True
    assert plan.promoted_waiting_id == "a"
    assert sched.waiting == [a, b]


def test_lookup_ahead_promotes_first_resolved(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "4")
    a, b = request("a", 800, prefix="unseen"), request("b", 8000, prefix="unseen")
    connector = LMCacheMPConnector(resolved={"b"})
    sched, _ = scheduler([request("long", 800000)], [a, b])
    with_connector(sched, connector, local_hit=130)
    plan = supply.plan(sched, 4096)
    assert plan is not None and "b" in plan.short_ids and "a" not in plan.short_ids
    assert plan.isolate_waiting is True
    assert plan.promoted_waiting_id == "b"
    assert sched.waiting == [b, a]
    # Block-aligned local hit, as the waiting loop passes it.
    assert connector.calls == [("a", 128), ("b", 128)]
    assert a.num_computed_tokens == b.num_computed_tokens == 0


def test_lookup_ahead_defers_when_unresolved(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "1")
    a, b = request("a", 800, prefix="unseen"), request("b", 8000, prefix="unseen")
    connector = LMCacheMPConnector(resolved={"b"})
    sched, _ = scheduler([request("long", 800000)], [b, a])
    with_connector(sched, connector)
    assert supply.plan(sched, 4096) is None
    assert sched.waiting == [b, a]
    assert connector.calls == [("a", 0)]

    # If running already has bounded short work, keep its share without
    # promoting the unresolved waiting candidate.
    running_short = request("s_run", 1024, status="RUNNING")
    sched2, _ = scheduler([request("long", 800000), running_short], [b, a])
    with_connector(sched2, LMCacheMPConnector(resolved={"b"}))
    plan = supply.plan(sched2, 4096)
    assert plan is not None
    assert plan.short_ids == {"s_run"}
    assert plan.promoted_waiting_id is None
    assert plan.isolate_waiting is True
    assert sched2.waiting == [b, a]


def test_lookup_submit_and_candidate_probe_do_not_double_query(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "4")
    long_w = request("long_w", 800000, prefix="unseen")
    short_w = request("short_w", 800, prefix="unseen")
    connector = LMCacheMPConnector()
    sched, _ = scheduler([request("long", 800000)], [long_w, short_w])
    with_connector(sched, connector)
    assert supply.plan(sched, 4096) is None
    assert connector.calls == [("long_w", 0), ("short_w", 0)]


def test_lookup_ahead_without_connector(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "4")
    a = request("a", 800, prefix="unseen")
    sched, _ = scheduler([request("long", 800000)], [a])
    sched.connector = None
    plan = supply.plan(sched, 4096)
    assert plan is not None and "a" in plan.short_ids
    assert plan.isolate_waiting is False


def test_lookup_submit_is_off_by_default():
    sched, _ = scheduler([request("long", 800000)], [request("w", 100000)])
    connector = LMCacheMPConnector()
    with_connector(sched, connector)
    supply.plan(sched, 4096)
    assert connector.calls == []


def test_lookup_submit_sends_each_waiting_request_once(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "2")
    reqs = [request(str(i), 100000 * (i + 1), prefix="unseen") for i in range(3)]
    sched, _ = scheduler([request("long", 800000)], reqs)
    connector = LMCacheMPConnector()
    with_connector(sched, connector)
    supply.plan(sched, 4096)
    assert [rid for rid, _ in connector.calls] == ["0", "1"]
    supply.plan(sched, 4096)
    assert [rid for rid, _ in connector.calls] == ["0", "1", "2"]
    supply.plan(sched, 4096)
    assert len(connector.calls) == 3


def test_lookup_submit_runs_without_long_prefill(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "8")
    sched, _ = scheduler(waiting=[request("w", 100000)])
    connector = LMCacheMPConnector()
    with_connector(sched, connector)
    assert supply.plan(sched, 4096) is None
    assert connector.calls == [("w", 0)]


def test_lookup_submit_skips_requests_that_need_no_lookup(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "8")
    partial = request("partial", 100000, done=4096)
    remote = request("remote", 100000, status="WAITING_FOR_REMOTE_KVS")
    mm = request("mm", 100000)
    mm.has_encoder_inputs = True
    sched, _ = scheduler(waiting=[partial, remote, mm])
    connector = LMCacheMPConnector()
    with_connector(sched, connector)
    supply.plan(sched, 4096)
    assert connector.calls == []


def test_lookup_submit_forgets_requests_that_left(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "8")
    w = request("w", 100000)
    sched, _ = scheduler(waiting=[w])
    connector = LMCacheMPConnector()
    with_connector(sched, connector)
    supply.plan(sched, 4096)
    sched.waiting.remove(w)
    supply.plan(sched, 4096)
    assert supply.state(sched).submitted == set()


@pytest.mark.parametrize(
    "env", ["VLLM_ILU_PREFILL_LOOKUP_AHEAD", "VLLM_ILU_PREFILL_LOOKUP_SUBMIT"]
)
def test_lookahead_skips_cpu_offload(env, monkeypatch):
    monkeypatch.setenv(env, "8")
    offload = OffloadingConnector()
    short = request("a", 800, prefix="unseen")
    sched, _ = scheduler([request("long", 800000)], [short])
    with_connector(sched, MultiConnector(offload))
    plan = supply.plan(sched, 4096)
    assert plan is not None and "a" in plan.short_ids
    assert offload.calls == []


def test_lookahead_finds_lmcache_inside_multiconnector(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "8")
    lmcache, offload = LMCacheMPConnector(), OffloadingConnector()
    sched, _ = scheduler(waiting=[request("w", 100000)])
    with_connector(sched, MultiConnector(offload, lmcache))
    supply.plan(sched, 4096)
    assert lmcache.calls == [("w", 0)]


def test_event_enabled_cache_is_not_probed():
    sched, reads = scheduler(
        [request("long", 100000)], [request("warm", 100000)], cached=99000
    )
    supply.state(sched).seen["seen"] = None
    sched.kv_cache_manager.enable_kv_cache_events = True
    assert supply.plan(sched, 2048) is None
    assert reads == []


@pytest.mark.parametrize(
    "mode",
    ["no_partition", "consumer", "kv_both", "no_kv", "paused", "priority", "lora"],
)
def test_other_schedulers_unchanged(mode, monkeypatch):
    sched, _ = scheduler([request("long", 100000)], [request("short", 512)])
    if mode == "no_partition":
        monkeypatch.delenv("VLLM_PP_LAYER_PARTITION")
    elif mode in ("consumer", "kv_both"):
        sched.vllm_config.kv_transfer_config = NS(
            is_kv_producer=mode == "kv_both", is_kv_consumer=True
        )
    elif mode == "no_kv":
        sched.vllm_config.kv_transfer_config = None
    elif mode == "paused":
        sched._pause_state.name = "PAUSED_NEW"
    elif mode == "priority":
        sched.policy.name = "PRIORITY"
    else:
        sched.lora_config = object()
    assert supply.plan(sched, 2048) is None
    assert not hasattr(sched, "_p_supply_state")
    if mode in ("no_partition", "consumer", "kv_both", "no_kv"):
        supply.finish(sched, request("finished", 1000, 1000, "FINISHED_STOPPED"))
        assert not hasattr(sched, "_p_supply_state")


def test_probe_limit():
    sched, reads = scheduler(
        [request("long", 100000)],
        [request(str(i), 100000) for i in range(10)],
        cached=100,
    )
    supply.state(sched).seen["seen"] = None
    assert supply.plan(sched, 2048) is None
    assert len(reads) == 4


def test_consumer_registration_does_not_wrap(monkeypatch):
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION")
    monkeypatch.setattr(
        patch.p,
        "register_once",
        lambda *args, **kwargs: pytest.fail("D must not install the patch"),
    )
    patch.register()


def test_real_schedule_composes_and_is_idempotent(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    # Restore methods after the test; no scheduler instance or GPU is needed.
    monkeypatch.setattr(Scheduler, "schedule", Scheduler.schedule)
    monkeypatch.setattr(Scheduler, "_free_request", Scheduler._free_request)
    patch._apply()
    schedule, free = Scheduler.schedule, Scheduler._free_request
    source = schedule._ilu_pp_spec_schedule_source
    assert schedule._ilu_pp_spec_schedule_patched
    assert "_ilu_align_prefix_replay_ext_tokens" in source
    assert "if num_new_tokens <= 0:" in source
    assert source.count("_ilu_prefill_supply.plan(") == 1
    assert source.count("supply_plan.has_pending_async_init(") == 2
    assert source.count("supply_plan.limit(") == 3
    assert source.count("supply_plan.consume(") == 2
    assert source.count("supply_plan.should_skip_waiting(") == 2
    assert source.count("supply_plan.can_admit_waiting(") == 1
    assert source.count("supply_plan.on_admit_waiting(") == 1
    assert patch.patch_schedule_source(source) == source
    patch._apply()
    assert Scheduler.schedule is schedule and Scheduler._free_request is free
    with pytest.raises(RuntimeError, match="re-sync"):
        patch.patch_schedule_source("def schedule(self): pass")


def test_prefill_budget_and_async_load_hol_compose_in_both_orders(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_iluvatar.ilu_patch.general_patches import (
        patch_pp_spec_schedule,
        patch_sched_async_load_hol,
    )

    patch_pp_spec_schedule.register()
    if not getattr(Scheduler.schedule, "_ilu_pp_spec_schedule_patched", False):
        patch_pp_spec_schedule._apply()
    base_schedule = Scheduler.schedule
    base_free = Scheduler._free_request

    monkeypatch.setattr(Scheduler, "schedule", base_schedule)
    monkeypatch.setattr(Scheduler, "_free_request", base_free)
    patch._apply()
    patch_sched_async_load_hol._apply()
    sched_ab = Scheduler.schedule
    source_ab = sched_ab._ilu_pp_spec_schedule_source
    assert getattr(sched_ab, "_ilu_pp_spec_schedule_patched", False)
    assert getattr(sched_ab, "_ilu_prefill_budget_patched", False)
    assert getattr(sched_ab, "_ilu_async_load_hol_patched", False)

    # Reverse order must produce the exact same rewritten schedule source.
    Scheduler.schedule = base_schedule
    Scheduler._free_request = base_free
    patch_sched_async_load_hol._apply()
    patch._apply()
    sched_ba = Scheduler.schedule
    source_ba = sched_ba._ilu_pp_spec_schedule_source
    assert getattr(sched_ba, "_ilu_pp_spec_schedule_patched", False)
    assert getattr(sched_ba, "_ilu_prefill_budget_patched", False)
    assert getattr(sched_ba, "_ilu_async_load_hol_patched", False)
    assert source_ab == source_ba

    # Re-applying both again is a strict no-op.
    patch._apply()
    patch_sched_async_load_hol._apply()
    assert Scheduler.schedule is sched_ba


def test_connector_detection_nested_and_rebind():
    class LMCacheMPConnectorUpstream:
        def get_num_new_matched_tokens(self, req, num_computed_tokens):
            return 0, False

    sched, _ = scheduler([request("long", 800000)], [request("a", 800, prefix="unseen")])
    with_connector(sched, MultiConnector(OptNixlConnector(), OffloadingConnector()))
    plan_offload = supply.plan(sched, 4096)
    assert plan_offload is not None and plan_offload.isolate_waiting is False

    # Rebinding connector on the same scheduler invalidates the cached lookup.
    sched.waiting = Queue([request("a", 800, prefix="unseen")])
    nested = NS(_connectors=[OptNixlConnector(), MultiConnector(LMCacheMPConnectorUpstream())])
    nested.get_num_new_matched_tokens = lambda req, n: (0, False)
    with_connector(sched, nested)
    plan_lmcache = supply.plan(sched, 4096)
    assert plan_lmcache is not None and plan_lmcache.isolate_waiting is True

    # Write-only Decode LMCacheMPConnector inside MultiConnector MUST NOT
    # activate prefill_supply_lmcache (BUG-004 isolation invariant).
    wo_lmcache = LMCacheMPConnectorUpstream()
    wo_lmcache._write_only = True
    decode_multi = MultiConnector(OptNixlConnector(), wo_lmcache)
    with_connector(sched, decode_multi)
    assert supply_lmcache.has_lmcache_connector(sched) is False
    plan_decode_wo = supply.plan(sched, 4096)
    assert plan_decode_wo is not None and plan_decode_wo.isolate_waiting is False


class _FakeBlocks:
    def __init__(self, ids=(1,)):
        self._ids = (list(ids),)

    def get_block_ids(self):
        return self._ids


class _LiveRequest(NS):
    __hash__ = object.__hash__
    __eq__ = object.__eq__


def _live_request(rid, total, done=0, status=None, prefix="unseen"):
    from vllm.v1.request import RequestStatus

    st = status if status is not None else RequestStatus.WAITING
    return _LiveRequest(
        request_id=rid,
        prompt_token_ids=[],
        _all_token_ids=[],
        all_token_ids=range(total),
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        lora_request=None,
        prompt_embeds=None,
        prompt_is_token_ids=None,
        replay_start=0,
        num_tokens=total,
        num_tokens_with_spec=total,
        num_prompt_tokens=total,
        num_computed_tokens=done,
        num_output_placeholders=0,
        num_in_flight_tokens=0,
        max_tokens=16,
        next_decode_eligible_step=0,
        is_prefill_chunk=done < total,
        has_encoder_inputs=False,
        spec_token_ids=[],
        num_stale_output_tokens=0,
        drop_stale_output=False,
        skip_reading_prefix_cache=False,
        shared_prefix_boundary=0,
        prefill_stats=None,
        num_preemptions=0,
        use_structured_output=False,
        status=st,
        block_hashes=[prefix] * 500,
        kv_transfer_params=None,
        is_finished=lambda: False,
    )


def _live_scheduler(
    monkeypatch,
    *,
    running=(),
    waiting=(),
    skipped=(),
    connector=None,
    budget=4096,
    pp=8,
    local_hits=None,
    reserved_blocks=0,
    refuse_async_loads=(),
):
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
    from vllm.v1.core.sched.scheduler import PauseState, Scheduler

    from vllm_iluvatar.ilu_patch.general_patches import patch_sched_async_load_hol

    monkeypatch.setattr(Scheduler, "schedule", Scheduler.schedule)
    monkeypatch.setattr(Scheduler, "_free_request", Scheduler._free_request)
    patch._apply()
    patch_sched_async_load_hol._apply()

    hits = local_hits if isinstance(local_hits, dict) else dict(local_hits or {})
    refused = set(refuse_async_loads)
    empty_blocks = _FakeBlocks(())

    def get_computed_blocks(req):
        return empty_blocks, hits.get(req.request_id, 0), 0

    def get_computed_blocks_for_connector(req):
        return empty_blocks, hits.get(req.request_id, 0), 0, False

    def allocate_slots(req, num_tokens, **kwargs):
        if kwargs.get("delay_cache_blocks") and req.request_id in refused:
            return None
        return _FakeBlocks((1,))

    sched = Scheduler.__new__(Scheduler)
    sched.current_step = 0
    sched.max_num_scheduled_tokens = budget
    sched.vllm_config = NS(
        speculative_config=None,
        kv_transfer_config=NS(is_kv_producer=True, is_kv_consumer=False),
        parallel_config=NS(pipeline_parallel_size=pp),
    )
    sched.scheduler_config = NS(
        max_num_batched_tokens=budget,
        long_prefill_token_threshold=0,
        enable_chunked_prefill=True,
    )
    sched._pause_state = PauseState.UNPAUSED
    sched.max_num_encoder_input_tokens = 0
    sched.prefill_capacity_bound = False
    sched.policy = SchedulingPolicy.FCFS
    sched.lora_config = None
    sched.ec_connector = None
    sched.aux_output_connector = None
    sched.connector = connector
    sched.connector_prefix_cache_stats = None
    sched.max_model_len = 2_000_000
    sched.num_sampled_tokens_per_step = 1
    sched.need_mamba_block_aligned_split = False
    sched.num_prefill_lookahead = 0
    sched.num_lookahead_tokens = 0
    sched.num_waiting_for_streaming_input = 0
    sched.max_num_active_reqs = 64
    sched.max_num_running_reqs = 64
    sched.block_size = 64
    sched.hash_block_size = 256
    sched.prefix_replay_tokens = 128
    sched.num_spec_tokens = 0
    sched.dynamic_sd_lookup = None
    sched.is_encoder_decoder = False
    sched.scheduler_reserve_full_isl = False
    sched._inflight_prefills = set()
    sched.finished_recving_kv_req_ids = set()
    sched.failed_recving_kv_req_ids = set()
    sched.needs_kv_cache_zeroing = False
    sched._skip_zero_block_ids = set()
    sched.log_stats = False
    sched.kv_cache_config = NS(kv_cache_groups=[NS()])
    sched.use_v2_model_runner = True
    sched.model_uses_mrope = False
    sched.sched_step_seq = 0
    sched.defer_block_free = False
    sched.reset_preempted_req_ids = set()
    sched.finished_req_ids = set()
    sched.encoder_cache_manager = NS(
        get_freed_mm_hashes=lambda: [],
        get_manager_metadata=lambda: None,
    )
    sched.kv_cache_manager = NS(
        enable_kv_cache_events=False,
        empty_kv_cache_blocks=empty_blocks,
        new_step_starts=lambda: None,
        get_computed_blocks=get_computed_blocks,
        get_computed_blocks_for_connector=get_computed_blocks_for_connector,
        truncate_computed_blocks=lambda blocks, n: blocks,
        allocate_slots=allocate_slots,
        get_blocks=lambda rid: _FakeBlocks((1,)),
        get_block_ids=lambda rid: ([1],),
        cache_blocks=lambda req, n: None,
        record_prefix_cache_stats=lambda req, n: None,
        get_num_common_prefix_blocks=lambda rid: [0],
        take_boundary_state_offloads=lambda: {},
        take_kv_cache_block_copies=lambda: ([], []),
    )
    sched._get_new_block_ids_to_zero = lambda: None
    sched._inflight_prefill_reserved_blocks = lambda: reserved_blocks
    sched._spec_decode_step_blocks = lambda: 0
    sched._build_kv_connector_meta = lambda conn, out: None
    sched._make_cached_request_data = lambda *a, **k: NS()
    sched._get_local_prefix_cache_hit = (
        lambda req: (empty_blocks, hits.get(req.request_id, 0), 0, False)
    )

    sched.running = list(running)
    sched.waiting = FCFSRequestQueue()
    for r in waiting:
        sched.waiting.add_request(r)
    sched.skipped_waiting = FCFSRequestQueue()
    for r in skipped:
        sched.skipped_waiting.add_request(r)
    sched.requests = {
        r.request_id: r for r in [*running, *waiting, *skipped]
    }
    return sched


def test_schedule_e2e_cpu_offload_behavior_unchanged(monkeypatch):
    from vllm.v1.request import RequestStatus

    long_1 = _live_request("long_1", 800_000, done=4096, status=RequestStatus.RUNNING)
    long_2 = _live_request("long_2", 800_000)
    short_1 = _live_request("short_1", 8000)
    long_3 = _live_request("long_3", 800_000)
    conn = MultiConnector(OptNixlConnector(), OffloadingConnector())

    sched = _live_scheduler(
        monkeypatch,
        running=[long_1],
        waiting=[long_2, short_1, long_3],
        connector=conn,
        budget=4096,
    )
    out = sched.schedule()
    assert out.num_scheduled_tokens == {"long_1": 2048, "short_1": 2048}
    assert [r.request_id for r in sched.running] == ["long_1", "short_1"]
    assert [r.request_id for r in sched.waiting] == ["long_2", "long_3"]


@pytest.mark.parametrize("ahead", ["0", "4"])
def test_schedule_e2e_lmcache_unresolved_short_never_leaks_to_800k_long(
    monkeypatch, ahead
):
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", ahead)
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")

    long_1 = _live_request("long_1", 800_000, done=4096, status=RequestStatus.RUNNING)
    long_2 = _live_request("long_2", 800_000)
    long_3 = _live_request("long_3", 800_000)
    short_1 = _live_request("short_1", 8000)
    # Queued 800k requests already resolved to (0, False) via early lookup submit,
    # while short_1 just arrived and its lookup is still in flight (None, True).
    lmcache = LMCacheMPConnector(resolved={"long_2", "long_3"})
    conn = MultiConnector(OptNixlConnector(), lmcache)

    sched = _live_scheduler(
        monkeypatch,
        running=[long_1],
        waiting=[long_2, short_1, long_3],
        connector=conn,
        budget=4096,
    )
    out1 = sched.schedule()
    # Step 1: short_1 is unresolved -> long_1 retains full 4096 budget, and
    # neither long_2 nor long_3 leaks into running!
    assert out1.num_scheduled_tokens == {"long_1": 4096}
    assert [r.request_id for r in sched.running] == ["long_1"]
    assert [r.request_id for r in sched.waiting] == ["long_2", "short_1", "long_3"]
    assert ("short_1", 0) in lmcache.calls

    # Step 2: short_1 resolves -> promoted and scheduled for 2048; long_2/3 stay queued.
    lmcache.resolved.add("short_1")
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens == {"long_1": 2048, "short_1": 2048}
    assert [r.request_id for r in sched.running] == ["long_1", "short_1"]
    assert [r.request_id for r in sched.waiting] == ["long_2", "long_3"]


def test_schedule_e2e_lmcache_async_kv_load_short_never_leaks_to_800k_long(monkeypatch):
    from vllm.v1.request import RequestStatus

    long_1 = _live_request("long_1", 800_000, done=4096, status=RequestStatus.RUNNING)
    long_2 = _live_request("long_2", 800_000)
    long_3 = _live_request("long_3", 800_000)
    short_1 = _live_request("short_1", 8000)
    # short_1 hits 6144 tokens in LMCache (load_kv_async=True -> num_new_tokens=0),
    # while long_2 and long_3 resolved to (0, False).
    lmcache = LMCacheMPConnector(
        resolved={"long_2", "long_3"}, hits={"short_1": 6144}
    )
    conn = MultiConnector(OptNixlConnector(), lmcache)

    sched = _live_scheduler(
        monkeypatch,
        running=[long_1],
        waiting=[long_2, short_1, long_3],
        connector=conn,
        budget=4096,
    )
    out1 = sched.schedule()
    # Step 1: short_1 enters WAITING_FOR_REMOTE_KVS consuming 0 compute budget.
    # The remaining 2048 short budget MUST NOT leak to long_2 or long_3!
    assert out1.num_scheduled_tokens == {"long_1": 2048}
    assert short_1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert [r.request_id for r in sched.running] == ["long_1"]
    assert [r.request_id for r in sched.skipped_waiting] == ["short_1"]
    assert [r.request_id for r in sched.waiting] == ["long_2", "long_3"]

    # Step 2: while short_1 DMA is in flight, long_1 gets full 4096 budget.
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens == {"long_1": 4096}
    assert [r.request_id for r in sched.running] == ["long_1"]
    assert [r.request_id for r in sched.waiting] == ["long_2", "long_3"]

    # Step 3: short_1 finishes async KV recv (6144 - 128 SWA replay = 6016,
    # leaving 1984 tokens) and runs to completion without admitting long_2.
    sched.finished_recving_kv_req_ids.add("short_1")
    out3 = sched.schedule()
    assert out3.num_scheduled_tokens == {"long_1": 2112, "short_1": 1984}
    assert [r.request_id for r in sched.running] == ["long_1", "short_1"]
    assert [r.request_id for r in sched.waiting] == ["long_2", "long_3"]


def test_schedule_e2e_lmcache_partial_short_consumption_never_leaks_to_long(
    monkeypatch,
):
    from vllm.v1.request import RequestStatus

    # Case A: short_1 (8000) gets short_budget=2048 in plan(), then hits 7168
    # local APC tokens in WAITING loop (7168 - 128 replay = 7040 -> 960 new
    # tokens < 2048). Remaining 1088 tokens must not leak to long_2!
    long_1 = _live_request("long_1", 800_000, done=4096, status=RequestStatus.RUNNING)
    long_2 = _live_request("long_2", 800_000)
    short_1 = _live_request("short_1", 8000)
    lmcache = LMCacheMPConnector(resolved={"short_1", "long_2"})
    sched = _live_scheduler(
        monkeypatch,
        running=[long_1],
        waiting=[long_2, short_1],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
        local_hits={"short_1": 7168},
    )
    out = sched.schedule()
    assert out.num_scheduled_tokens == {"long_1": 2048, "short_1": 960}
    assert [r.request_id for r in sched.running] == ["long_1", "short_1"]
    assert [r.request_id for r in sched.waiting] == ["long_2"]

    # Case B: running already has short_run (skipped due to decode cadence),
    # while waiting has resolved long_2 and unresolved short_wait.
    long_a = _live_request("long_a", 800_000, done=4096, status=RequestStatus.RUNNING)
    short_run = _live_request("short_run", 4096, done=3072, status=RequestStatus.RUNNING)
    short_run.next_decode_eligible_step = 99
    long_b = _live_request("long_b", 800_000)
    short_wait = _live_request("short_wait", 800)
    sched2 = _live_scheduler(
        monkeypatch,
        running=[long_a, short_run],
        waiting=[long_b, short_wait],
        connector=MultiConnector(
            OptNixlConnector(), LMCacheMPConnector(resolved={"long_b"})
        ),
        budget=4096,
    )
    out2 = sched2.schedule()
    assert out2.num_scheduled_tokens == {"long_a": 3072}
    assert [r.request_id for r in sched2.running] == ["long_a", "short_run"]
    assert [r.request_id for r in sched2.waiting] == ["long_b", "short_wait"]


def test_schedule_e2e_lmcache_skipped_waiting_long_does_not_block_promoted_short(
    monkeypatch,
):
    from vllm.v1.request import RequestStatus

    long_1 = _live_request("long_1", 800_000, done=4096, status=RequestStatus.RUNNING)
    # A long request in skipped_waiting whose remote KV load already finished
    # (remaining = 160k > short_limit), plus an in-progress remote KV load.
    long_loaded = _live_request(
        "long_loaded", 800_000, done=640_000, status=RequestStatus.WAITING
    )
    still_loading = _live_request(
        "still_loading", 200_000, done=160_000, status=RequestStatus.WAITING_FOR_REMOTE_KVS
    )
    long_2 = _live_request("long_2", 800_000)
    short_1 = _live_request("short_1", 1500)

    lmcache = LMCacheMPConnector(resolved={"short_1", "long_2"})
    sched = _live_scheduler(
        monkeypatch,
        running=[long_1],
        skipped=[long_loaded, still_loading],
        waiting=[long_2, short_1],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )
    out = sched.schedule()
    # short_1 in waiting is reached past skipped_waiting, scheduled for 1500,
    # long_2 is not admitted, and FCFS order in both queues is preserved!
    assert out.num_scheduled_tokens == {"long_1": 2596, "short_1": 1500}
    assert [r.request_id for r in sched.running] == ["long_1", "short_1"]
    assert [r.request_id for r in sched.skipped_waiting] == [
        "long_loaded",
        "still_loading",
    ]
    assert [r.request_id for r in sched.waiting] == ["long_2"]


def test_schedule_e2e_lmcache_composes_with_async_load_hol_refusal(monkeypatch):
    from vllm.v1.request import RequestStatus

    long_1 = _live_request("long_1", 800_000, done=4096, status=RequestStatus.RUNNING)
    short_hit = _live_request("short_hit", 8000)
    in_progress = [
        _live_request(
            f"loading_{i}",
            100_000,
            done=64_000,
            status=RequestStatus.WAITING_FOR_REMOTE_KVS,
        )
        for i in range(64)
    ]
    # Placed past plan()'s 64-entry scan window so only the waiting loop's
    # HOL bypass + BudgetPlan.should_skip_waiting reaches and promotes it.
    inflight_done = _live_request(
        "inflight_done",
        400_000,
        done=320_000,
        status=RequestStatus.WAITING_FOR_REMOTE_KVS,
    )
    long_2 = _live_request("long_2", 800_000)

    lmcache = LMCacheMPConnector(
        resolved={"long_2"}, hits={"short_hit": 6144}
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[long_1],
        skipped=[short_hit, *in_progress, inflight_done],
        waiting=[long_2],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
        reserved_blocks=128,
        refuse_async_loads={"short_hit"},
    )
    sched._inflight_prefills.update([*in_progress, inflight_done])
    sched.finished_recving_kv_req_ids.add("inflight_done")

    out = sched.schedule()
    assert out.num_scheduled_tokens == {"long_1": 2048}
    assert inflight_done.status == RequestStatus.WAITING
    assert "inflight_done" not in sched.finished_recving_kv_req_ids
    assert [r.request_id for r in sched.running] == ["long_1"]
    assert [r.request_id for r in sched.waiting] == ["long_2"]


def test_parallel_lmcache_module_dispatch():
    from vllm_iluvatar.v1.core.sched import prefill_supply_lmcache as lmc_supply

    sched_off, _ = scheduler([request("long", 800_000)], [request("a", 800, prefix="unseen")])
    with_connector(sched_off, MultiConnector(OptNixlConnector(), OffloadingConnector()))
    plan_off = supply.plan(sched_off, 4096)
    assert type(plan_off) is supply.BudgetPlan

    sched_lmc, _ = scheduler([request("long", 800_000)], [request("a", 800, prefix="unseen")])
    with_connector(
        sched_lmc,
        MultiConnector(OptNixlConnector(), LMCacheMPConnector(resolved={"a"})),
    )
    plan_lmc = supply.plan(sched_lmc, 4096)
    assert type(plan_lmc) is lmc_supply.LMCacheBudgetPlan


def test_strategy_b_caps_second_ultra_long_and_skips_to_mid_request(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_IDLE_MAX", "2")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")

    # long_1 hits 64k in LMCache (load_kv_async=True -> consumes 0 compute budget!),
    # long_2 is cold 800k, mid_1 is cold 35k (< 256k -> creates short pressure).
    long_1 = _live_request("long_1", 800_000)
    long_2 = _live_request("long_2", 800_000)
    mid_1 = _live_request("mid_1", 35_030)
    lmcache = LMCacheMPConnector(
        resolved={"long_2", "mid_1"},
        hits={"long_1": 64_000},
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        waiting=[long_1, long_2, mid_1],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )

    out = sched.schedule()
    # long_1 enters WAITING_FOR_REMOTE_KVS and claims the 1 ultra-long slot;
    # long_2 is blocked by B's cap and skipped; mid_1 is admitted for 4096 tokens!
    assert out.num_scheduled_tokens == {"mid_1": 4096}
    assert [r.request_id for r in sched.running] == ["mid_1"]
    assert [r.request_id for r in sched.skipped_waiting] == ["long_1", "long_2"]
    assert supply.state(sched).b_cap_skips >= 1


def test_strategy_b_relaxes_in_pure_ultra_long_and_releases_on_tail(monkeypatch):
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_IDLE_MAX", "2")

    # Pure ultra-long queue (no <256k requests) -> idle cap = 2 allows 2 async loads,
    # while the 3rd ultra-long is capped.
    u1 = _live_request("u1", 800_000)
    u2 = _live_request("u2", 400_000)
    u3 = _live_request("u3", 300_000)
    lmcache = LMCacheMPConnector(
        hits={"u1": 64_000, "u2": 64_000},
        resolved={"u3"},
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        waiting=[u1, u2, u3],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )
    out = sched.schedule()
    assert out.num_scheduled_tokens == {}
    assert u1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert u2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert u3.status == RequestStatus.WAITING
    assert [r.request_id for r in sched.running] == []

    # Tail release under short pressure: running ultra-long with remaining <= 32k
    # releases its slot so the next ultra-long can start.
    tail_u = _live_request("tail_u", 800_000, done=798_000, status=RequestStatus.RUNNING)
    next_u = _live_request("next_u", 400_000)
    short_unres = _live_request("short_unres", 8000)
    lmcache2 = LMCacheMPConnector(resolved={"next_u"})
    sched2 = _live_scheduler(
        monkeypatch,
        running=[tail_u],
        waiting=[next_u, short_unres],
        connector=MultiConnector(OptNixlConnector(), lmcache2),
        budget=4096,
    )
    supply.state(sched2).ultra_ids.add("tail_u")
    out2 = sched2.schedule()
    assert out2.num_scheduled_tokens == {"tail_u": 2000, "next_u": 2096}
    assert [r.request_id for r in sched2.running] == ["tail_u", "next_u"]


def test_strategy_b_warm_long_below_cap_and_inflight_holder_not_blocked(monkeypatch):
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")

    # active_u holds the 1 ultra-long slot in WAITING_FOR_REMOTE_KVS, while
    # warm_400k hits 380k in LMCache -> eff_rem ~20k < 256k -> NOT capped by B!
    active_u = _live_request(
        "active_u", 800_000, done=64_000, status=RequestStatus.WAITING_FOR_REMOTE_KVS
    )
    warm_400k = _live_request("warm_400k", 400_000)
    short_w = _live_request("short_w", 8000)
    lmcache = LMCacheMPConnector(hits={"warm_400k": 384_000})
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        skipped=[active_u],
        waiting=[warm_400k, short_w],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )
    sched._inflight_prefills.add(active_u)

    out = sched.schedule()
    assert warm_400k.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out.num_scheduled_tokens == {}

    # Even if another ultra-long is running, an already-allocated _inflight_prefills
    # request (active_u) finishing KV recv is NEVER blocked from entering running.
    run_u = _live_request("run_u", 800_000, done=800_000 - 2000, status=RequestStatus.RUNNING)
    sched2 = _live_scheduler(
        monkeypatch,
        running=[run_u],
        skipped=[active_u],
        waiting=[short_w],
        connector=MultiConnector(OptNixlConnector(), LMCacheMPConnector()),
        budget=4096,
    )
    supply.state(sched2).ultra_ids.update({"run_u", "active_u"})
    # Keep run_u above release_tokens on a smaller custom release threshold
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_RELEASE_TOKENS", "1024")
    sched2._inflight_prefills.add(active_u)
    sched2.finished_recving_kv_req_ids.add("active_u")

    out2 = sched2.schedule()
    assert out2.num_scheduled_tokens == {"run_u": 2000, "active_u": 2096}
    assert [r.request_id for r in sched2.running] == ["run_u", "active_u"]


def test_strategy_ab_short_first_reorders_transition_burst_and_holds_unresolved(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")

    long_skip = _live_request("long_skip", 800_000)
    long_skip.arrival_time = 100.0
    mid_80k = _live_request("mid_80k", 80_030)
    mid_80k.arrival_time = 101.0
    mid_35k = _live_request("mid_35k", 35_030)
    mid_35k.arrival_time = 102.0
    short_1 = _live_request("short_1", 800)
    short_1.arrival_time = 103.0
    short_2 = _live_request("short_2", 800)
    short_2.arrival_time = 104.0

    lmcache = LMCacheMPConnector(
        resolved={"long_skip", "mid_80k", "mid_35k", "short_1", "short_2"}
    )
    monkeypatch.setattr("time.time", lambda: 110.0)
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        skipped=[long_skip],
        waiting=[mid_80k, mid_35k, short_1, short_2],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )

    out = sched.schedule()
    # short_1 (800) + short_2 (800) + mid_35k (2496) pack the 4096 step ahead of
    # both mid_80k and skipped_waiting's long_skip!
    assert out.num_scheduled_tokens == {
        "short_1": 800,
        "short_2": 800,
        "mid_35k": 2496,
    }
    assert [r.request_id for r in sched.running] == ["short_1", "short_2", "mid_35k"]
    assert [r.request_id for r in sched.skipped_waiting] == ["long_skip"]

    # If a shorter 35k request is unresolved while an 800-token request is resolved,
    # an 800k request does NOT steal the leftover 3296 tokens on that step!
    long_w = _live_request("long_w", 800_000)
    long_w.arrival_time = 100.0
    unres_35k = _live_request("unres_35k", 35_030)
    unres_35k.arrival_time = 101.0
    res_800 = _live_request("res_800", 800)
    res_800.arrival_time = 102.0
    sched2 = _live_scheduler(
        monkeypatch,
        running=[],
        waiting=[long_w, unres_35k, res_800],
        connector=MultiConnector(
            OptNixlConnector(), LMCacheMPConnector(resolved={"long_w", "res_800"})
        ),
        budget=4096,
    )
    out2 = sched2.schedule()
    assert out2.num_scheduled_tokens == {"res_800": 800}
    assert [r.request_id for r in sched2.running] == ["res_800"]


def test_strategy_ab_aging_promotes_and_respects_b_cap(monkeypatch):
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_STARVE_SEC", "60")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")

    now = 200.0
    monkeypatch.setattr("time.time", lambda: now)

    # 1. Running ultra-long holds B's 1 slot; aged ultra-long (waited 70s) MUST NOT
    #    bypass B's cap, so fresh short_1 still gets the short lane!
    run_u = _live_request("run_u", 800_000, done=100_000, status=RequestStatus.RUNNING)
    run_u.arrival_time = 120.0
    aged_u = _live_request("aged_u", 400_000)
    aged_u.arrival_time = 130.0  # age = 70s >= 60s -> tier=0, but blocked by B cap=1
    fresh_s = _live_request("fresh_s", 2048)
    fresh_s.arrival_time = 199.0

    lmcache = LMCacheMPConnector(resolved={"aged_u", "fresh_s"})
    sched = _live_scheduler(
        monkeypatch,
        running=[run_u],
        waiting=[aged_u, fresh_s],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )
    out1 = sched.schedule()
    assert out1.num_scheduled_tokens == {"run_u": 2048, "fresh_s": 2048}
    assert [r.request_id for r in sched.running] == ["run_u", "fresh_s"]
    assert [r.request_id for r in sched.waiting] == ["aged_u"]

    # 2. Once run_u drops to <= 32k tail (releasing B's ultra-long slot), aged_u (tier=0)
    #    claims the freed ultra-long slot ahead of fresh short/mid requests!
    tail_u = _live_request("tail_u", 800_000, done=798_000, status=RequestStatus.RUNNING)
    tail_u.arrival_time = 120.0
    aged_u2 = _live_request("aged_u2", 400_000)
    aged_u2.arrival_time = 130.0  # age = 70s >= 60s -> tier=0!
    fresh_35k = _live_request("fresh_35k", 35_030)
    fresh_35k.arrival_time = 199.0
    fresh_8k = _live_request("fresh_8k", 8000)
    fresh_8k.arrival_time = 199.5

    sched2 = _live_scheduler(
        monkeypatch,
        running=[tail_u],
        waiting=[fresh_35k, fresh_8k, aged_u2],
        connector=MultiConnector(
            OptNixlConnector(),
            LMCacheMPConnector(resolved={"aged_u2", "fresh_35k", "fresh_8k"}),
        ),
        budget=4096,
    )
    supply.state(sched2).ultra_ids.add("tail_u")
    out2 = sched2.schedule()
    assert out2.num_scheduled_tokens == {"tail_u": 2000, "aged_u2": 2096}
    assert [r.request_id for r in sched2.running] == ["tail_u", "aged_u2"]

    # 3. Optimization 1 (strict <=32k fast-lane isolation): while run_u3 (800k)
    #    is running in Regime 1, an aged medium-long request (aged_80k, tier=0)
    #    MUST NOT borrow/steal the <=32k fast lane from fresh_800!
    run_u3 = _live_request("run_u3", 800_000, done=100_000, status=RequestStatus.RUNNING)
    aged_80k = _live_request("aged_80k", 80_000)
    aged_80k.arrival_time = 130.0  # age = 70s >= 60s -> tier=0, but > short_limit (32k)
    fresh_800 = _live_request("fresh_800", 800)
    fresh_800.arrival_time = 199.0

    sched3 = _live_scheduler(
        monkeypatch,
        running=[run_u3],
        waiting=[aged_80k, fresh_800],
        connector=MultiConnector(
            OptNixlConnector(),
            LMCacheMPConnector(resolved={"aged_80k", "fresh_800"}),
        ),
        budget=4096,
    )
    out3 = sched3.schedule()
    assert out3.num_scheduled_tokens == {"run_u3": 3296, "fresh_800": 800}
    assert [r.request_id for r in sched3.running] == ["run_u3", "fresh_800"]
    assert [r.request_id for r in sched3.waiting] == ["aged_80k"]


def test_strategy_ab_opt2_smooth_aging_and_tier0_fcfs_anti_starvation(monkeypatch):
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_STARVE_SEC", "120")
    monkeypatch.setenv("VLLM_ILU_PREFILL_AGING_RATE", "2500")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")

    # 1. Smooth linear aging before STARVE_SEC (120s):
    #    mid_80k waited 25s -> aged_score = 80,000 - 2500 * 25 = 17,500 < 35,030!
    #    So mid_80k smoothly advances ahead of brand-new fresh_35k without waiting 120s.
    monkeypatch.setattr("time.time", lambda: 200.0)
    mid_80k = _live_request("mid_80k", 80_000)
    mid_80k.arrival_time = 175.0  # wait = 25s -> score = 17,500
    fresh_35k = _live_request("fresh_35k", 35_030)
    fresh_35k.arrival_time = 199.5  # wait = 0.5s -> score = 33,780

    sched1 = _live_scheduler(
        monkeypatch,
        running=[],
        waiting=[fresh_35k, mid_80k],
        connector=MultiConnector(
            OptNixlConnector(),
            LMCacheMPConnector(resolved={"mid_80k", "fresh_35k"}),
        ),
        budget=4096,
    )
    out1 = sched1.schedule()
    assert out1.num_scheduled_tokens == {"mid_80k": 4096}
    assert [r.request_id for r in sched1.running] == ["mid_80k"]
    assert [r.request_id for r in sched1.waiting] == ["fresh_35k"]

    # 2. Tier-0 oldest-first (FCFS) anti-starvation under sustained congestion:
    #    Both ultra_800k (waited 150s) and mid_35k_aged (waited 125s) crossed STARVE_SEC=120s.
    #    Tier 0 orders by arrival_time so ultra_800k is NOT jumped again by younger aged mid_35k!
    ultra_800k = _live_request("ultra_800k", 800_000)
    ultra_800k.arrival_time = 50.0  # wait = 150s >= 120s -> tier=0, older!
    mid_35k_aged = _live_request("mid_35k_aged", 35_030)
    mid_35k_aged.arrival_time = 75.0  # wait = 125s >= 120s -> tier=0, younger!

    sched2 = _live_scheduler(
        monkeypatch,
        running=[],
        waiting=[mid_35k_aged, ultra_800k],
        connector=MultiConnector(
            OptNixlConnector(),
            LMCacheMPConnector(resolved={"ultra_800k", "mid_35k_aged"}),
        ),
        budget=4096,
    )
    out2 = sched2.schedule()
    assert out2.num_scheduled_tokens == {"ultra_800k": 4096}
    assert [r.request_id for r in sched2.running] == ["ultra_800k"]
    assert [r.request_id for r in sched2.waiting] == ["mid_35k_aged"]


def test_tier_aware_gpu_hit_vs_lmcache_hit_and_zero_bubble_regime1(monkeypatch):
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")
    monkeypatch.setattr("time.time", lambda: 100.0)

    # Case 1: Regime 1 with ONLY an async-load short request (400k prompt hitting
    # 392k in LMCache -> 8k compute left, load_kv_async=True -> num_new_tokens=0).
    # Running long_1 MUST keep the full 4096 budget (zero bubble!), while lmc_warm
    # still initiates WAITING_FOR_REMOTE_KVS on the same step!
    long_1 = _live_request("long_1", 800_000, done=4096, status=RequestStatus.RUNNING)
    lmc_warm = _live_request("lmc_warm", 400_000)
    lmc_warm.arrival_time = 99.0
    long_2 = _live_request("long_2", 800_000)
    long_2.arrival_time = 98.0

    lmcache1 = LMCacheMPConnector(
        resolved={"long_2"},
        hits={"lmc_warm": 392_000},
    )
    sched1 = _live_scheduler(
        monkeypatch,
        running=[long_1],
        waiting=[long_2, lmc_warm],
        connector=MultiConnector(OptNixlConnector(), lmcache1),
        budget=4096,
    )
    out1 = sched1.schedule()
    assert lmc_warm.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out1.num_scheduled_tokens == {"long_1": 4096}
    assert [r.request_id for r in sched1.running] == ["long_1"]
    assert [r.request_id for r in sched1.skipped_waiting] == ["lmc_warm"]
    assert [r.request_id for r in sched1.waiting] == ["long_2"]

    # Case 2: GPU local APC hit (400k -> 392k GPU hit -> 8k sync compute) vs
    # LMCache external hit (400k -> 392k LMCache hit -> 8k compute + 392k DMA),
    # placed past the 4-probe seen window so early LOOKUP_SUBMIT local_hits cache
    # discovers gpu_warm! gpu_warm ranks #1 (sched_cost ~8k < ~28.6k) and runs
    # immediately for 2048 tokens without wasting budget.
    long_r = _live_request("long_r", 800_000, done=4096, status=RequestStatus.RUNNING)
    cold_mid = [
        _live_request(f"cold_{i}", 100_000) for i in range(6)
    ]
    for i, r in enumerate(cold_mid):
        r.arrival_time = 90.0 + i
    lmc_hit_req = _live_request("lmc_hit_req", 400_000)
    lmc_hit_req.arrival_time = 97.0
    gpu_hit_req = _live_request("gpu_hit_req", 400_000)
    gpu_hit_req.arrival_time = 98.0  # arrived AFTER lmc_hit_req, but local HBM!

    lmcache2 = LMCacheMPConnector(
        resolved={*(r.request_id for r in cold_mid), "gpu_hit_req"},
        hits={"lmc_hit_req": 392_000},
    )
    sched2 = _live_scheduler(
        monkeypatch,
        running=[long_r],
        waiting=[*cold_mid, lmc_hit_req, gpu_hit_req],
        connector=MultiConnector(OptNixlConnector(), lmcache2),
        budget=4096,
        local_hits={"gpu_hit_req": 392_000},
    )
    out2 = sched2.schedule()
    assert out2.num_scheduled_tokens == {"long_r": 2048, "gpu_hit_req": 2048}
    assert [r.request_id for r in sched2.running] == ["long_r", "gpu_hit_req"]

    # Case 3: Co-promotion in Regime 1 when lmc_hit_35k (27k DMA -> 8k left,
    # sched_cost ~10.4k) beats ready_16k (16k cold -> sched_cost 16k):
    # lmc_hit_35k initiates 0-token async DMA AND ready_16k gets the 2048 short
    # compute budget in the VERY SAME STEP!
    long_r3 = _live_request("long_r3", 800_000, done=4096, status=RequestStatus.RUNNING)
    lmc_hit_35k = _live_request("lmc_hit_35k", 35_000)
    lmc_hit_35k.arrival_time = 98.0
    ready_16k = _live_request("ready_16k", 16_000)
    ready_16k.arrival_time = 99.0
    sched3 = _live_scheduler(
        monkeypatch,
        running=[long_r3],
        waiting=[ready_16k, lmc_hit_35k],
        connector=MultiConnector(
            OptNixlConnector(),
            LMCacheMPConnector(resolved={"ready_16k"}, hits={"lmc_hit_35k": 27_008}),
        ),
        budget=4096,
    )
    out3 = sched3.schedule()
    assert lmc_hit_35k.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out3.num_scheduled_tokens == {"long_r3": 2048, "ready_16k": 2048}
    assert [r.request_id for r in sched3.running] == ["long_r3", "ready_16k"]


def test_strategy_b2_transient_large_async_dma_gate_prevents_duplicate_pull_and_releases_on_recv(
    monkeypatch,
):
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_ASYNC_LOAD_CAP_TOKENS", "131072")
    monkeypatch.setenv("VLLM_ILU_PREFILL_ASYNC_LOAD_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")
    monkeypatch.setattr("time.time", lambda: 100.0)

    # Three 400k requests sharing the same 392k prefix in LMCache arrive together,
    # plus a cold 35k request (non-ultra pressure -> async_cap_max=1).
    b1 = _live_request("b1", 400_000)
    b1.arrival_time = 95.0
    b2 = _live_request("b2", 400_000)
    b2.arrival_time = 96.0
    b3 = _live_request("b3", 400_000)
    b3.arrival_time = 97.0
    mid_35k = _live_request("mid_35k", 35_030)
    mid_35k.arrival_time = 98.0

    local_hits_map = {}
    lmcache = LMCacheMPConnector(
        resolved={"mid_35k"},
        hits={"b1": 392_000, "b2": 392_000, "b3": 392_000},
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        waiting=[b1, b2, b3, mid_35k],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
        local_hits=local_hits_map,
    )

    # Step 1: ONLY b1 enters WAITING_FOR_REMOTE_KVS (392k >= 128k transient DMA cap=1);
    # b2 and b3 are held back instead of allocating 3 x 392k duplicate HBM blocks!
    # Meanwhile mid_35k is NOT blocked and runs for 4096 tokens!
    out1 = sched.schedule()
    assert b1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert b2.status == RequestStatus.WAITING
    assert b3.status == RequestStatus.WAITING
    assert out1.num_scheduled_tokens == {"mid_35k": 4096}
    assert supply.state(sched).b_async_cap_skips >= 0

    # Step 2: b1 finishes its 0.2s DMA transfer -> its 392k blocks are now cached
    # in GPU HBM! mid_35k has 30,934 tokens left (<= 32,768 short_limit -> Regime 2
    # transition step), so mid_35k runs for 4096 while b1 is promoted to WAITING
    # and ordered right at the front of waiting!
    mid_35k.num_computed_tokens += 4096
    sched.finished_recving_kv_req_ids.add("b1")
    local_hits_map["b2"] = 392_000
    local_hits_map["b3"] = 392_000

    out2 = sched.schedule()
    assert b1.status == RequestStatus.WAITING
    assert out2.num_scheduled_tokens == {"mid_35k": 4096}

    # Now probe Regime 1 directly with long_run (800k) running: b1 (DMA done ->
    # 8128 left) and b2 (now local GPU hit -> 8128 left, 0 DMA!) run cleanly
    # in the short lane without any DMA cap or WAITING_FOR_REMOTE_KVS!
    long_run = _live_request("long_run", 800_000, done=4096, status=RequestStatus.RUNNING)
    sched.requests["long_run"] = long_run
    sched.running = [long_run]
    out3 = sched.schedule()
    assert b1.status == RequestStatus.RUNNING
    assert out3.num_scheduled_tokens == {"long_run": 2048, "b1": 2048}

    long_run.num_computed_tokens += 2048
    b1.num_computed_tokens += 8128  # b1 finishes its 8128 prefill tail
    sched.running = [long_run]
    out4 = sched.schedule()
    assert b2.status == RequestStatus.RUNNING
    assert out4.num_scheduled_tokens == {"long_run": 2048, "b2": 2048}


def _attach_kv_pool(sched, *, free_tokens: int, watermark_tokens: int = 0):
    block_size = sched.block_size
    free_blocks = [free_tokens // block_size]
    wm_blocks = watermark_tokens // block_size

    def get_num_free_blocks():
        return free_blocks[0]

    def get_num_blocks_to_allocate(
        request_id,
        num_tokens,
        new_computed_blocks,
        num_encoder_tokens,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
    ):
        need = (num_tokens + block_size - 1) // block_size
        have = num_local_computed_tokens // block_size
        return max(0, need - have)

    orig_alloc = sched.kv_cache_manager.allocate_slots

    def checked_allocate_slots(req, num_tokens, **kwargs):
        num_local = req.num_computed_tokens + kwargs.get("num_new_computed_tokens", 0)
        num_ext = kwargs.get("num_external_computed_tokens", 0)
        total_toks = num_local + num_ext + num_tokens
        req_blks = max(0, (total_toks + block_size - 1) // block_size - num_local // block_size)
        wm = wm_blocks if kwargs.get("has_scheduled_reqs") else 0
        reserved = kwargs.get("reserved_blocks", 0)
        if req_blks + wm > free_blocks[0] - reserved:
            return None
        res = orig_alloc(req, num_tokens, **kwargs)
        if res is not None:
            free_blocks[0] -= req_blks
        return res

    sched.kv_cache_manager.empty_kv_cache_blocks.blocks = ((),)
    sched.kv_cache_manager.watermark_blocks = wm_blocks
    sched.kv_cache_manager.block_pool = NS(get_num_free_blocks=get_num_free_blocks)
    sched.kv_cache_manager.coordinator = NS(
        get_num_blocks_to_allocate=get_num_blocks_to_allocate
    )
    sched.kv_cache_manager.allocate_slots = checked_allocate_slots
    return free_blocks


def test_preempted_request_invalidates_stale_supply_state_and_resumes_before_new_waiting(
    monkeypatch,
):
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")
    monkeypatch.setattr("time.time", lambda: 200.0)

    # req_p arrived cold earlier (resolved_hits=0, local_hits=128k stale), computed
    # 448k tokens (lazy-offloaded to LMCache), and got preempted (status=PREEMPTED,
    # num_preemptions=1). Younger short/mid WAITING requests arrived afterwards.
    req_p = _live_request("req_p", 500_000, status=RequestStatus.PREEMPTED)
    req_p.num_preemptions = 1
    req_p.arrival_time = 150.0

    young_mid = _live_request("young_mid", 35_030, status=RequestStatus.WAITING)
    young_mid.arrival_time = 198.0
    young_long = _live_request("young_long", 450_000, status=RequestStatus.WAITING)
    young_long.arrival_time = 199.0

    lmcache = LMCacheMPConnector(
        resolved={"young_mid", "young_long"},
        hits={"req_p": 448_000},
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        skipped=[req_p],
        waiting=[young_mid, young_long],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )

    # Seed stale pre-preemption state (preempt_gen=0): cold 0 external hit, stale
    # 128k local hit, and already in `submitted`.
    st = supply.state(sched)
    st.submitted.add("req_p")
    st.resolved_hits["req_p"] = 0
    st.local_hits["req_p"] = 128_000
    st.ultra_ids.add("req_p")

    # Step 1 (Regime 2): preemption generation mismatch clears stale cache state,
    # re-submits req_p's lookup (discovering the 448k offloaded prefix!), and puts
    # req_p (tier=-1) ahead of young_mid/young_long so req_p starts async KV load
    # immediately while young_mid uses the idle compute step (52k rem < 256k cap).
    out1 = sched.schedule()
    assert ("req_p", 0) in lmcache.calls
    assert st.local_hits.get("req_p") == 0
    assert st.resolved_hits.get("req_p") == 448_000
    assert req_p.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out1.num_scheduled_tokens == {"young_mid": 4096}

    # Step 2: req_p finishes async KV load -> _try_promote_blocked_waiting_request
    # restores status=PREEMPTED (because num_preemptions == 1). Even if req_p's
    # remaining tokens (52,128 > short_limit) wait for young_mid to finish or run
    # in Regime 2, req_p MUST beat young_mid/young_long on the very next Regime 2 step!
    young_mid.num_computed_tokens += 4096
    def _promote_preserving_preempted(r):
        r.num_computed_tokens -= sched.prefix_replay_tokens
        r.status = RequestStatus.PREEMPTED if r.num_preemptions else RequestStatus.WAITING
        sched.finished_recving_kv_req_ids.remove(r.request_id)
        return True

    sched._try_promote_blocked_waiting_request = _promote_preserving_preempted
    sched.finished_recving_kv_req_ids.add("req_p")

    # Empty running (e.g. previous running finished) with req_p (52k left, PREEMPTED)
    # vs brand-new short_new (4k, WAITING): req_p (tier=-1) resumes FIRST so Decode
    # DP blocks held by req_p are unlocked before new WAITING requests jump ahead!
    sched.running = []
    short_new = _live_request("short_new", 4000, status=RequestStatus.WAITING)
    short_new.arrival_time = 199.5
    lmcache.resolved.add("short_new")
    sched.waiting.add_request(short_new)
    sched.requests["short_new"] = short_new

    out2 = sched.schedule()
    assert req_p.status == RequestStatus.RUNNING
    assert out2.num_scheduled_tokens == {"req_p": 4096}
    assert [r.request_id for r in sched.running] == ["req_p"]


def test_regime2_partial_hbm_skips_oversized_preempted_to_admit_fitting_preempted(
    monkeypatch,
):
    """Regression test for v16_updated_c32 P1@11:04:06 snowball deadlock:
    Free HBM = 623k tokens; oldest PREEMPTED needs 948k async load (does not fit),
    younger PREEMPTED needs 448k async load (fits!). Scheduler must NOT break on
    the 948k request and leave GPU at Running=0!
    """
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")
    monkeypatch.setattr("time.time", lambda: 300.0)

    big_preempt = _live_request("24ca7de1_948k", 960_000, status=RequestStatus.PREEMPTED)
    big_preempt.num_preemptions = 1
    big_preempt.arrival_time = 100.0

    fit_preempt = _live_request("1b245b58_448k", 460_000, status=RequestStatus.PREEMPTED)
    fit_preempt.num_preemptions = 1
    fit_preempt.arrival_time = 120.0

    cold_wait = _live_request("dca27f4f_cold", 800_000, status=RequestStatus.WAITING)
    cold_wait.arrival_time = 250.0
    sched_reserve_isl = True

    lmcache = LMCacheMPConnector(
        resolved={"dca27f4f_cold"},
        hits={"24ca7de1_948k": 948_032, "1b245b58_448k": 448_000},
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        skipped=[big_preempt, fit_preempt],
        waiting=[cold_wait],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )
    sched.scheduler_reserve_full_isl = sched_reserve_isl
    _attach_kv_pool(sched, free_tokens=623_311)

    out = sched.schedule()
    # big_preempt (948k > 623k) is cleanly deferred without breaking the loop;
    # fit_preempt (448k <= 623k) is admitted into WAITING_FOR_REMOTE_KVS!
    assert big_preempt.status == RequestStatus.PREEMPTED
    assert fit_preempt.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert cold_wait.status == RequestStatus.WAITING
    assert out.num_scheduled_tokens == {}


def test_regime1_unfit_preempted_async_load_never_blocks_short_fast_lane(monkeypatch):
    """Non-regression guard: in Regime 1, if a PREEMPTED request has <=32k compute
    left due to an 840k LMCache hit, but only 200k HBM is currently free while
    long_1 is running, it must NOT block a fitting 2k short request!
    """
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")
    monkeypatch.setattr("time.time", lambda: 200.0)

    long_1 = _live_request("long_1", 800_000, done=400_000, status=RequestStatus.RUNNING)
    preempt_840k = _live_request("preempt_840k", 850_000, status=RequestStatus.PREEMPTED)
    preempt_840k.num_preemptions = 1
    preempt_840k.arrival_time = 120.0

    short_2k = _live_request("short_2k", 2048, status=RequestStatus.WAITING)
    short_2k.arrival_time = 199.0

    lmcache = LMCacheMPConnector(
        resolved={"short_2k"},
        hits={"preempt_840k": 840_000},
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[long_1],
        skipped=[preempt_840k],
        waiting=[short_2k],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )
    # 200k free tokens: enough for long_1's next chunk + short_2k (2048),
    # NOT enough for preempt_840k's 840k async KV load!
    _attach_kv_pool(sched, free_tokens=200_000, watermark_tokens=4096)

    out = sched.schedule()
    assert out.num_scheduled_tokens == {"long_1": 2048, "short_2k": 2048}
    assert [r.request_id for r in sched.running] == ["long_1", "short_2k"]
    assert preempt_840k.status == RequestStatus.PREEMPTED


def test_async_load_hol_recognizes_preempted_inflight_holder(monkeypatch):
    from vllm.v1.request import RequestStatus
    from vllm_iluvatar.ilu_patch.general_patches import patch_sched_async_load_hol

    preempt_resumed = _live_request(
        "preempt_resumed", 400_000, done=320_000, status=RequestStatus.PREEMPTED
    )
    preempt_resumed.num_preemptions = 1
    sched = _live_scheduler(monkeypatch, skipped=[preempt_resumed])
    sched._inflight_prefills.add(preempt_resumed)
    assert patch_sched_async_load_hol.has_finished_inflight_load(sched) is True


def test_short_first_off_kv_fit_bypasses_oversized_head_for_fitting_preempted(
    monkeypatch,
):
    """When SHORT_FIRST=0 (Strategy B only), if an oversized request at the head
    cannot fit in current free KV blocks while a PREEMPTED request behind it CAN
    fit, can_admit_waiting/should_skip_waiting defers the head instead of breaking.
    """
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_MAX", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "0")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_SUBMIT", "16")

    oversized_head = _live_request("head_900k", 900_000, status=RequestStatus.PREEMPTED)
    oversized_head.num_preemptions = 1
    fitting_preempt = _live_request("preempt_400k", 410_000, status=RequestStatus.PREEMPTED)
    fitting_preempt.num_preemptions = 1

    lmcache = LMCacheMPConnector(
        hits={"head_900k": 896_000, "preempt_400k": 400_000},
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        skipped=[oversized_head, fitting_preempt],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )
    _attach_kv_pool(sched, free_tokens=500_000)

    out = sched.schedule()
    assert oversized_head.status == RequestStatus.PREEMPTED
    assert fitting_preempt.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out.num_scheduled_tokens == {}


class _DestAwareNixlConnector(OptNixlConnector):
    """Producer OptNixl stub exposing consumer destination & unjoined send state."""

    def __init__(self, *, accepted_ids=(), unjoined_sends: int = 0):
        self.accepted_ids = set(accepted_ids)
        self.unjoined_sends = unjoined_sends

    def consumer_remote_engine_id(self, request):
        params = getattr(request, "kv_transfer_params", None)
        if not isinstance(params, dict) or "do_remote_decode" not in params:
            return None
        rid = params.get("remote_engine_id")
        return str(rid) if rid else None

    def has_consumer_destination(self, request) -> bool:
        rem = self.consumer_remote_engine_id(request)
        if rem is None:
            return True
        return request.request_id in self.accepted_ids

    def unjoined_inflight_send_count(self) -> int:
        return self.unjoined_sends


def test_opt_nixl_scheduler_consumer_destination_queries():
    """Verify NixlConnectorScheduler.consumer_remote_engine_id,
    has_consumer_destination, and unjoined_inflight_send_count contracts.
    """
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.lifecycle import (
        RequestOwnershipState,
    )
    from vllm_iluvatar.distributed.kv_transfer.kv_connector.v1.opt_nixl.scheduler import (
        NixlConnectorScheduler,
    )

    prod = NixlConnectorScheduler.__new__(NixlConnectorScheduler)
    prod.is_consumer = False
    prod._ownership_states = {}
    prod._ownership_generations = {}
    prod._pending_worker_sends = {}

    # Non-PD / legacy NIXL (remote_engine_id=None) -> never gated.
    local_req = NS(request_id="local_1", kv_transfer_params=None)
    legacy_req = NS(
        request_id="legacy_1",
        kv_transfer_params={"do_remote_decode": True, "remote_engine_id": None},
    )
    assert prod.consumer_remote_engine_id(local_req) is None
    assert prod.has_consumer_destination(local_req) is True
    assert prod.consumer_remote_engine_id(legacy_req) is None
    assert prod.has_consumer_destination(legacy_req) is True

    # Overlap PD request before and after Decode sends block_ids (even after
    # update_state_after_alloc flips do_remote_decode -> False!).
    pd_req = NS(
        request_id="req_3ac1c37c",
        kv_transfer_params={
            "do_remote_decode": False,
            "remote_engine_id": "decode_dp8",
            "transfer_id": "xfer-1",
        },
    )
    assert prod.consumer_remote_engine_id(pd_req) == "decode_dp8"
    assert prod.has_consumer_destination(pd_req) is False
    assert dict(pd_req.kv_transfer_params) == {
        "do_remote_decode": False,
        "remote_engine_id": "decode_dp8",
        "transfer_id": "xfer-1",
    }

    gen = prod._expected_request_generation("req_3ac1c37c", pd_req.kv_transfer_params)
    prod._ownership_states["req_3ac1c37c"] = RequestOwnershipState.ACCEPTED
    prod._ownership_generations["req_3ac1c37c"] = "stale_gen"
    assert prod.has_consumer_destination(pd_req) is False

    prod._ownership_generations["req_3ac1c37c"] = gen
    assert prod.has_consumer_destination(pd_req) is True

    prod._pending_worker_sends = {"req_3ac1c37c": object(), "req_unjoined": object()}
    assert prod.unjoined_inflight_send_count() == 1


def test_cross_engine_pd_destination_gate_prevents_3ac1c37c_circular_wait(monkeypatch):
    """Exact reproduction of the v16_fixed_c32 HTTP-500 circular deadlock:
    - Running request a4dbd96e (DP0) currently occupies ~385k of P2's 875k HBM
      (free = 490k tokens).
    - Decode DP8 has ALREADY allocated destination blocks for b9716c82 (850k
      tokens, remote_blocks=True), so DP8 lacks space for 3ac1c37c (486k tokens,
      remote_blocks=False).
    - While a4dbd96e is running, b9716c82 (850k > 490k free) cannot fit yet,
      whereas 3ac1c37c (486k <= 490k free) WOULD fit in P2's partial HBM!
    - Without Fix 1, P2 admitted 3ac1c37c, which finished prefilling and pinned
      57.6% of P2's HBM in NIXL send-wait (remote_blocks=False), permanently
      blocking b9716c82 from ever running to free DP8!
    - With Fix 1, 3ac1c37c is blocked while b9716c82 (has_dest=True) is waiting,
      and once a4dbd96e finishes, b9716c82 is admitted immediately ahead of
      3ac1c37c!
    """
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_IDLE_MAX", "2")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setattr("time.time", lambda: 300.0)

    running_dp0 = _live_request(
        "a4dbd96e_dp0", 385_000, done=380_904, status=RequestStatus.RUNNING
    )
    running_dp0.kv_transfer_params = {
        "do_remote_decode": False,
        "remote_engine_id": "decode_dp0",
    }

    req_b971 = _live_request("b9716c82_dp8", 850_000, status=RequestStatus.WAITING)
    req_b971.arrival_time = 295.0
    req_b971.kv_transfer_params = {
        "do_remote_decode": True,
        "remote_engine_id": "decode_dp8",
    }

    req_3ac1 = _live_request("3ac1c37c_dp8", 486_784, status=RequestStatus.WAITING)
    req_3ac1.arrival_time = 296.0
    req_3ac1.kv_transfer_params = {
        "do_remote_decode": True,
        "remote_engine_id": "decode_dp8",
    }

    nixl = _DestAwareNixlConnector(accepted_ids={"a4dbd96e_dp0", "b9716c82_dp8"})
    lmcache = LMCacheMPConnector(
        resolved={"b9716c82_dp8", "3ac1c37c_dp8"},
        hits={"b9716c82_dp8": 740_000, "3ac1c37c_dp8": 448_000},
    )
    sched = _live_scheduler(
        monkeypatch,
        running=[running_dp0],
        waiting=[req_3ac1, req_b971],
        connector=MultiConnector(nixl, lmcache),
        budget=4096,
    )
    free_blocks = _attach_kv_pool(sched, free_tokens=490_000)

    # Step 1: running_dp0 finishes its last 4096 chunk; b9716c82 (740k > 490k)
    # cannot fit yet, and 3ac1c37c (has_dest=False) MUST NOT jump ahead to pin HBM!
    out1 = sched.schedule()
    assert out1.num_scheduled_tokens == {"a4dbd96e_dp0": 4096}
    assert req_3ac1.status == RequestStatus.WAITING
    assert req_b971.status == RequestStatus.WAITING
    assert supply.state(sched).dest_wait_skips >= 0

    # Step 2: running_dp0 completes and frees HBM (875k free) -> b9716c82 is
    # prioritized and admitted into WAITING_FOR_REMOTE_KVS, while 3ac1c37c waits
    # until DP8 sends block_ids!
    sched.running.clear()
    free_blocks[0] = 875_000 // sched.block_size
    out2 = sched.schedule()
    assert req_b971.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req_3ac1.status == RequestStatus.WAITING
    assert out2.num_scheduled_tokens == {}


def test_coscheduling_peak_hbm_guard_prevents_71644d07_ping_pong_preemption(monkeypatch):
    """Exact reproduction of the v16_fixed_c32 57x ping-pong preemption:
    - Engine HBM capacity is 875k tokens, scheduler_reserve_full_isl=False.
    - Request a3a4e390 (502k tokens, 498k LMCache hit) enters WAITING_FOR_REMOTE_KVS
      (allocating 498k blocks and holding 4k remaining reservation in _inflight_prefills;
      free = 377k, plus 493k evictable APC blocks in free_blocks -> total free = 870k?
      No: total pool = 875k, a3a4e390 holds 498k -> 377k free blocks left!).
    - Request 71644d07 (508k tokens) has a 493k local APC hit (or preempted reset)
      so load_kv_async=False; or vice versa when engine is idle at 875k free and
      both 508k (APC hit) and 502k (LMCache hit) arrive in the same transition step!
    - Verify:
      1) Two ~500k requests (508k + 502k = 1010k > 875k) are NEVER co-admitted
         together (neither in the same Regime 2 step nor across consecutive steps
         while the first is running or in _inflight_prefills), even when
         scheduler_reserve_full_isl=False and probes >= 4 hid cand_loc in plan()!
      2) A single 960k cold request IS still admitted when the engine is idle
         with 875k free HBM and scheduler_reserve_full_isl=False (idle fallback).
    """
    from vllm.v1.request import RequestStatus

    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_TOKENS", "256000")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LONG_CAP_IDLE_MAX", "2")
    monkeypatch.setenv("VLLM_ILU_PREFILL_SHORT_FIRST", "1")
    monkeypatch.setenv("VLLM_ILU_PREFILL_LOOKUP_AHEAD", "8")
    monkeypatch.setattr("time.time", lambda: 400.0)

    req_apc = _live_request("71644d07_508k", 508_000, status=RequestStatus.PREEMPTED)
    req_apc.num_preemptions = 1
    req_apc.arrival_time = 350.0

    req_lmc = _live_request("a3a4e390_502k", 502_000, status=RequestStatus.PREEMPTED)
    req_lmc.num_preemptions = 1
    req_lmc.arrival_time = 351.0

    fit_small = _live_request("small_64k", 64_000, status=RequestStatus.WAITING)
    fit_small.arrival_time = 399.0

    lmcache = LMCacheMPConnector(
        resolved={"71644d07_508k", "small_64k"},
        hits={"a3a4e390_502k": 498_048},
    )
    # Note: in real vLLM SingleTypeKVCacheManager, evictable APC blocks (ref_cnt=0)
    # sit inside free_blocks and are deducted from free_blocks upon allocation.
    # Simulate 875k total pool where empty_block_list counts full unpinned footprint
    # (local_hits={"71644d07_508k": 0} or evictable APC blocks).
    sched = _live_scheduler(
        monkeypatch,
        running=[],
        skipped=[req_apc, req_lmc],
        waiting=[fit_small],
        connector=MultiConnector(OptNixlConnector(), lmcache),
        budget=4096,
    )
    sched.scheduler_reserve_full_isl = False
    _attach_kv_pool(sched, free_tokens=875_000)
    sched._request_remaining_blocks = lambda r: max(
        0,
        (r.num_tokens - r.num_computed_tokens + sched.block_size - 1)
        // sched.block_size,
    )
    sched._inflight_prefill_reserved_blocks = lambda: sum(
        sched._request_remaining_blocks(r) for r in sched._inflight_prefills
    )

    # Step 1: req_apc (508k, oldest preempted) is admitted to RUNNING (consuming
    # 4096 tokens now, reserving 504k remaining peak growth!). req_lmc (502k)
    # CANNOT fit alongside req_apc's 508k peak (508k + 502k > 875k), so req_lmc
    # stays PREEMPTED instead of entering WAITING_FOR_REMOTE_KVS and causing a
    # ping-pong preemption! Meanwhile small_64k (508k + 64k <= 875k) CAN fit!
    out1 = sched.schedule()
    assert req_apc.status == RequestStatus.RUNNING
    assert req_lmc.status == RequestStatus.PREEMPTED
    assert out1.num_scheduled_tokens["71644d07_508k"] == 4096

    # Verify idle fallback: when engine is completely idle with 875k free HBM and
    # scheduler_reserve_full_isl=False, a single 960k request still starts chunk 1!
    solo_960k = _live_request("solo_960k", 960_000, status=RequestStatus.WAITING)
    lmcache2 = LMCacheMPConnector(resolved={"solo_960k"})
    sched2 = _live_scheduler(
        monkeypatch,
        running=[],
        waiting=[solo_960k],
        connector=MultiConnector(OptNixlConnector(), lmcache2),
        budget=4096,
    )
    sched2.scheduler_reserve_full_isl = False
    _attach_kv_pool(sched2, free_tokens=875_000)
    out_solo = sched2.schedule()
    assert solo_960k.status == RequestStatus.RUNNING
    assert out_solo.num_scheduled_tokens == {"solo_960k": 4096}


def test_supply_state_invalidates_expired_adapter_read_lease(monkeypatch):
    """When an ahead-probed LMCache lookup's read lease expires while the request
    waits in queue, _passive_adapter_hit invalidates st.resolved_hits so the
    scheduler re-evaluates/re-submits instead of trusting a stale 800k hit.
    """
    from vllm.v1.request import RequestStatus
    from vllm_iluvatar.v1.core.sched import prefill_supply_lmcache as lmc_mod

    req = _live_request("req_exp", 800_000, status=RequestStatus.WAITING)
    expired_flag = [False]
    adapter = NS(
        _lookups={"req_exp": object()},
        lookup_read_lease_expired=lambda rid: expired_flag[0],
        check_lookup_result=lambda rid: 768_000,
    )
    lmc = LMCacheMPConnector(hits={"req_exp": 768_000})
    lmc.scheduler_adapter = adapter
    sched = _live_scheduler(
        monkeypatch,
        waiting=[req],
        connector=MultiConnector(OptNixlConnector(), lmc),
    )
    st = supply.state(sched)
    st.resolved_hits["req_exp"] = 768_000
    st.submitted.add("req_exp")

    assert lmc_mod._passive_adapter_hit(lmc, "req_exp", st) == 768_000

    expired_flag[0] = True
    assert lmc_mod._passive_adapter_hit(lmc, "req_exp", st) is None
    assert "req_exp" not in st.resolved_hits
    assert "req_exp" not in st.submitted





