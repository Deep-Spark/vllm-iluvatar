# SPDX-License-Identifier: Apache-2.0
"""Unit tests for age-bounded KV backfill scheduler optimization."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
from vllm.v1.request import RequestStatus

from vllm_iluvatar.v1.core.sched.kv_backfill import apply_age_bounded_kv_backfill


def _req(rid: str, tokens: int, status=RequestStatus.WAITING):
    return SimpleNamespace(
        request_id=rid,
        num_tokens=tokens,
        num_prompt_tokens=tokens,
        num_computed_tokens=0,
        status=status,
    )


def _scheduler(
    waiting,
    *,
    free_blocks: int,
    total_blocks: int = 1000,
    running=1,
    max_seqs=8,
    watermark=10,
    scheduler_reserve_full_isl: bool = True,
):
    block_size = 64

    class _Coord:
        def get_num_blocks_to_allocate(self, *, num_tokens, **kwargs):
            return (num_tokens + block_size - 1) // block_size

    class _Pool:
        num_gpu_blocks = total_blocks

        def get_num_free_blocks(self):
            return free_blocks

    kvm = SimpleNamespace(
        max_model_len=262144,
        watermark_blocks=watermark,
        block_pool=_Pool(),
        coordinator=_Coord(),
        empty_kv_cache_blocks=SimpleNamespace(blocks=()),
    )
    return SimpleNamespace(
        waiting=deque(waiting),
        running=[object()] * running,
        max_num_running_reqs=max_seqs,
        kv_holding_waiting=deque(),
        kv_cache_manager=kvm,
        scheduler_reserve_full_isl=scheduler_reserve_full_isl,
        _inflight_prefill_reserved_blocks=lambda: 0,
        _spec_decode_step_blocks=lambda: 0,
    )


def test_backfill_promotes_fitting_requests_past_giant_hol():
    # free_blocks=200, watermark=10 -> avail=190; margin=40 -> budget=150 blocks (9600 tokens)
    r_big = _req("big", 300 * 64)
    r_med = _req("med", 80 * 64)
    r_small = _req("small", 50 * 64)
    r_tail = _req("tail", 10 * 64)
    sched = _scheduler([r_big, r_med, r_small, r_tail], free_blocks=200)

    promoted = apply_age_bounded_kv_backfill(
        sched,
        max_wait_s=15.0,
        max_skips=6,
        max_scan=16,
        max_promote=2,
        margin_frac=0.04,
        now_fn=lambda: 100.0,
    )
    assert promoted == 2
    assert [r.request_id for r in sched.waiting] == ["med", "small", "big", "tail"]
    assert r_big._ilu_bf_hol_skips == 2


def test_backfill_respects_aging_and_skip_limits():
    r_big = _req("big", 300 * 64)
    r_small = _req("small", 20 * 64)
    sched = _scheduler([r_big, r_small], free_blocks=200)

    # First pass at t=100 promotes 1
    assert (
        apply_age_bounded_kv_backfill(
            sched,
            max_wait_s=10.0,
            max_skips=2,
            max_promote=1,
            margin_frac=0.04,
            now_fn=lambda: 100.0,
        )
        == 1
    )
    # Re-insert another small behind big at t=111 (>= 10s elapsed) -> must NOT starve big
    sched.waiting = deque([r_big, _req("s2", 20 * 64)])
    assert (
        apply_age_bounded_kv_backfill(
            sched,
            max_wait_s=10.0,
            max_skips=2,
            max_promote=1,
            margin_frac=0.04,
            now_fn=lambda: 111.0,
        )
        == 0
    )


def test_backfill_never_bypasses_preempted_and_skips_remote_kv_prefix():
    r_rem = _req("rem", 100 * 64, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    r_pre = _req("pre", 300 * 64, status=RequestStatus.PREEMPTED)
    r_small = _req("small", 20 * 64)
    sched = _scheduler([r_rem, r_pre, r_small], free_blocks=200)
    assert apply_age_bounded_kv_backfill(sched, now_fn=lambda: 10.0) == 0
    assert [r.request_id for r in sched.waiting] == ["rem", "pre", "small"]

    # If head after WAITING_FOR_REMOTE_KVS is WAITING big, promote right after r_rem
    r_big = _req("big", 300 * 64, status=RequestStatus.WAITING)
    sched2 = _scheduler([r_rem, r_big, r_small], free_blocks=200)
    assert apply_age_bounded_kv_backfill(sched2, now_fn=lambda: 10.0) == 1
    assert [r.request_id for r in sched2.waiting] == ["rem", "small", "big"]


def test_kv_backfill_schedule_transform_default_off_and_idempotent(monkeypatch):
    from vllm_iluvatar.ilu_patch.general_patches.scheduler import patch_kv_backfill

    monkeypatch.delenv("VLLM_ILU_KV_BACKFILL_ENABLE", raising=False)
    assert patch_kv_backfill.SCHEDULE_TRANSFORM.enabled() is False

    monkeypatch.setenv("VLLM_ILU_KV_BACKFILL_ENABLE", "1")
    assert patch_kv_backfill.SCHEDULE_TRANSFORM.enabled() is True

    sample = (
        "def schedule(self):\n"
        "    if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:\n"
        "        step_skipped_waiting: deque[Request] = deque()\n"
    )
    edits = patch_kv_backfill.SCHEDULE_TRANSFORM.plan(sample)
    assert len(edits) == 1
    ed = edits[0]
    patched = sample[: ed.start] + ed.replacement + sample[ed.end :]
    patch_kv_backfill.SCHEDULE_TRANSFORM.validate(patched)
    # Applying plan a second time on already-patched source is an idempotent no-op.
    assert patch_kv_backfill.SCHEDULE_TRANSFORM.plan(patched) == ()


def test_backfill_noop_when_full_isl_reservation_disabled():
    r_big_off = _req("big", 300 * 64)
    r_small_off = _req("small", 20 * 64)
    sched_off = _scheduler(
        [r_big_off, r_small_off],
        free_blocks=200,
        scheduler_reserve_full_isl=False,
    )
    assert apply_age_bounded_kv_backfill(sched_off, now_fn=lambda: 100.0) == 0
    assert [r.request_id for r in sched_off.waiting] == ["big", "small"]
    assert not hasattr(r_big_off, "_ilu_bf_hol_since")

    r_big_on = _req("big", 300 * 64)
    r_small_on = _req("small", 20 * 64)
    sched_on = _scheduler(
        [r_big_on, r_small_on],
        free_blocks=200,
        scheduler_reserve_full_isl=True,
    )
    assert apply_age_bounded_kv_backfill(sched_on, now_fn=lambda: 100.0) == 1
    assert [r.request_id for r in sched_on.waiting] == ["small", "big"]


def test_backfill_real_fcfs_and_priority_queues():
    from dataclasses import dataclass

    from vllm.v1.core.sched.request_queue import (
        FCFSRequestQueue,
        PriorityRequestQueue,
        SchedulingPolicy,
    )

    from vllm_iluvatar.v1.core.sched.kv_backfill import safe_kv_backfill

    @dataclass
    class _SortableReq:
        request_id: str
        num_tokens: int
        num_prompt_tokens: int
        priority: int
        arrival_time: float
        num_computed_tokens: int = 0
        status: RequestStatus = RequestStatus.WAITING

        def __lt__(self, other: _SortableReq) -> bool:
            if self.priority != other.priority:
                return self.priority < other.priority
            return self.arrival_time < other.arrival_time

    r_big = _SortableReq("big", 300 * 64, 300 * 64, priority=0, arrival_time=1.0)
    r_small = _SortableReq("small", 20 * 64, 20 * 64, priority=1, arrival_time=2.0)

    # Real FCFSRequestQueue + SchedulingPolicy.FCFS promotes fitting short request.
    fcfs_q = FCFSRequestQueue()
    fcfs_q.add_request(r_big)
    fcfs_q.add_request(r_small)
    sched_fcfs = _scheduler([], free_blocks=200)
    sched_fcfs.waiting = fcfs_q
    sched_fcfs.policy = SchedulingPolicy.FCFS
    assert apply_age_bounded_kv_backfill(sched_fcfs, now_fn=lambda: 100.0) == 1
    assert [r.request_id for r in sched_fcfs.waiting] == ["small", "big"]

    # Real PriorityRequestQueue + SchedulingPolicy.PRIORITY skips cleanly without
    # raising TypeError or hitting safe_kv_backfill's exception fallback.
    p_big = _SortableReq("big", 300 * 64, 300 * 64, priority=0, arrival_time=1.0)
    p_small = _SortableReq("small", 20 * 64, 20 * 64, priority=1, arrival_time=2.0)
    prio_q = PriorityRequestQueue()
    prio_q.add_request(p_big)
    prio_q.add_request(p_small)
    sched_prio = _scheduler([], free_blocks=200)
    sched_prio.waiting = prio_q
    sched_prio.policy = SchedulingPolicy.PRIORITY
    assert apply_age_bounded_kv_backfill(sched_prio, now_fn=lambda: 100.0) == 0
    assert [r.request_id for r in sched_prio.waiting] == ["big", "small"]
    safe_kv_backfill(sched_prio)
    assert not getattr(sched_prio, "_ilu_bf_err_logged", False)
    assert [r.request_id for r in sched_prio.waiting] == ["big", "small"]


def _make_kvm(total_blocks: int = 401, *, enable_caching: bool = True):
    import torch
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    block_size = 64

    # Block 0 is the null block, so 401 total blocks gives 400 allocatable blocks.
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=total_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)],
    )
    kvm = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=262144,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=enable_caching,
        log_stats=True,
        enable_kv_cache_events=True,
        watermark=0.025,
    )
    # Ensure exact watermark=10 matching the test setup.
    kvm.watermark_blocks = 10
    return kvm


def test_backfill_real_kv_cache_manager_apc_three_cases():
    """Verify no-hit, pinned ref_cnt=1 hit, evictable ref_cnt=0 hit, and fail-closed."""
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy

    block_size = 64

    def _make_hashes(tag: str, n_blocks: int) -> list[BlockHash]:
        return [BlockHash(f"{tag}-{i}".encode()) for i in range(n_blocks)]

    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    def _make_req(rid: str, n_blocks: int, hashes: list[BlockHash] | None):
        req = Request(
            request_id=rid,
            prompt_token_ids=[1] * (n_blocks * block_size),
            sampling_params=SamplingParams(),
            pooling_params=None,
            block_hasher=(lambda _r: list(hashes)) if hashes is not None else None,
        )
        if hashes is None:
            req.block_hashes = None  # type: ignore[assignment]
        return req

    def _wrap_sched(kvm, reqs):
        q = FCFSRequestQueue()
        for r in reqs:
            q.add_request(r)
        return SimpleNamespace(
            waiting=q,
            running=[object()],
            max_num_running_reqs=8,
            policy=SchedulingPolicy.FCFS,
            kv_holding_waiting=FCFSRequestQueue(),
            kv_cache_manager=kvm,
            scheduler_reserve_full_isl=True,
            _inflight_prefill_reserved_blocks=lambda: 0,
            _spec_decode_step_blocks=lambda: 0,
        )

    shared_200 = _make_hashes("shared", 200)
    tail_100 = _make_hashes("head_tail", 100)
    small_20 = _make_hashes("small", 20)
    other_200 = _make_hashes("other", 200)

    # Case 1: No prefix hit (200 free blocks, watermark=10 -> avail=190; head needs 300).
    kvm1 = _make_kvm()
    holder1 = _make_req("holder1", 200, other_200)
    assert kvm1.allocate_slots(holder1, 200 * block_size) is not None
    assert kvm1.block_pool.get_num_free_blocks() == 200
    kvm1.take_events()
    r_big1 = _make_req("big", 300, shared_200 + tail_100)
    r_small1 = _make_req("small", 20, small_20)
    sched1 = _wrap_sched(kvm1, [r_big1, r_small1])
    assert apply_age_bounded_kv_backfill(sched1, now_fn=lambda: 100.0) == 1
    assert [r.request_id for r in sched1.waiting] == ["small", "big"]
    assert kvm1.prefix_cache_stats.queries == 0
    assert kvm1.take_events() == []

    # Case 2: 200-block prefix hit with ref_cnt=1 (pinned by active holder):
    # actual allocation needed is 100 <= 190, so head is runnable and NOT reordered.
    kvm2 = _make_kvm()
    holder2 = _make_req("holder2", 200, shared_200)
    assert kvm2.allocate_slots(holder2, 200 * block_size) is not None
    assert kvm2.block_pool.get_num_free_blocks() == 200
    kvm2.take_events()
    r_big2 = _make_req("big", 300, shared_200 + tail_100)
    r_small2 = _make_req("small", 20, small_20)
    sched2 = _wrap_sched(kvm2, [r_big2, r_small2])
    assert apply_age_bounded_kv_backfill(sched2, now_fn=lambda: 100.0) == 0
    assert [r.request_id for r in sched2.waiting] == ["big", "small"]
    assert kvm2.prefix_cache_stats.queries == 0
    assert kvm2.take_events() == []

    # Case 3: 200-block prefix hit with ref_cnt=0 (evictable blocks already counted
    # in the 200 free blocks): SingleTypeKVCacheManager counts 100 new + 200 evictable
    # = 300 > 190, so head is blocked and short request IS promoted.
    kvm3 = _make_kvm()
    seed3 = _make_req("seed3", 200, shared_200)
    assert kvm3.allocate_slots(seed3, 200 * block_size) is not None
    kvm3.free(seed3)
    holder3 = _make_req("holder3", 200, other_200)
    assert kvm3.allocate_slots(holder3, 200 * block_size) is not None
    assert kvm3.block_pool.get_num_free_blocks() == 200
    kvm3.take_events()
    r_big3 = _make_req("big", 300, shared_200 + tail_100)
    r_small3 = _make_req("small", 20, small_20)
    sched3 = _wrap_sched(kvm3, [r_big3, r_small3])
    assert apply_age_bounded_kv_backfill(sched3, now_fn=lambda: 100.0) == 1
    assert [r.request_id for r in sched3.waiting] == ["small", "big"]
    assert kvm3.prefix_cache_stats.queries == 0
    assert kvm3.take_events() == []

    # Case 4: Fail-closed when enable_caching=True but block_hashes unavailable.
    r_big_nohash = _make_req("big", 300, None)  # type: ignore[arg-type]
    r_small4 = _make_req("small", 20, small_20)
    sched4 = _wrap_sched(kvm2, [r_big_nohash, r_small4])
    assert apply_age_bounded_kv_backfill(sched4, now_fn=lambda: 100.0) == 0
    assert [r.request_id for r in sched4.waiting] == ["big", "small"]


@pytest.mark.parametrize("load_kv_async", [False, True])
def test_backfill_mtp_admission_before_connector_lookup(load_kv_async):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    def request(rid, tokens):
        return Request(
            request_id=rid,
            prompt_token_ids=[1] * tokens,
            sampling_params=SamplingParams(),
            pooling_params=None,
        )

    # 12152 tokens plus three lookahead slots still fit in 190 blocks.
    head = request("head", 12152)
    small = request("small", 20 * 64)
    sched = _scheduler([head, small], free_blocks=200)
    kvm = _make_kvm(total_blocks=201, enable_caching=False)
    sched.kv_cache_manager = kvm
    assert kvm.block_pool.get_num_free_blocks() == 200
    sched._spec_decode_step_blocks = lambda: 1
    assert apply_age_bounded_kv_backfill(sched) == 0
    assert list(sched.waiting) == [head, small]
    assert not hasattr(head, "_ilu_bf_hol_since")

    # The scheduler learns the load mode only after the backfill pass.
    slots = kvm.allocate_slots(
        head,
        num_new_tokens=0 if load_kv_async else head.num_tokens,
        num_external_computed_tokens=head.num_tokens if load_kv_async else 0,
        num_lookahead_tokens=3,
        full_sequence_must_fit=True,
        delay_cache_blocks=load_kv_async,
        reserved_blocks=sched._spec_decode_step_blocks() if load_kv_async else 0,
        has_scheduled_reqs=True,
    )
    assert (slots is None) == load_kv_async


def test_backfill_keeps_async_reservations_for_promoted_requests():
    # 200 free - 10 watermark - 10 margin - 2 inflight - 1 spec = 177.
    head = _req("head", 191 * 64)
    large = _req("large", 178 * 64)
    fits = _req("fits", 177 * 64)
    sched = _scheduler([head, large, fits], free_blocks=200)
    sched._inflight_prefill_reserved_blocks = lambda: 2
    sched._spec_decode_step_blocks = lambda: 1
    assert apply_age_bounded_kv_backfill(sched, margin_frac=0) == 1
    assert list(sched.waiting) == [fits, head, large]
