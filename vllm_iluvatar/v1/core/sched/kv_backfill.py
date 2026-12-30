# SPDX-License-Identifier: Apache-2.0
"""Age-bounded KV backfill for waiting-queue admission under full-ISL reservation.

When ``scheduler_reserve_full_isl=True`` (e.g. disaggregated P/D NIXL Pull or
large-context Prefill/Decode queues), a giant prompt (180K-256K tokens) at the
head of ``scheduler.waiting`` can fail ``allocate_slots`` and ``break`` the
waiting admission loop even while 30%-60% of GPU KV cache remains free,
blocking smaller waiting requests behind it and pinning Prefill KV leases.

This helper inspects the head ``WAITING`` request right before waiting
admission; if it cannot fit in currently available KV blocks and has not
exceeded the anti-starvation age or skip budget, up to ``max_promote`` older
fitting ``WAITING`` requests (preserving a safety margin for active decode
growth) are promoted ahead of the blocked head request.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from vllm.logger import init_logger

from vllm_iluvatar import envs as ilu_envs

logger = init_logger(__name__)


def _readonly_prefix_hit(
    kvm: Any,
    req: Any,
) -> tuple[tuple[Any, ...], int] | None:
    """Return ``(hit_blocks, hit_tokens)`` without mutating cache state or stats.

    Returns ``None`` when prefix caching is active for ``req`` but a read-only
    lookup cannot be performed, letting callers fail closed.
    """
    empty_blocks = kvm.empty_kv_cache_blocks.blocks
    if req.num_computed_tokens > 0 or not getattr(kvm, "enable_caching", False):
        return empty_blocks, 0
    lookup_enabled = getattr(kvm, "prefix_cache_lookup_enabled", None)
    if callable(lookup_enabled):
        if not lookup_enabled(req):
            return empty_blocks, 0
    elif getattr(req, "skip_reading_prefix_cache", False):
        return empty_blocks, 0
    if req.num_tokens <= 1:
        return empty_blocks, 0
    block_hashes = getattr(req, "block_hashes", None)
    find_hit = getattr(kvm.coordinator, "find_longest_cache_hit", None)
    if block_hashes is None or not callable(find_hit):
        return None
    hit_blocks, hit_tokens, _ = find_hit(block_hashes, req.num_tokens - 1)
    return hit_blocks, int(hit_tokens)


def _need_blocks(scheduler: Any, req: Any) -> int | None:
    kvm = scheduler.kv_cache_manager
    prefix_hit = _readonly_prefix_hit(kvm, req)
    if prefix_hit is None:
        return None
    new_computed_blocks, num_new_local_computed_tokens = prefix_hit
    local_computed_tokens = req.num_computed_tokens + num_new_local_computed_tokens
    full_num_tokens = min(req.num_tokens, kvm.max_model_len)
    prefill_end = max(req.num_prompt_tokens, req.num_tokens - 1)
    return int(
        kvm.coordinator.get_num_blocks_to_allocate(
            request_id=req.request_id,
            num_tokens=full_num_tokens,
            new_computed_blocks=new_computed_blocks,
            num_encoder_tokens=0,
            total_computed_tokens=local_computed_tokens,
            num_local_computed_tokens=local_computed_tokens,
            num_tokens_main_model=full_num_tokens,
            apply_admission_cap=True,
            prefill_end=prefill_end,
        )
    )


def apply_age_bounded_kv_backfill(
    scheduler: Any,
    *,
    max_wait_s: float | None = None,
    max_skips: int | None = None,
    max_scan: int | None = None,
    max_promote: int | None = None,
    margin_frac: float | None = None,
    require_running: bool = False,
    now_fn=time.monotonic,
) -> int:
    """Promote fitting WAITING requests past an unschedulable HOL giant prompt.

    Returns the number of promoted requests (0 if no reorder was performed).
    """
    if not getattr(scheduler, "scheduler_reserve_full_isl", False):
        return 0

    # Backfill reorders waiting requests and is defined only for FCFS queues.
    policy = getattr(scheduler, "policy", None)
    if policy is not None:
        policy_val = getattr(policy, "value", policy)
        if str(policy_val).lower() != "fcfs":
            return 0

    q = scheduler.waiting
    if not isinstance(q, deque):
        return 0
    if (
        len(q) < 2
        or len(scheduler.running) >= scheduler.max_num_running_reqs
        or (require_running and len(scheduler.running) == 0)
        or getattr(scheduler, "kv_holding_waiting", None)
    ):
        return 0

    from vllm.v1.request import RequestStatus

    first_idx = -1
    for idx, req in enumerate(q):
        if req.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            first_idx = idx
            break
    if first_idx < 0 or first_idx >= len(q) - 1:
        return 0

    head = q[first_idx]
    # Never bypass a PREEMPTED request so preempted work always resumes first.
    if head.status != RequestStatus.WAITING:
        return 0

    kvm = scheduler.kv_cache_manager
    free_blocks = int(kvm.block_pool.get_num_free_blocks())
    watermark = int(kvm.watermark_blocks) if scheduler.running else 0
    # Only the connector lookup during admission can confirm an async load.
    # Preserve FCFS whenever the head fits under synchronous admission rules.
    avail = free_blocks - watermark
    if avail <= 0:
        return 0

    head_need = _need_blocks(scheduler, head)
    if head_need is None:
        return 0
    if head_need <= avail:
        if hasattr(head, "_ilu_bf_hol_since"):
            delattr(head, "_ilu_bf_hol_since")
        return 0

    eff_max_wait_s = (
        float(ilu_envs.VLLM_ILU_KV_BACKFILL_MAX_WAIT_S)
        if max_wait_s is None
        else float(max_wait_s)
    )
    eff_max_skips = (
        int(ilu_envs.VLLM_ILU_KV_BACKFILL_MAX_SKIPS)
        if max_skips is None
        else int(max_skips)
    )
    eff_max_scan = (
        int(ilu_envs.VLLM_ILU_KV_BACKFILL_MAX_SCAN)
        if max_scan is None
        else int(max_scan)
    )
    eff_max_promote = (
        int(ilu_envs.VLLM_ILU_KV_BACKFILL_MAX_PROMOTE)
        if max_promote is None
        else int(max_promote)
    )
    eff_margin_frac = (
        float(ilu_envs.VLLM_ILU_KV_BACKFILL_MARGIN_FRAC)
        if margin_frac is None
        else float(margin_frac)
    )

    now = float(now_fn())
    hol_since = getattr(head, "_ilu_bf_hol_since", None)
    if hol_since is None:
        head._ilu_bf_hol_since = now
        head._ilu_bf_hol_skips = 0
        hol_since = now

    skips = int(getattr(head, "_ilu_bf_hol_skips", 0))
    if (now - hol_since) >= eff_max_wait_s or skips >= eff_max_skips:
        return 0

    margin = max(watermark, int(kvm.block_pool.num_gpu_blocks * eff_margin_frac))
    # A promoted request may load asynchronously. Keep its reservations intact.
    reserved = int(scheduler._inflight_prefill_reserved_blocks()) + int(
        scheduler._spec_decode_step_blocks()
    )
    budget = avail - reserved - margin
    if budget <= 0:
        return 0

    slots_left = min(
        eff_max_promote,
        scheduler.max_num_running_reqs - len(scheduler.running),
        eff_max_skips - skips,
    )
    if slots_left <= 0:
        return 0

    items = list(q)
    scan_end = min(len(items), first_idx + 1 + eff_max_scan)
    promote_indices: list[int] = []
    for idx in range(first_idx + 1, scan_end):
        cand = items[idx]
        if cand.status != RequestStatus.WAITING:
            continue
        need = _need_blocks(scheduler, cand)
        if need is not None and 0 <= need <= budget:
            promote_indices.append(idx)
            budget -= need
            if len(promote_indices) >= slots_left or budget <= 0:
                break

    if not promote_indices:
        return 0

    pset = set(promote_indices)
    promoted = [items[i] for i in promote_indices]
    new_items = (
        items[:first_idx]
        + promoted
        + [items[i] for i in range(first_idx, len(items)) if i not in pset]
    )
    q.clear()
    q.extend(new_items)
    head._ilu_bf_hol_skips = skips + len(promoted)
    total = int(getattr(scheduler, "_ilu_bf_promoted_total", 0)) + len(promoted)
    scheduler._ilu_bf_promoted_total = total
    if total in (1, 10, 50, 200, 1000):
        logger.info(
            "ILU KV backfill promoted total=%d head_toks=%d cand_toks=%s free_blk=%d avail_blk=%d",
            total,
            head.num_tokens,
            [c.num_tokens for c in promoted],
            free_blocks,
            avail,
        )
    return len(promoted)


def safe_kv_backfill(scheduler: Any) -> None:
    """Exception-safe entrypoint invoked from Scheduler.schedule transform."""
    try:
        apply_age_bounded_kv_backfill(scheduler)
    except Exception as exc:  # pragma: no cover - defensive guard
        if not getattr(scheduler, "_ilu_bf_err_logged", False):
            scheduler._ilu_bf_err_logged = True
            logger.warning("ILU KV backfill skipped due to error: %r", exc)
