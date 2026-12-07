# SPDX-License-Identifier: Apache-2.0
"""Share a PP producer's chunk budget between long and short prefills.

Long running prefills retain at least half of the step budget. At most one
waiting short request is promoted per step; normal KV admission still applies.
Only FCFS pure KV producers with an explicit PP partition use this policy.

Select short work using actual resident cache coverage / confirmed remote completion,
not the seen-prefix hint (the hint only bounds expensive cache probes).
"""

import collections

from vllm import envs


class SupplyState:
    def __init__(self, block_size):
        self.hash_block_size = block_size
        self.seen = collections.OrderedDict()

    def key(self, request, budget, replay):
        # Only a prefix covering the required boundary can make this request
        # short. A common 32K prefix alone says nothing about a 100K prompt.
        need = max(1, request.num_tokens + replay - budget)
        index = (need + self.hash_block_size - 1) // self.hash_block_size - 1
        h = request.block_hashes
        return h[index] if len(h) > index else None

    def finish(self, request):
        # Hint only: residency is still checked through the original manager.
        for key in request.block_hashes:
            self.seen[key] = None
            self.seen.move_to_end(key)
        while len(self.seen) > 262144:
            self.seen.popitem(last=False)


class BudgetPlan:
    def __init__(self, budget, short_ids, short_work):
        self.short_ids = set(short_ids)
        # The oldest long-running prefill retains >= half of the step budget.
        self.short_budget = min(budget // 2, short_work)
        self.long_budget = budget - self.short_budget
        self.short_used = self.long_used = 0

    def limit(self, rid, tokens):
        available = (
            self.short_budget - self.short_used
            if rid in self.short_ids
            else self.long_budget - self.long_used
        )
        return min(tokens, max(0, available))

    def consume(self, rid, tokens):
        if rid in self.short_ids:
            self.short_used += tokens
        else:
            self.long_used += tokens


def state(scheduler):
    if not hasattr(scheduler, "_p_supply_state"):
        scheduler._p_supply_state = SupplyState(scheduler.hash_block_size)
    return scheduler._p_supply_state


def remaining(request):
    return max(
        0,
        request.num_tokens_with_spec
        + request.num_output_placeholders
        - request.num_computed_tokens,
    )


def enabled(scheduler):
    config = scheduler.vllm_config.kv_transfer_config
    return bool(
        envs.VLLM_PP_LAYER_PARTITION
        and config is not None
        and config.is_kv_producer
        and not config.is_kv_consumer
    )


def plan(scheduler, budget):
    """Called after new_step_starts, before either allocation loop."""
    if (
        not enabled(scheduler)
        or budget <= 0
        or scheduler.policy.name != "FCFS"
        or scheduler._pause_state.name != "UNPAUSED"
        or scheduler.lora_config is not None
    ):
        return None
    # A half-step cap smaller than a Mamba page can align every running
    # request to zero tokens. Neither side then consumes its reserved budget,
    # so sharing repeats the same empty schedule forever. Retain normal FCFS
    # when the full step fits one aligned page but not two. If even the full
    # step is smaller than a page, the scheduler permits sub-page progress.
    if getattr(scheduler, "need_mamba_block_aligned_split", False):
        block_size = scheduler.cache_config.block_size
        if block_size <= budget < 2 * block_size:
            return None
    st = state(scheduler)
    short = {
        r.request_id: remaining(r)
        for r in scheduler.running
        if 0 < remaining(r) <= budget
    }
    long_exists = any(remaining(r) > budget for r in scheduler.running)
    if not long_exists:
        return None

    candidates = []
    probes = 0
    queues = (
        (scheduler.skipped_waiting, scheduler.waiting)
        if hasattr(scheduler, "skipped_waiting")
        else (scheduler.waiting, getattr(scheduler, "kv_holding_waiting", ()))
    )
    for queue in queues:
        for n, request in enumerate(list(queue)):
            if n >= 64:
                break
            status = request.status.name
            if (
                status == "WAITING_FOR_REMOTE_KVS"
                and request.request_id in scheduler.finished_recving_kv_req_ids
            ):
                # Retain the original completion fence and cache bookkeeping.
                # The v0.31 scheduler renamed this hook.
                promote = getattr(scheduler, "_handle_blocked_waiting_request", None)
                if promote is None:
                    promote = scheduler._try_promote_blocked_waiting_request
                promote(request)
                status = request.status.name
            if status != "WAITING" or request.has_encoder_inputs:
                continue
            if request.num_computed_tokens:
                count = remaining(request)
            elif request.num_tokens <= budget:
                count = request.num_tokens
            elif (
                probes < 4
                and st.key(request, budget, scheduler.prefix_replay_tokens) in st.seen
            ):
                # Read-only coverage probe. Do not retain block views, mutate
                # num_computed_tokens, or emit cached-block KV events when
                # enable_kv_cache_events is active.
                mgr = scheduler.kv_cache_manager
                lookup_ok = getattr(mgr, "prefix_cache_lookup_enabled", None)
                if callable(lookup_ok) and not lookup_ok(request):
                    continue
                probes += 1
                coordinator = getattr(mgr, "coordinator", None)
                if mgr.enable_kv_cache_events and coordinator is not None:
                    _, cached, _ = coordinator.find_longest_cache_hit(
                        request.block_hashes, request.num_tokens - 1
                    )
                else:
                    _, cached, _ = mgr.get_computed_blocks(request)
                count = request.num_tokens - max(
                    0, cached - scheduler.prefix_replay_tokens
                )
            else:
                continue
            if 0 < count <= budget:
                candidates.append((count, n, queue, request))
    # One bounded promotion per step. Retain original order of all other requests.
    if candidates:
        count, _, queue, request = min(candidates, key=lambda x: (x[0], x[1]))
        if queue.peek_request() is not request:
            queue.remove_request(request)
            queue.prepend_request(request)
        short[request.request_id] = count
    if not short:
        return None
    return BudgetPlan(budget, short, sum(short.values()))


def finish(scheduler, request):
    if (
        enabled(scheduler)
        and request.num_computed_tokens >= request.num_prompt_tokens
        and request.status.name in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED")
    ):
        state(scheduler).finish(request)
