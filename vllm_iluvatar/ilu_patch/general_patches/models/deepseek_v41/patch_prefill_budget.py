# SPDX-License-Identifier: Apache-2.0
"""Compose DeepSeek V4.1 PP producer prefill budgeting into Scheduler.schedule."""

from functools import wraps

from vllm import envs

from vllm_iluvatar.models.deepseek_v41 import prefill_supply

from ...scheduler import ScheduleTransform, SourceEdit


def configure_prefill_budget(scheduler) -> None:
    """Track completed prefixes only on eligible producer instances."""
    if not prefill_supply.enabled(scheduler):
        return
    free_request = scheduler._free_request
    if getattr(free_request, "_ilu_prefill_budget", False):
        return

    @wraps(free_request)
    def finish(request, *args, **kwargs):
        if request.is_finished():
            prefill_supply.finish(scheduler, request)
        return free_request(request, *args, **kwargs)

    finish._ilu_prefill_budget = True
    scheduler._free_request = finish


def _plan(source: str) -> tuple[SourceEdit, ...]:
    def insert(anchor: str, text: str, *, after: bool = False) -> SourceEdit:
        # Match a whole line including its indentation, but claim only the insertion.
        if source.count("\n" + anchor) != 1:
            raise RuntimeError(
                f"Scheduler.schedule changed; re-sync prefill budget hook: {anchor!r}"
            )
        pos = source.index("\n" + anchor) + 1
        if after:
            pos += len(anchor)
        return SourceEdit(pos, pos, text)

    return (
        insert(
            "    # First, schedule the RUNNING requests.\n",
            "    supply_plan = _ilu_prefill_plan(self, token_budget)\n\n",
        ),
        insert(
            "        # Make sure the input position does not exceed the max model len.\n",
            "        if supply_plan is not None:\n"
            "            num_new_tokens = supply_plan.limit(request.request_id, num_new_tokens)\n\n",
        ),
        insert(
            "        num_scheduled_tokens[request_id] = num_new_tokens\n",
            "        if supply_plan is not None:\n"
            "            supply_plan.consume(request_id, num_new_tokens)\n",
            after=True,
        ),
    )


def _check_prefill_budget_source(source: str) -> None:
    for call in ("_ilu_prefill_plan(", "supply_plan.limit(", "supply_plan.consume("):
        if source.count(call) != 1:
            raise RuntimeError(f"Expected exactly one prefill budget hook: {call}")


SCHEDULE_TRANSFORM = ScheduleTransform(
    plan=_plan,
    validate=_check_prefill_budget_source,
    helper_name="_ilu_prefill_plan",
    helper=prefill_supply.plan,
    enabled=lambda: bool(envs.VLLM_PP_LAYER_PARTITION),
)
