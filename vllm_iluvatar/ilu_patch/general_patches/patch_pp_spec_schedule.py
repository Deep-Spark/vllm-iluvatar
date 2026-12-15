# SPDX-License-Identifier: Apache-2.0
"""Keep PP+spec schedule rows wide enough for ``drafts + bonus`` logits.

Corresponds to: vllm/v1/core/sched/scheduler.py
Target   : Scheduler.schedule, Scheduler.update_draft_token_ids, Scheduler._free_request
Baseline : v0.31.0
Why      : two PP+spec shapes break
           ``assert (num_scheduled_tokens_np >= num_logits).all()`` in
           ``prepare_inputs`` (num_logits = drafts + bonus):

           1. PP batch-queue advances ``num_computed_tokens`` before the
              sampled token is appended, so ``num_new_tokens`` can go
              negative. Community only skips ``== 0``.
           2. Healthy decode keeps ``computed == tokens - 1`` so algebra
              schedules ``drafts + 1``. When ``computed == tokens`` and
              drafts attach, algebra schedules exactly ``len(drafts)`` —
              too short for the bonus row.

              Widening ``num_new`` (bonus bump) is wrong: with
              ``computed == tokens`` it writes ``last_sampled`` into a
              new sequence position and duplicates text. Trimming drafts
              traps ``computed == tokens`` forever. Rolling ``computed``
              back by 1 restores the natural ``tokens - 1`` shape.

How      : rebind ``schedule`` with idle checks widened to ``<= 0``; in
           ``update_draft_token_ids``, roll ``computed`` back one when
           equal to ``tokens``, and drop drafts when PP is still ahead
           (``computed > tokens``).
           Apply connector-validated even alignment for complete V4.1 remote
           prefix hits in the same rewrite. Other hits retain block alignment.
           Compose PP chunk sharing before the same exec. Install its request
           cleanup only when VLLM_PP_LAYER_PARTITION is set.
Scope    : PP speculative decode, connector-backed SWA replay and PP prefill.
Remove   : when community schedule skips ``num_new_tokens <= 0`` and always
           keeps ``computed == tokens - 1`` when drafts are attached. Retire the
           budget hook when upstream supports producer chunk sharing.
"""

from __future__ import annotations

import inspect
import textwrap
from collections.abc import Callable
from functools import wraps
from typing import Any

from vllm_iluvatar.ilu_patch import general_patch as p

_IDLE_CHECK = "if num_new_tokens == 0:"
_IDLE_CHECK_FIXED = "if num_new_tokens <= 0:"
_WATERMARK_ARG = "has_scheduled_reqs=bool(self.running),"
_WAITING_RESERVATION = textwrap.indent(
    """\
reserved_blocks = 0
if load_kv_async:
    # An async load holds its blocks for the whole transfer with
    # no forward progress and isn't preemptible here. Admit it
    # only if it fits in (free - other in-flight reservations)
    # plus its own spec decode step blocks, to avoid deadlock and
    # predictable preemptions.
    reserved_blocks = (
        self._inflight_prefill_reserved_blocks()
        + self._spec_decode_step_blocks()
    )
""",
    " " * 12,
)
_PUSH_WAITING_RESERVATION = textwrap.indent(
    """\
reserved_blocks, has_watermark_peer = _ilu_waiting_kv_budget(
    self, request, load_kv_async
)
""",
    " " * 12,
)
_READY_GATE_OLD = """\
    defer_prefills = (
        throttle_prefills and not self.prefill_capacity_bound
    ) and any(not r.is_prefill_chunk for r in self.running)
"""
_READY_GATE_NEW = """\
    defer_prefills = getattr(self, "_ilu_ready_replay_throttle", False) or (
        (throttle_prefills and not self.prefill_capacity_bound)
        and any(not r.is_prefill_chunk for r in self.running)
    )
"""


def _patch_ready_replay_throttle_source(source: str) -> str:
    """Apply the EngineCore readiness decision to the live scheduler body.

    A completed remote-KV replay must obey the common DP admission gate even
    when the previous scheduling pass left transport requests in ``waiting``.
    That queue sets ``prefill_capacity_bound`` and would otherwise bypass the
    gate. With the readiness flag false, preserve the community expression.
    """
    if _READY_GATE_NEW in source:
        if source.count(_READY_GATE_NEW) != 1 or _READY_GATE_OLD in source:
            raise RuntimeError("Ambiguous Scheduler.schedule ready-replay gate")
        return source
    if _READY_GATE_OLD in source:
        if source.count(_READY_GATE_OLD) != 1:
            raise RuntimeError("Ambiguous Scheduler.schedule ready-replay gate")
        return source.replace(_READY_GATE_OLD, _READY_GATE_NEW, 1)
    if "defer_prefills" in source:
        raise RuntimeError(
            "Scheduler.schedule prefill throttle changed; re-sync the "
            "authoritative ready-replay source patch"
        )
    return source


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="PP+spec schedule bonus-slot and negative-budget guards",
    )


# Dedented ``Scheduler.schedule`` body (``textwrap.dedent`` drops the class indent).
_REPLAY_OLD_BLOCK = """\
                    if self.prefix_replay_tokens:
                        # SWA bounded replay recomputes the hit's last
                        # window, from the block holding its first
                        # token; the sliding-window groups retire
                        # whole blocks below the window of the hit's
                        # next token. Hits end on a block boundary, or
                        # a hit ending one token short of one would
                        # retire the block the replay starts in.
                        ext_tokens -= ext_tokens % self.block_size
                        load_kv_async = load_kv_async and ext_tokens > 0
"""

_REPLAY_HELPER = "_ilu_align_prefix_replay_ext_tokens"
_REPLAY_NEW_CALL = f"""\
                    ext_tokens, load_kv_async = {_REPLAY_HELPER}(
                        self,
                        request,
                        ext_tokens,
                        load_kv_async,
                        block_aligned_local,
                    )
"""


def align_prefix_replay_ext_tokens(
    scheduler: Any,
    request: Any,
    ext_tokens: int,
    load_kv_async: bool,
    block_aligned_local: int,
) -> tuple[int, bool]:
    """Round a remote prefix hit for SWA bounded replay.

    Whole blocks remain the default. Even alignment is used only when the
    connector advertises it and the hit is a complete remote prompt.
    """
    if not scheduler.prefix_replay_tokens:
        return ext_tokens, load_kv_async

    alignment = scheduler.block_size
    connector = scheduler.connector
    remote_alignment = getattr(connector, "prefix_replay_alignment", None)
    params = request.kv_transfer_params or {}
    if (
        load_kv_async
        and remote_alignment == 2
        and scheduler.prefix_replay_tokens == 128
        and block_aligned_local % 2 == 0
        and params.get("do_remote_prefill")
        and (params.get("transfer_id") or params.get("remote_request_id"))
        and block_aligned_local + ext_tokens == request.num_prompt_tokens
    ):
        alignment = remote_alignment
    ext_tokens -= ext_tokens % alignment
    return ext_tokens, load_kv_async and ext_tokens > 0


def _patch_prefix_replay_source(source: str) -> str:
    """Replace block-only prefix replay rounding in dedented schedule source."""
    if _REPLAY_HELPER in source:
        return source
    if _REPLAY_OLD_BLOCK in source:
        return source.replace(_REPLAY_OLD_BLOCK, _REPLAY_NEW_CALL, 1)
    if "if self.prefix_replay_tokens:" in source:
        raise RuntimeError(
            "Scheduler.schedule prefix-replay block no longer matches "
            "patch_pp_spec_schedule.py; re-sync the patch"
        )
    return source


def _check_prefix_replay_source(source: str) -> None:
    if source.count(_REPLAY_HELPER + "(") != 1 or _REPLAY_OLD_BLOCK in source:
        raise RuntimeError(
            "Scheduler.schedule requires exactly one prefix replay alignment call"
        )


def _patched_schedule_source(source: str) -> str:
    """Patch the live schedule's idle, remote-prefix and ready-replay gates."""
    source = _patch_prefix_replay_source(source)
    source = _patch_ready_replay_throttle_source(source)
    if "has_scheduled_reqs=" in source:
        if source.count(_WATERMARK_ARG) != 1 or source.count(_WAITING_RESERVATION) != 1:
            raise RuntimeError("Scheduler.schedule changed its waiting KV admission")
        source = source.replace(_WAITING_RESERVATION, _PUSH_WAITING_RESERVATION, 1)
        source = source.replace(
            _WATERMARK_ARG, "has_scheduled_reqs=has_watermark_peer,", 1
        )
    if _IDLE_CHECK not in source:
        raise RuntimeError(
            "Scheduler.schedule no longer contains "
            f"{_IDLE_CHECK!r}; re-sync patch_pp_spec_schedule.py"
        )
    return source.replace(_IDLE_CHECK, _IDLE_CHECK_FIXED)


def _uses_push_watermark(connector: Any) -> bool:
    return bool(getattr(connector, "watermark_inflight_loads", False)) or any(
        _uses_push_watermark(child)
        for child in getattr(connector, "sub_connectors", ())
    )


def _waiting_kv_budget(
    scheduler: Any, request: Any, load_kv_async: bool
) -> tuple[int, bool]:
    cache = scheduler.kv_cache_manager
    own_async_blocks = scheduler._spec_decode_step_blocks() if load_kv_async else 0
    if not cache.watermark_blocks or not _uses_push_watermark(scheduler.connector):
        reserved = scheduler._inflight_prefill_reserved_blocks() if load_kv_async else 0
        return reserved + own_async_blocks, bool(scheduler.running)

    # Failed receives can remain in _inflight_prefills after the scheduler
    # frees their blocks. A replay can also rewind computed tokens to zero
    # while retaining KV. Look at the pool when deciding who still owns KV.
    holding = {
        admitted
        for admitted in scheduler._inflight_prefills
        if any(
            not block.is_null
            for group in cache.get_blocks(admitted.request_id).blocks
            for block in reversed(group)
        )
    }
    resuming = request in holding and not load_kv_async
    holding.discard(request)
    reserved = sum(scheduler._request_remaining_blocks(peer) for peer in holding)
    # A request resuming from an existing allocation keeps the other
    # reservations and still has to fit in the free blocks.
    has_watermark_peer = not resuming and (bool(scheduler.running) or bool(holding))
    return reserved + own_async_blocks, has_watermark_peer


def _align_computed_for_drafts(scheduler: Any, draft_token_ids: Any) -> None:
    """Restore drafts+bonus schedule shape; drop drafts if PP is still ahead.

    When ``computed == tokens`` and nothing is in flight, roll ``computed``
    back one so the next schedule is ``num_sched = drafts + 1``.

    When ``computed == tokens`` but ``num_in_flight_tokens > 0``, a sample
    for that position is still in the PP queue. Rewinding would schedule
    another verify from the same token and emit it twice. Drop the drafts
    instead of rewinding.

    When ``computed > tokens``, PP is still ahead — drop drafts.
    """
    for req_id in draft_token_ids.req_ids:
        request = scheduler.requests.get(req_id)
        if request is None or request.is_finished() or not request.spec_token_ids:
            continue
        pending = request.num_tokens + request.num_output_placeholders
        in_flight = int(getattr(request, "num_in_flight_tokens", 0) or 0)
        if request.num_computed_tokens > pending or (
            request.num_computed_tokens == pending and in_flight > 0
        ):
            request.spec_token_ids = []
        elif request.num_computed_tokens == pending:
            request.num_computed_tokens -= 1


def _wrap_update_draft_token_ids(original: Callable[..., None]) -> Callable[..., None]:
    @wraps(original)
    def update_draft_token_ids(self, draft_token_ids) -> None:
        original(self, draft_token_ids)
        _align_computed_for_drafts(self, draft_token_ids)

    return update_draft_token_ids


def _patch_update_draft_token_ids(Scheduler: Any) -> None:
    if getattr(Scheduler.update_draft_token_ids, "_ilu_pp_spec_draft_patched", False):
        return
    wrapped = _wrap_update_draft_token_ids(Scheduler.update_draft_token_ids)
    wrapped._ilu_pp_spec_draft_patched = True  # type: ignore[attr-defined]
    Scheduler.update_draft_token_ids = wrapped  # type: ignore[method-assign]


def _patch_prefill_budget_source(source: str) -> str:
    replacements = (
        (
            "    # First, schedule the RUNNING requests.\n",
            (
                "    supply_plan = _ilu_prefill_supply.plan(self, token_budget)\n\n"
                "    # First, schedule the RUNNING requests.\n"
            ),
        ),
        (
            "        # Make sure the input position does not exceed the max model len.\n",
            (
                "        if supply_plan is not None:\n"
                "            num_new_tokens = supply_plan.limit(request.request_id, num_new_tokens)\n\n"
                "        # Make sure the input position does not exceed the max model len.\n"
            ),
        ),
        (
            "        num_scheduled_tokens[request_id] = num_new_tokens\n",
            (
                "        num_scheduled_tokens[request_id] = num_new_tokens\n"
                "        if supply_plan is not None:\n"
                "            supply_plan.consume(request_id, num_new_tokens)\n"
            ),
        ),
    )
    for old, new in replacements:
        if source.count("\n" + old) != 1:
            raise RuntimeError(
                f"Scheduler.schedule changed; re-sync prefill budget hook: {old!r}"
            )
        source = source.replace("\n" + old, "\n" + new, 1)
    return source


def _apply() -> None:
    from vllm import envs
    from vllm.v1.core.sched import scheduler as sched_mod
    from vllm.v1.core.sched.scheduler import Scheduler

    sched_mod._ilu_align_prefix_replay_ext_tokens = align_prefix_replay_ext_tokens
    sched_mod._ilu_waiting_kv_budget = _waiting_kv_budget

    if getattr(Scheduler.schedule, "_ilu_pp_spec_schedule_patched", False):
        _check_prefix_replay_source(
            getattr(Scheduler.schedule, "_ilu_pp_spec_schedule_source", "")
        )
        _patch_update_draft_token_ids(Scheduler)
        return

    # Read the community body while it still has a source file. An exec'd
    # replacement is not inspect-able, so never getsource the patched method.
    source = textwrap.dedent(inspect.getsource(Scheduler.schedule))
    patched = _patched_schedule_source(source)
    share_prefill = bool(envs.VLLM_PP_LAYER_PARTITION)
    if share_prefill:
        patched = _patch_prefill_budget_source(patched)
    _check_prefix_replay_source(patched)
    if _READY_GATE_NEW not in patched:
        raise RuntimeError(
            "Scheduler.schedule prefill throttle changed; re-sync the "
            "authoritative ready-replay source patch"
        )
    namespace: dict[str, object] = {}
    exec(patched, sched_mod.__dict__, namespace)  # noqa: S102
    schedule = namespace["schedule"]
    schedule._ilu_pp_spec_schedule_patched = True  # type: ignore[attr-defined]
    schedule._ilu_pp_spec_schedule_source = patched  # type: ignore[attr-defined]
    if share_prefill:
        from vllm_iluvatar.v1.core.sched import prefill_supply

        sched_mod._ilu_prefill_supply = prefill_supply
        free_request = Scheduler._free_request

        @wraps(free_request)
        def finish(self, request, *args, **kwargs):
            if request.is_finished():
                prefill_supply.finish(self, request)
            return free_request(self, request, *args, **kwargs)

        Scheduler._free_request = finish

    Scheduler.schedule = schedule  # type: ignore[method-assign]
    _patch_update_draft_token_ids(Scheduler)
