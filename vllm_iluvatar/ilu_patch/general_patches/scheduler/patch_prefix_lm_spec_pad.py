# SPDX-License-Identifier: Apache-2.0
"""Do not pad non-causal PrefixLM prompts with placeholder ``-1`` spec tokens.

Corresponds to: vllm/v1/core/sched/scheduler.py
Target        : Scheduler.schedule
Baseline      : v0.31.0 (db9527a468)
Why           : Upstream ``Scheduler.schedule`` pads a newly admitted 1-token
                request with ``[-1] * num_spec_tokens`` when another request is
                decoding under speculative decoding, assuming causal attention
                hides the trailing placeholders from position 0. PrefixLM layers
                (``non_causal=True``, e.g. HRM-Text) run prompts bidirectionally
                (``causal=False``), so position 0 would attend to the ``-1``
                placeholders and corrupt the prompt output.
How           : Export a ``SCHEDULE_TRANSFORM`` composed by
                ``general_patches/scheduler/patch_schedule.py`` that appends
                ``_ilu_allow_spec_pad_prompt(self, request, num_computed_tokens)``
                to the ``pad_spec_decode`` admission guard.
Scope         : Requests in prefill (``num_computed_tokens < num_prompt_tokens``)
                on models whose ``kv_cache_config`` contains any
                ``non_causal=True`` layer spec (including inside
                ``UniformTypeKVCacheSpecs``). Causal models and decode-phase
                requests are unaffected.
Remove        : Retire once upstream ``Scheduler.schedule`` skips ``-1`` spec
                placeholder padding for non-causal KV cache specs.
"""

from . import ScheduleTransform, SourceEdit

_HELPER_NAME = "_ilu_allow_spec_pad_prompt"

_SPEC_PAD_OLD = """\
                if (
                    (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                    and self.num_sampled_tokens_per_step > 0
                    and num_new_tokens == 1
                    and not prefill_scheduled
                    and (scheduled_running_reqs or num_computed_tokens > 0)
                ):
"""
# [ILU override] Scheduler.schedule — delta: skip -1 spec placeholder padding
# on non-causal PrefixLM prompts (num_computed_tokens < num_prompt_tokens).
_SPEC_PAD_NEW = f"""\
                if (
                    (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                    and self.num_sampled_tokens_per_step > 0
                    and num_new_tokens == 1
                    and not prefill_scheduled
                    and (scheduled_running_reqs or num_computed_tokens > 0)
                    and {_HELPER_NAME}(self, request, num_computed_tokens)
                ):
"""


def _ilu_allow_spec_pad_prompt(scheduler, request, num_computed_tokens: int) -> bool:
    """Reject placeholder ``-1`` spec padding on non-causal PrefixLM prefills.

    PrefixLM layers run prompts (``num_computed_tokens < num_prompt_tokens``)
    with ``causal=False``, so appending ``-1`` placeholder draft tokens to a
    1-token prompt lets the real token attend to the placeholders and corrupts
    its attention output.
    """
    if num_computed_tokens >= request.num_prompt_tokens:
        return True
    has_non_causal = getattr(scheduler, "_ilu_has_non_causal_kv", None)
    if has_non_causal is None:
        from vllm.v1.kv_cache_interface import iter_layer_specs

        kv_cfg = getattr(scheduler, "kv_cache_config", None)
        groups = getattr(kv_cfg, "kv_cache_groups", ()) if kv_cfg is not None else ()
        has_non_causal = any(
            getattr(spec, "non_causal", False)
            for group in groups
            for spec in iter_layer_specs(group.kv_cache_spec)
        )
        scheduler._ilu_has_non_causal_kv = has_non_causal
    return not has_non_causal


def _plan(source: str) -> tuple[SourceEdit, ...]:
    if _SPEC_PAD_NEW in source:
        _validate(source)
        return ()
    return (SourceEdit.replace_once(source, _SPEC_PAD_OLD, _SPEC_PAD_NEW),)


def _validate(source: str) -> None:
    if source.count(_SPEC_PAD_NEW) != 1 or _SPEC_PAD_OLD in source:
        raise RuntimeError(
            "Expected exactly one Scheduler.schedule PrefixLM spec-pad guard"
        )


SCHEDULE_TRANSFORM = ScheduleTransform(
    plan=_plan,
    validate=_validate,
    helper_name=_HELPER_NAME,
    helper=_ilu_allow_spec_pad_prompt,
)
