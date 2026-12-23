# SPDX-License-Identifier: Apache-2.0
"""Do not report a P/D KV transfer as a prefix-cache hit.

Corresponds to: vllm/v1/engine/output_processor.py
Target   : OutputProcessor.add_request (and lazily per-instance
           _update_stats_from_output, _update_stats_from_finished)
Baseline : v0.31.0
Why      : In both pull and push (IluNixlPushConnector) P/D Decode paths,
           Decode counts KV blocks transferred from Prefill as external cached
           tokens (PrefillStats.set sums local + external into
           num_cached_tokens). A cold end-to-end request then reports
           cached_tokens close to prompt_tokens, and vllm:prompt_tokens_cached
           rises by the same amount. Those tokens were computed on Prefill.
How      : record whether a new request explicitly asks for remote prefill,
           then lazily install per-instance _update_stats_from_output and
           _update_stats_from_finished hooks on that OutputProcessor (leaving
           non-PD pure Decode with zero extra batch loop and zero stats-hook
           overhead). On prefill output, save the original
           local + external non-computed count before rewriting
           stats.num_cached_tokens to num_local_cached_tokens so API usage and
           vllm:prompt_tokens_cached reflect local prefix hits only. On request
           finish, temporarily restore the saved non-computed count around
           _update_stats_from_finished so
           vllm:request_prefill_kv_computed_tokens matches
           prefill_stats.num_computed_tokens. CPU/Mooncake offload hits on
           ordinary or producer requests keep their original accounting, and
           upstream remote_prefill_cached_tokens override remains intact for
           API usage. External, computed, and cache-creation fields stay as
           recorded.
Scope    : requests carrying kv_transfer_params.do_remote_prefill.
Remove   : when serving stops folding KV transfer into cached_tokens.
"""

from __future__ import annotations

from functools import wraps

from vllm_iluvatar.ilu_patch import general_patch as p


def _exclude_remote_prefill_transfer(req_state, stats) -> None:
    external = getattr(stats, "num_external_cached_tokens", 0) or 0
    if external <= 0:
        req_state._ilu_prefill_non_computed_tokens = None
        return
    req_state._ilu_prefill_non_computed_tokens = stats.num_cached_tokens
    local = getattr(stats, "num_local_cached_tokens", 0) or 0
    stats.num_cached_tokens = local


def _install_pd_hooks(processor) -> None:
    if getattr(processor, "_ilu_pd_transfer_hooks", False):
        return

    orig_update_output = processor._update_stats_from_output
    orig_update_finished = processor._update_stats_from_finished

    @wraps(orig_update_output)
    def update_stats_from_output(
        req_state,
        engine_core_output,
        engine_core_timestamp,
        iteration_stats,
    ):
        if (
            req_state.is_prefilling
            and (stats := engine_core_output.prefill_stats) is not None
            and getattr(req_state, "_ilu_remote_prefill", False)
        ):
            _exclude_remote_prefill_transfer(req_state, stats)
        return orig_update_output(
            req_state,
            engine_core_output,
            engine_core_timestamp,
            iteration_stats,
        )

    @wraps(orig_update_finished)
    def update_stats_from_finished(req_state, finish_reason, iteration_stats):
        non_computed = getattr(req_state, "_ilu_prefill_non_computed_tokens", None)
        if iteration_stats is None or non_computed is None:
            return orig_update_finished(req_state, finish_reason, iteration_stats)
        saved_cached = req_state.num_cached_tokens
        req_state.num_cached_tokens = non_computed
        try:
            return orig_update_finished(req_state, finish_reason, iteration_stats)
        finally:
            req_state.num_cached_tokens = saved_cached

    processor._update_stats_from_output = update_stats_from_output
    processor._update_stats_from_finished = update_stats_from_finished
    processor._ilu_pd_transfer_hooks = True


def _apply() -> None:
    from vllm.v1.engine.output_processor import OutputProcessor

    if getattr(OutputProcessor.add_request, "_ilu_pd_transfer_usage", False):
        return

    original_add = OutputProcessor.add_request

    @wraps(original_add)
    def add_request(self, request, *args, **kwargs):
        is_new = request.request_id not in self.request_states
        original_add(self, request, *args, **kwargs)
        # Streaming updates may omit the original transfer parameters.
        if not is_new:
            return
        state = self.request_states.get(request.request_id)
        if state is not None:
            extra = getattr(request.sampling_params, "extra_args", None)
            transfer = (
                extra.get("kv_transfer_params") if isinstance(extra, dict) else None
            )
            is_remote_prefill = bool(
                isinstance(transfer, dict) and transfer.get("do_remote_prefill")
            )
            state._ilu_remote_prefill = is_remote_prefill
            if is_remote_prefill:
                _install_pd_hooks(self)

    add_request._ilu_pd_transfer_usage = True
    OutputProcessor.add_request = add_request


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="KV transfer is not a prefix-cache hit",
    )
