# SPDX-License-Identifier: Apache-2.0
"""Fence opt-in Prefill Mooncake Store recompute.

Target   : vllm.v1.core.sched.scheduler.Scheduler.update_from_output
           vllm.v1.core.sched.scheduler.Scheduler._handle_failed_recving
           vllm.v1.core.sched.scheduler.Scheduler._update_from_kv_xfer_finished
Baseline : v0.31.0 (341bf7d4)
Why      : A failed async Store load can be recomputed without repeating
           the same external lookup once all readers are finished and the
           NIXL push sibling can still send safely.
Scope    : Under kv_load_failure_policy="recompute", apply Store-specific
           checks to standalone Store and Prefill Store + NIXL push. Unsafe
           producer state (including Host Staging) finishes with an error.
           Other connectors and the default fail keep upstream semantics.
"""

from __future__ import annotations

import contextlib
from functools import wraps
from types import SimpleNamespace

from vllm_iluvatar.ilu_patch import general_patch as p

_UNSET = object()


def register() -> None:
    p.register_once(
        __name__,
        _apply,
        detail="Scoped Mooncake Store KV load recovery",
    )


def _apply() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
    from vllm.v1.request import RequestStatus

    from vllm_iluvatar.v1.core.sched.kv_load_recovery import (
        apply_store_load_recovery,
        async_store_recovery_targets,
        is_prefill_nixl_receive_failure,
        note_nixl_recovery_blocked_from_output,
        should_recover_store_load,
    )

    original_update = Scheduler.update_from_output
    original_failed = Scheduler._handle_failed_recving
    original_finished = Scheduler._update_from_kv_xfer_finished
    if getattr(original_update, "_ilu_kv_load_recovery_patched", False):
        return

    @wraps(original_update)
    def update_from_output(self, scheduler_output, model_runner_output):
        kv_output = model_runner_output.kv_connector_output
        if kv_output is None or not self.recompute_kv_load_failures:
            return original_update(self, scheduler_output, model_runner_output)

        note_nixl_recovery_blocked_from_output(self, kv_output)
        previous = getattr(self, "_ilu_store_recovery_step", _UNSET)
        step = SimpleNamespace(kv_output=kv_output, rejected=set(), failed_requests=[])
        self._ilu_store_recovery_step = step
        try:
            outputs = original_update(self, scheduler_output, model_runner_output)
        finally:
            if previous is _UNSET:
                with contextlib.suppress(AttributeError):
                    delattr(self, "_ilu_store_recovery_step")
            else:
                self._ilu_store_recovery_step = previous

        for request in step.failed_requests:
            client = outputs.setdefault(request.client_index, EngineCoreOutputs())
            client.outputs.append(
                EngineCoreOutput(
                    request_id=request.request_id,
                    new_token_ids=[],
                    finish_reason=request.get_finished_reason(),
                    events=request.take_events(),
                    trace_headers=request.trace_headers,
                )
            )
        return outputs

    @wraps(original_failed)
    def _handle_failed_recving(self, failed_req_ids):
        step = getattr(self, "_ilu_store_recovery_step", None)
        if step is None:
            return original_failed(self, failed_req_ids)

        upstream = set()
        rejected = set()
        for req_id in failed_req_ids - self.failed_recving_kv_req_ids:
            if is_prefill_nixl_receive_failure(self, req_id):
                rejected.add(req_id)
            elif async_store_recovery_targets(self, req_id) is None:
                upstream.add(req_id)
            elif should_recover_store_load(self, step.kv_output, req_id):
                apply_store_load_recovery(self, req_id)
            else:
                rejected.add(req_id)

        step.rejected.update(rejected)
        return rejected | original_failed(self, upstream)

    @wraps(original_finished)
    def _update_from_kv_xfer_finished(self, kv_connector_output):
        original_finished(self, kv_connector_output)
        step = getattr(self, "_ilu_store_recovery_step", None)
        if step is not None and step.rejected:
            # Consume receive completion while the request is still waiting.
            # The subsequent finish can then hold blocks for any outbound WRITE.
            step.failed_requests.extend(
                self.finish_requests(step.rejected, RequestStatus.FINISHED_ERROR)
            )

    update_from_output._ilu_kv_load_recovery_patched = True
    _handle_failed_recving._ilu_kv_load_recovery_patched = True

    p.check_signatures(
        Scheduler,
        SimpleNamespace(
            update_from_output=update_from_output,
            _handle_failed_recving=_handle_failed_recving,
            _update_from_kv_xfer_finished=_update_from_kv_xfer_finished,
        ),
        [
            "update_from_output",
            "_handle_failed_recving",
            "_update_from_kv_xfer_finished",
        ],
        strict=True,
    )
    Scheduler.update_from_output = update_from_output
    Scheduler._handle_failed_recving = _handle_failed_recving
    Scheduler._update_from_kv_xfer_finished = _update_from_kv_xfer_finished
