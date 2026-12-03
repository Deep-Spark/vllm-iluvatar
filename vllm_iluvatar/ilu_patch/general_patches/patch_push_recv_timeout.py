# SPDX-License-Identifier: Apache-2.0
"""Turn Iluvatar Push receive deadlines into normal request error outputs.

Fail through Scheduler.finish_requests so WAITING_FOR_REMOTE_KVS blocks keep
the existing async-write fence. A timer alone must never report finished_recving
or make a destination address available to a different request.
"""

import inspect
import textwrap

from vllm.logger import init_logger

from vllm_iluvatar.ilu_patch import general_patch

logger = init_logger(__name__)


def _take_recv_timeouts(scheduler, connector_output) -> set[str]:
    from vllm.v1.request import RequestStatus

    pending = [scheduler.connector] if scheduler.connector is not None else []
    expired: set[str] = set()
    while pending:
        connector = pending.pop()
        pending.extend(getattr(connector, "sub_connectors", ()))
        handler = getattr(connector, "connector_scheduler", None)
        take = getattr(handler, "take_timed_out_receives", None)
        if take is not None:
            expired.update(take())
    # The worker may have completed while the deadline metadata was in flight.
    # That real completion wins; unrelated connectors retain their failure policy.
    completed = set(scheduler.finished_recving_kv_req_ids) - set(
        scheduler.failed_recving_kv_req_ids
    )
    if connector_output is not None:
        completed.update(
            set(connector_output.finished_recving or ())
            - set(connector_output.failed_recving or ())
        )
    failures = {
        rid
        for rid in expired
        if (request := scheduler.requests.get(rid)) is not None
        and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        and rid not in completed
    }
    for rid in failures:
        logger.warning(
            "KV receive timed out for request %s; failing the request while "
            "retaining destination blocks until remote writes complete",
            rid,
        )
    return failures


def _apply() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler.update_from_output
    if getattr(original, "_ilu_push_recv_timeout", False):
        return
    anchor = "error_req_ids = set(self.grammar_compile_error_reqs)"
    lines, first_line = inspect.getsourcelines(original)
    source = textwrap.dedent("".join(lines))
    if source.count(anchor) != 1:
        raise RuntimeError(
            "Scheduler error-output path changed; re-sync Push receive timeout patch"
        )
    source = source.replace(
        anchor,
        anchor + ".union(_ilu_take_recv_timeouts(self, kv_connector_output))",
        1,
    )
    namespace = dict(original.__globals__, _ilu_take_recv_timeouts=_take_recv_timeouts)
    source = "\n" * (first_line - 1) + source
    exec(compile(source, original.__code__.co_filename, "exec"), namespace)  # noqa: S102
    patched = namespace[original.__name__]
    patched.__qualname__ = original.__qualname__
    patched._ilu_push_recv_timeout = True
    Scheduler.update_from_output = patched


def register() -> None:
    general_patch.register_once(
        __name__,
        _apply,
        detail="fail Push receive timeouts through request error outputs",
    )
