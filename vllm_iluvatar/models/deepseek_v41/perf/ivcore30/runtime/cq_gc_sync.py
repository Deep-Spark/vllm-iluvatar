"""Align due full collections using one bit in the existing CPU DP vote."""

import atexit
import gc
import json
import logging
import os
from functools import wraps
from pathlib import Path
from threading import RLock
from time import monotonic_ns

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv
from vllm_iluvatar.runtime_extensions import (
    register_dp_vote_hooks,
    unregister_dp_vote_hooks,
)

from .cq_gc_pacing import sample

logger = logging.getLogger(__name__)

lock = RLock()
owners = 0
original = None
applied = None
trigger = 0
logfile = None
_atexit_registered = False


def enable(cadence, path=None):
    global owners, original, applied, trigger, logfile
    with lock:
        if not owners:
            original = gc.get_threshold()
            trigger = 10 if min(original) > 0 and gc.isenabled() else 0
            # Keep ordinary collection active, including a finite fallback for
            # periods without any participating distributed model steps.
            applied = (28000, 20, 3 * trigger) if trigger else original
            logfile = path
            if applied != original:
                gc.set_threshold(*applied)
        owners += 1
        return original, applied


def disable():
    global owners, original, applied, trigger, logfile
    with lock:
        if not owners:
            return
        owners -= 1
        if not owners:
            if gc.get_threshold() == applied and applied != original:
                gc.set_threshold(*original)
            original = applied = logfile = None
            trigger = 0
            unregister_dp_vote_hooks()


def vote():
    return int(
        bool(
            trigger
            and gc.isenabled()
            and gc.get_threshold() == applied
            and gc.get_count()[2] >= trigger
        )
    )


def consume(packed):
    global logfile
    # Every rank receives the identical CPU vector, including idle ranks.
    # Restore idle bits before the existing dispatch code reads them.
    if int(packed.max().item()) < 2:
        return
    packed.bitwise_and_(1)
    if not trigger or not gc.isenabled() or gc.get_threshold() != applied:
        return
    start = monotonic_ns()
    freed = gc.collect(2)
    end = monotonic_ns()
    if logfile is not None:
        try:
            with logfile.open("a") as f:
                f.write(json.dumps([start, end, freed]) + "\n")
        except OSError as exc:
            logger.warning(
                "Disabling DP8 GC collect telemetry after write failure on %s: %s",
                logfile,
                exc,
            )
            logfile = None


def restore():
    while owners:
        disable()


def is_eligible(vllm_config) -> bool:
    from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config
    from vllm_iluvatar.ilu_util.arch import is_ivcore30

    parallel = getattr(vllm_config, "parallel_config", None)
    scheduler = getattr(vllm_config, "scheduler_config", None)
    return (
        parallel is not None
        and scheduler is not None
        and is_ivcore30()
        and is_ilu_dsv41_config(vllm_config)
        and parallel.data_parallel_size == 8
        and scheduler.max_num_batched_tokens == 16384
    )


def attach_worker(worker, vllm_config) -> bool:
    """Bind synchronized GC hooks to a single eligible worker instance."""
    global _atexit_registered
    if (
        worker is None
        or dp8_getenv("DP8_16K_SYNC_GC") != "hi"
        or getattr(worker, "_cq_sync_gc", False)
        or not is_eligible(vllm_config)
    ):
        return False

    telemetry = dp8_getenv("DP8_GC_SAMPLE") == "1"
    with lock:
        if not _atexit_registered:
            atexit.register(restore)
            _atexit_registered = True

    path = None
    gc_sample_path = None
    if telemetry:
        trace_dir = dp8_getenv("DP8_STEP_TRACE_DIR")
        if trace_dir:
            folder = Path(trace_dir).parent / "gc-samples"
            try:
                folder.mkdir(parents=True, exist_ok=True)
                gc_sample_path = folder / f"pid-{os.getpid()}.jsonl"
                path = folder / f"collect-{os.getpid()}.jsonl"
            except OSError as exc:
                logger.warning(
                    "Disabling DP8 GC telemetry after mkdir failure on %s: %s",
                    folder,
                    exc,
                )

    prior, current = enable(1, path)
    register_dp_vote_hooks(vote, consume)
    worker._cq_sync_gc = True
    worker._cq_gc_prior = prior
    worker._cq_gc_applied = current
    worker._cq_gc_path = gc_sample_path
    worker._cq_gc_step = 0

    orig_execute = worker.execute_model
    orig_shutdown = worker.shutdown

    @wraps(orig_execute)
    def execute_model(*args, **kwargs):
        if telemetry and worker._cq_sync_gc and worker._cq_gc_path is not None:
            if worker._cq_gc_step % 4 == 0:
                try:
                    sample(
                        worker._cq_gc_path,
                        worker._cq_gc_step,
                        worker._cq_gc_prior,
                        worker._cq_gc_applied,
                    )
                except OSError as exc:
                    logger.warning(
                        "Disabling DP8 GC sample telemetry after write failure on %s: %s",
                        worker._cq_gc_path,
                        exc,
                    )
                    worker._cq_gc_path = None
            worker._cq_gc_step += 1
        return orig_execute(*args, **kwargs)

    @wraps(orig_shutdown)
    def shutdown(*args, **kwargs):
        try:
            return orig_shutdown(*args, **kwargs)
        finally:
            if getattr(worker, "_cq_sync_gc", False):
                worker._cq_sync_gc = False
                worker.__dict__.pop("execute_model", None)
                worker.__dict__.pop("shutdown", None)
                disable()

    worker.execute_model = execute_model
    worker.shutdown = shutdown
    return True
