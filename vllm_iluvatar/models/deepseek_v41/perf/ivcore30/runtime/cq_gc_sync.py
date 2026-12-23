"""Align due full collections using one bit in the existing CPU DP vote."""

import atexit
import gc
import json
import os
from functools import wraps
from pathlib import Path
from threading import RLock
from time import monotonic_ns

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

from .cq_gc_pacing import sample

lock = RLock()
owners = 0
original = None
applied = None
trigger = 0
logfile = None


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
        with logfile.open("a") as f:
            f.write(json.dumps([start, end, freed]) + "\n")


def restore():
    while owners:
        disable()


def attach(cls):
    value = dp8_getenv("DP8_16K_SYNC_GC")
    if value != "hi":
        return
    telemetry = dp8_getenv("DP8_GC_SAMPLE") == "1"
    atexit.register(restore)
    execute, close = cls.execute_model, cls.shutdown

    @wraps(execute)
    def execute_model(self, *args, **kwargs):
        if not hasattr(self, "_cq_sync_gc"):
            from vllm_iluvatar.ilu_patch.dsv41_utils import is_ilu_dsv41_config
            from vllm_iluvatar.ilu_util.arch import is_ivcore30

            parallel = self.vllm_config.parallel_config
            self._cq_sync_gc = (
                is_ivcore30()
                and is_ilu_dsv41_config(self.vllm_config)
                and parallel.data_parallel_size == 8
                and self.vllm_config.scheduler_config.max_num_batched_tokens == 16384
            )
            if self._cq_sync_gc:
                path = None
                self._cq_gc_path = None
                if telemetry:
                    trace_dir = dp8_getenv("DP8_STEP_TRACE_DIR")
                    if trace_dir:
                        folder = Path(trace_dir).parent / "gc-samples"
                        folder.mkdir(exist_ok=True)
                        self._cq_gc_path = folder / f"pid-{os.getpid()}.jsonl"
                        path = folder / f"collect-{os.getpid()}.jsonl"
                self._cq_gc_prior, self._cq_gc_applied = enable(1, path)
                self._cq_gc_step = 0
        if telemetry and self._cq_sync_gc and getattr(self, "_cq_gc_path", None):
            if self._cq_gc_step % 4 == 0:
                sample(
                    self._cq_gc_path,
                    self._cq_gc_step,
                    self._cq_gc_prior,
                    self._cq_gc_applied,
                )
            self._cq_gc_step += 1
        return execute(self, *args, **kwargs)

    @wraps(close)
    def shutdown(self, *args, **kwargs):
        try:
            return close(self, *args, **kwargs)
        finally:
            if getattr(self, "_cq_sync_gc", False):
                self._cq_sync_gc = False
                disable()

    cls.execute_model = execute_model
    cls.shutdown = shutdown
