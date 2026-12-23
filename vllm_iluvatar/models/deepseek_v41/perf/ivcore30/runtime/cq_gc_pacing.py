"""Bound young-generation collections during large-budget prefill; retain all three generations."""

import atexit
import gc
import json
import os
import sys
from functools import wraps
from pathlib import Path
from threading import RLock
from time import monotonic_ns

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

lock = RLock()
owners = 0
old = None
active = None


def acquire(factor):
    global owners, old, active
    with lock:
        if not owners:
            old = gc.get_threshold()
            active = (
                (old[0] * factor, old[1], old[2]) if old[0] and gc.isenabled() else old
            )
            if active != old:
                gc.set_threshold(*active)
        owners += 1
        return old, active


def release():
    global owners, old, active
    with lock:
        if not owners:
            return
        owners -= 1
        if not owners:
            if gc.get_threshold() == active and active != old:
                gc.set_threshold(*old)
            old = active = None


def release_all():
    while owners:
        release()


def sample(path, step, prior, applied):
    rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf(
        "SC_PAGE_SIZE"
    )
    with path.open("a") as f:
        f.write(
            json.dumps(
                dict(
                    t=monotonic_ns(),
                    step=step,
                    rss=rss,
                    original=prior,
                    applied=applied,
                    threshold=gc.get_threshold(),
                    enabled=gc.isenabled(),
                    generations=gc.get_stats(),
                    python=sys.version.split()[0],
                ),
                separators=(",", ":"),
            )
            + "\n"
        )


def attach(cls):
    value = dp8_getenv("DP8_16K_GC_FACTOR")
    if value not in ("1", "2", "4"):
        return
    factor = int(value)
    telemetry = dp8_getenv("DP8_GC_SAMPLE") == "1"
    atexit.register(release_all)
    execute = cls.execute_model
    close = cls.shutdown

    @wraps(execute)
    def execute_model(self, *args, **kwargs):
        if not hasattr(self, "_cq_gc_active"):
            self._cq_gc_active = (
                self.vllm_config.scheduler_config.max_num_batched_tokens == 16384
            )
            if self._cq_gc_active:
                self._cq_gc_original, self._cq_gc_value = acquire(factor)
                self._cq_gc_step = 0
                self._cq_gc_path = None
                if telemetry:
                    trace_dir = dp8_getenv("DP8_STEP_TRACE_DIR")
                    if trace_dir:
                        directory = Path(trace_dir).parent / "gc-samples"
                        directory.mkdir(exist_ok=True)
                        self._cq_gc_path = directory / f"pid-{os.getpid()}.jsonl"
        if telemetry and self._cq_gc_active and getattr(self, "_cq_gc_path", None):
            if self._cq_gc_step % 4 == 0:
                sample(
                    self._cq_gc_path,
                    self._cq_gc_step,
                    self._cq_gc_original,
                    self._cq_gc_value,
                )
            self._cq_gc_step += 1
        return execute(self, *args, **kwargs)

    @wraps(close)
    def shutdown(self, *args, **kwargs):
        try:
            return close(self, *args, **kwargs)
        finally:
            if getattr(self, "_cq_gc_active", False):
                self._cq_gc_active = False
                release()

    cls.execute_model = execute_model
    cls.shutdown = shutdown
