# SPDX-License-Identifier: Apache-2.0
"""Keep the small expert schedule local to this dispatch on the calling thread."""

from __future__ import annotations

import ctypes
import importlib.util
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def setter(symbol: str = "prefill_set_split"):
    runtime_root = os.environ.get("RUNTIME_ROOT")
    if runtime_root:
        path = Path(runtime_root, "ixmm/lib/libixmm.so").resolve(strict=True)
    else:
        spec = importlib.util.find_spec("ixmm")
        if spec is None or not spec.origin:
            raise RuntimeError("ixmm package not found")
        path = (Path(spec.origin).resolve().parent / "lib" / "libixmm.so").resolve(
            strict=True
        )
    mapped = {
        line.split()[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libixmm.so" in line
    }
    if str(path) not in mapped:
        raise RuntimeError(f"Unexpected loaded ixMM: {mapped}")
    fn = getattr(ctypes.CDLL(str(path)), symbol)
    fn.argtypes = [ctypes.c_uint]
    fn.restype = ctypes.c_uint
    return fn


@contextmanager
def small_schedule(schedule, symbol: str = "prefill_set_split"):
    fn = setter(symbol)
    previous = fn(schedule)
    try:
        yield
    finally:
        fn(previous)
