# SPDX-License-Identifier: Apache-2.0
"""Keep the small expert schedule local to this dispatch on the calling thread."""

from __future__ import annotations

import ctypes
import importlib.util
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path


def _mapped_lib_paths(substring: str) -> set[Path]:
    paths: set[Path] = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        if substring not in line:
            continue
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        raw = parts[5].strip()
        if raw.endswith(" (deleted)"):
            raw = raw[: -len(" (deleted)")]
        try:
            paths.add(Path(raw).resolve())
        except OSError:
            continue
    return paths


@lru_cache(maxsize=2)
def setter(symbol: str = "prefill_set_split"):
    runtime_root = os.environ.get("RUNTIME_ROOT")
    if runtime_root:
        path = Path(runtime_root, "ixmm/lib/libixmm.so").resolve(strict=True)
    else:
        spec = importlib.util.find_spec("ixmm")
        if spec is None or not spec.origin:
            raise RuntimeError("ixmm package not found")
        pkg_dir = Path(spec.origin).resolve().parent
        candidates = [
            pkg_dir / "lib" / "libixmm.so",
            pkg_dir / "libixmm.so",
        ]
        path = next((p.resolve(strict=True) for p in candidates if p.exists()), None)
        if path is None:
            raise RuntimeError(f"libixmm.so not found under {pkg_dir}")
    mapped = _mapped_lib_paths("libixmm.so")
    if path not in mapped:
        raise RuntimeError(f"Unexpected loaded ixMM: {mapped}")
    fn = getattr(ctypes.CDLL(str(path)), symbol)
    fn.argtypes = [ctypes.c_uint]
    fn.restype = ctypes.c_uint
    return fn


@contextmanager
def small_schedule(schedule, symbol: str = "prefill_set_split"):
    if not isinstance(schedule, int) or isinstance(schedule, bool):
        raise TypeError(f"schedule must be an int, got {type(schedule).__name__}")
    if not (0 <= schedule <= 0xFFFFFFFF):
        raise ValueError(f"schedule out of uint32 range: {schedule}")
    fn = setter(symbol)
    previous = fn(schedule)
    try:
        yield
    finally:
        fn(previous)
