"""Issue ready H0 strip reductions as one group on the deployed ring communicator."""

import ctypes
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def functions():
    so_path = os.environ.get("VLLM_NCCL_SO_PATH", "").strip()
    if not so_path:
        raise RuntimeError("VLLM_NCCL_SO_PATH is not set")
    library = Path(so_path).resolve(strict=True)
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        if "libnccl.so" not in line:
            continue
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        raw = parts[5].strip()
        if raw.endswith(" (deleted)"):
            raw = raw[: -len(" (deleted)")]
        try:
            mapped.add(Path(raw).resolve())
        except OSError:
            continue
    if library not in mapped:
        raise RuntimeError(f"Expected loaded collective library {library}")
    lib = ctypes.CDLL(str(library))
    for fn in (lib.ncclGroupStart, lib.ncclGroupEnd):
        fn.argtypes = []
        fn.restype = ctypes.c_int
    return lib.ncclGroupStart, lib.ncclGroupEnd


@contextmanager
def group():
    begin, end = functions()
    rc = begin()
    if rc:
        raise RuntimeError(f"ncclGroupStart returned {rc}")
    body_failed = False
    try:
        yield
    except BaseException:
        body_failed = True
        raise
    finally:
        rc = end()
        if rc and not body_failed:
            raise RuntimeError(f"ncclGroupEnd returned {rc}")
