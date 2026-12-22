"""Issue ready H0 strip reductions as one group on the deployed ring communicator."""

import ctypes
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def functions():
    library = Path(os.environ["VLLM_NCCL_SO_PATH"]).resolve(strict=True)
    mapped = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libnccl.so" in line
    }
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
    try:
        yield
    finally:
        rc = end()
        if rc:
            raise RuntimeError(f"ncclGroupEnd returned {rc}")
