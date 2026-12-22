"""A bounded speculative expert view with an exact overflow replay."""

import ctypes
import os
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def native():
    f = ctypes.CDLL(os.environ["DP8_BOUNDED_LIB"]).prefill_bound
    f.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    f.restype = ctypes.c_int
    return f


@lru_cache(maxsize=8)
def staging(device):
    return torch.empty(
        (1,), device="cpu", dtype=torch.int32, pin_memory=True
    ), torch.cuda.Event()


def prepare(inverse, layout, actual, cap):
    host, event = staging(actual.device)
    host.copy_(actual, non_blocking=True)
    event.record()
    rc = native()(
        inverse.data_ptr(),
        layout.data_ptr(),
        actual.data_ptr(),
        inverse.numel(),
        layout.shape[0],
        cap,
        torch.cuda.current_stream(actual.device).cuda_stream,
    )
    if rc:
        raise RuntimeError(f"bounded row kernel returned {rc}")
    return host, event
