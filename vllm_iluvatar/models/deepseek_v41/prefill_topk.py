import ctypes
import os
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def kernel():
    lib = ctypes.CDLL(os.environ["DP8_TOPK_LIB"])
    fn = lib.prefill_topk
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def apply(scores, start, end, out):
    if not (
        scores.ndim == 2
        and 0 < scores.shape[1] <= 65536
        and scores.shape[1] % 8 == 0
        and scores.dtype == torch.bfloat16
        and scores.data_ptr() % 16 == 0
        and out.shape == (scores.shape[0], 512)
        and out.dtype == torch.int32
        and start.dtype == end.dtype == torch.int32
        and start.numel() == end.numel() == scores.shape[0]
        and all(
            t.is_contiguous() and t.device == scores.device
            for t in (scores, start, end, out)
        )
    ):
        return False
    rc = kernel()(
        scores.data_ptr(),
        start.data_ptr(),
        end.data_ptr(),
        out.data_ptr(),
        None,
        None,
        *scores.shape,
        torch.cuda.current_stream(scores.device).cuda_stream,
    )
    if rc:
        raise RuntimeError(f"TopK kernel returned {rc}")
    return True
