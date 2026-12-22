import ctypes as C
import os
from functools import lru_cache


@lru_cache(maxsize=1)
def op():
    f = C.CDLL(os.environ["DP8_RS2_SUM4_LIB"]).prefill_sum4
    f.argtypes = [C.c_void_p] * 5 + [C.c_int, C.c_void_p]
    f.restype = C.c_int
    return f


def reduce4(src, received, dst, n, stream, side):
    rc = op()(
        src,
        *[received[i, side].data_ptr() for i in range(3)],
        dst,
        n,
        stream.cuda_stream,
    )
    if rc:
        raise RuntimeError(f"BF16 to FP32 reduction returned {rc}")
