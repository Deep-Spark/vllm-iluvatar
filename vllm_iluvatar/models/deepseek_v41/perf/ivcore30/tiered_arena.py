"""Contiguous device-addressable storage with an HBM prefix and a cold overflow region."""

import ctypes as C
import os
from functools import lru_cache

import torch

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import (
    dp8_getenv,
    dp8_option_value,
)


@lru_cache(maxsize=2)
def driver(path, managed):
    lib = C.CDLL(path)
    if managed:
        lib.cq_managed_create.argtypes = [C.c_size_t, C.c_size_t, C.POINTER(C.c_uint64)]
        lib.cq_managed_error.restype = C.c_char_p
        lib.cq_managed_release.argtypes = [C.c_uint64]
    else:
        lib.prefill_vm_create.argtypes = [
            C.c_size_t,
            C.c_size_t,
            C.c_int,
            C.c_int,
            C.POINTER(C.c_uint64),
        ]
        lib.prefill_vm_create.restype = C.c_void_p
        lib.prefill_vm_error.restype = C.c_char_p
        lib.prefill_vm_free.argtypes = [C.c_void_p]
    return lib


class Region:
    def __init__(self, size, hot, kind, node):
        self.device = torch.cuda.current_device()
        self.managed = kind == 0
        from dsv41_kernels._prefill_libraries import library_path

        self.lib = driver(str(library_path("prefill_dp8_vmm")), self.managed)
        ptr = C.c_uint64()
        if self.managed:
            if self.lib.cq_managed_create(size, hot, C.byref(ptr)):
                raise RuntimeError(self.lib.cq_managed_error().decode())
            self.handle = ptr.value
        else:
            self.handle = self.lib.prefill_vm_create(
                size, hot, kind, node, C.byref(ptr)
            )
            if not self.handle:
                raise RuntimeError(self.lib.prefill_vm_error().decode())
        self.__cuda_array_interface__ = dict(
            version=2,
            data=(ptr.value, False),
            shape=(size,),
            typestr="|u1",
            strides=None,
        )

    def __del__(self):
        if getattr(self, "handle", None):
            with torch.cuda.device(self.device):
                torch.cuda.synchronize()
                if self.managed:
                    self.lib.cq_managed_release(self.handle)
                else:
                    self.lib.prefill_vm_free(self.handle)
            self.handle = None


def allocate(device, tag, size, hot, cache):
    key = (device, ("tiered", tag))
    tensor = cache.get(key)
    if tensor is None or tensor.numel() < size:
        kind = int(dp8_option_value("DP8_TIERED_KIND"))
        node = int(dp8_getenv("DP8_TIERED_NODE", "0"))
        if kind == 3:
            physical = int(
                os.environ["CUDA_VISIBLE_DEVICES"].split(",")[
                    torch.cuda.current_device()
                ]
            )
            node = physical // 4
        owner = Region(size, hot, kind, node)
        tensor = torch.as_tensor(owner, device=device)
        assert tensor.data_ptr() == owner.__cuda_array_interface__["data"][0]
        tensor._prefill_owner = owner
        cache[key] = tensor
    return tensor
