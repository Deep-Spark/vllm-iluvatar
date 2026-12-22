# SPDX-License-Identifier: Apache-2.0
"""Submit CE hypercube pull waves with the communicator's own streams and events."""

from __future__ import annotations

import ctypes as C
import os
from functools import lru_cache


@lru_cache(maxsize=1)
def entry():
    from dsv41_kernels.prefill_comm import CeSubmitContext, load_comm_library

    custom = os.environ.get("DP8_CE_SUBMIT_LIB")
    if custom and os.path.isfile(custom):
        fn = C.CDLL(custom).prefill_submit
        fn.argtypes = [C.POINTER(CeSubmitContext), C.c_int64, C.c_size_t]
        fn.restype = C.c_int
        return fn
    return load_comm_library().prefill_submit


def submit(comm, slot, gen, size):
    if not hasattr(comm, "_native_ag_contexts"):
        comm._native_ag_contexts = {}
    if slot not in comm._native_ag_contexts:
        from dsv41_kernels.prefill_comm import CeSubmitContext

        ctx = CeSubmitContext()
        base = slot * comm.ag_slot_bytes
        ns = (comm.nb_w0, comm.nb_w1, comm.nb_n)
        ctx.dst = comm.ag_local_ptr.value + base
        ctx.src[:] = [comm.ag_peer_ptrs[n] + base for n in ns]
        ctx.stream[:] = [s.cuda_stream for s in (comm.s_w0, comm.s_w1, comm.s_n)]
        ctx.local[:] = [e.value for e in comm.ag_local_evs[slot]]
        for p, n in enumerate(ns):
            ctx.peer[p][:] = [e.value for e in comm.ag_peer_evs[n][slot]]
        ctx.fence = C.addressof(comm.ag_fence.arr)
        ctx.rank = comm.rank
        ctx.neighbors[:] = ns
        ctx.slots = comm.ag_fence.num_slots
        ctx.spacing = comm.ag_fence.stride_i64
        ctx.relative[:] = [comm.h2r[comm.h ^ i] for i in range(8)]
        ctx.fbase = slot * 6
        comm._native_ag_contexts[slot] = ctx
    rc = entry()(C.byref(comm._native_ag_contexts[slot]), gen, size)
    if rc:
        raise RuntimeError(
            f"CE submission failed on rank {comm.rank}, slot {slot}, generation {gen}: {rc}"
        )
