# SPDX-License-Identifier: Apache-2.0
"""Zero-SM 3-Port 3D-Hypercube Copy-Engine Pull AllGather & ReduceScatter
for Iluvatar CoreX 5.1.0 (TG-V300 / ivcore30, 8-die 3D Hypercube).

Hardware Redlines Strictly Enforced:
  1. Pull-only P2P via cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice) on IPC/UVA pointers.
     NEVER remote Push (avoids CoreX IO_PAGE_FAULT / TLB timeout).
  2. Strictly 3 direct P2P DMA streams: W0=h^1 (IX2), W1=h^2 (IX2), N=h^4 (IX1).
     NEVER exceed 3 concurrent P2P DMA streams alongside compute (avoids PCIe DPC).
  3. Zero UBB Switch hops.
  4. Arbitrary hypercube rank permutation supported (e.g. Gray-code [0,1,3,2,4,5,7,6])
     with zero-copy contiguous logical-rank-ordered views!
  5. Collectives provided:
     - AllGather (3:3:1): 6-step Pull-Only, 0 SMs, zero-copy output, ~106 GB/s.
     - RS2 (4:4:1) 2-Stage Zero-SM Pipelined ReduceScatter:
         * Stage 1 (W0+W1 only, 0 SMs): 4S/link intra-plane pull (~1.48 ms for S=20 MiB).
         * Midpoint (main_stream between strips): fused float4 4-way BF16 sum (~0.10 ms).
         * Stage 2 (N only, 0 SMs): 1S cross-plane pull (~0.73 ms), 100% overlapped with
           NEXT strip's Stage 1 (W0+W1) AND next strip's GEMM!
         * Finalize (main_stream): fused float4 2-way BF16 add (~0.038 ms).
     - Legacy A2A-RS (4:4:4): 12-op Pull-Only, 0 SMs, fused float4 8-way BF16 sum.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import time

import torch
import torch.distributed as dist

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_options import dp8_getenv

_DTYPE_ITEMSIZE: dict[torch.dtype, int] = {
    torch.int8: 1,
    torch.uint8: 1,
    torch.float8_e4m3fn: 1,
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.int32: 4,
    torch.float32: 4,
    torch.int64: 8,
    torch.float64: 8,
}


def _dtype_itemsize(dtype: torch.dtype) -> int:
    sz = _DTYPE_ITEMSIZE.get(dtype)
    if sz is not None:
        return sz
    sz = dtype.itemsize
    _DTYPE_ITEMSIZE[dtype] = sz
    return sz


CUDA_MEMCPY_DEVICE_TO_DEVICE = 3
CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1
CUDA_EVENT_DISABLE_TIMING = 0x02
CUDA_EVENT_INTERPROCESS = 0x04

NUM_AG_EVENTS = 9
NUM_A2A_EVENTS = 7
# RS2 (4:4:1) IPC event IDs per ring slot:
#   0: ev_s1_start     (local in[0..7] ready -> waited by nb_w0, nb_w1)
#   1: ev_s1_relay_w0  (W0 relay ready -> waited by nb_w1)
#   2: ev_s1_relay_w1  (W1 relay ready -> waited by nb_w0)
#   3: ev_s1_done      (all Stage 1 reads of nb_w0, nb_w1 complete -> slot in/relay reuse)
#   4: ev_s2_ready     (local sum4 s2_opp ready -> waited by nb_n)
#   5: ev_s2_done      (Stage 2 read of nb_n complete -> slot s2_opp reuse)
NUM_RS2_EVENTS = 6


class CudaIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


class CudaIpcEventHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


def _load_cudart():
    lib = ctypes.CDLL("libcudart.so")
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.cudaDeviceCanAccessPeer.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    lib.cudaIpcGetMemHandle.argtypes = [
        ctypes.POINTER(CudaIpcMemHandle),
        ctypes.c_void_p,
    ]
    lib.cudaIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        CudaIpcMemHandle,
        ctypes.c_uint,
    ]
    lib.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    lib.cudaEventCreateWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint,
    ]
    lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cudaStreamWaitEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    lib.cudaIpcGetEventHandle.argtypes = [
        ctypes.POINTER(CudaIpcEventHandle),
        ctypes.c_void_p,
    ]
    lib.cudaIpcOpenEventHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        CudaIpcEventHandle,
    ]
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    return lib


_CUDART = None
_REDUCE_LIB = None
_REDUCE_LIB_TRIED = False


def cudart():
    global _CUDART
    if _CUDART is None:
        _CUDART = _load_cudart()
    return _CUDART


def reduce_lib():
    global _REDUCE_LIB, _REDUCE_LIB_TRIED
    if not _REDUCE_LIB_TRIED:
        _REDUCE_LIB_TRIED = True
        from dsv41_kernels.prefill_comm import load_comm_library

        _REDUCE_LIB = load_comm_library()
    return _REDUCE_LIB


def _chk(rc: int, msg: str = "") -> None:
    if rc != 0:
        raise RuntimeError(f"CUDA error rc={rc}: {msg}")


def _ipc_tensor_view(ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    class _RawCudaArray:
        def __init__(self, p: int, n: int):
            self.__cuda_array_interface__ = {
                "shape": (n,),
                "typestr": "|u1",
                "data": (p, False),
                "version": 3,
            }

    return torch.as_tensor(_RawCudaArray(ptr, nbytes), device=device)


class _ShmFence:
    """Lock-free POSIX /dev/shm CPU submit-ordering fence across 8 local ranks."""

    def __init__(
        self,
        shm_path: str,
        rank: int,
        world_size: int,
        num_slots: int,
        gloo_pg,
    ):
        self.rank = rank
        self.num_slots = num_slots
        self.stride_i64 = 8  # 64B cache line
        self.total_bytes = world_size * num_slots * 64
        if rank == 0:
            if os.path.exists(shm_path):
                os.unlink(shm_path)
            fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            os.ftruncate(fd, self.total_bytes)
            os.close(fd)
        dist.barrier(group=gloo_pg)
        self.fd = os.open(shm_path, os.O_RDWR)
        self.mm = mmap.mmap(self.fd, self.total_bytes)
        self.arr = (ctypes.c_int64 * (self.total_bytes // 8)).from_buffer(self.mm)
        self.diag_wait_ns = 0
        self.diag_enabled = dp8_getenv("DP8_T3_DIAG", "0") == "1"
        self.timeout_s = float(dp8_getenv("DP8_CE_FENCE_TIMEOUT_S", "60"))
        dist.barrier(group=gloo_pg)
        if rank == 0:
            os.unlink(shm_path)

    def _idx(self, rank: int, slot: int) -> int:
        return (rank * self.num_slots + slot) * self.stride_i64

    def publish(self, slot: int, value: int) -> None:
        self.arr[self._idx(self.rank, slot)] = value

    def wait_peer(self, peer: int, slot: int, value: int) -> None:
        idx = self._idx(peer, slot)
        arr = self.arr
        timeout_s = self.timeout_s
        if self.diag_enabled:
            t0 = time.perf_counter_ns()
            deadline = (time.monotonic() + timeout_s) if timeout_s > 0 else 0.0
            spins = 0
            while arr[idx] < value:
                spins += 1
                if deadline and (spins & 4095) == 0 and time.monotonic() >= deadline:
                    observed = int(arr[idx])
                    raise TimeoutError(
                        f"_ShmFence timeout after {timeout_s:.1f}s: "
                        f"rank={self.rank} peer={peer} slot={slot} "
                        f"expected={value} observed={observed}"
                    )
            self.diag_wait_ns += time.perf_counter_ns() - t0
            return
        deadline = (time.monotonic() + timeout_s) if timeout_s > 0 else 0.0
        spins = 0
        while arr[idx] < value:
            spins += 1
            if deadline and (spins & 4095) == 0 and time.monotonic() >= deadline:
                observed = int(arr[idx])
                raise TimeoutError(
                    f"_ShmFence timeout after {timeout_s:.1f}s: "
                    f"rank={self.rank} peer={peer} slot={slot} "
                    f"expected={value} observed={observed}"
                )

    def close(self) -> None:
        if getattr(self, "mm", None) is not None:
            del self.arr
            self.mm.close()
            self.mm = None
        if getattr(self, "fd", -1) >= 0:
            os.close(self.fd)
            self.fd = -1


class HypercubeCECommunicator:
    """Zero-SM 3-Port 3D-Hypercube CE Pull AllGather + (4:4:1) RS2 + (4:4:4) A2A-RS."""

    def __init__(
        self,
        gloo_pg,
        max_ag_shard_bytes: int,
        max_rs2_shard_bytes: int = 0,
        max_a2a_rs_shard_bytes: int = 0,
        ag_ring_slots: int = 2,
        rs2_ring_slots: int = 3,
        a2a_ring_slots: int = 4,
        shm_tag: str = "hc_ce_v3",
    ):
        self.gloo_pg = gloo_pg
        self.rank = dist.get_rank(gloo_pg)
        self.world = dist.get_world_size(gloo_pg)
        assert self.world == 8
        self.dev_idx = torch.cuda.current_device()
        self.device = torch.device("cuda", self.dev_idx)
        self.ag_ring_slots = ag_ring_slots
        self.rs2_ring_slots = rs2_ring_slots
        self.a2a_ring_slots = a2a_ring_slots
        self._closed = False

        vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        vis = (
            [int(x) for x in vis_env.split(",") if x.strip()]
            if vis_env
            else list(range(16))
        )
        my_phys = vis[self.dev_idx] if self.dev_idx < len(vis) else self.dev_idx
        all_phys = [None] * 8
        all_devs = [None] * 8
        dist.all_gather_object(all_phys, my_phys, group=gloo_pg)
        dist.all_gather_object(all_devs, self.dev_idx, group=gloo_pg)
        p2r = {p: r for r, p in enumerate(all_phys)}
        base = my_phys & ~7
        assert all((p & ~7) == base for p in all_phys) and len(p2r) == 8

        self.h = my_phys & 7
        self.h2r = [p2r[base | h] for h in range(8)]
        self.r2h = [0] * 8
        for h, r in enumerate(self.h2r):
            self.r2h[r] = h
        self.r2dev = list(all_devs)

        self.nb_w0 = self.h2r[self.h ^ 1]
        self.nb_w1 = self.h2r[self.h ^ 2]
        self.nb_n = self.h2r[self.h ^ 4]

        # Precompute logical-rank indices for RS2 (4:4:1)
        self.r_me = self.h2r[self.h]
        self.r_opp = self.h2r[self.h ^ 4]
        self.r_w0_me = self.h2r[self.h ^ 1]
        self.r_w0_opp = self.h2r[self.h ^ 5]
        self.r_w1_me = self.h2r[self.h ^ 2]
        self.r_w1_opp = self.h2r[self.h ^ 6]

        rt = cudart()
        for _step_r in range(self.world):
            if _step_r == self.rank:
                for nb in (self.nb_w0, self.nb_w1, self.nb_n):
                    nb_dev = self.r2dev[nb]
                    if nb_dev != self.dev_idx:
                        can = ctypes.c_int(0)
                        _chk(
                            rt.cudaDeviceCanAccessPeer(
                                ctypes.byref(can), self.dev_idx, nb_dev
                            )
                        )
                        assert can.value == 1, (
                            f"dev {self.dev_idx} cannot access peer dev {nb_dev}"
                        )
                        rc = 0
                        for _attempt in range(8):
                            rc = rt.cudaDeviceEnablePeerAccess(nb_dev, 0)
                            if rc in (0, 704):
                                break
                            time.sleep(0.05)
                        if rc not in (0, 704):
                            _chk(rc, f"cudaDeviceEnablePeerAccess({nb_dev})")
            dist.barrier(group=gloo_pg)

        # Strictly 3 P2P DMA streams (CoreX redline: <=3 concurrent P2P DMA streams)
        self.s_w0 = torch.cuda.Stream(device=self.device)
        self.s_w1 = torch.cuda.Stream(device=self.device)
        self.s_n = torch.cuda.Stream(device=self.device)

        # Capacities (4096-byte aligned)
        self.ag_shard_cap = ((max(max_ag_shard_bytes, 4096) + 4095) // 4096) * 4096
        self.ag_slot_bytes = 8 * self.ag_shard_cap

        self.has_rs2 = max_rs2_shard_bytes > 0
        self.rs2_shard_cap = (
            ((max_rs2_shard_bytes + 4095) // 4096) * 4096 if self.has_rs2 else 0
        )
        # RS2 IPC slot: [0..7]=in (8*cap), [8]=relay_w0, [9]=relay_w1, [10]=s2_opp -> 11*cap
        self.rs2_hybrid = dp8_getenv("DP8_RS2_MIXED", "0") in ("all", "last")
        self.rs2_slot_bytes = (12 if self.rs2_hybrid else 11) * self.rs2_shard_cap

        self.has_a2a = max_a2a_rs_shard_bytes > 0
        self.a2a_shard_cap = (
            ((max_a2a_rs_shard_bytes + 4095) // 4096) * 4096 if self.has_a2a else 0
        )
        self.a2a_slot_bytes = 13 * self.a2a_shard_cap

        # Allocate IPC-exported local buffers
        self.ag_local_ptr = ctypes.c_void_p(0)
        self.rs2_local_ptr = ctypes.c_void_p(0)
        self.a2a_local_ptr = ctypes.c_void_p(0)

        ag_total = self.ag_ring_slots * self.ag_slot_bytes
        _chk(rt.cudaMalloc(ctypes.byref(self.ag_local_ptr), ag_total), "cudaMalloc ag")
        _chk(rt.cudaMemset(self.ag_local_ptr, 0, ag_total))
        self.ag_local_u8 = _ipc_tensor_view(
            self.ag_local_ptr.value, ag_total, self.device
        )

        if self.has_rs2:
            rs2_total = self.rs2_ring_slots * self.rs2_slot_bytes
            _chk(
                rt.cudaMalloc(ctypes.byref(self.rs2_local_ptr), rs2_total),
                "cudaMalloc rs2",
            )
            _chk(rt.cudaMemset(self.rs2_local_ptr, 0, rs2_total))
            self.rs2_local_u8 = _ipc_tensor_view(
                self.rs2_local_ptr.value, rs2_total, self.device
            )
            # Local (non-IPC) Stage-1 recv buffer: [3 peers, 2 targets, rs2_shard_cap]
            # (1 shared recv slot: guarded by _rs2_s1_inflight; sum4 consumes it before next S1)
            self.rs2_s1_recv_u8 = torch.empty(
                (3, 2, self.rs2_shard_cap), dtype=torch.uint8, device=self.device
            )
            # Local Stage-2 buffers per ring slot: s2_me (my 4-way sum) and s2_recv (N peer's 4-way sum)
            self.rs2_s2_me_u8 = torch.empty(
                (
                    self.rs2_ring_slots,
                    self.rs2_shard_cap * (2 if self.rs2_hybrid else 1),
                ),
                dtype=torch.uint8,
                device=self.device,
            )
            self.rs2_s2_recv_u8 = torch.empty(
                (
                    self.rs2_ring_slots,
                    self.rs2_shard_cap * (2 if self.rs2_hybrid else 1),
                ),
                dtype=torch.uint8,
                device=self.device,
            )
        else:
            self.rs2_local_u8 = None
            self.rs2_s1_recv_u8 = None
            self.rs2_s2_me_u8 = None
            self.rs2_s2_recv_u8 = None

        if self.has_a2a:
            a2a_total = self.a2a_ring_slots * self.a2a_slot_bytes
            _chk(
                rt.cudaMalloc(ctypes.byref(self.a2a_local_ptr), a2a_total),
                "cudaMalloc a2a",
            )
            _chk(rt.cudaMemset(self.a2a_local_ptr, 0, a2a_total))
            self.a2a_local_u8 = _ipc_tensor_view(
                self.a2a_local_ptr.value, a2a_total, self.device
            )
            self.a2a_recv_u8 = torch.empty(
                (self.a2a_ring_slots, 7, self.a2a_shard_cap),
                dtype=torch.uint8,
                device=self.device,
            )
        else:
            self.a2a_local_u8 = None
            self.a2a_recv_u8 = None

        # Exchange IPC memory handles for direct neighbors ONLY
        def _exchange_mem(ptr: ctypes.c_void_p) -> dict[int, int]:
            mh = CudaIpcMemHandle()
            _chk(rt.cudaIpcGetMemHandle(ctypes.byref(mh), ptr))
            all_mh = [None] * 8
            dist.all_gather_object(all_mh, bytes(mh), group=gloo_pg)
            out = {self.rank: ptr.value}
            for nb in (self.nb_w0, self.nb_w1, self.nb_n):
                p = ctypes.c_void_p(0)
                _chk(
                    rt.cudaIpcOpenMemHandle(
                        ctypes.byref(p),
                        CudaIpcMemHandle.from_buffer_copy(all_mh[nb]),
                        CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
                    )
                )
                out[nb] = p.value
                self._opened_mem_ptrs.append(p.value)
            return out

        self._opened_mem_ptrs: list[int] = []
        self.ag_peer_ptrs = _exchange_mem(self.ag_local_ptr)
        self.rs2_peer_ptrs = _exchange_mem(self.rs2_local_ptr) if self.has_rs2 else {}
        self.a2a_peer_ptrs = _exchange_mem(self.a2a_local_ptr) if self.has_a2a else {}

        # Create & exchange IPC events
        ev_flags = CUDA_EVENT_DISABLE_TIMING | CUDA_EVENT_INTERPROCESS
        self._opened_evs: list[ctypes.c_void_p] = []

        def _make_exchange_evs(n_slots: int, n_evs: int):
            local_evs, local_h = [], []
            for _ in range(n_slots):
                se, sh = [], []
                for _ in range(n_evs):
                    ev = ctypes.c_void_p(0)
                    _chk(rt.cudaEventCreateWithFlags(ctypes.byref(ev), ev_flags))
                    eh = CudaIpcEventHandle()
                    _chk(rt.cudaIpcGetEventHandle(ctypes.byref(eh), ev))
                    se.append(ev)
                    sh.append(bytes(eh))
                local_evs.append(se)
                local_h.append(sh)
            all_h = [None] * 8
            dist.all_gather_object(all_h, local_h, group=gloo_pg)
            peer_evs = {}
            for nb in (self.nb_w0, self.nb_w1, self.nb_n):
                nb_list = []
                for s in range(n_slots):
                    s_list = []
                    for eid in range(n_evs):
                        ev = ctypes.c_void_p(0)
                        _chk(
                            rt.cudaIpcOpenEventHandle(
                                ctypes.byref(ev),
                                CudaIpcEventHandle.from_buffer_copy(all_h[nb][s][eid]),
                            )
                        )
                        s_list.append(ev)
                        self._opened_evs.append(ev)
                    nb_list.append(s_list)
                peer_evs[nb] = nb_list
            return local_evs, peer_evs

        self.ag_local_evs, self.ag_peer_evs = _make_exchange_evs(
            self.ag_ring_slots, NUM_AG_EVENTS
        )
        if self.has_rs2:
            self.rs2_local_evs, self.rs2_peer_evs = _make_exchange_evs(
                self.rs2_ring_slots, NUM_RS2_EVENTS
            )
        else:
            self.rs2_local_evs, self.rs2_peer_evs = [], {}
        if self.has_a2a:
            self.a2a_local_evs, self.a2a_peer_evs = _make_exchange_evs(
                self.a2a_ring_slots, NUM_A2A_EVENTS
            )
        else:
            self.a2a_local_evs, self.a2a_peer_evs = [], {}

        # Local non-IPC events
        self._ev_enter = torch.cuda.Event(enable_timing=False)
        self._ev_staged = torch.cuda.Event(enable_timing=False)
        self._ev_w0_done = torch.cuda.Event(enable_timing=False)
        self._ev_w1_done = torch.cuda.Event(enable_timing=False)
        self._ev_n_done = torch.cuda.Event(enable_timing=False)

        self._rs2_s1_evs = [
            (
                torch.cuda.Event(enable_timing=False),
                torch.cuda.Event(enable_timing=False),
            )
            for _ in range(max(1, self.rs2_ring_slots))
        ]
        self._rs2_s2_evs = [
            torch.cuda.Event(enable_timing=False)
            for _ in range(max(1, self.rs2_ring_slots))
        ]
        self._rs2_s2_consumed_evs = [
            torch.cuda.Event(enable_timing=False)
            for _ in range(max(1, self.rs2_ring_slots))
        ]
        self._rs2_s2_consumed_ready = [False] * max(1, self.rs2_ring_slots)
        self._rs2_last_gen = [0] * max(1, self.rs2_ring_slots)
        self._rs2_s1_inflight = False

        self._a2a_done_evs = [
            (
                torch.cuda.Event(enable_timing=False),
                torch.cuda.Event(enable_timing=False),
                torch.cuda.Event(enable_timing=False),
            )
            for _ in range(max(1, self.a2a_ring_slots))
        ]

        uid = [f"{shm_tag}_{os.getpid()}_{time.time_ns()}" if self.rank == 0 else None]
        dist.broadcast_object_list(uid, src=0, group=gloo_pg)
        self.ag_fence = _ShmFence(
            f"/dev/shm/{uid[0]}_ag", self.rank, 8, self.ag_ring_slots * 6, gloo_pg
        )
        self.rs2_fence = (
            _ShmFence(
                f"/dev/shm/{uid[0]}_rs2", self.rank, 8, self.rs2_ring_slots * 5, gloo_pg
            )
            if self.has_rs2
            else None
        )
        self.a2a_fence = (
            _ShmFence(
                f"/dev/shm/{uid[0]}_a2a", self.rank, 8, self.a2a_ring_slots * 4, gloo_pg
            )
            if self.has_a2a
            else None
        )
        self._ag_gen = 0
        self._rs2_gen = 0
        self._a2a_gen = 0
        # Trigger lazy load of prefill_comm.so up front
        self._rlib = reduce_lib()
        dist.barrier(group=gloo_pg)

    def _rec(self, ev: ctypes.c_void_p, stream: torch.cuda.Stream) -> None:
        _chk(cudart().cudaEventRecord(ev, ctypes.c_void_p(stream.cuda_stream)))

    def _wait(self, stream: torch.cuda.Stream, ev: ctypes.c_void_p) -> None:
        _chk(cudart().cudaStreamWaitEvent(ctypes.c_void_p(stream.cuda_stream), ev, 0))

    def _pull(
        self,
        dst_ptr: int,
        src_ptr: int,
        nbytes: int,
        stream: torch.cuda.Stream,
    ) -> None:
        _chk(
            cudart().cudaMemcpyAsync(
                ctypes.c_void_p(dst_ptr),
                ctypes.c_void_p(src_ptr),
                nbytes,
                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                ctypes.c_void_p(stream.cuda_stream),
            )
        )

    # =========================================================================
    # 1. ZERO-SM 6-STEP 3D-HYPERCUBE (3:3:1) PULL-ONLY ALLGATHER
    #    Supports ANY hypercube rank permutation (e.g. Gray-code [0,1,3,2,4,5,7,6])
    #    with ZERO-COPY contiguous logical-rank-ordered [8 * T, ...] output!
    # =========================================================================

    def next_ag_input_view(
        self, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        slot = self._ag_gen % self.ag_ring_slots
        shard_bytes = 1
        for d in shape:
            shard_bytes *= d
        shard_bytes *= _dtype_itemsize(dtype)
        assert shard_bytes <= self.ag_shard_cap
        off = slot * self.ag_slot_bytes + self.rank * shard_bytes
        return self.ag_local_u8[off : off + shard_bytes].view(dtype).view(shape)

    def prepare_next_ag_input(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Wait until the next AG ring slot is completely free on all neighbors,
        then return the zero-copy staging view for `pack_out=` (input_is_staged=True)!"""
        gen_next = self._ag_gen + 1
        slot = (gen_next - 1) % self.ag_ring_slots
        prev_gen = gen_next - self.ag_ring_slots
        if prev_gen > 0:
            cur = (
                stream if stream is not None else torch.cuda.current_stream(self.device)
            )
            fbase = slot * 6
            lev = self.ag_local_evs[slot]
            ev_w0 = self.ag_peer_evs[self.nb_w0][slot]
            ev_w1 = self.ag_peer_evs[self.nb_w1][slot]
            ev_n = self.ag_peer_evs[self.nb_n][slot]
            self.ag_fence.wait_peer(self.nb_w0, fbase + 5, prev_gen)
            self.ag_fence.wait_peer(self.nb_w1, fbase + 5, prev_gen)
            self.ag_fence.wait_peer(self.nb_n, fbase + 5, prev_gen)
            self._wait(cur, lev[8])
            self._wait(cur, ev_w0[8])
            self._wait(cur, ev_w1[8])
            self._wait(cur, ev_n[8])
        return self.next_ag_input_view(shape, dtype)

    def launch_ag_zero_copy(
        self,
        input_: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        input_is_staged: bool = False,
    ) -> tuple[torch.Tensor, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]:
        """Async Zero-SM 6-step (3:3:1) Pull-Only AllGather!

        Returns (output_view, ev_w0, ev_w1, ev_n). Caller runs compute on `stream`
        (e.g. SharedExperts!) and then calls `wait_ag_zero_copy(handle, stream)`.
        """
        assert input_.is_contiguous()
        shard_bytes = input_.numel() * input_.element_size()
        assert shard_bytes <= self.ag_shard_cap
        half_a = ((shard_bytes // 2) + 15) & ~15
        half_b = shard_bytes - half_a
        assert half_a > 0 and half_b > 0

        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._ag_gen += 1
        gen = self._ag_gen
        slot = (gen - 1) % self.ag_ring_slots
        fbase = slot * 6

        slot_off = slot * self.ag_slot_bytes
        loc_base = self.ag_local_ptr.value + slot_off
        p_w0 = self.ag_peer_ptrs[self.nb_w0] + slot_off
        p_w1 = self.ag_peer_ptrs[self.nb_w1] + slot_off
        p_n = self.ag_peer_ptrs[self.nb_n] + slot_off

        lev = self.ag_local_evs[slot]
        ev_w0 = self.ag_peer_evs[self.nb_w0][slot]
        ev_w1 = self.ag_peer_evs[self.nb_w1][slot]
        ev_n = self.ag_peer_evs[self.nb_n][slot]

        s_w0, s_w1, s_n = self.s_w0, self.s_w1, self.s_n
        nb_w0, nb_w1, nb_n = self.nb_w0, self.nb_w1, self.nb_n
        fence = self.ag_fence
        h = self.h
        h2r = self.h2r
        stride = shard_bytes  # contiguous logical-rank-ordered 8 * shard_bytes!

        self._ev_enter.record(cur)
        s_w0.wait_event(self._ev_enter)
        s_w1.wait_event(self._ev_enter)
        s_n.wait_event(self._ev_enter)

        prev_gen = gen - self.ag_ring_slots
        if not input_is_staged and prev_gen > 0:
            fence.wait_peer(nb_w0, fbase + 5, prev_gen)
            fence.wait_peer(nb_w1, fbase + 5, prev_gen)
            fence.wait_peer(nb_n, fbase + 5, prev_gen)
            self._wait(s_w0, ev_w0[8])
            self._wait(s_w0, ev_w1[8])
            self._wait(s_w0, ev_n[8])

        if not input_is_staged:
            self._pull(loc_base + h2r[h] * stride, input_.data_ptr(), shard_bytes, s_w0)
        self._ev_staged.record(s_w0)
        s_w1.wait_event(self._ev_staged)
        s_n.wait_event(self._ev_staged)
        if dp8_getenv("DP8_CE_NATIVE_SUBMIT") == "1":
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.ce_submit import submit

            submit(self, slot, gen, shard_bytes)
        else:
            self._rec(lev[0], s_w0)
            fence.publish(fbase + 0, gen)

            # Wave 0
            fence.wait_peer(nb_w0, fbase + 0, gen)
            fence.wait_peer(nb_w1, fbase + 0, gen)
            fence.wait_peer(nb_n, fbase + 0, gen)
            self._wait(s_w0, ev_w0[0])
            self._wait(s_w1, ev_w1[0])
            self._wait(s_n, ev_n[0])

            off = h2r[h ^ 1] * stride + half_a
            self._pull(loc_base + off, p_w0 + off, half_b, s_w0)
            self._rec(lev[1], s_w0)

            off = h2r[h ^ 2] * stride
            self._pull(loc_base + off, p_w1 + off, half_a, s_w1)
            self._rec(lev[2], s_w1)

            off = h2r[h ^ 4] * stride
            self._pull(loc_base + off, p_n + off, half_a, s_n)
            self._rec(lev[3], s_n)
            fence.publish(fbase + 1, gen)

            # Wave 1
            fence.wait_peer(nb_w0, fbase + 1, gen)
            fence.wait_peer(nb_w1, fbase + 1, gen)

            self._wait(s_w0, ev_w0[2])
            off = h2r[h ^ 3] * stride
            self._pull(loc_base + off, p_w0 + off, half_a, s_w0)

            self._wait(s_w1, ev_w1[1])
            off = h2r[h ^ 3] * stride + half_a
            self._pull(loc_base + off, p_w1 + off, half_b, s_w1)
            self._rec(lev[4], s_w1)

            self._wait(s_w0, ev_w0[3])
            off = h2r[h ^ 5] * stride
            self._pull(loc_base + off, p_w0 + off, half_a, s_w0)

            self._wait(s_w1, ev_w1[3])
            off = h2r[h ^ 6] * stride
            self._pull(loc_base + off, p_w1 + off, half_a, s_w1)
            self._rec(lev[5], s_w1)
            fence.publish(fbase + 2, gen)

            # Wave 2
            fence.wait_peer(nb_n, fbase + 2, gen)
            fence.wait_peer(nb_w0, fbase + 2, gen)

            self._wait(s_n, ev_n[4])
            off = h2r[h ^ 7] * stride + half_a
            self._pull(loc_base + off, p_n + off, half_b, s_n)
            self._rec(lev[6], s_n)

            self._wait(s_w0, ev_w0[5])
            off = h2r[h ^ 7] * stride
            self._pull(loc_base + off, p_w0 + off, half_a, s_w0)

            off = h2r[h ^ 2] * stride + half_a
            self._pull(loc_base + off, p_w1 + off, half_b, s_w1)
            fence.publish(fbase + 3, gen)

            # Wave 3
            fence.wait_peer(nb_w0, fbase + 3, gen)
            fence.wait_peer(nb_w1, fbase + 3, gen)

            self._wait(s_w0, ev_w0[6])
            off = h2r[h ^ 6] * stride + half_a
            self._pull(loc_base + off, p_w0 + off, half_b, s_w0)
            self._rec(lev[7], s_w0)

            self._wait(s_w1, ev_w1[6])
            off = h2r[h ^ 5] * stride + half_a
            self._pull(loc_base + off, p_w1 + off, half_b, s_w1)

            off = h2r[h ^ 1] * stride
            self._pull(loc_base + off, p_w0 + off, half_a, s_w0)
            fence.publish(fbase + 4, gen)

            # Wave 4
            fence.wait_peer(nb_w1, fbase + 4, gen)
            self._wait(s_w1, ev_w1[7])
            off = h2r[h ^ 4] * stride + half_a
            self._pull(loc_base + off, p_w1 + off, half_b, s_w1)

        # Join all 3 DMA streams -> record slot-done IPC event
        self._ev_w0_done.record(s_w0)
        self._ev_w1_done.record(s_w1)
        self._ev_n_done.record(s_n)
        s_w0.wait_event(self._ev_w1_done)
        s_w0.wait_event(self._ev_n_done)
        self._rec(lev[8], s_w0)
        fence.publish(fbase + 5, gen)

        out_shape = (8 * input_.shape[0],) + tuple(input_.shape[1:])
        out_view = (
            self.ag_local_u8[slot_off : slot_off + 8 * shard_bytes]
            .view(input_.dtype)
            .view(out_shape)
        )
        return (out_view, self._ev_w0_done, self._ev_w1_done, self._ev_n_done)

    def wait_ag_zero_copy(
        self,
        handle: tuple[
            torch.Tensor, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event
        ],
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        out_view, ev0, ev1, ev2 = handle
        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        cur.wait_event(ev0)
        cur.wait_event(ev1)
        cur.wait_event(ev2)
        return out_view

    def all_gather_zero_copy(
        self,
        input_: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        input_is_staged: bool = False,
    ) -> torch.Tensor:
        handle = self.launch_ag_zero_copy(
            input_, stream=stream, input_is_staged=input_is_staged
        )
        return self.wait_ag_zero_copy(handle, stream=stream)

    # =========================================================================
    # 2. (4:4:1) 2-STAGE ZERO-SM PIPELINED HYPERCUBE REDUCE-SCATTER (RS2)
    #    - Stage 1 (W0+W1 only, 0 SMs): 4S/link intra-plane pull (~1.48 ms @ S=20M)
    #    - Midpoint (main_stream): fused float4 4-way BF16 sum (~0.10 ms)
    #    - Stage 2 (N only, 0 SMs): 1S cross-plane pull (~0.73 ms), overlapped
    #      100% with NEXT strip's Stage 1 (W0+W1) AND NEXT strip's GEMM!
    #    - Finish (main_stream): fused float4 2-way BF16 add (~0.038 ms)
    # =========================================================================

    def rs2_input_view(
        self, slot_idx: int, shard_shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Zero-copy staging buffer [8 * S, ...] for strip/microblock `slot_idx`."""
        assert self.has_rs2
        slot = slot_idx % self.rs2_ring_slots
        shard_bytes = 1
        for d in shard_shape:
            shard_bytes *= d
        shard_bytes *= _dtype_itemsize(dtype)
        assert shard_bytes <= self.rs2_shard_cap
        slot_off = slot * self.rs2_slot_bytes
        full_shape = (8 * shard_shape[0],) + tuple(shard_shape[1:])
        return (
            self.rs2_local_u8[slot_off : slot_off + 8 * shard_bytes]
            .view(dtype)
            .view(full_shape)
        )

    def wait_rs2_slot_free(
        self, slot_idx: int, stream: torch.cuda.Stream | None = None
    ) -> None:
        """Ensure W0, W1, and N neighbors finished reading `slot_idx` before writing it."""
        assert self.has_rs2
        slot = slot_idx % self.rs2_ring_slots
        prev_gen = self._rs2_last_gen[slot]
        if prev_gen <= 0:
            return
        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        fbase = slot * 5
        ev_w0 = self.rs2_peer_evs[self.nb_w0][slot]
        ev_w1 = self.rs2_peer_evs[self.nb_w1][slot]
        ev_n = self.rs2_peer_evs[self.nb_n][slot]
        self.rs2_fence.wait_peer(self.nb_w0, fbase + 2, prev_gen)
        self.rs2_fence.wait_peer(self.nb_w1, fbase + 2, prev_gen)
        self.rs2_fence.wait_peer(self.nb_n, fbase + 4, prev_gen)
        self._wait(cur, ev_w0[3])
        self._wait(cur, ev_w1[3])
        self._wait(cur, ev_n[5])

    def launch_rs2_stage1(
        self,
        input_: torch.Tensor,
        slot_idx: int | None = None,
        stream: torch.cuda.Stream | None = None,
        input_is_staged: bool = False,
    ) -> tuple[int, int, int, tuple[int, ...], torch.dtype]:
        """Launch Stage 1 (W0+W1 only, 0 SMs, 4S/link) of (4:4:1) 2-Stage Zero-SM RS.

        Caller MUST run `run_rs2_mid_and_launch_stage2` on the returned handle
        before launching the NEXT Stage 1 (since s1_recv is shared & serialized via stream).
        """
        assert self.has_rs2
        assert not self._rs2_s1_inflight, (
            "Previous RS2 Stage 1 must run midpoint before next Stage 1"
        )
        assert input_.is_contiguous() and input_.shape[0] % 8 == 0
        shard_shape = (input_.shape[0] // 8,) + tuple(input_.shape[1:])
        shard_bytes = (input_.numel() // 8) * input_.element_size()
        assert shard_bytes <= self.rs2_shard_cap
        half_a = ((shard_bytes // 2) + 15) & ~15
        half_b = shard_bytes - half_a
        assert half_a > 0 and half_b > 0 and 2 * half_a <= self.rs2_shard_cap

        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._rs2_gen += 1
        gen = self._rs2_gen
        slot = (
            slot_idx % self.rs2_ring_slots
            if slot_idx is not None
            else (gen - 1) % self.rs2_ring_slots
        )
        prev_gen = self._rs2_last_gen[slot]
        fbase = slot * 5

        slot_off = slot * self.rs2_slot_bytes
        loc_base = self.rs2_local_ptr.value + slot_off
        p_w0 = self.rs2_peer_ptrs[self.nb_w0] + slot_off
        p_w1 = self.rs2_peer_ptrs[self.nb_w1] + slot_off

        off_relay_w0 = 8 * self.rs2_shard_cap
        off_relay_w1 = 9 * self.rs2_shard_cap
        stride = shard_bytes

        r00 = self.rs2_s1_recv_u8[0, 0].data_ptr()
        r01 = self.rs2_s1_recv_u8[0, 1].data_ptr()
        r10 = self.rs2_s1_recv_u8[1, 0].data_ptr()
        r11 = self.rs2_s1_recv_u8[1, 1].data_ptr()
        r20 = self.rs2_s1_recv_u8[2, 0].data_ptr()
        r21 = self.rs2_s1_recv_u8[2, 1].data_ptr()

        lev = self.rs2_local_evs[slot]
        ev_w0 = self.rs2_peer_evs[self.nb_w0][slot]
        ev_w1 = self.rs2_peer_evs[self.nb_w1][slot]
        s_w0, s_w1 = self.s_w0, self.s_w1
        nb_w0, nb_w1 = self.nb_w0, self.nb_w1
        fence = self.rs2_fence

        self._ev_enter.record(cur)
        s_w0.wait_event(self._ev_enter)
        s_w1.wait_event(self._ev_enter)

        # If caller didn't pre-wait slot free (e.g. non-staged path), guard W0/W1 slot reuse
        if not input_is_staged and prev_gen > 0:
            fence.wait_peer(nb_w0, fbase + 2, prev_gen)
            fence.wait_peer(nb_w1, fbase + 2, prev_gen)
            self._wait(s_w0, ev_w0[3])
            self._wait(s_w0, ev_w1[3])

        if not input_is_staged:
            self._pull(loc_base, input_.data_ptr(), 8 * shard_bytes, s_w0)
        self._ev_staged.record(s_w0)
        s_w1.wait_event(self._ev_staged)
        self._rec(lev[0], s_w0)
        fence.publish(fbase + 0, gen)

        # Hop 1: relay halves FIRST (1.0S -> signals ev_s1_relay immediately for zero bubble!),
        #        then direct full shards (2.0S)
        fence.wait_peer(nb_w0, fbase + 0, gen)
        fence.wait_peer(nb_w1, fbase + 0, gen)
        self._wait(s_w0, ev_w0[0])
        self._wait(s_w1, ev_w1[0])

        # s_w0 relays (A-halves for W1 neighbor's r_me and r_opp)
        self._pull(loc_base + off_relay_w0, p_w0 + self.r_w1_me * stride, half_a, s_w0)
        self._pull(
            loc_base + off_relay_w0 + half_a,
            p_w0 + self.r_w1_opp * stride,
            half_a,
            s_w0,
        )
        self._rec(lev[1], s_w0)

        # s_w1 relays (B-halves for W0 neighbor's r_me and r_opp)
        self._pull(
            loc_base + off_relay_w1,
            p_w1 + self.r_w0_me * stride + half_a,
            half_b,
            s_w1,
        )
        self._pull(
            loc_base + off_relay_w1 + half_b,
            p_w1 + self.r_w0_opp * stride + half_a,
            half_b,
            s_w1,
        )
        self._rec(lev[2], s_w1)
        fence.publish(fbase + 1, gen)

        # Direct full shards (2.0S per link) run while peers' relay events arrive!
        self._pull(r00, p_w0 + self.r_me * stride, shard_bytes, s_w0)
        self._pull(r01, p_w0 + self.r_opp * stride, shard_bytes, s_w0)
        self._pull(r10, p_w1 + self.r_me * stride, shard_bytes, s_w1)
        self._pull(r11, p_w1 + self.r_opp * stride, shard_bytes, s_w1)

        # Hop 2: pull diagonal peer (h^3)'s halves (1.0S per link)
        fence.wait_peer(nb_w0, fbase + 1, gen)
        fence.wait_peer(nb_w1, fbase + 1, gen)

        self._wait(s_w0, ev_w0[2])
        self._pull(r20 + half_a, p_w0 + off_relay_w1, half_b, s_w0)
        self._pull(r21 + half_a, p_w0 + off_relay_w1 + half_b, half_b, s_w0)

        self._wait(s_w1, ev_w1[1])
        self._pull(r20, p_w1 + off_relay_w0, half_a, s_w1)
        self._pull(r21, p_w1 + off_relay_w0 + half_a, half_a, s_w1)

        ev_l0, ev_l1 = self._rs2_s1_evs[slot]
        ev_l0.record(s_w0)
        ev_l1.record(s_w1)
        s_w0.wait_event(ev_l1)
        self._rec(lev[3], s_w0)
        fence.publish(fbase + 2, gen)

        self._rs2_last_gen[slot] = gen
        self._rs2_s1_inflight = True
        return (slot, gen, prev_gen, shard_bytes, shard_shape, input_.dtype)

    def run_rs2_mid_and_launch_stage2(
        self,
        handle1: tuple[int, int, int, int, tuple[int, ...], torch.dtype],
        stream: torch.cuda.Stream | None = None,
    ) -> tuple[int, int, int, int, tuple[int, ...], torch.dtype]:
        """Run fused 4-way intra-plane sum on `stream` (~0.10 ms) and launch Stage 2
        1S cross-plane pull on `s_n` (0 SMs, ~0.73 ms)!"""
        slot, gen, prev_gen, shard_bytes, shard_shape, dtype = handle1
        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        ev_l0, ev_l1 = self._rs2_s1_evs[slot]
        cur.wait_event(ev_l0)
        cur.wait_event(ev_l1)

        # Ensure N peer finished reading s2_opp[slot] from previous generation before overwriting!
        fbase = slot * 5
        ev_n = self.rs2_peer_evs[self.nb_n][slot]
        if prev_gen > 0:
            self.rs2_fence.wait_peer(self.nb_n, fbase + 4, prev_gen)
            self._wait(cur, ev_n[5])

        slot_off = slot * self.rs2_slot_bytes
        loc_base = self.rs2_local_ptr.value + slot_off
        off_s2_opp = 10 * self.rs2_shard_cap
        in0_ptr = loc_base + self.r_me * shard_bytes
        in1_ptr = loc_base + self.r_opp * shard_bytes
        out0_ptr = self.rs2_s2_me_u8[slot].data_ptr()
        out1_ptr = loc_base + off_s2_opp
        n_elems = shard_bytes // _dtype_itemsize(dtype)

        mixed = self.rs2_hybrid and dtype == torch.bfloat16
        if mixed:
            from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.rs2_hybrid import (
                reduce4,
            )

            reduce4(in0_ptr, self.rs2_s1_recv_u8, out0_ptr, n_elems, cur, 0)
            reduce4(in1_ptr, self.rs2_s1_recv_u8, out1_ptr, n_elems, cur, 1)
        elif self._rlib is not None and dtype == torch.bfloat16 and (n_elems & 7) == 0:
            rc = self._rlib.ce_bf16_sum4_2tgt(
                ctypes.c_void_p(in0_ptr),
                ctypes.c_void_p(in1_ptr),
                ctypes.c_void_p(self.rs2_s1_recv_u8[0, 0].data_ptr()),
                ctypes.c_void_p(self.rs2_s1_recv_u8[0, 1].data_ptr()),
                ctypes.c_void_p(self.rs2_s1_recv_u8[1, 0].data_ptr()),
                ctypes.c_void_p(self.rs2_s1_recv_u8[1, 1].data_ptr()),
                ctypes.c_void_p(self.rs2_s1_recv_u8[2, 0].data_ptr()),
                ctypes.c_void_p(self.rs2_s1_recv_u8[2, 1].data_ptr()),
                ctypes.c_void_p(out0_ptr),
                ctypes.c_void_p(out1_ptr),
                n_elems,
                ctypes.c_void_p(cur.cuda_stream),
            )
            _chk(rc, "ce_bf16_sum4_2tgt")
        else:
            with torch.cuda.stream(cur):
                in0 = self.rs2_local_u8[
                    slot_off + self.r_me * shard_bytes : slot_off
                    + (self.r_me + 1) * shard_bytes
                ].view(dtype)
                in1 = self.rs2_local_u8[
                    slot_off + self.r_opp * shard_bytes : slot_off
                    + (self.r_opp + 1) * shard_bytes
                ].view(dtype)
                r0 = self.rs2_s1_recv_u8[:, 0, :shard_bytes].view(dtype)
                r1 = self.rs2_s1_recv_u8[:, 1, :shard_bytes].view(dtype)
                o0 = self.rs2_s2_me_u8[slot, :shard_bytes].view(dtype)
                o1 = self.rs2_local_u8[
                    slot_off + off_s2_opp : slot_off + off_s2_opp + shard_bytes
                ].view(dtype)
                torch.sum(r0, dim=0, dtype=dtype, out=o0)
                o0.add_(in0)
                torch.sum(r1, dim=0, dtype=dtype, out=o1)
                o1.add_(in1)

        self._rs2_s1_inflight = False

        # Signal N neighbor & launch Stage 2 (1S pull on s_n, 0 SMs!)
        lev = self.rs2_local_evs[slot]
        self._rec(lev[4], cur)
        self.rs2_fence.publish(fbase + 3, gen)

        self.rs2_fence.wait_peer(self.nb_n, fbase + 3, gen)
        self._wait(self.s_n, ev_n[4])
        if self._rs2_s2_consumed_ready[slot]:
            self.s_n.wait_event(self._rs2_s2_consumed_evs[slot])
        p_n = self.rs2_peer_ptrs[self.nb_n] + slot_off
        self._pull(
            self.rs2_s2_recv_u8[slot].data_ptr(),
            p_n + off_s2_opp,
            shard_bytes * (2 if mixed else 1),
            self.s_n,
        )
        self._rs2_s2_evs[slot].record(self.s_n)
        self._rec(lev[5], self.s_n)
        self.rs2_fence.publish(fbase + 4, gen)

        if mixed:
            return slot, gen, prev_gen, shard_bytes * 2, shard_shape, torch.float32
        return handle1

    def finish_rs2_stage2(
        self,
        handle2: tuple[int, int, int, int, tuple[int, ...], torch.dtype],
        output: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Wait for Stage 2 N-pull and run fused 2-way BF16 add into `output` (~0.038 ms)."""
        slot, _gen, _prev_gen, shard_bytes, _shard_shape, dtype = handle2
        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        cur.wait_event(self._rs2_s2_evs[slot])

        n_elems = shard_bytes // _dtype_itemsize(dtype)
        if self._rlib is not None and dtype == torch.bfloat16 and (n_elems & 7) == 0:
            rc = self._rlib.ce_bf16_add2(
                ctypes.c_void_p(self.rs2_s2_me_u8[slot].data_ptr()),
                ctypes.c_void_p(self.rs2_s2_recv_u8[slot].data_ptr()),
                ctypes.c_void_p(output.data_ptr()),
                n_elems,
                ctypes.c_void_p(cur.cuda_stream),
            )
            _chk(rc, "ce_bf16_add2")
        else:
            with torch.cuda.stream(cur):
                a = self.rs2_s2_me_u8[slot, :shard_bytes].view(dtype).view_as(output)
                b = self.rs2_s2_recv_u8[slot, :shard_bytes].view(dtype).view_as(output)
                torch.add(a, b, out=output)
        self._rs2_s2_consumed_evs[slot].record(cur)
        self._rs2_s2_consumed_ready[slot] = True
        return output

    # =========================================================================
    # 3. 100% ZERO-SM 12-OP 3D-HYPERCUBE (4:4:4) PULL-ONLY A2A REDUCE-SCATTER
    # =========================================================================

    def a2a_rs_input_view(
        self, slot_idx: int, shard_shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        assert self.has_a2a
        slot = slot_idx % self.a2a_ring_slots
        shard_bytes = 1
        for d in shard_shape:
            shard_bytes *= d
        shard_bytes *= _dtype_itemsize(dtype)
        assert shard_bytes <= self.a2a_shard_cap
        slot_off = slot * self.a2a_slot_bytes
        full_shape = (8 * shard_shape[0],) + tuple(shard_shape[1:])
        return (
            self.a2a_local_u8[slot_off : slot_off + 8 * shard_bytes]
            .view(dtype)
            .view(full_shape)
        )

    def wait_a2a_slot_free(
        self, slot_idx: int, stream: torch.cuda.Stream | None = None
    ) -> None:
        assert self.has_a2a
        slot = slot_idx % self.a2a_ring_slots
        if self._a2a_gen < self.a2a_ring_slots:
            return
        prev_gen = self._a2a_gen - self.a2a_ring_slots + 1
        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        fbase = slot * 4
        ev_w0 = self.a2a_peer_evs[self.nb_w0][slot]
        ev_w1 = self.a2a_peer_evs[self.nb_w1][slot]
        ev_n = self.a2a_peer_evs[self.nb_n][slot]
        self.a2a_fence.wait_peer(self.nb_w0, fbase + 3, prev_gen)
        self.a2a_fence.wait_peer(self.nb_w1, fbase + 3, prev_gen)
        self.a2a_fence.wait_peer(self.nb_n, fbase + 3, prev_gen)
        self._wait(cur, ev_w0[6])
        self._wait(cur, ev_w1[6])
        self._wait(cur, ev_n[6])

    def launch_zero_sm_a2a_rs(
        self,
        input_: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
        input_is_staged: bool = False,
    ) -> tuple[int, int, tuple[int, ...], torch.dtype]:
        assert self.has_a2a
        assert input_.is_contiguous() and input_.shape[0] % 8 == 0
        shard_shape = (input_.shape[0] // 8,) + tuple(input_.shape[1:])
        shard_bytes = (input_.numel() // 8) * input_.element_size()
        assert shard_bytes <= self.a2a_shard_cap

        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        self._a2a_gen += 1
        gen = self._a2a_gen
        slot = (gen - 1) % self.a2a_ring_slots
        fbase = slot * 4

        slot_off = slot * self.a2a_slot_bytes
        loc_base = self.a2a_local_ptr.value + slot_off
        p_w0 = self.a2a_peer_ptrs[self.nb_w0] + slot_off
        p_w1 = self.a2a_peer_ptrs[self.nb_w1] + slot_off
        p_n = self.a2a_peer_ptrs[self.nb_n] + slot_off

        fwd_base_off = 8 * self.a2a_shard_cap
        stride = shard_bytes
        h2r = self.h2r

        def inp_off(dst_h: int) -> int:
            return h2r[dst_h] * stride

        def fwd_off(idx: int) -> int:
            return fwd_base_off + idx * self.a2a_shard_cap

        recv_ptrs = [self.a2a_recv_u8[slot, k].data_ptr() for k in range(7)]

        lev = self.a2a_local_evs[slot]
        ev_w0 = self.a2a_peer_evs[self.nb_w0][slot]
        ev_w1 = self.a2a_peer_evs[self.nb_w1][slot]
        ev_n = self.a2a_peer_evs[self.nb_n][slot]

        s_w0, s_w1, s_n = self.s_w0, self.s_w1, self.s_n
        nb_w0, nb_w1, nb_n = self.nb_w0, self.nb_w1, self.nb_n
        fence = self.a2a_fence
        h = self.h

        self._ev_enter.record(cur)
        s_w0.wait_event(self._ev_enter)
        s_w1.wait_event(self._ev_enter)
        s_n.wait_event(self._ev_enter)

        prev_gen = gen - self.a2a_ring_slots
        if prev_gen > 0:
            fence.wait_peer(nb_w0, fbase + 3, prev_gen)
            fence.wait_peer(nb_w1, fbase + 3, prev_gen)
            fence.wait_peer(nb_n, fbase + 3, prev_gen)
            self._wait(s_w0, ev_w0[6])
            self._wait(s_w0, ev_w1[6])
            self._wait(s_w0, ev_n[6])

        if not input_is_staged:
            self._pull(loc_base, input_.data_ptr(), 8 * shard_bytes, s_w0)
        self._ev_staged.record(s_w0)
        s_w1.wait_event(self._ev_staged)
        s_n.wait_event(self._ev_staged)
        self._rec(lev[0], s_w0)
        fence.publish(fbase + 0, gen)

        fence.wait_peer(nb_w0, fbase + 0, gen)
        fence.wait_peer(nb_w1, fbase + 0, gen)
        fence.wait_peer(nb_n, fbase + 0, gen)
        self._wait(s_w0, ev_w0[0])
        self._wait(s_w1, ev_w1[0])
        self._wait(s_n, ev_n[0])

        self._pull(loc_base + fwd_off(0), p_w0 + inp_off(h ^ 4), shard_bytes, s_w0)
        self._rec(lev[1], s_w0)
        self._pull(loc_base + fwd_off(1), p_w0 + inp_off(h ^ 6), shard_bytes, s_w0)
        self._rec(lev[2], s_w0)
        self._pull(loc_base + fwd_off(2), p_w0 + inp_off(h ^ 2), shard_bytes, s_w0)
        self._rec(lev[3], s_w0)
        self._pull(recv_ptrs[0], p_w0 + inp_off(h), shard_bytes, s_w0)

        self._pull(loc_base + fwd_off(3), p_w1 + inp_off(h ^ 4), shard_bytes, s_w1)
        self._rec(lev[4], s_w1)
        self._pull(recv_ptrs[1], p_w1 + inp_off(h), shard_bytes, s_w1)

        self._pull(recv_ptrs[3], p_n + inp_off(h), shard_bytes, s_n)
        fence.publish(fbase + 1, gen)

        fence.wait_peer(nb_w1, fbase + 1, gen)
        fence.wait_peer(nb_n, fbase + 1, gen)

        self._wait(s_w1, ev_w1[2])
        self._pull(loc_base + fwd_off(4), p_w1 + fwd_off(1), shard_bytes, s_w1)
        self._rec(lev[5], s_w1)
        self._wait(s_w1, ev_w1[3])
        self._pull(recv_ptrs[2], p_w1 + fwd_off(2), shard_bytes, s_w1)

        self._wait(s_n, ev_n[1])
        self._pull(recv_ptrs[4], p_n + fwd_off(0), shard_bytes, s_n)
        self._wait(s_n, ev_n[4])
        self._pull(recv_ptrs[5], p_n + fwd_off(3), shard_bytes, s_n)
        fence.publish(fbase + 2, gen)

        fence.wait_peer(nb_n, fbase + 2, gen)
        self._wait(s_n, ev_n[5])
        self._pull(recv_ptrs[6], p_n + fwd_off(4), shard_bytes, s_n)

        ev0, ev1, ev2 = self._a2a_done_evs[slot]
        ev0.record(s_w0)
        ev1.record(s_w1)
        ev2.record(s_n)
        s_n.wait_event(ev0)
        s_n.wait_event(ev1)
        self._rec(lev[6], s_n)
        fence.publish(fbase + 3, gen)

        return (slot, shard_bytes, shard_shape, input_.dtype)

    def finish_zero_sm_a2a_rs(
        self,
        handle: tuple[int, int, tuple[int, ...], torch.dtype],
        output: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        slot, shard_bytes, shard_shape, dtype = handle
        cur = stream if stream is not None else torch.cuda.current_stream(self.device)
        ev0, ev1, ev2 = self._a2a_done_evs[slot]
        cur.wait_event(ev0)
        cur.wait_event(ev1)
        cur.wait_event(ev2)

        slot_off = slot * self.a2a_slot_bytes
        self_off = slot_off + self.rank * shard_bytes
        elem_sz = _dtype_itemsize(dtype)
        n_elems = shard_bytes // elem_sz
        if self._rlib is not None and dtype == torch.bfloat16 and (n_elems & 7) == 0:
            rc = self._rlib.ce_bf16_sum8(
                ctypes.c_void_p(self.a2a_local_ptr.value + self_off),
                ctypes.c_void_p(self.a2a_recv_u8[slot, 0].data_ptr()),
                ctypes.c_void_p(output.data_ptr()),
                n_elems,
                self.a2a_shard_cap // elem_sz,
                ctypes.c_void_p(cur.cuda_stream),
            )
            _chk(rc, "ce_bf16_sum8")
        else:
            self_t = (
                self.a2a_local_u8[self_off : self_off + shard_bytes]
                .view(dtype)
                .view(shard_shape)
            )
            r7 = (
                self.a2a_recv_u8[slot, :, :shard_bytes]
                .view(dtype)
                .view((7,) + shard_shape)
            )
            with torch.cuda.stream(cur):
                torch.sum(r7, dim=0, dtype=dtype, out=output)
                output.add_(self_t)
        return output

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        torch.cuda.synchronize(self.device)
        rt = cudart()
        for ev in self._opened_evs:
            rt.cudaEventDestroy(ev)
        for ev_group in (self.ag_local_evs, self.rs2_local_evs, self.a2a_local_evs):
            for slot_evs in ev_group:
                for ev in slot_evs:
                    rt.cudaEventDestroy(ev)
        for ptr in self._opened_mem_ptrs:
            rt.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
        if self.ag_local_ptr.value:
            rt.cudaFree(self.ag_local_ptr)
        if self.rs2_local_ptr.value:
            rt.cudaFree(self.rs2_local_ptr)
        if self.a2a_local_ptr.value:
            rt.cudaFree(self.a2a_local_ptr)
        self.ag_fence.close()
        if self.rs2_fence is not None:
            self.rs2_fence.close()
        if self.a2a_fence is not None:
            self.a2a_fence.close()
