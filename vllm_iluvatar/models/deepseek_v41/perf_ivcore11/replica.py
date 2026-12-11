# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) optional EP16 hot-28 live expert replica placement.

Activated only when ``VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN`` points to a learned
JSON placement plan. Uses ``dsv41_kernels.ivcore11.replica.replica_choose`` and
unmodified upstream ``ixmm`` origin/master (dispatch v2, V4 FC1, swiglu_quant,
canonical combine v1).
"""

from __future__ import annotations

import ctypes
import json
import re
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from vllm_iluvatar import envs

from . import load_ivcore11_kernels
from .w13_v4 import pack_inplace

_PLAN: dict[str, Any] | None = None
_SELECTED: set[int] = set()
_BINDINGS: dict[int, tuple[int, tuple[Any, ...]]] = {}
_ORIGINALS: dict[int, Any] = {}
_ARENA: ReplicaArena | None = None


def _ensure_plan() -> dict[str, Any] | None:
    global _PLAN, _SELECTED
    path = envs.VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN
    if not path:
        return None
    if _PLAN is None:
        _PLAN = json.loads(Path(path).read_text(encoding="utf-8"))
        _SELECTED = set(_PLAN["layers"])
    return _PLAN


def replica_enabled() -> bool:
    return bool(envs.VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN)


def which_layer(name: str) -> int | None:
    if _ensure_plan() is None:
        return None
    m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    return int(m.group(1)) if m and int(m.group(1)) in _SELECTED else None


def allocate_weight(
    layer: Any, group: str, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    name = getattr(layer, "layer_name", "")
    if (
        which_layer(name) is None
        or len(shape) != 3
        or shape[0] != 24
        or group not in ("w13", "w2")
    ):
        return torch.empty(shape, dtype=dtype)
    w = torch.empty((28, *shape[1:]), dtype=dtype)
    setattr(layer, "_iv11_replica_" + group, w)
    return w[:24]


def _pack_pair_routes(
    full_ids: torch.Tensor, chunks: tuple[int, int], padded: torch.Tensor
) -> torch.Tensor:
    left, right = chunks
    if (
        left == 6
        and right == 6
        and full_ids.dtype == torch.int32
        and full_ids.is_contiguous()
    ):
        return full_ids
    padded.fill_(-1)
    if left:
        padded[:left].copy_(full_ids[:left])
    if right:
        padded[6 : 6 + right].copy_(full_ids[left:])
    return padded


class _ByteView:
    def __init__(self, address: int, size: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "strides": None,
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


class ReplicaArena:
    def __init__(self, group: Any, device: torch.device, view: Any = _ByteView) -> None:
        from ixmm import comm
        from ixmm._C import swiglu_quant as _ixmm_sq
        from ixmm.comm import dispatch_low_latency_v2 as dispatch
        from ixmm.comm._nvshmem_host import nvshmem_host
        from ixmm.comm.groupgemm_combine_token import (
            groupgemm_combine_token_w4i_a8i_bf16 as combine,
        )
        from ixmm.comm.groupgemm_combine_token import (
            groupgemm_combine_token_workspace_size as comb_size,
        )
        from ixmm.gemm.i4_i8_fp16 import gemm_i4_i8_fp16_graph_group_v4 as fc1_v4

        iv11 = load_ivcore11_kernels()
        if iv11 is None:
            raise RuntimeError(
                "EP16 hot-28 replica planner requires dsv41_kernels.ivcore11"
            )
        if group.world_size != 16:
            raise RuntimeError(f"ReplicaArena requires EP=16, got {group.world_size}")

        self.iv11 = iv11
        self.rank = int(group.rank_in_group)
        self.control = group.cpu_group
        self.dispatch = dispatch
        self.combine = combine
        self.ixmm_swiglu = _ixmm_sq
        self.fc1_v4 = fc1_v4

        def new(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        rows = 28 * 16 * 6
        ds = int(dispatch.dispatch_low_latency_v2_workspace_size(6, 5120, 16, 28, 6))
        cs = int(comb_size(rows, 5120, 6, 6))
        size = ds + cs + 6 * 4096
        torch.cuda.synchronize()
        dist.barrier(group=self.control)
        self.addr = comm.shmem_alloc(size)
        self.base = torch.as_tensor(view(self.addr, size), device=device)
        off = (-self.addr) % 4096
        co = off + (ds + 4095) // 4096 * 4096
        wo = co + (cs + 4095) // 4096 * 4096
        self.dw = self.base[off : off + ds].view(torch.int8)
        self.cw = self.base[co : co + cs].view(torch.int8)
        self.mail = self.base[wo : wo + 8192].view(torch.int32)
        self.mail.zero_()

        ptr = nvshmem_host().nvshmem_ptr
        ptr.argtypes = (ctypes.c_void_p, ctypes.c_int)
        ptr.restype = ctypes.c_void_p
        pointers = [ptr(self.mail.data_ptr(), i) for i in range(16)]
        if not all(pointers):
            raise RuntimeError("nvshmem_ptr returned null for replica mailbox")
        self.peers = torch.tensor(pointers, device=device, dtype=torch.int64)
        self.epoch = new((1,), torch.int32)
        self.err = new((1,), torch.int32)

        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        base_rank = self.rank & ~1
        topology_ok = (
            tuple(tp.ranks) == tuple(group.ranks[base_rank : base_rank + 2])
            and self.rank % 2 == tp.rank_in_group
        )
        membership = [None] * group.world_size
        dist.all_gather_object(membership, topology_ok, group=self.control)
        self.use_pair_routes = all(membership)

        self.ids = new((6, 6), torch.int32)
        self.padded_routes = new((12, 6), torch.int32)
        self.scale = new(6, torch.float32)
        self.raw = new((rows, 5120), torch.int8)
        self.ss = new(rows, torch.float32)
        self.nat = new((28, 3), torch.int32)
        self.nat[:, 2] = torch.arange(28, device=device)
        self.hot = self.nat.clone()
        self.route = new(rows, torch.int32)
        self.h = new((rows, 4608), torch.bfloat16)
        self.act = new((rows, 2304), torch.int8)
        self.sa = new(rows, torch.float32)
        self.count = new(28, torch.int32)
        self.out = new((6, 5120), torch.bfloat16)
        dispatch.dispatch_low_latency_v2_init(self.dw)
        torch.cuda.synchronize()
        dist.barrier(group=self.control)

    def exchange(self, buf: torch.Tensor, inv: dict[str, Any]) -> None:
        destinations = inv["copies"]
        pending, incoming, outgoing = [], [], []
        for slot, logical in enumerate(destinations[self.rank]):
            owner = logical // 24
            remote = dist.get_global_rank(self.control, owner)
            take = torch.empty(buf.shape[1:], dtype=buf.dtype, device="cpu")
            pending.append(
                dist.irecv(take, src=remote, group=self.control, tag=slot + 31)
            )
            incoming.append(take)
        for receiver, copies in enumerate(destinations):
            for slot, logical in enumerate(copies):
                if logical // 24 != self.rank:
                    continue
                give = buf[logical % 24].detach().contiguous().cpu()
                outgoing.append(give)
                remote = dist.get_global_rank(self.control, receiver)
                pending.append(
                    dist.isend(give, dst=remote, group=self.control, tag=slot + 31)
                )
        for work in pending:
            work.wait()
        for slot, value in enumerate(incoming):
            buf[24 + slot].copy_(value)

    def plan(
        self,
        entry: tuple[Any, ...],
        ids: torch.Tensor,
        full_ids: torch.Tensor | None,
        chunks: tuple[int, int] | None,
    ) -> torch.Tensor:
        inv = entry[0]
        pair_mode = bool(
            self.use_pair_routes and full_ids is not None and chunks is not None
        )
        source = (
            _pack_pair_routes(full_ids, chunks, self.padded_routes)
            if pair_mode
            else ids
        )
        self.iv11.ep_comm.replica_choose(
            source,
            self.ids,
            inv,
            self.peers,
            self.mail,
            self.epoch,
            self.err,
            self.rank,
            pair_mode,
        )
        return self.ids

    def start(self, hidden: torch.Tensor, ids: torch.Tensor) -> None:
        self.dispatch.dispatch_low_latency_v2_send_a8i(
            hidden, self.scale, ids, self.dw, 28
        )

    def finish(
        self, entry: tuple[Any, ...], ids: torch.Tensor, gates: torch.Tensor
    ) -> torch.Tensor:
        _, w, ws, v, vs = entry
        self.dispatch.dispatch_low_latency_v2_recv_a8i(
            self.raw,
            self.ss,
            self.nat,
            self.route,
            self.dw,
            6,
            num_tokens_per_expert=self.count,
            hot_first_group_layout=self.hot,
        )
        self.fc1_v4(self.raw, w, self.ss, ws, self.hot, self.h)
        self.ixmm_swiglu(self.h, self.hot, self.act, self.sa, 0, 10.0)
        self.combine(
            self.act,
            self.sa,
            v,
            vs,
            self.hot,
            self.route,
            ids,
            gates,
            self.out,
            self.cw,
        )
        return self.out


def attach(layers: dict[str, Any], ep: Any, lookup: Any, view: Any = _ByteView) -> None:
    global _ARENA
    plan = _ensure_plan()
    if plan is None or _ARENA is not None:
        return
    active_layers = []
    for name, (routed, _compute, _loaded) in layers.items():
        idx = which_layer(name)
        state = lookup(routed)
        if idx is not None and state is not None:
            active_layers.append((idx, routed, state))
    if len(active_layers) != len(_SELECTED):
        return
    for i, layer, state in sorted(active_layers, key=lambda x: x[0]):
        original = state.weights
        w = getattr(layer, "_iv11_replica_w13", None)
        v = getattr(layer, "_iv11_replica_w2", None)
        if w is None or v is None:
            return
        if _ARENA is None:
            _ARENA = ReplicaArena(ep, w.device, view)
        inv = plan["plans"][str(i)]
        _ARENA.exchange(w, inv)
        _ARENA.exchange(v, inv)
        pack_inplace(
            w, original.w13_weight_scale, name=getattr(layer, "layer_name", "")
        )

        def _scales(
            a: torch.Tensor, arena: ReplicaArena = _ARENA, inv_map: dict[str, Any] = inv
        ) -> torch.Tensor:
            dest = torch.empty((28, *a.shape[1:]), device=a.device, dtype=a.dtype)
            dest[:24].copy_(a)
            arena.exchange(dest, inv_map)
            return dest

        entry = (
            torch.tensor(inv["table"], dtype=torch.int32, device=w.device),
            w,
            _scales(original.w13_weight_scale),
            v,
            _scales(original.w2_weight_scale),
        )
        _BINDINGS[id(state)] = (i, entry)
        _ORIGINALS[i] = original
    torch.cuda.synchronize()
    dist.barrier(group=ep.cpu_group)


def refresh() -> None:
    plan = _ensure_plan()
    if plan is None or _ARENA is None:
        return
    for i, entry in sorted(_BINDINGS.values(), key=lambda v: v[0]):
        inv = plan["plans"][str(i)]
        orig = _ORIGINALS[i]
        _ARENA.exchange(entry[1], inv)
        _ARENA.exchange(entry[3], inv)
        for full, source in (
            (entry[2], orig.w13_weight_scale),
            (entry[4], orig.w2_weight_scale),
        ):
            full[:24].copy_(source)
            _ARENA.exchange(full, inv)


def active_entry(
    state: Any, ids: torch.Tensor
) -> tuple[ReplicaArena, tuple[Any, ...]] | None:
    if _ARENA is None or ids.shape != (6, 6) or id(state) not in _BINDINGS:
        return None
    _, entry = _BINDINGS[id(state)]
    return _ARENA, entry
