# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) optional EP16 hot-28 live expert replica placement.

Activated strictly when ``VLLM_ILU_DSV41_PERF=1``,
``VLLM_ILU_DSV41_IVCORE11_BS2=1``, and
``VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN`` points to a learned JSON placement
plan. Uses ``dsv41_kernels.ivcore11.ep_comm.replica_choose`` and upstream
``ixmm`` public APIs (dispatch v2, V4 FC1, ``ixmm.fused.swiglu_quant``,
combine v1).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import re
import weakref
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from vllm_iluvatar.model_executor.layers.fused_moe.ilu_ixmm_ll_decode import (
    get_layer_state,
)

from . import bs2_enabled, bs2_replica_plan_path, load_ivcore11_kernels


def v4_ops_available() -> bool:
    """Return True iff the installed ``ixmm`` exposes V4 FC1 + packing ops."""
    try:
        from ixmm.gemm.i4_i8_fp16 import (
            gemm_i4_i8_fp16_graph_group_v4,
            pack_w4a8_tiled_weight,
        )
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False
    return gemm_i4_i8_fp16_graph_group_v4 is not None and (
        pack_w4a8_tiled_weight is not None
    )


def register_v4_weight(
    w: torch.Tensor, scale: torch.Tensor, *, old_ptr: int | None = None
) -> None:
    """Register an already-V4-packed tensor after BS2 replica storage expansion."""
    if (
        not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or not w.is_contiguous()
        or w.ndim != 3
        or w.dtype != torch.int8
        or w.numel() <= 0
    ):
        raise ValueError(
            "register_v4_weight requires a non-empty contiguous CUDA 3D int8 tensor"
        )
    from vllm_iluvatar.model_executor.layers.fused_moe.experts import (
        ilu_ixmm_w4a8 as w4a8_mod,
    )

    if old_ptr is not None and old_ptr != w.data_ptr():
        w4a8_mod._V4_WEIGHT_REGISTRY.pop(old_ptr, None)
    w4a8_mod._V4_WEIGHT_REGISTRY[w.data_ptr()] = (
        weakref.ref(w),
        scale,
        w._version,
        w4a8_mod._v4_weight_fingerprint(w),
    )


def _iter_layer_moe_kernels(
    layer: Any,
    owner_method: Any = None,
    quant_wrapper: Any = None,
    owner: Any = None,
):
    seen: set[int] = set()
    for holder, attr in (
        (owner_method, "moe_kernel"),
        (quant_wrapper, "moe_kernel"),
        (getattr(layer, "quant_method", None), "moe_kernel"),
        (owner, "_dp_ep_ll_moe_kernel"),
    ):
        kernel = getattr(holder, attr, None) if holder is not None else None
        if kernel is not None and id(kernel) not in seen:
            seen.add(id(kernel))
            yield kernel


def rebind_layer_weights(
    layer: Any,
    state: Any = None,
    *,
    owner_method: Any = None,
    quant_wrapper: Any = None,
    owner: Any = None,
    w13_weight: torch.Tensor | None = None,
    w2_weight: torch.Tensor | None = None,
    old_w13_ptr: int | None = None,
) -> Any:
    """Propagate expanded replica weights across MoEWeights views and V4 registry.

    Keeps mainline ``IxmmLLLayerState`` frozen by writing a replaced state back
    onto ``layer._ilu_ixmm_ll_state`` rather than mutating the dataclass.
    """
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_compute_backend import (  # noqa: E501
        MoEWeights,
    )

    updates: dict[str, Any] = {}
    if w13_weight is not None:
        updates["w13_weight"] = w13_weight
    if w2_weight is not None:
        updates["w2_weight"] = w2_weight
    if not updates:
        return state

    new_state = state
    if state is not None and isinstance(getattr(state, "weights", None), MoEWeights):
        new_state = replace(state, weights=replace(state.weights, **updates))
        layer._ilu_ixmm_ll_state = new_state

    if owner_method is not None and isinstance(
        getattr(owner_method, "_runtime_weights", None), MoEWeights
    ):
        owner_method._runtime_weights = replace(
            owner_method._runtime_weights, **updates
        )

    nvsm_weights = getattr(layer, "_ilu_ixmm_ll_nvsm_weights", None)
    if isinstance(nvsm_weights, MoEWeights):
        layer._ilu_ixmm_ll_nvsm_weights = replace(nvsm_weights, **updates)

    for kernel in _iter_layer_moe_kernels(layer, owner_method, quant_wrapper, owner):
        fused_experts = getattr(kernel, "fused_experts", None)
        if fused_experts is not None and isinstance(
            getattr(fused_experts, "weights", None), MoEWeights
        ):
            fused_experts.weights = replace(fused_experts.weights, **updates)

    if (
        new_state is not None
        and getattr(new_state, "v4_packed", False)
        and w13_weight is not None
        and w13_weight.is_cuda
    ):
        register_v4_weight(
            w13_weight, new_state.weights.w13_weight_scale, old_ptr=old_w13_ptr
        )
    return new_state


def _plan_content_digest(plan: dict[str, Any], selected: set[int]) -> str:
    """Return a deterministic SHA-256 digest covering all selected layers' copies & tables."""
    canonical = {
        str(layer_id): {
            "copies": plan["plans"][str(layer_id)]["copies"],
            "table": plan["plans"][str(layer_id)]["table"],
        }
        for layer_id in sorted(selected)
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def collect_model_moe_layers(
    model: torch.nn.Module,
) -> dict[str, tuple[Any, Any, Any, Any]]:
    """Discover IXMM-LL-prepared MoE layers on ``model`` without touching common MoE."""
    layers: dict[str, tuple[Any, Any, Any, Any]] = {}
    for name, owner in model.named_modules():
        runner = getattr(owner, "experts", None)
        routed = getattr(runner, "routed_experts", None)
        if routed is None or get_layer_state(routed) is None:
            continue
        quant_wrapper = getattr(runner, "_quant_method", None)
        method = getattr(quant_wrapper, "old_quant_method", quant_wrapper)
        layers[name] = (routed, method, quant_wrapper, owner)
    return layers


def _validate_plan(plan: Any, selected: set[int]) -> bool:
    """Validate placement JSON schema and expert bounds before any GPU/SHMEM alloc."""
    if not isinstance(plan, dict):
        return False
    plans = plan.get("plans")
    if not isinstance(plans, dict) or not selected:
        return False
    for layer_id in selected:
        inv = plans.get(str(layer_id))
        if not isinstance(inv, dict):
            return False
        copies = inv.get("copies")
        table = inv.get("table")
        if (
            not isinstance(copies, list)
            or len(copies) != 16
            or not isinstance(table, list)
            or len(table) != 384
        ):
            return False
        for rank_copies in copies:
            if not isinstance(rank_copies, list) or len(rank_copies) > 4:
                return False
            if any(
                not isinstance(e, int) or isinstance(e, bool) or not (0 <= e < 384)
                for e in rank_copies
            ):
                return False
        if any(not isinstance(t, int) or isinstance(t, bool) for t in table):
            return False
    return True


def _load_plan() -> tuple[dict[str, Any], set[int]] | None:
    if not bs2_enabled():
        return None
    path = bs2_replica_plan_path()
    if not path:
        return None
    try:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
        layers_raw = plan.get("layers")
        if not isinstance(layers_raw, list):
            return None
        selected = {int(layer_id) for layer_id in layers_raw}
    except Exception:
        return None
    if not _validate_plan(plan, selected):
        return None
    return plan, selected


def _which_layer(name: str, selected: set[int]) -> int | None:
    m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    return int(m.group(1)) if m and int(m.group(1)) in selected else None


def _pack_pair_routes(
    full_ids: torch.Tensor, chunks: tuple[int, int], padded: torch.Tensor
) -> torch.Tensor:
    left, right = int(chunks[0]), int(chunks[1])
    if (
        not (0 <= left <= 6)
        or not (0 <= right <= 6)
        or left + right > int(full_ids.shape[0])
    ):
        raise ValueError(
            f"Invalid pair route chunks {chunks} for full_ids shape {tuple(full_ids.shape)}"
        )
    if (
        left == 6
        and right == 6
        and int(full_ids.shape[0]) == 12
        and full_ids.dtype == torch.int32
        and full_ids.is_contiguous()
    ):
        return full_ids
    padded.fill_(-1)
    if left:
        padded[:left].copy_(full_ids[:left])
    if right:
        padded[6 : 6 + right].copy_(full_ids[left : left + right])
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


def _resolve_nvshmem_peer_ptr(local_addr: int, peer_rank: int) -> int:
    """Resolve remote PE virtual address without mutating shared ctypes prototypes."""
    from ixmm.comm._nvshmem_host import nvshmem_host

    lib = nvshmem_host()
    sym_addr = ctypes.cast(lib.nvshmem_ptr, ctypes.c_void_p).value
    if not sym_addr:
        raise RuntimeError("nvshmem_ptr symbol missing from libnvshmem_host")
    fn = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)(sym_addr)
    peer = fn(ctypes.c_void_p(local_addr), int(peer_rank))
    if not peer:
        raise RuntimeError(f"nvshmem_ptr returned null for peer rank {peer_rank}")
    return int(peer)


class ReplicaArena:
    """Symmetric workspace and scratch owned by one ``ReplicaController``."""

    def __init__(
        self,
        group: Any,
        device: torch.device,
        *,
        hidden: int,
        intermediate: int,
        limit: float,
        warmup_w2: torch.Tensor | None = None,
        warmup_w2_scale: torch.Tensor | None = None,
        warmup_w2_shape: tuple[int, ...] | None = None,
        warmup_w2_dtype: torch.dtype | None = None,
        warmup_w2_scale_shape: tuple[int, ...] | None = None,
        warmup_w2_scale_dtype: torch.dtype | None = None,
        view: Any = _ByteView,
    ) -> None:
        from ixmm import comm
        from ixmm.comm import dispatch_low_latency_v2 as dispatch
        from ixmm.comm.groupgemm_combine_token import (
            groupgemm_combine_token_w4i_a8i_bf16 as combine,
        )
        from ixmm.comm.groupgemm_combine_token import (
            groupgemm_combine_token_workspace_size as comb_size,
        )
        from ixmm.fused.swiglu_quant import swiglu_quant as ixmm_sq
        from ixmm.gemm.i4_i8_fp16 import gemm_i4_i8_fp16_graph_group_v4 as fc1_v4

        iv11 = load_ivcore11_kernels(strict=True)
        if int(group.world_size) != 16:
            raise RuntimeError(f"ReplicaArena requires EP=16, got {group.world_size}")

        self.iv11 = iv11
        self.comm = comm
        self._device = device
        self.rank = int(group.rank_in_group)
        self.control = group.cpu_group
        self.dispatch = dispatch
        self.combine = combine
        self.ixmm_swiglu = ixmm_sq
        self.fc1_v4 = fc1_v4
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.limit = float(limit)
        self.addr: int = 0
        self._closed = False
        self.base: torch.Tensor | None = None
        self.dw: torch.Tensor | None = None
        self.cw: torch.Tensor | None = None
        self.mail: torch.Tensor | None = None

        rows = 28 * 16 * 6
        ds = int(
            dispatch.dispatch_low_latency_v2_workspace_size(6, self.hidden, 16, 28, 6)
        )
        cs = int(comb_size(rows, self.hidden, 6, 6))
        size = ds + cs + 6 * 4096

        # Phase 0: Allocate ALL local scratch and warmup tensors BEFORE any
        # barrier or shmem_alloc, and confirm success across the entire EP group.
        local_err: str | None = None
        w2_buf = warmup_w2
        w2_scale_buf = warmup_w2_scale
        empty_ids: torch.Tensor | None = None
        empty_gates: torch.Tensor | None = None
        try:

            def new(shape, dtype):
                return torch.zeros(shape, dtype=dtype, device=device)

            self.epoch = new((1,), torch.int32)
            self.err = new((1,), torch.int32)
            self.ids = new((6, 6), torch.int32)
            self.padded_routes = new((12, 6), torch.int32)
            self.scale = new((6,), torch.float32)
            self.raw = new((rows, self.hidden), torch.int8)
            self.ss = new((rows,), torch.float32)
            self.nat = new((28, 3), torch.int32)
            self.nat[:, 2] = torch.arange(28, device=device, dtype=torch.int32)
            self.hot = self.nat.clone()
            self.route = new((rows,), torch.int32)
            self.h = new((rows, 2 * self.intermediate), torch.bfloat16)
            self.act = new((rows, self.intermediate), torch.int8)
            self.sa = new((rows,), torch.float32)
            self.count = new((28,), torch.int32)
            self.out = new((6, self.hidden), torch.bfloat16)
            empty_ids = torch.full((6, 6), -1, dtype=torch.int32, device=device)
            empty_gates = torch.zeros((6, 6), dtype=torch.float32, device=device)
            if w2_buf is None:
                if warmup_w2_shape is None or warmup_w2_dtype is None:
                    raise ValueError("warmup_w2 or warmup_w2_shape/dtype is required")
                w2_buf = torch.zeros(
                    warmup_w2_shape, device=device, dtype=warmup_w2_dtype
                )
            if w2_scale_buf is None:
                if warmup_w2_scale_shape is None or warmup_w2_scale_dtype is None:
                    raise ValueError(
                        "warmup_w2_scale or warmup_w2_scale_shape/dtype is required"
                    )
                w2_scale_buf = torch.ones(
                    warmup_w2_scale_shape, device=device, dtype=warmup_w2_scale_dtype
                )
        except Exception as exc:
            local_err = str(exc)

        local_votes: list[Any] = [None] * int(group.world_size)
        dist.all_gather_object(local_votes, local_err is None, group=self.control)
        if not all(local_votes):
            self._closed = True
            raise RuntimeError(
                "ReplicaArena local workspace allocation failed: "
                f"{local_err or 'remote rank failed'}"
            )

        # Phase 1: Collective symmetric heap allocation + alignment consensus.
        torch.cuda.synchronize(device)
        dist.barrier(group=self.control)
        alloc_err: str | None = None
        try:
            self.addr = int(comm.shmem_alloc(size))
        except Exception as exc:
            self.addr = 0
            alloc_err = str(exc)
        off = (-self.addr) % 4096 if self.addr else -1
        alloc_votes: list[Any] = [None] * int(group.world_size)
        dist.all_gather_object(
            alloc_votes, (alloc_err is None and self.addr != 0, off), group=self.control
        )
        if not all(v[0] for v in alloc_votes) or any(
            v[1] != alloc_votes[0][1] for v in alloc_votes
        ):
            # Collectively release symmetric heap only if every rank allocated.
            self.close(collective=all(v[0] for v in alloc_votes))
            raise RuntimeError(
                f"ReplicaArena symmetric shmem_alloc({size}) failed or misaligned "
                f"across EP ranks: {alloc_err or 'remote rank failed'}"
            )

        # Phase 2: Build symmetric views, resolve all 16 NVSHMEM peer pointers,
        # and materialize self.peers under a single collective vote before any
        # device collective kernel is submitted.
        peer_err: str | None = None
        try:
            self.base = torch.as_tensor(view(self.addr, size), device=device)
            co = off + (ds + 4095) // 4096 * 4096
            wo = co + (cs + 4095) // 4096 * 4096
            self.dw = self.base[off : off + ds].view(torch.int8)
            self.cw = self.base[co : co + cs].view(torch.int8)
            self.mail = self.base[wo : wo + 8192].view(torch.int32)
            self.mail.zero_()
            pointers = [
                _resolve_nvshmem_peer_ptr(self.mail.data_ptr(), i) for i in range(16)
            ]
            self.peers = torch.tensor(pointers, device=device, dtype=torch.int64)
        except Exception as exc:
            peer_err = str(exc)
        peer_votes: list[Any] = [None] * int(group.world_size)
        dist.all_gather_object(peer_votes, peer_err is None, group=self.control)
        if not all(peer_votes):
            self.close(collective=True)
            raise RuntimeError(
                "ReplicaArena symmetric view/peer pointer setup failed: "
                f"{peer_err or 'remote rank failed'}"
            )

        # Phase 3: Pure-Python TP membership vote (zero device allocation).
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        base_rank = self.rank & ~1
        topology_ok = (
            tuple(tp.ranks) == tuple(group.ranks[base_rank : base_rank + 2])
            and self.rank % 2 == tp.rank_in_group
        )
        membership: list[Any] = [None] * int(group.world_size)
        dist.all_gather_object(membership, topology_ok, group=self.control)
        self.use_pair_routes = all(membership)

        # Phase 4: Staged collective workspace init & Combine V1 warmup using
        # pre-allocated empty_ids / empty_gates / warmup buffers.
        assert empty_ids is not None and empty_gates is not None
        assert w2_buf is not None and w2_scale_buf is not None
        self._init_and_warmup_workspaces(
            group,
            device,
            dispatch,
            w2_buf,
            w2_scale_buf,
            empty_ids=empty_ids,
            empty_gates=empty_gates,
        )

    def _init_and_warmup_workspaces(
        self,
        group: Any,
        device: torch.device,
        dispatch: Any,
        warmup_w2: torch.Tensor,
        warmup_w2_scale: torch.Tensor,
        *,
        empty_ids: torch.Tensor | None = None,
        empty_gates: torch.Tensor | None = None,
    ) -> None:
        """Staged 3-phase workspace init + Combine V1 warmup with per-stage voting."""

        def _run_stage(
            stage_name: str,
            operation: Callable[[], None],
            *,
            collective_op: bool = False,
            sync_on_close: bool = True,
        ) -> None:
            stage_err: str | None = None
            try:
                operation()
            except Exception as exc:
                stage_err = str(exc)
            stage_votes: list[Any] = [None] * int(group.world_size)
            dist.all_gather_object(stage_votes, stage_err is None, group=self.control)
            if not all(stage_votes):
                # If some ranks submitted a collective NVSHMEM kernel/barrier while
                # others failed before submitting, neither side may block in
                # cudaSynchronize or collective shmem_free.
                partial_collective = collective_op and any(stage_votes)
                self.close(
                    collective=not partial_collective,
                    sync=sync_on_close and not partial_collective,
                )
                raise RuntimeError(
                    f"ReplicaArena {stage_name} failed: "
                    f"{stage_err or 'remote rank failed'}"
                )

        if empty_ids is None:
            empty_ids = torch.full((6, 6), -1, dtype=torch.int32, device=device)
        if empty_gates is None:
            empty_gates = torch.zeros((6, 6), dtype=torch.float32, device=device)

        # Stage 1: dispatch_low_latency_v2_init invokes nvshmemx_barrier_on_stream,
        # so mark collective_op=True to prevent partial-launch close() deadlocks.
        _run_stage(
            "dispatch_init",
            lambda: dispatch.dispatch_low_latency_v2_init(self.dw),
            collective_op=True,
        )

        # Stage 2: Pre-warm Combine V1 outside CUDA Graph capture; confirm every
        # rank submitted the kernel before any rank blocks waiting for its barrier.
        _run_stage(
            "combine warmup launch",
            lambda: self.combine(
                self.act,
                self.sa,
                warmup_w2,
                warmup_w2_scale,
                self.hot,
                self.route,
                empty_ids,
                empty_gates,
                self.out,
                self.cw,
            ),
            collective_op=True,
        )

        # Stage 3: Only after every rank submitted Dispatch init and Combine V1,
        # synchronize the stream and verify completion across the group.
        _run_stage(
            "combine warmup completion",
            lambda: torch.cuda.current_stream(device).synchronize(),
            sync_on_close=False,
        )
        dist.barrier(group=self.control)

    def close(self, *, collective: bool = True, sync: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        if sync and self._device.type == "cuda" and torch.cuda.is_available():
            with suppress(Exception):
                torch.cuda.synchronize(self._device)
        # Clear all tensor views over symmetric memory before releasing it.
        self.dw = None
        self.cw = None
        self.mail = None
        self.base = None
        if self.addr:
            addr = self.addr
            self.addr = 0
            if collective:
                free_fn = getattr(self.comm, "shmem_free", None)
                if callable(free_fn):
                    free_fn(addr)

    def exchange(self, buf: torch.Tensor, inv: dict[str, Any]) -> None:
        destinations = inv["copies"]
        pending, incoming, outgoing = [], [], []
        local_copies: list[tuple[int, int]] = []
        for slot, logical in enumerate(destinations[self.rank]):
            owner = logical // 24
            if owner == self.rank:
                local_copies.append((slot, logical % 24))
                continue
            remote = dist.get_global_rank(self.control, owner)
            take = torch.empty(buf.shape[1:], dtype=buf.dtype, device="cpu")
            pending.append(
                dist.irecv(take, src=remote, group=self.control, tag=slot + 31)
            )
            incoming.append((slot, take))
        for receiver, copies in enumerate(destinations):
            if receiver == self.rank:
                continue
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
        for slot, local_idx in local_copies:
            buf[24 + slot].copy_(buf[local_idx])
        for slot, value in incoming:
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
        self.ixmm_swiglu(self.h, self.hot, self.act, self.sa, 0, self.limit)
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


class ReplicaController:
    """Instance-owned controller binding ``ReplicaArena`` to model layers."""

    def __init__(
        self, ep_group: Any, plan: dict[str, Any], arena: ReplicaArena
    ) -> None:
        self._ep_group = ep_group
        self._plan = plan
        self._arena: ReplicaArena | None = arena
        # Keyed by routed_experts module object (never mutates frozen IxmmLLLayerState).
        self._bindings: dict[int, tuple[int, Any, tuple[Any, ...]]] = {}

    def bind(self, layer_idx: int, routed: Any, entry: tuple[Any, ...]) -> None:
        self._bindings[id(routed)] = (layer_idx, routed, entry)

    def active_entry(
        self, routed: Any, ids: torch.Tensor
    ) -> tuple[ReplicaArena, tuple[Any, ...]] | None:
        if self._arena is None or ids.shape != (6, 6):
            return None
        record = self._bindings.get(id(routed))
        if record is None or record[1] is not routed:
            return None
        return self._arena, record[2]

    def owns_model(self, model: torch.nn.Module) -> bool:
        if not self._bindings:
            return False
        for mod in model.modules():
            rec = self._bindings.get(id(mod))
            if rec is not None and rec[1] is mod:
                return True
        return False

    @torch.inference_mode()
    def refresh(self) -> None:
        if self._arena is None:
            return
        for layer_idx, routed, entry in sorted(
            self._bindings.values(), key=lambda rec: rec[0]
        ):
            state = get_layer_state(routed)
            if state is None:
                continue
            inv = self._plan["plans"][str(layer_idx)]
            self._arena.exchange(entry[1], inv)
            self._arena.exchange(entry[3], inv)
            for full, source in (
                (entry[2], state.weights.w13_weight_scale),
                (entry[4], state.weights.w2_weight_scale),
            ):
                full[:24].copy_(source)
                self._arena.exchange(full, inv)
        torch.cuda.synchronize()
        dist.barrier(group=self._ep_group.cpu_group)

    def close(self, *, collective: bool = True, sync: bool = True) -> None:
        self._bindings.clear()
        if self._arena is not None:
            self._arena.close(collective=collective, sync=sync)
            self._arena = None


def attach_replica_controller(
    layers_or_model: dict[str, Any] | torch.nn.Module,
    ep_group: Any,
    lookup: Any = None,
    *,
    view: Any = _ByteView,
) -> ReplicaController | None:
    """Collectively validate enablement + full plan content, then attach controller.

    Every EP rank always participates in the initial ``all_gather_object`` vote
    (even when BS2 is off or ``VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN`` is empty)
    so asymmetric env/plan configuration across ranks cleanly returns ``None``
    instead of deadlocking in collectives or ``ReplicaArena.exchange()``.
    """
    if lookup is None:
        lookup = get_layer_state

    if isinstance(layers_or_model, torch.nn.Module):
        layers = collect_model_moe_layers(layers_or_model)
    else:
        layers = layers_or_model

    enabled_local = bool(bs2_enabled() and bs2_replica_plan_path())
    loaded = _load_plan() if enabled_local else None
    active_layers: list[tuple[int, Any, Any, Any, Any, Any]] = []
    local_ok = enabled_local and loaded is not None and v4_ops_available()
    plan: dict[str, Any] = {}
    selected: set[int] = set()
    hidden = intermediate = 0
    limit = 10.0
    plan_digest = ""
    if local_ok and loaded is not None:
        plan, selected = loaded
        for name, item in layers.items():
            if isinstance(item, tuple):
                routed = item[0]
                owner_method = item[1] if len(item) > 1 else None
                quant_wrapper = item[2] if len(item) > 2 else None
                owner = item[3] if len(item) > 3 else None
            else:
                routed = item
                owner_method = quant_wrapper = owner = None
            idx = _which_layer(name, selected)
            state = lookup(routed)
            if idx is None or state is None:
                continue
            w13 = state.weights.w13_weight
            w2 = state.weights.w2_weight
            cfg = state.compute.config
            if (
                not state.v4_packed
                or w13.ndim != 3
                or w13.shape[0] != 24
                or w2.ndim != 3
                or w2.shape[0] != 24
                or not w13.is_cuda
            ):
                local_ok = False
                break
            hidden = int(cfg.hidden)
            intermediate = int(cfg.intermediate)
            limit = float(cfg.limit) if cfg.limit is not None else -1.0
            active_layers.append(
                (idx, routed, state, owner_method, quant_wrapper, owner)
            )
        w13 = w2 = None
        if len(active_layers) != len(selected):
            local_ok = False
        elif local_ok:
            plan_digest = _plan_content_digest(plan, selected)

    vote_payload = (
        local_ok,
        tuple(sorted(rec[0] for rec in active_layers)) if local_ok else (),
        plan_digest if local_ok else "",
        hidden if local_ok else 0,
        intermediate if local_ok else 0,
        limit if local_ok else 0.0,
    )
    votes: list[Any] = [None] * int(ep_group.world_size)
    dist.all_gather_object(votes, vote_payload, group=ep_group.cpu_group)
    if not all(v[0] for v in votes) or any(v != votes[0] for v in votes):
        return None
    if not active_layers:
        return None

    active_layers.sort(key=lambda x: x[0])
    first_state = active_layers[0][2]
    dev = first_state.weights.w13_weight.device
    arena = ReplicaArena(
        ep_group,
        dev,
        hidden=hidden,
        intermediate=intermediate,
        limit=limit,
        warmup_w2_shape=(28, *first_state.weights.w2_weight.shape[1:]),
        warmup_w2_dtype=first_state.weights.w2_weight.dtype,
        warmup_w2_scale_shape=(28, *first_state.weights.w2_weight_scale.shape[1:]),
        warmup_w2_scale_dtype=first_state.weights.w2_weight_scale.dtype,
        view=view,
    )
    controller = ReplicaController(ep_group, plan, arena)
    try:
        for (
            layer_idx,
            routed,
            state,
            owner_method,
            quant_wrapper,
            owner,
        ) in active_layers:
            # Expand w13 and w2 sequentially, swapping Parameter.data in place
            # and rebinding every MoEWeights reference immediately so the old
            # 24-expert storage is reclaimed before the next allocation.
            orig_w = state.weights.w13_weight
            old_w_ptr = orig_w.data_ptr()
            w28 = torch.empty(
                (28, *orig_w.shape[1:]), device=orig_w.device, dtype=orig_w.dtype
            )
            w28[:24].copy_(orig_w)
            if isinstance(getattr(routed, "w13_weight", None), torch.nn.Parameter):
                routed.w13_weight.data = w28[:24]
            else:
                routed.w13_weight = torch.nn.Parameter(w28[:24], requires_grad=False)
            state = rebind_layer_weights(
                routed,
                state,
                owner_method=owner_method,
                quant_wrapper=quant_wrapper,
                owner=owner,
                w13_weight=routed.w13_weight,
                old_w13_ptr=old_w_ptr,
            )
            del orig_w
            torch.cuda.empty_cache()

            orig_v = state.weights.w2_weight
            v28 = torch.empty(
                (28, *orig_v.shape[1:]), device=orig_v.device, dtype=orig_v.dtype
            )
            v28[:24].copy_(orig_v)
            if isinstance(getattr(routed, "w2_weight", None), torch.nn.Parameter):
                routed.w2_weight.data = v28[:24]
            else:
                routed.w2_weight = torch.nn.Parameter(v28[:24], requires_grad=False)
            state = rebind_layer_weights(
                routed,
                state,
                owner_method=owner_method,
                quant_wrapper=quant_wrapper,
                owner=owner,
                w2_weight=routed.w2_weight,
            )
            del orig_v
            torch.cuda.empty_cache()

            inv = plan["plans"][str(layer_idx)]
            arena.exchange(w28, inv)
            arena.exchange(v28, inv)

            def _scales(a: torch.Tensor, inv_map: dict[str, Any] = inv) -> torch.Tensor:
                dest = torch.empty((28, *a.shape[1:]), device=a.device, dtype=a.dtype)
                dest[:24].copy_(a)
                arena.exchange(dest, inv_map)
                return dest

            entry = (
                torch.tensor(inv["table"], dtype=torch.int32, device=w28.device),
                w28,
                _scales(state.weights.w13_weight_scale),
                v28,
                _scales(state.weights.w2_weight_scale),
            )
            controller.bind(layer_idx, routed, entry)
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        dist.barrier(group=ep_group.cpu_group)
    except Exception:
        # Unbind hooks and drop views without calling collective shmem_free
        # asymmetrically while peer ranks may be blocked in exchange/barrier.
        controller.close(collective=False)
        raise
    return controller
