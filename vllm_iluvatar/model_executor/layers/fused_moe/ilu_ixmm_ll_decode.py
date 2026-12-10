# SPDX-License-Identifier: Apache-2.0
"""Graph-scoped IXMM low-latency MoE decode and fused TP combine."""

from __future__ import annotations

import os
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import ixformer.distributed as ixfd
import torch
import torch.distributed as dist
from vllm.distributed import get_ep_group, get_tp_group
from vllm.logger import init_logger

from vllm_iluvatar import envs

if TYPE_CHECKING:
    from .experts.ilu_compute_backend import MoEComputeBackend, MoEWeights

logger = init_logger(__name__)

_SUPPORTED_EP_SIZES = (2, 4, 8, 16)
_SUPPORTED_TP_JOIN_SIZES = (2, 4, 8)
# Intersect moe_group_gemm_swiglu_quant widths with Combine V1's K >= 256 rule.
_SUPPORTED_SWIGLU_INTERMEDIATE_SIZES = (256, 512, 1024, 2048, 2304)
_MAX_COMBINE_V1_TOKENS_PER_RANK = 128
_MAX_COMBINE_V1_BLOCKS = 1024
_MAX_GLOBAL_EXPERTS = 1024
_MAX_TOPK = 32
_INT32_MAX = (1 << 31) - 1
_WORLD_PAIRS_ENV = "IXMM_FUSED_ROUTE_AG_SHARED_AR_WORLD_PAIRS"

_CAPACITIES_ATTR = "_ilu_ixmm_ll_capacities"
_LAYER_STATE_ATTR = "_ilu_ixmm_ll_state"
_GROUP_CACHE_ATTR = "_ilu_ixmm_ll_group_cache"
_DESTROY_HOOKED_ATTR = "_ilu_ixmm_ll_destroy_hooked"


class _SymmetricCudaBytes:
    """Expose an ``ixmm.comm.shmem_alloc`` buffer to PyTorch without copying."""

    def __init__(self, ptr: int, size: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "strides": None,
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


@dataclass(frozen=True)
class IxmmLLShapeSpec:
    """Per-MoE-shape dimensions validated against IXMM and IxFormer contracts."""

    local_experts: int
    ep_size: int
    hidden_size: int
    intermediate_size: int
    top_k: int

    def validate(self) -> None:
        if self.ep_size not in _SUPPORTED_EP_SIZES:
            raise ValueError(
                f"IXMM LL decode requires ep_size in {_SUPPORTED_EP_SIZES}, "
                f"got {self.ep_size}"
            )
        if (
            self.local_experts <= 0
            or self.ep_size * self.local_experts > _MAX_GLOBAL_EXPERTS
        ):
            raise ValueError(
                f"IXMM LL decode requires 1 <= global_experts <= {_MAX_GLOBAL_EXPERTS}, "
                f"got local_experts={self.local_experts}, ep_size={self.ep_size}"
            )
        if (
            self.top_k <= 0
            or self.top_k > _MAX_TOPK
            or self.top_k > self.ep_size * self.local_experts
        ):
            raise ValueError(
                f"IXMM LL decode requires 1 <= top_k <= min({_MAX_TOPK}, global_experts), "
                f"got top_k={self.top_k}"
            )
        if self.hidden_size < 256 or self.hidden_size % 256 != 0:
            raise ValueError(
                "IXMM LL decode requires hidden_size >= 256 and hidden_size % 256 == 0, "
                f"got {self.hidden_size}"
            )
        if self.intermediate_size not in _SUPPORTED_SWIGLU_INTERMEDIATE_SIZES:
            raise ValueError(
                "IXMM LL decode requires intermediate_size in "
                f"{_SUPPORTED_SWIGLU_INTERMEDIATE_SIZES}, got {self.intermediate_size}"
            )


def _combine_v1_supports_tokens(spec: IxmmLLShapeSpec, tokens: int) -> bool:
    if not 0 < tokens <= _MAX_COMBINE_V1_TOKENS_PER_RANK:
        return False
    rows_cap = spec.ep_size * tokens * spec.top_k
    slots_cap = min(spec.local_experts, rows_cap)
    if (rows_cap + 31 * slots_cap) // 32 > _MAX_COMBINE_V1_BLOCKS:
        return False
    rows = spec.local_experts * spec.ep_size * tokens
    return (
        rows * spec.hidden_size <= _INT32_MAX
        and rows * spec.intermediate_size <= _INT32_MAX
    )


@dataclass
class IxmmLLShapeBuffers:
    """Preallocated PE-private scratch and symmetric workspaces for one bucket."""

    dispatch: torch.Tensor
    combine: torch.Tensor
    scale: torch.Tensor
    recv: torch.Tensor
    recv_scale: torch.Tensor
    natural: torch.Tensor
    hot: torch.Tensor
    routes: torch.Tensor
    fc1: torch.Tensor
    act: torch.Tensor
    act_scale: torch.Tensor
    out: torch.Tensor


@dataclass(frozen=True)
class IxmmLLLayerState:
    """Bound IXMM LL runtime, W4A8 compute backend, and IXMM-scaled weights."""

    runtime: IxmmLLRuntime
    compute: MoEComputeBackend
    weights: MoEWeights


@dataclass(frozen=True)
class _BucketLocalScratch:
    """Rank-local scratch tensors prepared for one decode capacity bucket."""

    scale: torch.Tensor
    recv: torch.Tensor
    recv_scale: torch.Tensor
    natural: torch.Tensor
    hot: torch.Tensor
    routes: torch.Tensor
    fc1: torch.Tensor
    act: torch.Tensor
    act_scale: torch.Tensor
    out: torch.Tensor
    empty_ids: torch.Tensor
    empty_weights: torch.Tensor


@dataclass(frozen=True)
class _LocalWorkspace:
    """All rank-local tensors for one shape, allocated before SHMEM collectives."""

    warmup_w2: torch.Tensor
    warmup_w2_scale: torch.Tensor
    buckets: dict[int, _BucketLocalScratch]


def _format_exception(exc: BaseException) -> str:
    detail = str(exc)
    name = type(exc).__name__
    return f"{name}: {detail}" if detail else name


def _load_ixmm_ops() -> SimpleNamespace:
    """Import IXMM low-latency communication Python operators."""
    from ixmm import comm as ixmm_comm
    from ixmm.comm.dispatch_low_latency_v2 import (
        dispatch_low_latency_v2_init,
        dispatch_low_latency_v2_recv_a8i,
        dispatch_low_latency_v2_send_a8i,
        dispatch_low_latency_v2_workspace_size,
    )
    from ixmm.comm.groupgemm_combine_token import (
        groupgemm_combine_token_w4i_a8i_bf16,
        groupgemm_combine_token_workspace_size,
    )

    uid_size = int(ixmm_comm.shmem_uid_size())
    if uid_size <= 0:
        raise RuntimeError("ixmm was built without SHMEM host support")

    return SimpleNamespace(
        uid_size=uid_size,
        shmem_get_uid=ixmm_comm.shmem_get_uid,
        shmem_init=ixmm_comm.shmem_init,
        shmem_alloc=ixmm_comm.shmem_alloc,
        shmem_free=ixmm_comm.shmem_free,
        dispatch_workspace_size=dispatch_low_latency_v2_workspace_size,
        dispatch_init=dispatch_low_latency_v2_init,
        dispatch_send=dispatch_low_latency_v2_send_a8i,
        dispatch_recv=dispatch_low_latency_v2_recv_a8i,
        combine_workspace_size=groupgemm_combine_token_workspace_size,
        combine=groupgemm_combine_token_w4i_a8i_bf16,
    )


class _WorkspaceUnavailable(RuntimeError):
    """All ranks can safely abandon this runtime before capture."""


class _InconsistentCollective(RuntimeError):
    """Native state may differ across PEs and collective cleanup is unsafe."""


def _group_stage(group, name, operation, *, local=False, recoverable=False):
    """Vote on a completed stage before anyone enters the next collective."""
    result = None
    error = None
    try:
        result = operation()
    except Exception as exc:
        error = _format_exception(exc)
    if getattr(group, "cpu_group", None) is not None and dist.is_initialized():
        errors = [None] * int(group.world_size)
        dist.all_gather_object(errors, error, group=group.cpu_group)
    else:
        errors = [error]
    for rank, detail in enumerate(errors):
        if detail is not None:
            message = f"{name} failed on EP rank {rank}: {detail}"
            if local or (recoverable and all(e is not None for e in errors)):
                raise _WorkspaceUnavailable(message)
            raise _InconsistentCollective(message)
    return result


@dataclass
class _IxmmLLGroupCache:
    """EP-group-scoped SHMEM session and per-shape ``IxmmLLRuntime`` cache."""

    ops: SimpleNamespace | None = None
    group_enabled: bool | None = None
    shmem_initialized: bool = False
    shmem_failed: bool = False
    abort_session: bool = False
    allocated_ptrs: list[int] = field(default_factory=list)
    devices: set[torch.device] = field(default_factory=set)
    runtimes: dict[tuple[Any, ...], IxmmLLRuntime] = field(default_factory=dict)
    warned_problems: set[str] = field(default_factory=set)

    def ensure_shmem(self, group: Any) -> bool:
        if self.shmem_initialized:
            return True
        assert self.ops is not None
        rank = int(group.rank_in_group)
        payload: list[tuple[bytes | None, str | None]] = [(None, None)]
        if rank == 0:
            try:
                uid = bytes(self.ops.shmem_get_uid())
                if len(uid) != int(self.ops.uid_size):
                    raise ValueError(
                        f"expected {self.ops.uid_size}-byte SHMEM UID, got {len(uid)}"
                    )
                payload[0] = (uid, None)
            except Exception as exc:  # noqa: BLE001
                payload[0] = (None, str(exc))

        control = group.cpu_group
        dist.broadcast_object_list(
            payload, group=control, src=dist.get_global_rank(control, 0)
        )
        uid, err = payload[0]
        if uid is None:
            self.shmem_failed = True
            if rank == 0:
                logger.warning(
                    "IXMM SHMEM UID unavailable (%s); all EP ranks are using NVSM",
                    err,
                )
            return False
        _group_stage(
            group,
            "shmem_init",
            lambda: self.ops.shmem_init(rank, int(group.world_size), uid),
            recoverable=True,
        )
        self.shmem_initialized = True
        return True

    def alloc_symmetric_bytes(
        self, group: Any, size: int, device: torch.device | str
    ) -> tuple[int, torch.Tensor]:
        assert self.ops is not None

        def allocate():
            addr = int(self.ops.shmem_alloc(size))
            if not addr:
                raise RuntimeError("ixmm.comm.shmem_alloc returned a null pointer")
            return addr

        addr = _group_stage(group, "shmem_alloc", allocate, recoverable=True)
        dev = torch.device(device)
        self.allocated_ptrs.append(addr)
        self.devices.add(dev)

        def borrow():
            if dev.type != "cuda":
                return torch.zeros((size,), dtype=torch.uint8, device=dev)
            return torch.as_tensor(_SymmetricCudaBytes(addr, size), device=dev)

        return addr, _group_stage(group, "SHMEM tensor view", borrow, local=True)

    def free_allocations_from(self, start: int, group: Any | None) -> None:
        """Drain pending device work before collectively releasing this suffix."""
        if start == len(self.allocated_ptrs) or self.abort_session:
            return
        assert self.ops is not None
        control = getattr(group, "cpu_group", None)
        use_barrier = control is not None and dist.is_initialized()

        def synchronize_devices():
            for dev in self.devices:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)

        try:
            _group_stage(group, "SHMEM device synchronization", synchronize_devices)
            if use_barrier:
                dist.barrier(group=control)
            while len(self.allocated_ptrs) > start:
                ptr = self.allocated_ptrs[-1]
                _group_stage(
                    group, "shmem_free", lambda ptr=ptr: self.ops.shmem_free(ptr)
                )
                self.allocated_ptrs.pop()
            if use_barrier:
                dist.barrier(group=control)
        except Exception:
            # A failed vote, fence or free makes subsequent collective cleanup unsafe.
            self.abort_session = True
            raise

    def destroy(self, group: Any | None = None) -> None:
        """Release borrowed symmetric views and collectively free SHMEM buffers."""
        for runtime in self.runtimes.values():
            runtime.close()
        self.runtimes.clear()
        self.free_allocations_from(0, group)
        self.devices.clear()


class IxmmLLRuntime:
    """EP-group-owned communication and compute buffers for one ``IxmmLLShapeSpec``."""

    def __init__(
        self,
        cache: _IxmmLLGroupCache,
        spec: IxmmLLShapeSpec,
        capacities: Sequence[int],
    ) -> None:
        assert cache.ops is not None
        spec.validate()
        valid_caps = tuple(
            sorted(
                {
                    int(t)
                    for t in capacities
                    if _combine_v1_supports_tokens(spec, int(t))
                }
            )
        )
        if not valid_caps:
            raise ValueError(
                "no decode graph capacities satisfy Combine V1 token/m-tile bounds"
            )
        self._cache = cache
        self.ops = cache.ops
        self.spec = spec
        self.capacities = valid_caps
        self.closed = False
        self.logged_capture_sizes: set[int] = set()
        self.tp_workspace_bytes = 0
        self.tp_workspace: torch.Tensor | None = None
        self.sizes: dict[int, tuple[int, int]] = {}
        for tokens in valid_caps:
            dispatch_bytes = int(
                self.ops.dispatch_workspace_size(
                    tokens,
                    spec.hidden_size,
                    spec.ep_size,
                    spec.local_experts,
                    spec.top_k,
                )
            )
            combine_bytes = int(
                self.ops.combine_workspace_size(
                    spec.local_experts * spec.ep_size * tokens,
                    spec.hidden_size,
                    tokens,
                    spec.top_k,
                )
            )
            if dispatch_bytes <= 0 or combine_bytes <= 0:
                raise ValueError("IXMM returned an empty communication workspace")
            self.sizes[tokens] = (dispatch_bytes, combine_bytes)
        self.buffers: dict[int, IxmmLLShapeBuffers] = {}

    def close(self) -> None:
        """Drop borrowed PyTorch views before freeing symmetric heap blocks."""
        self.closed = True
        self.buffers.clear()
        self.tp_workspace = None

    @staticmethod
    def _fused_tp_join_requested(tp_size: int) -> bool:
        return (
            tp_size > 1
            and bool(envs.VLLM_ILU_DISABLE_DEEPEP)
            and bool(envs.VLLM_ILU_LL_FUSED_AG_AR)
        )

    def plan_tp_join(self, ep_group: Any, tp_group: Any) -> None:
        size = int(tp_group.world_size)
        if not self._fused_tp_join_requested(size):
            return
        if size not in _SUPPORTED_TP_JOIN_SIZES or self.spec.ep_size % size != 0:
            raise ValueError(
                f"IXMM fused TP join requires tp_size in {_SUPPORTED_TP_JOIN_SIZES} "
                f"dividing ep_size={self.spec.ep_size}, got tp_size={size}"
            )
        # WORLD_PAIRS addresses consecutive EP ranks in groups of TP size.
        start = (int(ep_group.rank_in_group) // size) * size
        if list(ep_group.ranks[start : start + size]) != list(tp_group.ranks):
            raise ValueError(
                "IXMM TP join requires contiguous TP groups in EP rank order"
            )
        if os.environ.get(_WORLD_PAIRS_ENV, "1") != "1":
            raise ValueError(f"IXMM TP join requires {_WORLD_PAIRS_ENV}=1")
        if not hasattr(self.ops, "tp_join"):
            from ixmm.comm.fused_route_ag_shared_ar import (
                fused_route_ag_shared_ar_bf16,
                fused_route_ag_shared_ar_workspace_size,
            )

            self.ops.tp_join_workspace_size = fused_route_ag_shared_ar_workspace_size
            self.ops.tp_join = fused_route_ag_shared_ar_bf16
        tp_bytes = int(
            self.ops.tp_join_workspace_size(
                max(self.capacities) * size,
                self.spec.hidden_size,
                size,
                True,
            )
        )
        if tp_bytes <= 0:
            raise ValueError("IXMM returned an empty TP join workspace")
        self.tp_workspace_bytes = tp_bytes

    def capacity_for(self, local_tokens: int) -> int | None:
        if getattr(self, "closed", False):
            return None
        index = bisect_left(self.capacities, local_tokens)
        if local_tokens > 0 and index < len(self.capacities):
            return self.capacities[index]
        return None

    def _allocate_local_workspace(
        self,
        dev: torch.device,
        is_cuda: bool,
        sample_w2: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> _LocalWorkspace:
        spec = self.spec
        max_tokens = max(self.sizes)
        # Decode graphs run serially on this group. Scratch can overlap across
        # token buckets; dispatch/combine signal words stay private per bucket.
        max_rows = spec.local_experts * spec.ep_size * max_tokens
        fc1 = torch.empty(
            (max_rows, 2 * spec.intermediate_size),
            dtype=torch.bfloat16,
            device=dev,
        )
        act = torch.zeros(
            (max_rows, spec.intermediate_size), dtype=torch.int8, device=dev
        )
        act_scale = torch.zeros(max_rows, dtype=torch.float32, device=dev)
        recv = torch.empty((max_rows, spec.hidden_size), dtype=torch.int8, device=dev)
        recv_scale = torch.empty(max_rows, dtype=torch.float32, device=dev)
        if sample_w2 is not None and sample_w2[0].device == dev:
            warmup_w2, warmup_w2_scale = sample_w2
        else:
            warmup_w2 = torch.zeros(
                (
                    spec.local_experts,
                    spec.intermediate_size,
                    spec.hidden_size // 2,
                ),
                dtype=torch.int8,
                device=dev,
            )
            warmup_w2_scale = torch.zeros(
                (spec.local_experts, spec.hidden_size),
                dtype=torch.float32,
                device=dev,
            )
        empty_ids = torch.full(
            (max_tokens, spec.top_k), -1, dtype=torch.int32, device=dev
        )
        empty_weights = torch.zeros(
            (max_tokens, spec.top_k), dtype=torch.float32, device=dev
        )
        buckets: dict[int, _BucketLocalScratch] = {}
        for tokens in self.sizes:
            rows = spec.local_experts * spec.ep_size * tokens
            natural = torch.zeros(
                (spec.local_experts, 3), dtype=torch.int32, device=dev
            )
            natural[:, 2] = torch.arange(
                spec.local_experts, dtype=torch.int32, device=dev
            )
            buckets[tokens] = _BucketLocalScratch(
                scale=torch.empty((tokens,), dtype=torch.float32, device=dev),
                recv=recv[:rows],
                recv_scale=recv_scale[:rows],
                natural=natural,
                hot=natural.clone(),
                routes=torch.full((rows,), -1, dtype=torch.int32, device=dev),
                fc1=fc1[:rows],
                act=act[:rows],
                act_scale=act_scale[:rows],
                out=torch.empty(
                    (tokens, spec.hidden_size), dtype=torch.bfloat16, device=dev
                ),
                empty_ids=empty_ids[:tokens],
                empty_weights=empty_weights[:tokens],
            )
        if is_cuda:
            torch.cuda.current_stream(dev).synchronize()
        return _LocalWorkspace(
            warmup_w2=warmup_w2,
            warmup_w2_scale=warmup_w2_scale,
            buckets=buckets,
        )

    def initialize(
        self,
        device: torch.device | str,
        group: Any,
        sample_w2: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> bool:
        dev = torch.device(device)
        is_cuda = dev.type == "cuda" and torch.cuda.is_available()
        control = getattr(group, "cpu_group", None)

        local_ws: _LocalWorkspace | None = None
        local_err: str | None = None
        try:
            local_ws = self._allocate_local_workspace(dev, is_cuda, sample_w2)
        except Exception as exc:  # noqa: BLE001
            local_err = _format_exception(exc)

        # Confirm all ranks allocated every bucket's local buffers before any
        # rank enters SHMEM UID broadcast, shmem_alloc, or Combine V1 warmup.
        if control is not None and dist.is_initialized():
            statuses: list[str | None] = [None] * int(group.world_size)
            dist.all_gather_object(statuses, local_err, group=control)
            problem = next(
                (
                    f"rank {i}: {err}"
                    for i, err in enumerate(statuses)
                    if err is not None
                ),
                None,
            )
        else:
            problem = local_err

        if problem is not None:
            if (
                int(group.rank_in_group) == 0
                and problem not in self._cache.warned_problems
            ):
                self._cache.warned_problems.add(problem)
                logger.warning(
                    "IXMM LL decode workspace unavailable (%s); "
                    "all %d EP ranks are using NVSM",
                    problem,
                    int(group.world_size),
                )
            return False

        assert local_ws is not None
        initial_ptr_count = len(self._cache.allocated_ptrs)
        try:
            if not self._cache.ensure_shmem(group):
                return False
            self._initialize_symmetric(dev, is_cuda, group, local_ws)
        except _InconsistentCollective:
            # Shutdown must not enter another symmetric free/barrier on a
            # partially initialized world. Worker exit releases this session.
            self._cache.abort_session = True
            raise
        except _WorkspaceUnavailable as exc:
            self.close()
            self._cache.free_allocations_from(initial_ptr_count, group)
            self._cache.shmem_failed = True
            if int(group.rank_in_group) == 0:
                logger.warning(
                    "IXMM LL decode unavailable (%s); all %d EP ranks are using NVSM",
                    exc,
                    group.world_size,
                )
            return False
        return True

    def _initialize_symmetric(self, dev, is_cuda, group, local_ws):
        for tokens in self.sizes:
            self._initialize_bucket(tokens, dev, is_cuda, group, local_ws)

        if self.tp_workspace_bytes:
            os.environ.setdefault(_WORLD_PAIRS_ENV, "1")
            alloc_bytes = self.tp_workspace_bytes + 255
            addr, storage = self._cache.alloc_symmetric_bytes(group, alloc_bytes, dev)

            def init_join():
                offset = (-addr) % 256
                self.tp_workspace = storage.narrow(0, offset, self.tp_workspace_bytes)
                self.tp_workspace.zero_()
                if is_cuda:
                    torch.cuda.current_stream(dev).synchronize()

            _group_stage(group, "TP join workspace", init_join, local=True)

        dist.barrier(group=group.cpu_group)

    def _initialize_bucket(self, tokens, dev, is_cuda, group, local_ws):
        dispatch_size, combine_size = self.sizes[tokens]
        scratch = local_ws.buckets[tokens]
        alloc_bytes = dispatch_size + combine_size + 8192
        addr, storage = self._cache.alloc_symmetric_bytes(group, alloc_bytes, dev)

        def make_buffers():
            offset = (-addr) % 4096
            combine_offset = offset + ((dispatch_size + 4095) // 4096) * 4096
            dispatch = storage[offset : offset + dispatch_size].view(torch.int8)
            combine = storage[combine_offset : combine_offset + combine_size].view(
                torch.int8
            )
            return IxmmLLShapeBuffers(
                dispatch=dispatch,
                combine=combine,
                scale=scratch.scale,
                recv=scratch.recv,
                recv_scale=scratch.recv_scale,
                natural=scratch.natural,
                hot=scratch.hot,
                routes=scratch.routes,
                fc1=scratch.fc1,
                act=scratch.act,
                act_scale=scratch.act_scale,
                out=scratch.out,
            )

        buf = _group_stage(group, "bucket tensor views", make_buffers, local=True)
        _group_stage(
            group, "dispatch_init", lambda: self.ops.dispatch_init(buf.dispatch)
        )

        # Pre-warm Combine V1 outside CUDA Graph capture so its one-time
        # wire cudaMemsetAsync and initial generation advance never enter a
        # captured graph.
        def warmup():
            self.ops.combine(
                buf.act,
                buf.act_scale,
                local_ws.warmup_w2,
                local_ws.warmup_w2_scale,
                buf.natural,
                buf.routes,
                scratch.empty_ids,
                scratch.empty_weights,
                buf.out,
                buf.combine,
            )

        _group_stage(group, "combine warmup launch", warmup)
        if is_cuda:
            # Every PE submitted the kernel before any PE waits on its barrier.
            _group_stage(
                group,
                "combine warmup completion",
                lambda: torch.cuda.current_stream(dev).synchronize(),
            )
        self.buffers[tokens] = buf

    def dispatch_send(self, x: torch.Tensor, ids: torch.Tensor) -> IxmmLLShapeBuffers:
        buf = self.buffers[x.shape[0]]
        self.ops.dispatch_send(x, buf.scale, ids, buf.dispatch, self.spec.local_experts)
        return buf

    def dispatch_recv(self, buf: IxmmLLShapeBuffers) -> None:
        self.ops.dispatch_recv(
            buf.recv,
            buf.recv_scale,
            buf.natural,
            buf.routes,
            buf.dispatch,
            self.spec.top_k,
            hot_first_group_layout=buf.hot,
        )


def destroy_group_cache(group: Any) -> None:
    """Release all symmetric heap allocations cached on ``group``."""
    cache: _IxmmLLGroupCache | None = getattr(group, _GROUP_CACHE_ATTR, None)
    if cache is None:
        return
    delattr(group, _GROUP_CACHE_ATTR)
    cache.destroy(group)


def _install_group_destroy_hook(group: Any) -> None:
    if getattr(group, _DESTROY_HOOKED_ATTR, False):
        return
    orig_destroy = getattr(group, "destroy", None)
    if not callable(orig_destroy):
        return

    def _destroy(*args: Any, **kwargs: Any) -> Any:
        try:
            destroy_group_cache(group)
        except Exception:
            orig_destroy(*args, **kwargs)
            raise
        return orig_destroy(*args, **kwargs)

    group.destroy = _destroy
    setattr(group, _DESTROY_HOOKED_ATTR, True)


def _group_cache(group: Any) -> _IxmmLLGroupCache:
    cache = getattr(group, _GROUP_CACHE_ATTR, None)
    if cache is None:
        cache = _IxmmLLGroupCache()
        setattr(group, _GROUP_CACHE_ATTR, cache)
        _install_group_destroy_hook(group)
    return cache


SampleW2Arg = (
    tuple[torch.Tensor, torch.Tensor]
    | Callable[[], tuple[torch.Tensor, torch.Tensor]]
    | None
)


def _tail_pad_guard_error() -> str | None:
    from vllm_iluvatar.ilu_util.malloc_tail_pad import malloc_tail_pad_guard_error

    return malloc_tail_pad_guard_error()


def prepare_runtime(
    device: torch.device | str,
    group: Any,
    spec: IxmmLLShapeSpec,
    capacities: Sequence[int],
    tp_group: Any,
    *,
    layer_error: str | None = None,
    sample_w2: SampleW2Arg = None,
) -> IxmmLLRuntime | None:
    """Collectively validate and initialize an ``IxmmLLRuntime`` on ``group``."""
    cache = _group_cache(group)
    if cache.group_enabled is False:
        return None

    enabled = bool(envs.VLLM_ILU_V41_IXMM_LL_DECODE)
    if not enabled and (group.cpu_group is None or not dist.is_initialized()):
        return None

    tp_size = int(tp_group.world_size)
    norm_caps = tuple(int(c) for c in capacities)
    shape_key = (
        spec,
        norm_caps,
        tp_size,
        IxmmLLRuntime._fused_tp_join_requested(tp_size),
    )
    cached = cache.runtimes.get(shape_key)

    candidate: IxmmLLRuntime | None = cached
    resolved_w2: tuple[torch.Tensor, torch.Tensor] | None = None
    reason: str | None = None
    contract: tuple[Any, ...] | None = None

    if not enabled:
        reason = "disabled"
    elif layer_error is not None:
        reason = layer_error
    elif (guard_error := _tail_pad_guard_error()) is not None:
        reason = guard_error
    elif cache.abort_session:
        raise _InconsistentCollective("IXMM SHMEM session aborted")
    elif cached is None and cache.shmem_failed:
        reason = "SHMEM initialization previously failed"
    elif not norm_caps:
        reason = "no decode graph workspace for this configuration"
    elif cached is not None:
        assert cache.ops is not None
        try:
            resolved_w2 = sample_w2() if callable(sample_w2) else sample_w2
            contract = (
                True,
                int(cache.ops.uid_size),
                spec,
                cached.sizes,
                tp_size,
                cached.tp_workspace_bytes,
            )
        except Exception as exc:  # noqa: BLE001
            reason = _format_exception(exc)
    else:
        try:
            if cache.ops is None:
                cache.ops = _load_ixmm_ops()
            candidate = IxmmLLRuntime(cache, spec, norm_caps)
            candidate.plan_tp_join(group, tp_group)
            resolved_w2 = sample_w2() if callable(sample_w2) else sample_w2
            contract = (
                False,
                int(cache.ops.uid_size),
                spec,
                candidate.sizes,
                tp_size,
                candidate.tp_workspace_bytes,
            )
        except Exception as exc:  # noqa: BLE001
            reason = _format_exception(exc)

    # Confirm the group-wide switch once; when enabled on all ranks, keep running
    # the EP-group compatibility vote on every layer (after local weight prep) so
    # rank-local failures never desynchronize SHMEM init or layer bindings.
    reports: list[Any] = [None] * int(group.world_size)
    dist.all_gather_object(reports, (enabled, reason, contract), group=group.cpu_group)
    enabled_flags = [bool(report[0]) for report in reports]
    if not any(enabled_flags):
        cache.group_enabled = False
        return None
    if not all(enabled_flags):
        cache.group_enabled = False
    elif cache.group_enabled is None:
        cache.group_enabled = True

    problem = next(
        (
            f"rank {i}: {report[1]}"
            for i, report in enumerate(reports)
            if report[1] is not None
        ),
        None,
    )
    if problem is None and any(report[2] != reports[0][2] for report in reports):
        problem = "inconsistent SHMEM UID, shape spec, or workspace sizes across ranks"
    if problem is not None:
        if int(group.rank_in_group) == 0 and problem not in cache.warned_problems:
            cache.warned_problems.add(problem)
            logger.warning(
                "IXMM LL decode unavailable (%s); all %d EP ranks are using NVSM",
                problem,
                int(group.world_size),
            )
        return None

    if cached is not None:
        return cached

    assert candidate is not None
    if not candidate.initialize(device, group, resolved_w2):
        return None
    if int(group.rank_in_group) == 0:
        logger.info(
            "Initialized IXMM LL decode runtime "
            "(ep=%d, tp=%d, fused_tp_join=%s, capacities=%s)",
            int(group.world_size),
            tp_size,
            candidate.tp_workspace is not None,
            candidate.capacities,
        )
    cache.runtimes[shape_key] = candidate
    return candidate


def is_target_backbone_moe_layer(prefix: str, hf_config: Any) -> bool:
    """Return True for target backbone layers, excluding MTP/DSpark draft layers.

    Speculative draft models (e.g. ``IluDSparkV41Model``) build layers at
    ``layers.{num_hidden_layers + i}`` with a copy of the target ``VllmConfig``,
    whereas ``DSparkSpeculator`` captures draft CUDA graphs with draft query
    lengths rather than ``decode_graph_token_capacities``.
    """
    num_hidden_layers = getattr(hf_config, "num_hidden_layers", None)
    if not prefix or num_hidden_layers is None or "layers." not in prefix:
        return True
    from vllm.model_executor.models.utils import extract_layer_index

    try:
        return extract_layer_index(prefix) < int(num_hidden_layers)
    except (IndexError, ValueError):
        return True


def enable_ixmm_ll_decode(layer: Any, token_capacities: Sequence[int]) -> None:
    """Mark a routed-experts layer eligible for graph-scoped IXMM LL decode."""
    setattr(layer, _CAPACITIES_ATTR, tuple(int(c) for c in token_capacities))


def get_layer_state(layer: Any) -> IxmmLLLayerState | None:
    """Return the initialized ``IxmmLLLayerState`` for ``layer``, if active."""
    state: IxmmLLLayerState | None = getattr(layer, _LAYER_STATE_ATTR, None)
    if state is not None and getattr(state.runtime, "closed", False):
        return None
    return state


@torch.inference_mode()
def refresh_model_decode_scales(model: torch.nn.Module) -> None:
    """Update converted scales at the addresses held by captured graphs."""
    for layer in model.modules():
        state = get_layer_state(layer)
        nvsm_weights = getattr(layer, "_ilu_ixmm_ll_nvsm_weights", None)
        if state is not None:
            multiplier = state.compute.weight_spec.code_multiplier
            for name in ("w13_weight_scale", "w2_weight_scale"):
                target = getattr(state.weights, name)
                source = getattr(layer, name).reshape_as(target)
                if multiplier != 1:
                    torch.mul(source, multiplier, out=target)
                elif source.data_ptr() != target.data_ptr():
                    target.copy_(source)
        if nvsm_weights is not None:
            divisor = nvsm_weights.spec.code_multiplier
            for name in ("w13_weight_scale", "w2_weight_scale"):
                torch.div(
                    getattr(layer, name), divisor, out=getattr(nvsm_weights, name)
                )
    if envs.VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN:
        from vllm_iluvatar.models.deepseek_v41.perf_ivcore11 import replica

        replica.refresh()


def _layer_compatibility_error(
    layer: Any,
    compute: MoEComputeBackend,
    weights: MoEWeights,
    spec: IxmmLLShapeSpec,
) -> str | None:
    cfg = compute.config
    if cfg.global_num_experts != spec.ep_size * spec.local_experts:
        return (
            f"global_num_experts={cfg.global_num_experts} != "
            f"ep_size * local_num_experts ({spec.ep_size * spec.local_experts})"
        )
    if (
        getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return "expert biases are not supported"
    return compute.ixmm_nn_support_error(weights)


def maybe_prepare_layer(
    layer: Any,
    compute: MoEComputeBackend,
    weights: MoEWeights,
    ep_group: Any | None = None,
    tp_group: Any | None = None,
) -> IxmmLLLayerState | None:
    """Bind finalized W4A8 NN weights to an ``IxmmLLRuntime`` when enabled."""
    capacities = getattr(layer, _CAPACITIES_ATTR, None)
    if capacities is None:
        return None

    active_ep = get_ep_group() if ep_group is None else ep_group
    cache = _group_cache(active_ep)
    if cache.group_enabled is False:
        return None

    enabled = bool(envs.VLLM_ILU_V41_IXMM_LL_DECODE)
    if not enabled and (active_ep.cpu_group is None or not dist.is_initialized()):
        return None

    active_tp = get_tp_group() if tp_group is None else tp_group
    cfg = compute.config
    spec = IxmmLLShapeSpec(
        local_experts=int(cfg.local_num_experts),
        ep_size=int(active_ep.world_size),
        hidden_size=int(cfg.hidden),
        intermediate_size=int(cfg.intermediate),
        top_k=int(layer.moe_config.experts_per_token),
    )
    error = (
        _layer_compatibility_error(layer, compute, weights, spec) if enabled else None
    )
    ixmm_weights: MoEWeights | None = None

    def _sample_w2() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal ixmm_weights
        if ixmm_weights is None:
            ixmm_weights = compute.prepare_ixmm_nn_weights(weights)
        return (ixmm_weights.w2_weight, ixmm_weights.w2_weight_scale)

    runtime = prepare_runtime(
        weights.w13_weight.device,
        active_ep,
        spec,
        capacities,
        active_tp,
        layer_error=error,
        sample_w2=_sample_w2 if enabled and error is None else None,
    )
    if runtime is None or ixmm_weights is None:
        return None

    from vllm_iluvatar.models.deepseek_v41.perf_ivcore11.w13_v4 import pack_inplace

    pack_inplace(
        ixmm_weights.w13_weight,
        ixmm_weights.w13_weight_scale,
        name=getattr(layer, "layer_name", ""),
    )

    state = IxmmLLLayerState(
        runtime=runtime,
        compute=compute,
        weights=ixmm_weights,
    )
    setattr(layer, _LAYER_STATE_ATTR, state)
    return state


def run_routed_experts(
    buf: IxmmLLShapeBuffers,
    state: IxmmLLLayerState,
    ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Delegate FC1 + SwiGLU quant to W4A8 compute; run fused FC2 + combine."""
    act, act_scale = state.compute.run_ixmm_fc1_act_quant(
        buf.recv,
        buf.recv_scale,
        state.weights,
        buf.hot,
        fc1_out=buf.fc1,
        act_out=buf.act,
        act_scale_out=buf.act_scale,
    )
    state.runtime.ops.combine(
        act,
        act_scale,
        state.weights.w2_weight,
        state.weights.w2_weight_scale,
        buf.hot,
        buf.routes,
        ids,
        topk_weights,
        buf.out,
        buf.combine,
    )
    return buf.out


def _all_gather_tp_shards(
    routed_padded: torch.Tensor,
    tp_chunk_sizes: Sequence[int],
    tp_group: Any,
) -> torch.Tensor:
    max_chunk = max(tp_chunk_sizes)
    if max_chunk == 0:
        return routed_padded.new_empty((0, *routed_padded.shape[1:]))
    tp_size = int(tp_group.world_size)
    tp_comm = getattr(tp_group, "device_communicator", None)
    if tp_comm is not None and getattr(tp_comm, "ixfd_group", None) is not None:
        gathered = torch.empty(
            (tp_size * max_chunk, *routed_padded.shape[1:]),
            device=routed_padded.device,
            dtype=routed_padded.dtype,
        )
        ixfd.all_gather_into_tensor(
            gathered,
            routed_padded,
            group=tp_comm.ixfd_group,
            async_op=True,
        )
        shards: Sequence[torch.Tensor] = gathered.view(
            (tp_size, max_chunk, *routed_padded.shape[1:])
        )
    else:
        gathered = tp_group.all_gather(routed_padded, dim=0)
        shards = gathered.split(max_chunk, dim=0)
    return torch.cat(
        [
            shards[rank][:chunk]
            for rank, chunk in enumerate(tp_chunk_sizes)
            if chunk > 0
        ],
        dim=0,
    )


def forward(
    state: IxmmLLLayerState,
    capacity: int,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    shared_layer: Callable[[Any], torch.Tensor],
    shared_input: Any,
    routed_scale: float,
    tp_chunk_sizes: Sequence[int] | None,
    tp_group: Any,
    *,
    use_fused_ag_ar: bool = True,
    full_topk_ids: torch.Tensor | None = None,
    pending_shared: tuple[torch.Tensor, torch.cuda.Stream] | None = None,
) -> torch.Tensor:
    """Overlap shared-expert compute with IXMM transit, then combine TP outputs."""
    runtime = state.runtime
    ids = ids.to(torch.int32).contiguous()
    weights = weights.float().contiguous()
    padding = capacity - hidden.shape[0]
    if padding:
        # All PEs use identical IXMM strides. Inactive rows carry route -1.
        hidden = torch.nn.functional.pad(hidden, (0, 0, 0, padding))
        ids = torch.nn.functional.pad(ids, (0, 0, 0, padding), value=-1)
        weights = torch.nn.functional.pad(weights, (0, 0, 0, padding))

    rep = None
    if envs.VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN:
        from vllm_iluvatar.models.deepseek_v41.perf_ivcore11 import replica

        rep = replica.active_entry(state, ids)

    if rep is not None:
        arena, entry = rep
        chunks = (
            (int(tp_chunk_sizes[0]), int(tp_chunk_sizes[1]))
            if tp_chunk_sizes is not None and len(tp_chunk_sizes) == 2
            else None
        )
        mapped = arena.plan(entry, ids, full_topk_ids, chunks)
        arena.start(hidden, mapped)
        shared = (
            pending_shared[0]
            if pending_shared is not None
            else shared_layer(shared_input)
        )
        routed = arena.finish(entry, mapped, weights)
    else:
        buffers = runtime.dispatch_send(hidden, ids)
        shared = (
            pending_shared[0]
            if pending_shared is not None
            else shared_layer(shared_input)
        )
        runtime.dispatch_recv(buffers)
        routed = run_routed_experts(buffers, state, ids, weights)
    if pending_shared is not None:
        torch.cuda.current_stream().wait_stream(pending_shared[1])

    if (
        tp_chunk_sizes is not None
        and use_fused_ag_ar
        and runtime.tp_workspace is not None
    ):
        # The fused kernel consumes the unpadded local slice and produces the
        # full token order with canonical-rank shared AllReduce + BF16 rounding.
        local_rows = int(tp_chunk_sizes[int(tp_group.rank_in_group)])
        shared_contig = shared.contiguous()
        out = torch.empty_like(shared_contig)
        runtime.ops.tp_join(
            routed[:local_rows].contiguous(),
            shared_contig,
            [int(n) for n in tp_chunk_sizes],
            out,
            runtime.tp_workspace,
            router_scale=float(routed_scale),
            shared_scale=1.0,
        )
        return out

    if tp_chunk_sizes is not None:
        max_chunk = max(tp_chunk_sizes)
        routed_shard = routed[:max_chunk]
        if routed_scale != 1.0:
            routed_shard.mul_(routed_scale)
        routed_full = _all_gather_tp_shards(routed_shard, tp_chunk_sizes, tp_group)
        if int(tp_group.world_size) > 1:
            shared = tp_group.all_reduce(shared)
        return shared + routed_full[: shared.shape[0]]

    routed_local = routed[: shared.shape[0]]
    if routed_scale != 1.0:
        routed_local.mul_(routed_scale)
    if int(tp_group.world_size) > 1:
        shared = tp_group.all_reduce(shared)
    return shared + routed_local


def select_ixmm_ll_decode(owner, hidden, local_tokens):
    state = get_layer_state(owner.experts.routed_experts)
    if (
        state is None
        or hidden.dtype != torch.bfloat16
        or not torch.cuda.is_current_stream_capturing()
        or not owner._is_all_ranks_decode_only()
    ):
        return None
    capacity = state.runtime.capacity_for(local_tokens)
    if capacity is None:
        return None
    if capacity not in state.runtime.logged_capture_sizes:
        state.runtime.logged_capture_sizes.add(capacity)
        if get_ep_group().rank_in_group == 0:
            logger.info(
                "Selected IXMM LL decode for graph capture (local capacity=%d)",
                capacity,
            )
    return state, capacity


def prepare_model_decode(model, ep_group, tp_group):
    """Agree the target layer list before any rank enters per-layer collectives."""
    from vllm_iluvatar.models.deepseek_v41.model import IluDeepseekV41MoE

    layers = {}
    for name, owner in model.named_modules():
        if not isinstance(owner, IluDeepseekV41MoE):
            continue
        runner = owner.experts
        routed = getattr(runner, "routed_experts", None)
        if not getattr(routed, _CAPACITIES_ATTR, ()):
            continue
        if runner.moe_config.in_dtype != torch.bfloat16:
            continue
        method = getattr(runner._quant_method, "old_quant_method", runner._quant_method)
        compute = getattr(method, "_compute", None)
        weights = getattr(method, "_runtime_weights", None)
        if compute is not None and weights is not None:
            layers[name] = (routed, compute, weights)

    enabled = bool(envs.VLLM_ILU_V41_IXMM_LL_DECODE)
    vote = (enabled, tuple(sorted(layers)))
    votes = [None] * int(ep_group.world_size)
    dist.all_gather_object(votes, vote, group=ep_group.cpu_group)
    if any(v != vote for v in votes) or not enabled or not layers:
        if any(v[0] for v in votes) and int(ep_group.rank_in_group) == 0:
            logger.warning(
                "IXMM LL decode layer plan unavailable or inconsistent; "
                "all %d EP ranks are using NVSM",
                ep_group.world_size,
            )
        return
    for name in vote[1]:
        maybe_prepare_layer(*layers[name], ep_group=ep_group, tp_group=tp_group)
    if envs.VLLM_ILU_DSV41_IVCORE11_REPLICA_PLAN and len(layers) >= 40:
        from vllm_iluvatar.models.deepseek_v41.perf_ivcore11 import replica

        replica.attach(layers, ep_group, get_layer_state, _ByteView)
