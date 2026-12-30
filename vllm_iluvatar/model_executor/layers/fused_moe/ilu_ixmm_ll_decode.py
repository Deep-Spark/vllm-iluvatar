# SPDX-License-Identifier: Apache-2.0
"""Graph-scoped IXMM low-latency MoE decode and fused TP combine."""

from __future__ import annotations

import ctypes
import inspect
import math
import os
import socket
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import ixformer.distributed as ixfd
import ixformer.inference.functions as ixf_ops
import torch
import torch.distributed as dist
from vllm import envs as vllm_envs
from vllm.distributed import get_ep_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)

from vllm_iluvatar import envs
from vllm_iluvatar.ilu_util.arch import is_ivcore11

if TYPE_CHECKING:
    from .experts.ilu_compute_backend import MoEComputeBackend, MoEWeights

logger = init_logger(__name__)

_SUPPORTED_EP_SIZES = (2, 4, 8, 16)
_SUPPORTED_TP_JOIN_SIZES = (2, 4, 8)
# Intersect grouped swiglu_quant widths with Combine V1's K >= 256 rule.
_SUPPORTED_SWIGLU_INTERMEDIATE_SIZES = (256, 288, 512, 576, 1024, 1152, 2048, 2304)
_SUPPORTED_ROUTER_SCORING_FUNCS = ("sqrtsoftplus", "sigmoid", "softmax")
_MAX_COMBINE_V1_TOKENS_PER_RANK = 128
_MAX_COMBINE_V1_BLOCKS = 1024
_MAX_GLOBAL_EXPERTS = 1024
_MAX_TOPK = 32
_MAX_ROUTER_HIDDEN_SIZE = 8388576
_INT32_MAX = (1 << 31) - 1
_WORLD_PAIRS_ENV = "IXMM_FUSED_ROUTE_AG_SHARED_AR_WORLD_PAIRS"
_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
_AR_NORM_WORLD_PAIRS_ENV = "IXMM_FUSED_TP_AR_RESADD_NORM_WORLD_PAIRS"
_ACTIVE_TP_AR_NORM: dict[int, tuple[Any, torch.Tensor, int, int, int, int]] = {}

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


def _recv_rows(spec: IxmmLLShapeSpec, tokens: int) -> int:
    """Compact dispatch_low_latency_v2 row capacity: min(E_local, top_k) * EP * T."""
    return min(spec.local_experts, spec.top_k) * spec.ep_size * tokens


def _combine_v1_supports_tokens(spec: IxmmLLShapeSpec, tokens: int) -> bool:
    if not 0 < tokens <= _MAX_COMBINE_V1_TOKENS_PER_RANK:
        return False
    rows_cap = spec.ep_size * tokens * spec.top_k
    slots_cap = min(spec.local_experts, rows_cap)
    if (rows_cap + 31 * slots_cap) // 32 > _MAX_COMBINE_V1_BLOCKS:
        return False
    rows = _recv_rows(spec, tokens)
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
    quant_a: torch.Tensor | None = None
    shared_fc1: torch.Tensor | None = None
    shared_act: torch.Tensor | None = None
    shared_scale: torch.Tensor | None = None
    shared_out: torch.Tensor | None = None
    shared_layout: torch.Tensor | None = None


@dataclass(frozen=True)
class IxmmLLLayerState:
    """Bound IXMM LL runtime, W4A8 compute backend, and IXMM-scaled weights."""

    runtime: IxmmLLRuntime
    compute: MoEComputeBackend
    weights: MoEWeights
    v4_packed: bool = False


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
    quant_a: torch.Tensor | None = None
    shared_fc1: torch.Tensor | None = None
    shared_act: torch.Tensor | None = None
    shared_scale: torch.Tensor | None = None
    shared_out: torch.Tensor | None = None
    shared_layout: torch.Tensor | None = None


@dataclass(frozen=True)
class _LocalWorkspace:
    """All rank-local tensors for one shape, allocated before SHMEM collectives."""

    warmup_w2: torch.Tensor
    warmup_w2_scale: torch.Tensor
    buckets: dict[int, _BucketLocalScratch]
    tp_out: torch.Tensor | None = None
    tp_warmup_shared: torch.Tensor | None = None
    router_workspace: torch.Tensor | None = None
    router_weights: torch.Tensor | None = None
    router_ids: torch.Tensor | None = None
    router_max_tokens: int = 0


def _format_exception(exc: BaseException) -> str:
    detail = str(exc)
    name = type(exc).__name__
    return f"{name}: {detail}" if detail else name


def _supports_keyword(fn: Any, keyword: str) -> bool:
    try:
        return keyword in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return f"{keyword}:" in (getattr(fn, "__doc__", "") or "")


def _load_ixmm_ops() -> SimpleNamespace:
    """Import IXMM low-latency communication Python operators."""
    import ixmm
    from ixmm import comm as ixmm_comm
    from ixmm.comm import dispatch_low_latency_v2 as dispatch_mod
    from ixmm.comm import groupgemm_combine_token as _gct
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

    try:
        from ixmm.fused.swiglu_quant import swiglu_quant as ixmm_swiglu_quant
    except (ImportError, AttributeError, OSError, RuntimeError):
        ixmm_swiglu_quant = None
    try:
        from ixmm.fused.router_gate_topk import (
            router_gate_topk,
            router_gate_topk_workspace_size,
        )
    except (ImportError, AttributeError, OSError, RuntimeError):
        router_gate_topk = None
        router_gate_topk_workspace_size = None

    combine_v2 = getattr(_gct, "groupgemm_combine_token_v2_w4i_a8i_bf16", None)
    combine_v2_ws = getattr(_gct, "groupgemm_combine_token_v2_workspace_size", None)
    return SimpleNamespace(
        cuda_arch=getattr(ixmm, "__cuda_arch__", ""),
        uid_size=uid_size,
        shmem_get_uid=ixmm_comm.shmem_get_uid,
        shmem_init=ixmm_comm.shmem_init,
        shmem_alloc=ixmm_comm.shmem_alloc,
        shmem_free=ixmm_comm.shmem_free,
        nvshmem_host=getattr(ixmm_comm, "nvshmem_host", None),
        team_split_strided=getattr(ixmm_comm, "team_split_strided", None),
        team_destroy=getattr(ixmm_comm, "team_destroy", None),
        init_team=getattr(ixmm_comm, "init_team", None),
        reset_team=getattr(ixmm_comm, "reset_team", None),
        dispatch_workspace_size=dispatch_low_latency_v2_workspace_size,
        dispatch_init=dispatch_low_latency_v2_init,
        dispatch_send=dispatch_low_latency_v2_send_a8i,
        dispatch_recv=dispatch_low_latency_v2_recv_a8i,
        fused_dispatch_send_fc1=getattr(
            dispatch_mod, "fused_dispatch_token_send_shared_fc1", None
        ),
        fused_dispatch_recv_fc2=getattr(
            dispatch_mod, "fused_dispatch_token_recv_shared_fc2", None
        ),
        combine_workspace_size=groupgemm_combine_token_workspace_size,
        combine=groupgemm_combine_token_w4i_a8i_bf16,
        combine_supports_shared_x=_supports_keyword(
            groupgemm_combine_token_w4i_a8i_bf16, "shared_x"
        ),
        swiglu_quant=ixmm_swiglu_quant,
        router_gate_topk=router_gate_topk,
        router_gate_topk_workspace_size=router_gate_topk_workspace_size,
        combine_v2_workspace_size=combine_v2_ws,
        combine_v2=combine_v2,
        combine_v2_supports_epilogue=_supports_keyword(combine_v2, "shared_x")
        if combine_v2 is not None
        else False,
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


def _host_identity() -> tuple[str | None, str]:
    """Return ``(boot_id, hostname)`` so same-hostname nodes stay distinct."""
    hostname = socket.gethostname()
    try:
        boot_id = Path(_BOOT_ID_PATH).read_text(encoding="utf-8").strip()
    except OSError:
        boot_id = ""
    return (boot_id or None, hostname)


def _world_pairs_allowed(env_name: str = _WORLD_PAIRS_ENV) -> bool:
    """Return whether WORLD_PAIRS fallback is unset or enabled (C++ atoi rule)."""
    raw = os.environ.get(env_name)
    if raw is None:
        return True
    try:
        return int(raw.strip()) != 0
    except ValueError:
        return False


@dataclass
class _IxmmLLGroupCache:
    """EP-group-scoped SHMEM session and per-shape ``IxmmLLRuntime`` cache."""

    ops: SimpleNamespace | None = None
    group_enabled: bool | None = None
    shmem_initialized: bool = False
    shmem_failed: bool = False
    abort_session: bool = False
    allocated_ptrs: list[int] = field(default_factory=list)
    tp_teams: dict[int, int] = field(default_factory=dict)
    managed_tp_teams: set[int] = field(default_factory=set)
    devices: set[torch.device] = field(default_factory=set)
    runtimes: dict[tuple[Any, ...], IxmmLLRuntime] = field(default_factory=dict)
    warned_problems: set[str] = field(default_factory=set)

    def ensure_shmem(self, group: Any) -> bool:
        if self.shmem_initialized:
            return True
        assert self.ops is not None
        # IXMM LL decode kernels require intra-node P2P (nvshmem_ptr). Verify
        # all EP ranks share one host over the CPU control group so multi-node
        # deployments (including vLLM multiproc DP, Ray, and nodes sharing a
        # default hostname) fall back cleanly without injecting loopback
        # NVSHMEM defaults.
        world_size = int(group.world_size)
        rank = int(group.rank_in_group)
        control = group.cpu_group
        if control is not None and dist.is_initialized():
            hosts: list[Any] = [None] * world_size
            dist.all_gather_object(hosts, _host_identity(), group=control)
            unique_hosts = {h for h in hosts if h is not None}
            if len(unique_hosts) > 1:
                self.shmem_failed = True
                if rank == 0:
                    logger.warning(
                        "IXMM LL decode requires single-node P2P (found %d hosts); "
                        "all %d EP ranks are using NVSM",
                        len(unique_hosts),
                        world_size,
                    )
                return False

        # On single-node multi-NIC dual-NUMA servers, default remote transport
        # to "none" and UID bootstrap to loopback so libnvshmem_host never
        # attempts ibv_modify_qp across unconnected HCAs. Restore any added
        # keys if SHMEM initialization fails so fallback paths stay unpolluted.
        added_env: list[str] = []
        for key, default_val in (
            ("NVSHMEM_REMOTE_TRANSPORT", "none"),
            ("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME", "lo"),
        ):
            if key not in os.environ:
                os.environ[key] = default_val
                added_env.append(key)

        def _restore_env() -> None:
            for key in added_env:
                os.environ.pop(key, None)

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

        dist.broadcast_object_list(
            payload, group=control, src=dist.get_global_rank(control, 0)
        )
        uid, err = payload[0]
        if uid is None:
            _restore_env()
            self.shmem_failed = True
            if rank == 0:
                logger.warning(
                    "IXMM SHMEM UID unavailable (%s); all EP ranks are using NVSM",
                    err,
                )
            return False
        try:
            _group_stage(
                group,
                "shmem_init",
                lambda: self.ops.shmem_init(rank, world_size, uid),
                recoverable=True,
            )
        except BaseException:
            _restore_env()
            raise
        self.shmem_initialized = True
        return True

    def alloc_symmetric_bytes(
        self, group: Any, size: int, device: torch.device | str
    ) -> tuple[int, torch.Tensor]:
        assert self.ops is not None
        dev = torch.device(device)

        def allocate():
            # nvshmem_alloc invokes nvshmemi_barrier_all on NVSHMEM's private
            # stream. Drain PyTorch's stream first so two streams never run
            # barriers on NVSHMEM_TEAM_WORLD concurrently.
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(dev)
            addr = int(self.ops.shmem_alloc(size))
            if not addr:
                raise RuntimeError("ixmm.comm.shmem_alloc returned a null pointer")
            return addr

        addr = _group_stage(group, "shmem_alloc", allocate, recoverable=True)
        self.allocated_ptrs.append(addr)
        self.devices.add(dev)

        def borrow():
            if dev.type != "cuda":
                return torch.zeros((size,), dtype=torch.uint8, device=dev)
            return torch.as_tensor(_SymmetricCudaBytes(addr, size), device=dev)

        return addr, _group_stage(group, "SHMEM tensor view", borrow, local=True)

    def get_or_create_tp_team(
        self, group: Any, tp_size: int, is_cuda: bool
    ) -> int | None:
        """Split a strided NVSHMEM TP sub-team from TEAM_WORLD when supported."""
        ep_size = int(group.world_size)
        if tp_size == ep_size:
            return 0
        if tp_size in self.tp_teams:
            return self.tp_teams[tp_size]

        managed_split = None
        split_fn = None
        can_managed = False
        can_native = False
        if is_cuda and self.ops is not None:
            managed_split = getattr(self.ops, "team_split_strided", None)
            host_loader = getattr(self.ops, "nvshmem_host", None)
            nvshmem_ready = self.shmem_initialized
            if host_loader is not None:
                try:
                    lib = host_loader()
                    status_fn = lib.nvshmemx_init_status
                    status_fn.restype = ctypes.c_int
                    status_fn.argtypes = []
                    nvshmem_ready = status_fn() >= 2
                    split_fn = getattr(lib, "nvshmem_team_split_strided", None)
                    can_native = nvshmem_ready and split_fn is not None
                except (AttributeError, OSError, RuntimeError):
                    nvshmem_ready = False
                    can_native = False
            can_managed = managed_split is not None and nvshmem_ready

        vote: str | bool = "managed" if can_managed else bool(can_native)
        control = getattr(group, "cpu_group", None)
        if control is not None and dist.is_initialized():
            votes: list[Any] = [None] * ep_size
            dist.all_gather_object(votes, vote, group=control)
        else:
            votes = [vote]

        use_managed = all(v == "managed" for v in votes) and managed_split is not None
        use_native = (
            not use_managed and all(bool(v) for v in votes) and split_fn is not None
        )
        if not use_managed and not use_native:
            return None

        if use_native:
            assert split_fn is not None
            split_fn.restype = ctypes.c_int
            split_fn.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_int),
            ]
        ep_rank = int(group.rank_in_group)
        tp_start = (ep_rank // tp_size) * tp_size
        for dev in self.devices:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

        local_team: int | None = None
        for first in range(0, ep_size, tp_size):
            if use_managed:
                assert managed_split is not None

                def _split_one(start_pe: int = first) -> int | None:
                    team_id = int(managed_split(0, start_pe, 1, tp_size))
                    if start_pe == tp_start:
                        if team_id <= 0:
                            raise RuntimeError(
                                "ixmm_comm_team_split_strided returned invalid "
                                f"team {team_id}"
                            )
                        return team_id
                    return None

                stage_name = f"ixmm_comm_team_split_strided(first={first})"
            else:
                assert split_fn is not None

                def _split_one(start_pe: int = first) -> int | None:
                    team = ctypes.c_int(-1)
                    rc = split_fn(0, start_pe, 1, tp_size, None, 0, ctypes.byref(team))
                    if rc != 0:
                        raise RuntimeError(
                            f"nvshmem_team_split_strided(first={start_pe}, "
                            f"size={tp_size}) returned {rc}"
                        )
                    if start_pe == tp_start:
                        if team.value <= 0:
                            raise RuntimeError(
                                "nvshmem_team_split_strided returned invalid team "
                                f"{team.value}"
                            )
                        return int(team.value)
                    return None

                stage_name = f"nvshmem_team_split_strided(first={first})"

            # Vote after every TEAM_WORLD split round so no peer enters the next
            # NVSHMEM collective when another rank fails; only a uniform failure
            # on the very first round leaves zero created teams and is recoverable.
            round_team = _group_stage(
                group,
                stage_name,
                _split_one,
                recoverable=(first == 0),
            )
            if first == tp_start:
                local_team = round_team

        assert local_team is not None
        if use_managed:
            self.managed_tp_teams.add(tp_size)
        else:
            init_team_fn = getattr(self.ops, "init_team", None)
            if init_team_fn is not None:
                _group_stage(
                    group,
                    f"ixmm_comm_init_team(tp_size={tp_size})",
                    lambda team_id=int(local_team): init_team_fn(team_id),
                )
        self.tp_teams[tp_size] = int(local_team)
        return int(local_team)

    def _destroy_tp_teams(self) -> None:
        if not self.tp_teams or self.abort_session or self.ops is None:
            self.tp_teams.clear()
            self.managed_tp_teams.clear()
            return
        managed_destroy = getattr(self.ops, "team_destroy", None)
        reset_team_fn = getattr(self.ops, "reset_team", None)
        host_loader = getattr(self.ops, "nvshmem_host", None)
        native_destroy = None
        try:
            for tp_size, team in reversed(list(self.tp_teams.items())):
                if team <= 0:
                    continue
                if tp_size in self.managed_tp_teams and managed_destroy is not None:
                    managed_destroy(team)
                    continue
                if reset_team_fn is not None:
                    reset_team_fn(team)
                if native_destroy is None and host_loader is not None:
                    lib = host_loader()
                    native_destroy = lib.nvshmem_team_destroy
                    native_destroy.restype = None
                    native_destroy.argtypes = [ctypes.c_int]
                if native_destroy is not None:
                    native_destroy(team)
        finally:
            self.tp_teams.clear()
            self.managed_tp_teams.clear()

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
        self._destroy_tp_teams()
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
        self.tp_size = 1
        self.tp_team: int | None = None
        self.tp_workspace_bytes = 0
        self.tp_workspace: torch.Tensor | None = None
        self.tp_out: torch.Tensor | None = None
        self.router_workspace: torch.Tensor | None = None
        self.router_weights: torch.Tensor | None = None
        self.router_ids: torch.Tensor | None = None
        self.router_max_tokens = 0
        self.tp_ar_norm_workspace_bytes = 0
        self.tp_ar_norm_workspace: torch.Tensor | None = None
        self.tp_ar_norm_max_tokens = 0
        self.tp_ar_norm_tp_size = 1
        self.use_combine_v2 = bool(
            envs.VLLM_ILU_IXMM_COMBINE_V2
            and getattr(self.ops, "combine_v2", None) is not None
            and getattr(self.ops, "combine_v2_workspace_size", None) is not None
            and spec.ep_size in (1, 2, 4, 8, 16)
            and spec.local_experts <= 64
        )
        self.shared_combine_v2_bytes = 0
        self.shared_combine_v2_workspace: torch.Tensor | None = None
        if self.use_combine_v2:
            max_cap = max(valid_caps)
            self.shared_combine_v2_bytes = int(
                self.ops.combine_v2_workspace_size(
                    _recv_rows(spec, max_cap),
                    spec.hidden_size,
                    spec.local_experts,
                    spec.ep_size,
                    max_cap,
                    spec.top_k,
                )
            )
            if self.shared_combine_v2_bytes <= 0:
                raise ValueError("IXMM returned an empty Combine V2 workspace")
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
            if self.use_combine_v2:
                combine_bytes = 0
            else:
                combine_bytes = int(
                    self.ops.combine_workspace_size(
                        _recv_rows(spec, tokens),
                        spec.hidden_size,
                        tokens,
                        spec.top_k,
                    )
                )
            if dispatch_bytes <= 0 or (not self.use_combine_v2 and combine_bytes <= 0):
                raise ValueError("IXMM returned an empty communication workspace")
            self.sizes[tokens] = (dispatch_bytes, combine_bytes)
        self.buffers: dict[int, IxmmLLShapeBuffers] = {}

    def close(self) -> None:
        """Drop borrowed PyTorch views before freeing symmetric heap blocks."""
        self.closed = True
        self.buffers.clear()
        self.shared_combine_v2_workspace = None
        self.tp_workspace = None
        self.tp_out = None
        self.tp_team = None
        self.router_workspace = None
        self.router_weights = None
        self.router_ids = None
        self.router_max_tokens = 0

        if self.tp_ar_norm_workspace is not None:
            dev_idx = self.tp_ar_norm_workspace.device.index
            key = 0 if dev_idx is None else int(dev_idx)
            active = _ACTIVE_TP_AR_NORM.get(key)
            if active is not None and active[1] is self.tp_ar_norm_workspace:
                _ACTIVE_TP_AR_NORM.pop(key, None)
        self.tp_ar_norm_workspace = None

    @property
    def has_fused_tp1_shared(self) -> bool:
        combine_epilogue = (
            bool(getattr(self.ops, "combine_v2_supports_epilogue", False))
            if getattr(self, "use_combine_v2", False)
            else bool(getattr(self.ops, "combine_supports_shared_x", False))
        )
        return (
            self.tp_size == 1
            and getattr(self.ops, "fused_dispatch_send_fc1", None) is not None
            and getattr(self.ops, "fused_dispatch_recv_fc2", None) is not None
            and getattr(self.ops, "swiglu_quant", None) is not None
            and combine_epilogue
        )

    @staticmethod
    def _fused_tp_join_requested(tp_size: int) -> bool:
        return (
            tp_size > 1
            and bool(envs.VLLM_ILU_DISABLE_DEEPEP)
            and bool(envs.VLLM_ILU_LL_FUSED_AG_AR)
        )

    def plan_tp_join(self, ep_group: Any, tp_group: Any) -> None:
        size = int(tp_group.world_size)
        self.tp_size = size
        if not self._fused_tp_join_requested(size):
            return
        if size not in _SUPPORTED_TP_JOIN_SIZES or self.spec.ep_size % size != 0:
            raise ValueError(
                f"IXMM fused TP join requires tp_size in {_SUPPORTED_TP_JOIN_SIZES} "
                f"dividing ep_size={self.spec.ep_size}, got tp_size={size}"
            )
        # Consecutive EP ranks form each TP group (matches both NVSHMEM strided
        # TP sub-teams and WORLD_PAIRS fallback).
        start = (int(ep_group.rank_in_group) // size) * size
        if list(ep_group.ranks[start : start + size]) != list(tp_group.ranks):
            raise ValueError(
                "IXMM TP join requires contiguous TP groups in EP rank order"
            )
        if (
            size != self.spec.ep_size
            and getattr(self.ops, "nvshmem_host", None) is None
            and not _world_pairs_allowed()
        ):
            return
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

        if envs.VLLM_ILU_FUSED_TP_AR_NORM:
            try:
                from ixmm.comm.fused_tp_ar_resadd_norm import (
                    fused_tp_ar_resadd_norm_bf16,
                    fused_tp_ar_resadd_norm_workspace_size,
                )
            except ImportError:
                fused_tp_ar_resadd_norm_bf16 = None
                fused_tp_ar_resadd_norm_workspace_size = None
            if (
                fused_tp_ar_resadd_norm_bf16 is not None
                and fused_tp_ar_resadd_norm_workspace_size is not None
                and _supports_keyword(fused_tp_ar_resadd_norm_bf16, "quant_out")
                and _supports_keyword(fused_tp_ar_resadd_norm_bf16, "quant_scale_out")
            ):
                ar_max_tokens = max(max(self.capacities) * size, 64)
                ar_bytes = int(
                    fused_tp_ar_resadd_norm_workspace_size(
                        ar_max_tokens, self.spec.hidden_size, size
                    )
                )
                if ar_bytes > 0:
                    self.ops.tp_ar_norm_quant = fused_tp_ar_resadd_norm_bf16
                    self.tp_ar_norm_workspace_bytes = ar_bytes
                    self.tp_ar_norm_max_tokens = ar_max_tokens
                    self.tp_ar_norm_tp_size = size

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
        max_rows = _recv_rows(spec, max_tokens)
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
        tp_out: torch.Tensor | None = None
        tp_warmup_shared: torch.Tensor | None = None
        if self.tp_workspace_bytes:
            tp_out = torch.empty(
                (max_tokens * self.tp_size, spec.hidden_size),
                dtype=torch.bfloat16,
                device=dev,
            )
            tp_warmup_shared = torch.zeros(
                (self.tp_size, spec.hidden_size),
                dtype=torch.bfloat16,
                device=dev,
            )
        quant_a_base: torch.Tensor | None = None
        shared_fc1_base: torch.Tensor | None = None
        shared_act_base: torch.Tensor | None = None
        shared_scale_base: torch.Tensor | None = None
        shared_out_base: torch.Tensor | None = None
        shared_layouts: torch.Tensor | None = None
        if self.has_fused_tp1_shared:
            quant_a_base = torch.empty(
                (max_tokens, spec.hidden_size), dtype=torch.int8, device=dev
            )
            shared_fc1_base = torch.empty(
                (max_tokens, 2 * spec.intermediate_size),
                dtype=torch.bfloat16,
                device=dev,
            )
            shared_act_base = torch.empty(
                (max_tokens, spec.intermediate_size), dtype=torch.int8, device=dev
            )
            shared_scale_base = torch.empty(max_tokens, dtype=torch.float32, device=dev)
            shared_out_base = torch.empty(
                (max_tokens, spec.hidden_size), dtype=torch.bfloat16, device=dev
            )
            lengths = torch.arange(max_tokens + 1, device=dev, dtype=torch.int32)
            shared_layouts = torch.stack((torch.zeros_like(lengths), lengths), dim=1)

        router_workspace: torch.Tensor | None = None
        router_weights: torch.Tensor | None = None
        router_ids: torch.Tensor | None = None
        router_max_tokens = 0
        router_fn = getattr(self.ops, "router_gate_topk", None)
        router_ws_fn = getattr(self.ops, "router_gate_topk_workspace_size", None)
        if router_fn is not None and router_ws_fn is not None:
            router_max_tokens = max_tokens * self.tp_size
            global_experts = spec.local_experts * spec.ep_size
            router_bytes = max(
                int(router_ws_fn(m, global_experts, spec.hidden_size))
                for m in range(1, router_max_tokens + 1)
            )
            router_workspace = torch.empty(
                max(16, router_bytes), dtype=torch.uint8, device=dev
            )
            router_weights = torch.empty(
                (router_max_tokens, spec.top_k), dtype=torch.float32, device=dev
            )
            router_ids = torch.empty(
                (router_max_tokens, spec.top_k), dtype=torch.int32, device=dev
            )

        buckets: dict[int, _BucketLocalScratch] = {}
        for tokens in self.sizes:
            rows = _recv_rows(spec, tokens)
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
                quant_a=(quant_a_base[:tokens] if quant_a_base is not None else None),
                shared_fc1=(
                    shared_fc1_base[:tokens] if shared_fc1_base is not None else None
                ),
                shared_act=(
                    shared_act_base[:tokens] if shared_act_base is not None else None
                ),
                shared_scale=(
                    shared_scale_base[:tokens]
                    if shared_scale_base is not None
                    else None
                ),
                shared_out=(
                    shared_out_base[:tokens] if shared_out_base is not None else None
                ),
                shared_layout=(
                    shared_layouts[tokens : tokens + 1]
                    if shared_layouts is not None
                    else None
                ),
            )
        if is_cuda:
            torch.cuda.current_stream(dev).synchronize()
        return _LocalWorkspace(
            warmup_w2=warmup_w2,
            warmup_w2_scale=warmup_w2_scale,
            buckets=buckets,
            tp_out=tp_out,
            tp_warmup_shared=tp_warmup_shared,
            router_workspace=router_workspace,
            router_weights=router_weights,
            router_ids=router_ids,
            router_max_tokens=router_max_tokens,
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
        self.tp_out = local_ws.tp_out
        self.router_workspace = local_ws.router_workspace
        self.router_weights = local_ws.router_weights
        self.router_ids = local_ws.router_ids
        self.router_max_tokens = local_ws.router_max_tokens
        if self.use_combine_v2 and self.shared_combine_v2_bytes > 0:
            v2_alloc = self.shared_combine_v2_bytes + 8192
            v2_addr, v2_storage = self._cache.alloc_symmetric_bytes(
                group, v2_alloc, dev
            )

            def init_combine_v2():
                offset = (-v2_addr) % 4096
                ws = v2_storage[offset : offset + self.shared_combine_v2_bytes].view(
                    torch.int8
                )
                ws.zero_()
                if is_cuda:
                    torch.cuda.current_stream(dev).synchronize()
                self.shared_combine_v2_workspace = ws

            _group_stage(
                group, "combine v2 shared workspace", init_combine_v2, local=True
            )
            dist.barrier(group=group.cpu_group)
            max_cap = max(self.sizes)
            max_scratch = local_ws.buckets[max_cap]

            def warmup_v2():
                self.ops.combine_v2(
                    max_scratch.act,
                    max_scratch.act_scale,
                    local_ws.warmup_w2,
                    local_ws.warmup_w2_scale,
                    max_scratch.natural,
                    max_scratch.routes,
                    max_scratch.empty_ids,
                    max_scratch.empty_weights,
                    max_scratch.out,
                    self.shared_combine_v2_workspace,
                )

            _group_stage(group, "combine v2 warmup launch", warmup_v2)
            if is_cuda:
                _group_stage(
                    group,
                    "combine v2 warmup completion",
                    lambda: torch.cuda.current_stream(dev).synchronize(),
                )
            if int(group.rank_in_group) == 0:
                logger.info(
                    "IXMM LL decode: Combine V2 active "
                    "(shared_ws=%.2f MB, schedule=%s)",
                    self.shared_combine_v2_bytes / (1024.0 * 1024.0),
                    os.environ.get("IXMM_COMBINE_TOKEN_V2_SCHEDULE", "auto"),
                )

        for tokens in self.sizes:
            self._initialize_bucket(tokens, dev, is_cuda, group, local_ws)

        if self.tp_workspace_bytes:
            self.tp_team = self._cache.get_or_create_tp_team(
                group, self.tp_size, is_cuda
            )
            use_tp_join = True
            if self.tp_team is None:
                # Without an explicit NVSHMEM TP sub-team, fused TP join slices
                # TEAM_WORLD via WORLD_PAIRS. Honor an explicit user disable
                # across all EP ranks (skipping fused TP join and falling back
                # to standard TP AG/AR) instead of crashing inside warmup_join.
                can_world_pairs = _world_pairs_allowed()
                control = getattr(group, "cpu_group", None)
                if control is not None and dist.is_initialized():
                    votes: list[bool | None] = [None] * int(group.world_size)
                    dist.all_gather_object(votes, can_world_pairs, group=control)
                    use_tp_join = all(bool(v) for v in votes)
                else:
                    use_tp_join = can_world_pairs
                if use_tp_join:
                    os.environ.setdefault(_WORLD_PAIRS_ENV, "1")
                else:
                    self.tp_workspace_bytes = 0
                    self.tp_ar_norm_workspace_bytes = 0
                    self.tp_out = None
                    if int(group.rank_in_group) == 0:
                        logger.warning(
                            "IXMM fused TP join unavailable (%s=%r without "
                            "NVSHMEM TP sub-team); falling back to TP "
                            "AllGather/AllReduce",
                            _WORLD_PAIRS_ENV,
                            os.environ.get(_WORLD_PAIRS_ENV),
                        )

            if use_tp_join:
                alloc_bytes = self.tp_workspace_bytes + 255
                addr, storage = self._cache.alloc_symmetric_bytes(
                    group, alloc_bytes, dev
                )

                def init_join():
                    offset = (-addr) % 256
                    self.tp_workspace = storage.narrow(
                        0, offset, self.tp_workspace_bytes
                    )
                    self.tp_workspace.zero_()
                    if is_cuda:
                        torch.cuda.current_stream(dev).synchronize()

                _group_stage(group, "TP join workspace", init_join, local=True)

                # Pre-warm tp_join outside CUDA Graph capture so
                # CommEnsureStateReady (ring_topo H2D sync on CoreX 5.1+) and
                # half_meta initialization complete before any captured graph
                # runs.
                first_buf = next(iter(self.buffers.values()))
                warmup_tokens = [1] * self.tp_size
                join_kwargs: dict[str, Any] = {
                    "router_scale": 1.0,
                    "shared_scale": 1.0,
                }
                if self.tp_team is not None:
                    join_kwargs["team"] = self.tp_team

                def warmup_join():
                    assert self.tp_out is not None
                    assert local_ws.tp_warmup_shared is not None
                    assert self.tp_workspace is not None
                    self.ops.tp_join(
                        first_buf.out[:1].contiguous(),
                        local_ws.tp_warmup_shared,
                        warmup_tokens,
                        self.tp_out[: self.tp_size],
                        self.tp_workspace,
                        **join_kwargs,
                    )

                _group_stage(group, "TP join warmup launch", warmup_join)
                if is_cuda:
                    _group_stage(
                        group,
                        "TP join warmup completion",
                        lambda: torch.cuda.current_stream(dev).synchronize(),
                    )

        if self.tp_ar_norm_workspace_bytes:
            use_tp_ar_norm = True
            if self.tp_team is None:
                can_ar_world_pairs = _world_pairs_allowed(_AR_NORM_WORLD_PAIRS_ENV)
                control = getattr(group, "cpu_group", None)
                if control is not None and dist.is_initialized():
                    ar_votes: list[bool | None] = [None] * int(group.world_size)
                    dist.all_gather_object(ar_votes, can_ar_world_pairs, group=control)
                    use_tp_ar_norm = all(bool(v) for v in ar_votes)
                else:
                    use_tp_ar_norm = can_ar_world_pairs
                if use_tp_ar_norm:
                    os.environ.setdefault(_AR_NORM_WORLD_PAIRS_ENV, "1")
                else:
                    self.tp_ar_norm_workspace_bytes = 0
                    if int(group.rank_in_group) == 0:
                        logger.warning(
                            "IXMM fused TP AR+norm unavailable (%s=%r without "
                            "NVSHMEM TP sub-team); falling back to standard "
                            "o_proj AllReduce + RMSNorm",
                            _AR_NORM_WORLD_PAIRS_ENV,
                            os.environ.get(_AR_NORM_WORLD_PAIRS_ENV),
                        )

            if use_tp_ar_norm:
                ar_team = 0 if self.tp_team is None else int(self.tp_team)
                ar_alloc_bytes = self.tp_ar_norm_workspace_bytes + 255
                ar_addr, ar_storage = self._cache.alloc_symmetric_bytes(
                    group, ar_alloc_bytes, dev
                )

                def init_ar_norm():
                    offset = (-ar_addr) % 256
                    self.tp_ar_norm_workspace = ar_storage.narrow(
                        0, offset, self.tp_ar_norm_workspace_bytes
                    )
                    self.tp_ar_norm_workspace.zero_()
                    if is_cuda:
                        torch.cuda.current_stream(dev).synchronize()

                _group_stage(group, "TP AR+norm workspace", init_ar_norm, local=True)
                dist.barrier(group=group.cpu_group)

                # Pre-warm fused TP AR+ResAdd+RMSNorm outside CUDA Graph capture
                # so one-time communicator state initialization completes before
                # any captured graph runs.
                def warmup_ar_norm():
                    assert self.tp_ar_norm_workspace is not None
                    h = self.spec.hidden_size
                    w_x = torch.zeros((1, h), dtype=torch.bfloat16, device=dev)
                    w_res = torch.zeros((1, h), dtype=torch.bfloat16, device=dev)
                    w_weight = torch.ones((h,), dtype=torch.bfloat16, device=dev)
                    w_norm = torch.empty((1, h), dtype=torch.bfloat16, device=dev)
                    w_q = torch.empty((1, h), dtype=torch.int8, device=dev)
                    w_s = torch.empty((1,), dtype=torch.float32, device=dev)
                    self.ops.tp_ar_norm_quant(
                        w_x,
                        w_res,
                        w_weight,
                        1e-5,
                        w_res,
                        w_norm,
                        tp_size=self.tp_ar_norm_tp_size,
                        workspace=self.tp_ar_norm_workspace,
                        team=ar_team,
                        quant_out=w_q,
                        quant_scale_out=w_s,
                    )

                _group_stage(group, "TP AR+norm warmup launch", warmup_ar_norm)
                if is_cuda:
                    _group_stage(
                        group,
                        "TP AR+norm warmup completion",
                        lambda: torch.cuda.current_stream(dev).synchronize(),
                    )
                if is_cuda and self.tp_ar_norm_workspace is not None:
                    dev_idx = self.tp_ar_norm_workspace.device.index
                    key = 0 if dev_idx is None else int(dev_idx)
                    _ACTIVE_TP_AR_NORM[key] = (
                        self.ops.tp_ar_norm_quant,
                        self.tp_ar_norm_workspace,
                        self.tp_ar_norm_tp_size,
                        self.spec.hidden_size,
                        self.tp_ar_norm_max_tokens,
                        ar_team,
                    )
                    logger.info_once(
                        "IXMM fused TP AR+ResAdd+RMSNorm+INT8 enabled "
                        "(tp=%d, team=%d, hidden=%d, max_tokens=%d, ws=%d bytes)",
                        self.tp_ar_norm_tp_size,
                        ar_team,
                        self.spec.hidden_size,
                        self.tp_ar_norm_max_tokens,
                        self.tp_ar_norm_workspace_bytes,
                    )

        dist.barrier(group=group.cpu_group)

    def _initialize_bucket(self, tokens, dev, is_cuda, group, local_ws):
        dispatch_size, combine_size = self.sizes[tokens]
        scratch = local_ws.buckets[tokens]
        alloc_bytes = dispatch_size + combine_size + 8192
        addr, storage = self._cache.alloc_symmetric_bytes(group, alloc_bytes, dev)

        def make_buffers():
            offset = (-addr) % 4096
            dispatch = storage[offset : offset + dispatch_size].view(torch.int8)
            if self.use_combine_v2:
                assert self.shared_combine_v2_workspace is not None
                combine = self.shared_combine_v2_workspace
            else:
                combine_offset = offset + ((dispatch_size + 4095) // 4096) * 4096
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
                quant_a=scratch.quant_a,
                shared_fc1=scratch.shared_fc1,
                shared_act=scratch.shared_act,
                shared_scale=scratch.shared_scale,
                shared_out=scratch.shared_out,
                shared_layout=scratch.shared_layout,
            )

        buf = _group_stage(group, "bucket tensor views", make_buffers, local=True)
        _group_stage(
            group, "dispatch_init", lambda: self.ops.dispatch_init(buf.dispatch)
        )

        if not self.use_combine_v2:
            # Pre-warm Combine V1 outside CUDA Graph capture so its one-time
            # wire cudaMemsetAsync and initial generation advance never enter a
            # captured graph.
            def warmup():
                self.ops.combine(
                    buf.act,
                    buf.act_scale,
                    local_ws.warmup_w2,
                    local_ws.warmup_w2_scale,
                    buf.hot,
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

    def dispatch_send(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        quant_input: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> IxmmLLShapeBuffers:
        buf = self.buffers[x.shape[0]]
        if quant_input is not None:
            q, scale = quant_input
            self.ops.dispatch_send(q, scale, ids, buf.dispatch, self.spec.local_experts)
        else:
            self.ops.dispatch_send(
                x, buf.scale, ids, buf.dispatch, self.spec.local_experts
            )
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
    """Update converted scales and re-pack V4 W13 if overwritten in-place."""
    from .experts.ilu_ixmm_w4a8 import (
        invalidate_v4_weight,
        is_v4_weight_stale,
        pack_w13_v4_inplace,
        update_v4_weight_scale,
    )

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
            if state.v4_packed:
                w13 = state.weights.w13_weight
                if is_v4_weight_stale(w13):
                    invalidate_v4_weight(w13)
                    pack_w13_v4_inplace(w13, state.weights.w13_weight_scale)
                else:
                    update_v4_weight_scale(w13, state.weights.w13_weight_scale)
        if nvsm_weights is not None:
            divisor = nvsm_weights.spec.code_multiplier
            for name in ("w13_weight_scale", "w2_weight_scale"):
                torch.div(
                    getattr(layer, name), divisor, out=getattr(nvsm_weights, name)
                )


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

    from .experts.ilu_ixmm_w4a8 import can_use_v5_fc1, pack_w13_v4_inplace

    if can_use_v5_fc1(ixmm_weights.w13_weight):
        # TG-300 (ivcore30) V5 FC1 consumes canonical NN weights directly and
        # outperforms V4 by ~23 us/layer without in-place weight repacking.
        v4_packed = False
    else:
        v4_packed = pack_w13_v4_inplace(
            ixmm_weights.w13_weight, ixmm_weights.w13_weight_scale
        )

    state = IxmmLLLayerState(
        runtime=runtime,
        compute=compute,
        weights=ixmm_weights,
        v4_packed=v4_packed,
    )
    setattr(layer, _LAYER_STATE_ATTR, state)
    return state


def _extract_w8a8_projection(
    proj: Any, expected_k: int, expected_n: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return zero-copy ``(weight[k, n], scale[n])`` for a W8A8 shared linear."""
    scheme = getattr(proj, "scheme", None)
    get_params = getattr(scheme, "_get_layer_params", None)
    if get_params is None or getattr(proj, "bias", None) is not None:
        return None
    weight, scale, static, zero, adjust = get_params(proj)
    if static is not None or zero is not None or adjust is not None:
        return None
    info = getattr(scheme, "gemm_info", None)
    if info is None or info.pad_k != info.k or info.get_pad_n() != info.get_n():
        return None
    fmt = info.format_str
    if fmt == "NN":
        w = weight
    elif fmt == "TN":
        w = weight.t()
    else:
        return None
    if (
        not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.dtype != torch.int8
        or tuple(w.shape) != (expected_k, expected_n)
        or (w.data_ptr() & 63) != 0
    ):
        return None
    if fmt == "NN":
        if w.stride(1) != 1 or w.stride(0) < expected_n:
            return None
        leading_stride = w.stride(0)
    else:
        if w.stride(0) != 1 or w.stride(1) < expected_k:
            return None
        leading_stride = w.stride(1)
    if leading_stride % 64 != 0 or leading_stride >= (1 << 20) or expected_n % 2 != 0:
        return None
    if (
        not isinstance(scale, torch.Tensor)
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
        or scale.numel() != expected_n
    ):
        return None
    return w, scale.view(-1)


def _extract_shared_swiglu_limit(act_fn: Any) -> float | None:
    """Return IXMM ``swiglu_quant`` limit for supported activations, else None."""
    from vllm.model_executor.layers.activation import SiluAndMul, SiluAndMulWithClamp

    from vllm_iluvatar.model_executor.layers.activation import (
        IluSiluAndMul,
        IluSiluAndMulWithClamp,
    )

    if isinstance(act_fn, (SiluAndMulWithClamp, IluSiluAndMulWithClamp)):
        if (
            float(getattr(act_fn, "alpha", 1.0)) != 1.0
            or float(getattr(act_fn, "beta", 0.0)) != 0.0
        ):
            return None
        raw_limit = getattr(act_fn, "swiglu_limit", None)
        if raw_limit is None:
            return None
        limit = float(raw_limit)
        if not math.isfinite(limit) or limit < 0.0:
            return None
        return limit
    if type(act_fn) in (SiluAndMul, IluSiluAndMul):
        return -1.0
    return None


def _extract_w8a8_shared_params(
    shared_layer: Any, hidden_size: int, intermediate_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """Return ``(w13, s13, w2, s2, swiglu_limit)`` for fused TP1 shared dispatch."""
    gate_up = getattr(shared_layer, "gate_up_proj", None)
    down = getattr(shared_layer, "down_proj", None)
    act_fn = getattr(shared_layer, "act_fn", None)
    if gate_up is None or down is None or act_fn is None:
        return None
    if intermediate_size < 64 or intermediate_size % 64 != 0:
        return None
    limit = _extract_shared_swiglu_limit(act_fn)
    if limit is None:
        return None
    up = _extract_w8a8_projection(gate_up, hidden_size, 2 * intermediate_size)
    if up is None:
        return None
    dn = _extract_w8a8_projection(down, intermediate_size, hidden_size)
    if dn is None:
        return None
    return up[0], up[1], dn[0], dn[1], limit


def try_fused_router_gate_topk(
    state: IxmmLLLayerState,
    hidden: torch.Tensor,
    gate_mod: Any,
    router: Any,
    input_ids: torch.Tensor | None,
    ctx: Any,
    *,
    runner: Any = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run ``ixmm.fused.router_gate_topk`` into preallocated runtime scratch."""
    if not envs.VLLM_ILU_FUSED_ROUTER_GATE_TOPK:
        return None
    runtime = state.runtime
    router_fn = getattr(runtime.ops, "router_gate_topk", None)
    if (
        router_fn is None
        or runtime.router_workspace is None
        or runtime.router_weights is None
        or runtime.router_ids is None
        or gate_mod is None
        or router is None
    ):
        return None
    if runner is not None and (
        getattr(runner, "_fse_fuse_gate", False)
        or getattr(
            getattr(runner, "routed_experts", None), "custom_routing_function", None
        )
        is not None
    ):
        return None
    if isinstance(router, GroupedTopKRouter):
        if router.num_expert_group > 1 or router.topk_group > 1:
            return None
    elif not isinstance(router, (FusedTopKBiasRouter, FusedTopKRouter)):
        return None
    if (
        getattr(router, "custom_routing_function", None) is not None
        or getattr(router, "eplb_state", None) is not None
        or getattr(router, "capture_fn", None) is not None
        or getattr(router, "num_fused_shared_experts", 0) != 0
        or getattr(router, "_hash_indices_table", None) is not None
    ):
        return None

    router_scale = float(getattr(router, "routed_scaling_factor", 1.0))
    if math.isnan(router_scale):
        return None
    output_scale = float(getattr(state.compute, "output_scale", 1.0))
    if getattr(router, "apply_routed_scale_to_output", False) or (
        output_scale != 1.0 and router_scale != 1.0
    ):
        return None

    if (
        hidden.ndim != 2
        or hidden.dtype != torch.bfloat16
        or not hidden.is_cuda
        or not hidden.is_contiguous()
    ):
        return None
    rows, k = int(hidden.shape[0]), int(hidden.shape[1])
    global_experts = runtime.spec.local_experts * runtime.spec.ep_size
    top_k = int(getattr(router, "top_k", 0))
    if (
        rows <= 0
        or rows > runtime.router_max_tokens
        or k != runtime.spec.hidden_size
        or not (32 <= k <= _MAX_ROUTER_HIDDEN_SIZE)
        or (k % 32) != 0
        or not (1 <= global_experts <= _MAX_GLOBAL_EXPERTS)
        or not (1 <= top_k <= _MAX_TOPK)
        or top_k != runtime.spec.top_k
        or top_k > global_experts
    ):
        return None

    weight = getattr(gate_mod, "weight", None)
    if (
        weight is None
        or getattr(gate_mod, "bias", None) is not None
        or getattr(gate_mod, "tid2eid", None) is not None
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or weight.device != hidden.device
        or not weight.is_contiguous()
        or tuple(weight.shape) != (global_experts, k)
    ):
        return None
    if (
        runtime.router_workspace.device != hidden.device
        or runtime.router_weights.device != hidden.device
        or runtime.router_ids.device != hidden.device
    ):
        return None
    cuda_arch = getattr(runtime.ops, "cuda_arch", None)
    if cuda_arch is None:
        cuda_arch = "ivcore11" if is_ivcore11() else ""
    align = 64 if cuda_arch == "ivcore11" else 16
    if (hidden.data_ptr() % align) != 0 or (weight.data_ptr() % align) != 0:
        return None

    scoring_func = getattr(router, "scoring_func", None)
    if scoring_func not in _SUPPORTED_ROUTER_SCORING_FUNCS:
        return None
    bias = getattr(router, "e_score_correction_bias", None)
    if bias is not None:
        bias = bias.data
        if (
            bias.ndim != 1
            or bias.dtype != torch.float32
            or not bias.is_cuda
            or bias.device != hidden.device
            or not bias.is_contiguous()
            or int(bias.shape[0]) != global_experts
        ):
            return None
    bias_vl = getattr(router, "bias_vl", None)
    sentinel_lo = int(getattr(router, "image_sentinel_lo", 0) or 0)
    has_vl = bias_vl is not None and sentinel_lo > 0
    if bias_vl is not None and not isinstance(router, FusedTopKBiasRouter):
        return None
    ids_in: torch.Tensor | None = None
    if has_vl:
        bias_vl = bias_vl.data
        if (
            input_ids is None
            or input_ids.numel() != rows
            or not input_ids.is_cuda
            or input_ids.device != hidden.device
            or input_ids.dtype not in (torch.int32, torch.int64)
            or bias_vl.ndim != 1
            or bias_vl.dtype != torch.float32
            or not bias_vl.is_cuda
            or bias_vl.device != hidden.device
            or not bias_vl.is_contiguous()
            or int(bias_vl.shape[0]) != global_experts
        ):
            return None
        ids_flat = input_ids.reshape(-1)
        ids_in = ids_flat if ids_flat.is_contiguous() else ids_flat.contiguous()
    is_padding: torch.Tensor | None = None
    raw_pad = getattr(ctx, "is_padding", None) if ctx is not None else None
    if (
        vllm_envs.VLLM_MOE_SKIP_PADDING
        and raw_pad is not None
        and (
            not isinstance(router, GroupedTopKRouter)
            or getattr(router, "skip_padding", False)
        )
    ):
        if (
            raw_pad.ndim != 1
            or raw_pad.shape[0] < rows
            or raw_pad.dtype not in (torch.bool, torch.uint8)
            or not raw_pad.is_cuda
            or raw_pad.device != hidden.device
            or not raw_pad.is_contiguous()
        ):
            return None
        is_padding = raw_pad[:rows]

    topk_weights = runtime.router_weights[:rows]
    topk_ids = runtime.router_ids[:rows]
    router_fn(
        hidden,
        weight,
        topk_weights,
        topk_ids,
        top_k,
        bias=bias,
        is_padding=is_padding,
        bias_vl=bias_vl if has_vl else None,
        input_tokens=ids_in,
        workspace=runtime.router_workspace,
        routed_scaling_factor=router_scale,
        renormalize=bool(getattr(router, "renormalize", True)),
        image_sentinel_lo=sentinel_lo if has_vl else 0,
        scoring_func=scoring_func,
    )
    return topk_weights, topk_ids


def run_routed_experts(
    buf: IxmmLLShapeBuffers,
    state: IxmmLLLayerState,
    ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    shared_x: torch.Tensor | None = None,
    router_scale: float = 1.0,
    shared_scale: float = 1.0,
    out: torch.Tensor | None = None,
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
    use_v2 = bool(getattr(state.runtime, "use_combine_v2", False))
    if use_v2:
        combine_fn = state.runtime.ops.combine_v2
        supports_epilogue = bool(
            getattr(state.runtime.ops, "combine_v2_supports_epilogue", False)
        )
    else:
        combine_fn = state.runtime.ops.combine
        supports_epilogue = bool(
            getattr(state.runtime.ops, "combine_supports_shared_x", False)
        )
    out_buf = buf.out if out is None else out
    extra: dict[str, Any] = {}
    if supports_epilogue and (
        shared_x is not None or router_scale != 1.0 or shared_scale != 1.0
    ):
        extra["shared_x"] = shared_x
        extra["router_scale"] = float(router_scale)
        extra["shared_scale"] = float(shared_scale)
    # Compact deterministic dispatch_low_latency_v2 already orders rows per
    # expert by ascending (owner, token * topk + pick), so both Combine V1 and
    # Combine V2 consume buf.hot + buf.routes directly (hot-first scheduling).
    combine_fn(
        act,
        act_scale,
        state.weights.w2_weight,
        state.weights.w2_weight_scale,
        buf.hot,
        buf.routes,
        ids,
        topk_weights,
        out_buf,
        buf.combine,
        **extra,
    )
    return out_buf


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
    dispatch_quant_input: tuple[torch.Tensor, torch.Tensor] | None = None,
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
        if dispatch_quant_input is not None:
            q_in, s_in = dispatch_quant_input
            dispatch_quant_input = (
                torch.nn.functional.pad(q_in, (0, 0, 0, padding)),
                torch.nn.functional.pad(s_in, (0, padding), value=1.0),
            )

    tp_world = int(tp_group.world_size)
    # TP1 exact-bucket fused path (matches ixmm pipeline_dp_ep.py):
    # [reuse pre-quantized INT8 or dynamic_int8_quant]
    # -> fused_dispatch_send_shared_fc1 -> ixmm.fused.swiglu_quant
    # -> fused_dispatch_recv_shared_fc2 -> FC1 -> swiglu_quant
    # -> combine(shared_x=buf.shared_out).
    if (
        tp_chunk_sizes is None
        and tp_world == 1
        and padding == 0
        and getattr(runtime, "has_fused_tp1_shared", False)
        and (
            dispatch_quant_input is not None
            or (
                isinstance(shared_input, torch.Tensor)
                and shared_input.data_ptr() == hidden.data_ptr()
                and shared_input.shape == hidden.shape
                and shared_input.stride() == hidden.stride()
            )
        )
    ):
        shared_params = _extract_w8a8_shared_params(
            shared_layer,
            runtime.spec.hidden_size,
            runtime.spec.intermediate_size,
        )
        if shared_params is not None:
            buf = runtime.buffers[capacity]
            if (
                buf.quant_a is not None
                and buf.shared_fc1 is not None
                and buf.shared_act is not None
                and buf.shared_scale is not None
                and buf.shared_out is not None
                and buf.shared_layout is not None
            ):
                w_s13, s_s13, w_s2, s_s2, shared_limit = shared_params
                if dispatch_quant_input is not None:
                    q_in, s_in = dispatch_quant_input
                    q_in = q_in if q_in.is_contiguous() else q_in.contiguous()
                    s_in = s_in if s_in.is_contiguous() else s_in.contiguous()
                else:
                    hidden_contig = (
                        hidden if hidden.is_contiguous() else hidden.contiguous()
                    )
                    ixf_ops.dynamic_scaled_int8_quant(
                        buf.quant_a, hidden_contig, buf.scale
                    )
                    q_in, s_in = buf.quant_a, buf.scale
                runtime.ops.fused_dispatch_send_fc1(
                    q_in,
                    s_in,
                    ids,
                    w_s13,
                    s_s13,
                    buf.shared_fc1,
                    buf.dispatch,
                    runtime.spec.local_experts,
                )
                runtime.ops.swiglu_quant(
                    buf.shared_fc1,
                    buf.shared_layout,
                    buf.shared_act,
                    buf.shared_scale,
                    0,
                    shared_limit,
                )
                runtime.ops.fused_dispatch_recv_fc2(
                    buf.recv,
                    buf.recv_scale,
                    buf.natural,
                    buf.routes,
                    buf.shared_act,
                    buf.shared_scale,
                    w_s2,
                    s_s2,
                    buf.shared_out,
                    buf.dispatch,
                    runtime.spec.top_k,
                    hot_first_group_layout=buf.hot,
                )
                return run_routed_experts(
                    buf,
                    state,
                    ids,
                    weights,
                    shared_x=buf.shared_out,
                    router_scale=routed_scale,
                    shared_scale=1.0,
                )

    buffers = (
        runtime.dispatch_send(hidden, ids, quant_input=dispatch_quant_input)
        if dispatch_quant_input is not None
        else runtime.dispatch_send(hidden, ids)
    )
    shared = shared_layer(shared_input)
    runtime.dispatch_recv(buffers)

    combine_epilogue = (
        getattr(runtime.ops, "combine_v2_supports_epilogue", False)
        if getattr(runtime, "use_combine_v2", False)
        else getattr(runtime.ops, "combine_supports_shared_x", False)
    )
    if tp_chunk_sizes is None and tp_world == 1 and combine_epilogue:
        if padding == 0:
            return run_routed_experts(
                buffers,
                state,
                ids,
                weights,
                shared_x=shared.contiguous(),
                router_scale=routed_scale,
                shared_scale=1.0,
            )
        routed = run_routed_experts(
            buffers, state, ids, weights, router_scale=float(routed_scale)
        )
        return shared + routed[: shared.shape[0]]

    routed = run_routed_experts(buffers, state, ids, weights)

    if (
        tp_chunk_sizes is not None
        and use_fused_ag_ar
        and runtime.tp_workspace is not None
    ):
        # The fused kernel consumes the unpadded local slice and produces the
        # full token order with canonical-rank shared AllReduce + BF16 rounding.
        local_rows = int(tp_chunk_sizes[int(tp_group.rank_in_group)])
        shared_contig = shared.contiguous()
        tp_out = getattr(runtime, "tp_out", None)
        out = (
            tp_out[: shared_contig.shape[0]]
            if tp_out is not None
            and tp_out.shape[0] >= shared_contig.shape[0]
            and tp_out.dtype == shared_contig.dtype
            else torch.empty_like(shared_contig)
        )
        join_kwargs: dict[str, Any] = {
            "router_scale": float(routed_scale),
            "shared_scale": 1.0,
        }
        tp_team = getattr(runtime, "tp_team", None)
        if tp_team is not None:
            join_kwargs["team"] = tp_team
        runtime.ops.tp_join(
            routed[:local_rows].contiguous(),
            shared_contig,
            [int(n) for n in tp_chunk_sizes],
            out,
            runtime.tp_workspace,
            **join_kwargs,
        )
        return out

    if tp_chunk_sizes is not None:
        max_chunk = max(tp_chunk_sizes)
        routed_shard = routed[:max_chunk]
        if routed_scale != 1.0:
            routed_shard.mul_(routed_scale)
        routed_full = _all_gather_tp_shards(routed_shard, tp_chunk_sizes, tp_group)
        if tp_world > 1:
            shared = tp_group.all_reduce(shared)
        return shared + routed_full[: shared.shape[0]]

    routed_local = routed[: shared.shape[0]]
    if routed_scale != 1.0:
        routed_local.mul_(routed_scale)
    if tp_world > 1:
        shared = tp_group.all_reduce(shared)
    return shared + routed_local


def select_ixmm_ll_decode(owner, hidden, local_tokens):
    state = get_layer_state(owner.experts.routed_experts)
    if (
        state is None
        or getattr(owner.experts, "shared_experts", None) is None
        or hidden.dtype != torch.bfloat16
        or not owner._is_all_ranks_decode_only()
    ):
        return None
    # Capture-only left MTP step0/tail on NVSM. NVSM dispatch only accepts
    # BF16 and re-quantizes, so fuse_norm INT8 could not feed send outside
    # the graph. Eager IXMM reuses the same capacity buffers +
    # ``dispatch_quant_input`` path when VLLM_ILU_IXMM_LL_EAGER=1.
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing and not envs.VLLM_ILU_IXMM_LL_EAGER:
        return None
    capacity = state.runtime.capacity_for(local_tokens)
    if capacity is None:
        return None
    if capacity not in state.runtime.logged_capture_sizes:
        state.runtime.logged_capture_sizes.add(capacity)
        if get_ep_group().rank_in_group == 0:
            logger.info(
                "Selected IXMM LL decode for %s (local capacity=%d)",
                "graph capture" if capturing else "eager decode",
                capacity,
            )
    return state, capacity


def prepare_model_decode(model, ep_group, tp_group, *, extra_models=()):
    """Agree the target layer list before any rank enters per-layer collectives."""
    from .ilu_fused_moe_ep import IluFusedMoEEP

    layers = {}
    for idx, mod in enumerate((model, *extra_models)):
        if mod is None:
            continue
        key_prefix = "" if idx == 0 else f"extra{idx}."
        for name, owner in mod.named_modules():
            if not isinstance(owner, IluFusedMoEEP):
                continue
            runner = getattr(owner, "experts", None)
            routed = getattr(runner, "routed_experts", None)
            if not getattr(routed, _CAPACITIES_ATTR, ()):
                continue
            if getattr(runner, "shared_experts", None) is None:
                continue
            if runner.moe_config.in_dtype != torch.bfloat16:
                continue
            method = getattr(
                runner._quant_method, "old_quant_method", runner._quant_method
            )
            compute = getattr(method, "_compute", None)
            weights = getattr(method, "_runtime_weights", None)
            if compute is not None and weights is not None:
                layers[f"{key_prefix}{name}"] = (routed, compute, weights)

    use_ll_decode = getattr(model, "use_ixmm_ll_decode", None)
    enabled = bool(
        envs.VLLM_ILU_V41_IXMM_LL_DECODE
        or (callable(use_ll_decode) and use_ll_decode())
    )
    extra_vote_fn = getattr(model, "_ilu_decode_prepare_vote", None)
    if callable(extra_vote_fn):
        vote: tuple = (enabled, tuple(sorted(layers)), extra_vote_fn())
    else:
        vote = (enabled, tuple(sorted(layers)))
    votes = [None] * int(ep_group.world_size)
    dist.all_gather_object(votes, vote, group=ep_group.cpu_group)
    if callable(extra_vote_fn):
        model._ilu_decode_prepare_votes = [
            v[2] if isinstance(v, tuple) and len(v) >= 3 else None for v in votes
        ]
    if any(v[:2] != vote[:2] for v in votes) or not enabled or not layers:
        if any(v[0] for v in votes) and int(ep_group.rank_in_group) == 0:
            logger.warning(
                "IXMM LL decode layer plan unavailable or inconsistent; "
                "all %d EP ranks are using NVSM",
                ep_group.world_size,
            )
        return
    for name in vote[1]:
        maybe_prepare_layer(*layers[name], ep_group=ep_group, tp_group=tp_group)


def _active_tp_ar_norm_for_device(
    device: torch.device | None = None,
) -> tuple[Any, torch.Tensor, int, int, int, int] | None:
    if not _ACTIVE_TP_AR_NORM:
        return None
    if device is not None:
        if device.type != "cuda":
            return None
        dev_idx = 0 if device.index is None else int(device.index)
        return _ACTIVE_TP_AR_NORM.get(dev_idx)
    if torch.cuda.is_available():
        return _ACTIVE_TP_AR_NORM.get(int(torch.cuda.current_device()))
    return None


def can_use_ixmm_fused_tp_ar_resadd_norm(
    num_tokens: int,
    hidden_size: int,
    device: torch.device | None = None,
) -> bool:
    """Return True when the active IXMM TP AR+ResAdd+RMSNorm+INT8 workspace fits."""
    active = _active_tp_ar_norm_for_device(device)
    if active is None:
        return False
    _, _, _, active_hidden, max_tokens, _ = active
    return 0 < num_tokens <= max_tokens and hidden_size == active_hidden


def run_ixmm_fused_tp_ar_resadd_norm_quant(
    input_: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    return_normed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Run fused TP AllReduce + ResidualAdd + RMSNorm + per-token INT8 quant."""
    active = _active_tp_ar_norm_for_device(input_.device)
    assert active is not None
    op_fn, workspace, tp_size, _, _, team = active
    x = input_ if input_.is_contiguous() else input_.contiguous()
    res = residual if residual.is_contiguous() else residual.contiguous()
    t, h = x.shape
    q_out = torch.empty((t, h), dtype=torch.int8, device=x.device)
    scales = torch.empty((t,), dtype=torch.float32, device=x.device)
    norm_out = torch.empty_like(x)
    op_fn(
        x,
        res,
        weight,
        float(eps),
        res,
        norm_out,
        tp_size=tp_size,
        workspace=workspace,
        team=team,
        quant_out=q_out,
        quant_scale_out=scales,
    )
    return q_out, (norm_out if return_normed else None), res, scales
