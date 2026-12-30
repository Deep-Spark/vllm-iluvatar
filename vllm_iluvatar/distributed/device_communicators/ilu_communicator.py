# SPDX-License-Identifier: Apache-2.0
"""
IluCommunicator — Iluvatar GPU communicator for vLLM.

Inherits from the community CudaCommunicator and overrides communication
primitives to use ixformer.distributed (ixfd) instead of NCCL/pynccl.

The ixfd communication group is created internally from the standard torch
ProcessGroup passed in as device_group, so parallel_state.py does not need
any ixfd awareness.

Registered via IluPlatform.get_device_communicator_cls().
"""

import math
import socket
import weakref
from contextlib import contextmanager

import ixformer.distributed as ixfd
import torch
from torch.distributed import ProcessGroup
from torch.distributed.distributed_c10d import _world
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.device_communicators.cuda_communicator import (
    CudaCommunicator,
)
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger

from vllm_iluvatar import envs
from vllm_iluvatar.runtime_extensions import get_ragged_extension

from .compact_ragged import (
    compact_all_gather,
    compact_gather_beneficial,
    compact_reduce_scatter,
    compact_reduce_scatter_beneficial,
)

logger = init_logger(__name__)

# Explicit opt-in workaround for CoreX 5.0.1 libnccl.so.5.0.0.2289 (ixccl 2.28.9)
# multi-node strongstream.cc:314/383 bug where reusing one cross-node ncclComm
# across >1 CUDA graphs (or mixing eager after capture) deadlocks or raises
# ixErrorStreamCaptureInvalidated. Remove once CoreX SDK fixes strongstream.cc.
_MULTINODE_CAPTURE_COMMS: list[weakref.ref["IluCommunicator"]] = []
# CoreX libnccl.so.2 on ivcore30 requires one default-stream PyNCCL
# ncclCommInitRank + warmup all_reduce per worker before ixfd and side-stream
# collectives (e.g., PPHandler pp_broadcast + MoE shared-overlap aux_stream)
# run concurrently; skipping all PyNCCL init causes decode-step deadlocks on
# PPxPCPxEP. Warm up once and destroy immediately so zero duplicate
# PyNcclCommunicators are retained.
_IVCORE30_PYNCCL_RUNTIME_WARMED_UP = False


def _host_boot_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as f:
            boot_id = f.read().strip()
            if boot_id:
                return boot_id
    except OSError:
        pass
    return socket.gethostname()


def _live_multinode_capture_comms() -> list["IluCommunicator"]:
    live: list[IluCommunicator] = []
    kept: list[weakref.ref[IluCommunicator]] = []
    for ref in _MULTINODE_CAPTURE_COMMS:
        obj = ref()
        if obj is not None and obj._eager_ixfd_group is not None:
            live.append(obj)
            kept.append(ref)
    _MULTINODE_CAPTURE_COMMS[:] = kept
    return live


def begin_multinode_graph_capture(*, throwaway: bool) -> bool:
    if not envs.VLLM_ILU_MULTINODE_GRAPH_ISOLATED_COMM:
        return False
    comms = _live_multinode_capture_comms()
    return bool(comms)


def destroy_throwaway_multinode_graph_comms() -> None:
    if not envs.VLLM_ILU_MULTINODE_GRAPH_ISOLATED_COMM:
        return
    for comm in _live_multinode_capture_comms():
        comm._destroy_throwaway_graph_comms()


def prepare_next_multinode_graph_comm(*, throwaway: bool) -> None:
    comms = _live_multinode_capture_comms()
    if not comms:
        return
    names = []
    for comm in comms:
        comm.prepare_isolated_graph_comm(throwaway=throwaway)
        names.append(comm.unique_name)
    logger.info_once(
        "ILU multi-node CUDA graph isolated comm active "
        "(CoreX 5.0.1 libnccl strongstream.cc workaround): groups=%s",
        tuple(names),
    )


def end_multinode_graph_capture() -> None:
    for comm in _live_multinode_capture_comms():
        comm.clear_active_capture_comm()


def _as_gather_bytes(t: torch.Tensor) -> tuple[torch.Tensor, torch.dtype | None]:
    """Reinterpret an fp8 payload as raw bytes for a movement-only collective."""
    dtype = t.dtype
    if dtype.is_floating_point and dtype.itemsize == 1:
        return t.contiguous().view(torch.uint8), dtype
    return t, None


class IluCommunicator(CudaCommunicator):
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group: StatelessProcessGroup | None = None,
        use_all2all: bool = False,
    ):
        self._compact_ragged_gather = envs.VLLM_ILU_COMPACT_RAGGED_GATHER
        self._deterministic_ar: bool = False
        DeviceCommunicatorBase.__init__(
            self,
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
            use_all2all=use_all2all,
        )
        # Keep CudaCommunicator's attribute contract without eagerly creating a
        # duplicate PyNcclCommunicator on every group. Normal collectives use
        # ixfd or torch.distributed; callers that explicitly require PyNCCL
        # (such as the dedicated ``eplb`` group or CQ online swap/EPLB) obtain
        # it collectively via ``ensure_pynccl_comm()``.
        self.use_custom_allreduce = False
        self.use_torch_symm_mem = False
        self.use_flashinfer_allreduce = False
        self.use_flashinfer_pcie_ipc_allreduce = False
        self.use_aiter_allreduce = False
        self.pynccl_comm = None
        self.ca_comm = None
        self.qr_comm = None
        self.symm_mem_comm = None
        self.fi_ar_comm = None
        self.fi_pcie_ipc_ar_comm = None
        self.aiter_ar_comm = None
        self.use_aiter_ag_rs = False

        self.use_vllm_comm = not envs.VLLM_ILU_FORCE_NCCL_COMM
        self.tcp_store_group = tcp_store_group
        self.is_stateless_group = _world.pg_map.get(cpu_group, None) is None
        self.use_vllm_comm = self.use_vllm_comm and not self.is_stateless_group

        prefix = (unique_name or "").split(":")[0]
        if prefix == "eplb":
            self.ensure_pynccl_comm()
        else:
            self._warmup_ivcore30_pynccl_runtime()

        self._capture_ixfd_group = None
        self._graph_ixfd_groups: list[int] = []
        self._throwaway_graph_ixfd_groups: list[int] = []
        self._is_multinode = False
        if (
            self.use_vllm_comm
            and device_group is not None
            and not self.is_stateless_group
        ):
            self._eager_ixfd_group = ixfd.init_comm_with_store(device_group)
        else:
            self._eager_ixfd_group = None

        if (
            envs.VLLM_ILU_MULTINODE_GRAPH_ISOLATED_COMM
            and self._eager_ixfd_group is not None
            and self.world_size > 1
            and self.cpu_group is not None
        ):
            boot_ids = [None] * self.world_size
            torch.distributed.all_gather_object(
                boot_ids, _host_boot_id(), group=self.cpu_group
            )
            self._is_multinode = len(set(boot_ids)) > 1
            register_group = prefix in ("dp", "tp", "pp", "pcp", "dcp") or (
                prefix == "ep"
                and (envs.VLLM_ILU_FUSE_EP_COMBINE or envs.VLLM_ILU_MOE_EP_RS_TP_AG)
            )
            if self._is_multinode and register_group:
                _MULTINODE_CAPTURE_COMMS.append(weakref.ref(self))

        if self.use_all2all:
            if self.all2all_backend in ("naive", "allgather_reducescatter"):
                from vllm_iluvatar.distributed.device_communicators.all2all import (
                    AgRsAll2AllManager,
                )

                self.all2all_manager = AgRsAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_high_throughput":
                from vllm_iluvatar.distributed.device_communicators.all2all import (
                    DeepEPHTAll2AllManager,
                )

                self.all2all_manager = DeepEPHTAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_low_latency":
                from vllm_iluvatar.distributed.device_communicators.all2all import (
                    DeepEPLLAll2AllManager,
                )

                self.all2all_manager = DeepEPLLAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            else:
                raise ValueError(f"Unknown all2all backend: {self.all2all_backend}")

            logger.info_once(
                "Using %s all2all manager.",
                self.all2all_manager.__class__.__name__,
                scope="global",
            )

    def _warmup_ivcore30_pynccl_runtime(self) -> None:
        global _IVCORE30_PYNCCL_RUNTIME_WARMED_UP
        if (
            _IVCORE30_PYNCCL_RUNTIME_WARMED_UP
            or self.world_size <= 1
            or self.is_stateless_group
            or self.device.type != "cuda"
        ):
            return
        from vllm_iluvatar.ilu_util.arch import is_ivcore30

        if not is_ivcore30():
            return
        comm = self.ensure_pynccl_comm()
        try:
            if comm is not None:
                comm.destroy()
        finally:
            self.pynccl_comm = None
            _IVCORE30_PYNCCL_RUNTIME_WARMED_UP = True

    def ensure_pynccl_comm(self):
        """Collectively initialize ``self.pynccl_comm`` on demand.

        Must be called collectively by every rank in the group outside CUDA
        graph capture. Normal IluCommunicator collectives use ixfd or
        torch.distributed and do not require a duplicate PyNCCL communicator.
        """
        global _IVCORE30_PYNCCL_RUNTIME_WARMED_UP
        if self.pynccl_comm is not None or self.world_size <= 1:
            return self.pynccl_comm
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        self.pynccl_comm = PyNcclCommunicator(
            group=(
                self.cpu_group if self.tcp_store_group is None else self.tcp_store_group
            ),
            device=self.device,
        )
        if self.device.type == "cuda" and not getattr(
            self.pynccl_comm, "disabled", False
        ):
            _IVCORE30_PYNCCL_RUNTIME_WARMED_UP = True
        return self.pynccl_comm

    @property
    def ixfd_group(self):
        cap = getattr(self, "_capture_ixfd_group", None)
        if (
            cap is not None
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        ):
            return cap
        return getattr(self, "_eager_ixfd_group", None)

    @ixfd_group.setter
    def ixfd_group(self, value) -> None:
        self._eager_ixfd_group = value

    def _create_isolated_ixfd_group(self) -> int:
        from ixformer._C._distributed import comm as ccomm

        obj = [ccomm.create_nccl_unique_id() if self.rank_in_group == 0 else None]
        torch.distributed.broadcast_object_list(
            obj, src=self.ranks[0], group=self.cpu_group
        )
        comm = ccomm.init_communicator_by_nccl_id(
            obj[0], self.world_size, self.rank_in_group, 0, None
        )
        # Warm up outside stream capture so NCCL lazily connects proxy channels
        # before CUDA graph capture begins.
        buf = torch.ones(4, dtype=torch.bfloat16, device=self.device)
        ixfd.all_reduce(buf, group=comm, async_op=True)
        torch.cuda.synchronize(self.device)
        return comm

    def prepare_isolated_graph_comm(self, *, throwaway: bool) -> None:
        comm = self._create_isolated_ixfd_group()
        self._capture_ixfd_group = comm
        if throwaway:
            self._throwaway_graph_ixfd_groups.append(comm)
        else:
            self._graph_ixfd_groups.append(comm)

    def clear_active_capture_comm(self) -> None:
        self._capture_ixfd_group = None

    def _destroy_throwaway_graph_comms(self) -> None:
        for g in self._throwaway_graph_ixfd_groups:
            ixfd.destroy_process_group(g)
        self._throwaway_graph_ixfd_groups.clear()

    # ------------------------------------------------------------------
    # Communication primitives — override with ixfd
    # ------------------------------------------------------------------

    _DET_AR_CHUNK_ELEMS = 8_388_608

    @contextmanager
    def deterministic_all_reduce(self, enabled: bool = True):
        """Temporarily toggle deterministic BF16 all-reduce on this communicator."""
        prev = getattr(self, "_deterministic_ar", False)
        self._deterministic_ar = bool(enabled)
        try:
            yield
        finally:
            self._deterministic_ar = prev

    def _deterministic_all_reduce_bf16(self, input_: torch.Tensor) -> torch.Tensor:
        n = input_.numel()
        if n == 0:
            return input_
        flat = input_.contiguous().view(-1)
        chunk = self._DET_AR_CHUNK_ELEMS
        buf_len = min(n, chunk)
        gathered_flat = torch.empty(
            (self.world_size * buf_len,), dtype=input_.dtype, device=input_.device
        )
        acc_buf = torch.empty((buf_len,), dtype=torch.float32, device=input_.device)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            cur_len = end - start
            sub = flat[start:end]
            out_flat = (
                gathered_flat
                if cur_len == buf_len
                else gathered_flat[: self.world_size * cur_len]
            )
            self.all_gather_into_tensor(out_flat, sub)
            out_buf = out_flat.view(self.world_size, cur_len)
            acc = acc_buf[:cur_len]
            acc.copy_(out_buf[0])
            for r in range(1, self.world_size):
                acc.add_(out_buf[r])
            flat[start:end].copy_(acc)
        if not input_.is_contiguous():
            input_.copy_(flat.view_as(input_))
        return input_

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        if getattr(self, "_deterministic_ar", False) and input_.dtype == torch.bfloat16:
            return self._deterministic_all_reduce_bf16(input_)

        if self.use_vllm_comm:
            ixfd.all_reduce(input_, group=self.ixfd_group, async_op=True)
        else:
            torch.distributed.all_reduce(input_, group=self.device_group)
        return input_

    def all_gather_into_tensor(
        self, output: torch.Tensor, input_: torch.Tensor
    ) -> None:
        """Gather equal contributions into an existing buffer on this communicator."""
        if self.use_vllm_comm:
            ixfd.all_gather_into_tensor(
                output, input_, group=self.ixfd_group, async_op=True
            )
        else:
            torch.distributed.all_gather_into_tensor(
                output, input_, group=self.device_group
            )

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if dim < 0:
            dim += input_.dim()
        input_, restore_dtype = _as_gather_bytes(input_)
        input_size = input_.size()
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        self.all_gather_into_tensor(output_tensor, input_)
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        output_tensor = output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )
        if restore_dtype is not None:
            output_tensor = output_tensor.view(restore_dtype)
        return output_tensor

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        world_size = self.world_size
        assert -input_.dim() <= dim < input_.dim(), (
            f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        )
        if dim < 0:
            dim += input_.dim()

        if self.rank_in_group == dst:
            gather_list = [torch.empty_like(input_) for _ in range(world_size)]
        else:
            gather_list = None

        if self.use_vllm_comm:
            ixfd.gather(
                input_,
                gather_list,
                dst=self.ranks[dst],
                group=self.ixfd_group,
                async_op=True,
            )
        else:
            torch.distributed.gather(
                input_,
                gather_list,
                dst=self.ranks[dst],
                group=self.device_group,
            )

        if self.rank_in_group == dst:
            output_tensor = torch.cat(gather_list, dim=dim)
        else:
            output_tensor = None
        return output_tensor

    def all_gatherv(
        comm,
        input_: "torch.Tensor | list[torch.Tensor]",
        dim: int = 0,
        sizes: list[int] | None = None,
    ):
        """Device-group all-gather(v). ``comm`` is the owning ``CudaCommunicator``."""
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")
        world_size = comm.world_size

        # 'sizes' is unneeded when every rank contributes the same number of rows.
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        if sizes is None:

            def _all_gather_dev(inp: torch.Tensor) -> torch.Tensor:
                inp_c, restore_dtype = _as_gather_bytes(inp.contiguous())
                input_size = inp_c.size()
                output_size = (input_size[0] * world_size,) + tuple(input_size[1:])
                output_tensor = torch.empty(
                    output_size, dtype=inp_c.dtype, device=inp_c.device
                )
                if comm.use_vllm_comm:
                    ixfd.all_gather_into_tensor(
                        output_tensor, inp_c, group=comm.ixfd_group, async_op=True
                    )
                else:
                    torch.distributed.all_gather_into_tensor(
                        output_tensor, inp_c, group=comm.device_group
                    )
                if restore_dtype is not None:
                    output_tensor = output_tensor.view(restore_dtype)
                return output_tensor

            if isinstance(input_, torch.Tensor):
                return _all_gather_dev(input_)
            return [_all_gather_dev(inp) for inp in input_]

        # Variable-length all-gather (DP ranks carry different token counts):
        # pad every contribution to max(sizes), fixed-size all-gather, then slice
        # each rank back to its real length and concat.
        assert len(sizes) == world_size
        max_size = max(sizes)

        def _all_gatherv_dev(inp: torch.Tensor) -> torch.Tensor:
            inp_c, restore_dtype = _as_gather_bytes(inp.contiguous())
            s_self = sizes[comm.rank_in_group]
            assert inp_c.shape[0] == s_self, f"{inp_c.shape[0]} != {s_self}"
            rest = tuple(inp_c.shape[1:])
            if (
                getattr(comm, "_compact_ragged_gather", False)
                and compact_gather_beneficial(
                    sizes, math.prod(rest) * inp_c.element_size()
                )
                and not torch.cuda.is_current_stream_capturing()
            ):
                result = compact_all_gather(
                    inp_c, sizes, comm.rank_in_group, comm.all_reduce
                )
                if restore_dtype is not None:
                    result = result.view(restore_dtype)
                return result
            tiled_ragged = get_ragged_extension()
            rows = (
                tiled_ragged.rows_per_tile(inp_c, sizes, tiled_ragged.tile_mb)
                if tiled_ragged is not None
                else 0
            )
            if rows and not torch.cuda.is_current_stream_capturing():
                result = tiled_ragged.all_gather(
                    inp_c, sizes, comm.rank_in_group, rows, comm.all_gather_into_tensor
                )
                return (
                    result.view(restore_dtype) if restore_dtype is not None else result
                )
            # Padded rows [s_self:max_size] are sliced off after gather and never read.
            padded = torch.empty(
                (max_size,) + rest, dtype=inp_c.dtype, device=inp_c.device
            )
            if s_self > 0:
                padded[:s_self] = inp_c
            gathered = torch.empty(
                (world_size * max_size,) + rest,
                dtype=inp_c.dtype,
                device=inp_c.device,
            )
            if comm.use_vllm_comm:
                ixfd.all_gather_into_tensor(
                    gathered, padded, group=comm.ixfd_group, async_op=True
                )
            else:
                torch.distributed.all_gather_into_tensor(
                    gathered, padded, group=comm.device_group
                )
            gathered = gathered.view((world_size, max_size) + rest)
            parts = [gathered[r, : sizes[r]] for r in range(world_size)]
            result = torch.cat(parts, dim=0)
            if restore_dtype is not None:
                result = result.view(restore_dtype)
            return result

        if isinstance(input_, torch.Tensor):
            return _all_gatherv_dev(input_)
        return [_all_gatherv_dev(inp) for inp in input_]

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        world_size = self.world_size
        if dim < 0:
            dim += input_.dim()

        input_tensor = input_.movedim(0, dim).contiguous()

        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        output = torch.empty(
            output_shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        if self.use_vllm_comm:
            ixfd.reduce_scatter_tensor(
                output, input_tensor, group=self.ixfd_group, async_op=True
            )
        else:
            torch.distributed.reduce_scatter_tensor(
                output, input_tensor, group=self.device_group
            )

        return output.movedim(0, dim).contiguous()

    def reduce_scatterv(
        comm,
        input_: torch.Tensor,
        dim: int = -1,
        sizes: list[int] | None = None,
    ) -> torch.Tensor:
        """Device-group reduce-scatter(v)."""
        world_size = comm.world_size
        if dim < 0:
            dim += input_.dim()

        input_tensor = input_.movedim(0, dim)
        sizes_equal = sizes is None or sizes.count(sizes[0]) == len(sizes)

        if sizes_equal:
            input_tensor = input_tensor.contiguous()
            assert input_tensor.shape[0] % world_size == 0
            chunk_size = input_tensor.shape[0] // world_size
            output_shape = (chunk_size,) + tuple(input_tensor.shape[1:])
            output = torch.empty(
                output_shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            if comm.use_vllm_comm:
                ixfd.reduce_scatter_tensor(
                    output, input_tensor, group=comm.ixfd_group, async_op=True
                )
            else:
                torch.distributed.reduce_scatter_tensor(
                    output, input_tensor, group=comm.device_group
                )
            return output.movedim(0, dim).contiguous()

        # Variable-length reduce-scatter (DP ranks carry different token counts):
        # pad every segment to max(sizes), fixed-size reduce-scatter, slice off the
        # garbage padded rows.
        assert sizes is not None and len(sizes) == world_size
        assert input_tensor.shape[0] == sum(sizes)
        max_size = max(sizes)
        rest = tuple(input_tensor.shape[1:])
        tiled_ragged = get_ragged_extension()
        rows = (
            tiled_ragged.rows_per_tile(input_tensor, sizes, tiled_ragged.tile_mb)
            if tiled_ragged is not None
            else 0
        )
        if rows and not torch.cuda.is_current_stream_capturing():

            def reduce(output, input_chunk):
                if comm.use_vllm_comm:
                    ixfd.reduce_scatter_tensor(
                        output, input_chunk, group=comm.ixfd_group, async_op=True
                    )
                else:
                    torch.distributed.reduce_scatter_tensor(
                        output, input_chunk, group=comm.device_group
                    )

            result = tiled_ragged.reduce_scatter(
                input_tensor, sizes, comm.rank_in_group, rows, reduce
            )
            return result.movedim(0, dim).contiguous()
        if (
            getattr(comm, "_compact_ragged_gather", False)
            and hasattr(comm, "all_reduce")
            and compact_reduce_scatter_beneficial(
                sizes, math.prod(rest) * input_tensor.element_size()
            )
            and not torch.cuda.is_current_stream_capturing()
        ):
            out = compact_reduce_scatter(
                input_tensor, sizes, comm.rank_in_group, comm.all_reduce
            )
            return out.movedim(0, dim).contiguous()
        # Active slices [r*max_size : r*max_size + sizes[r]] are written by
        # every rank below; trailing padded rows are sliced off after RS.
        padded = torch.empty(
            (world_size * max_size,) + rest,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        offset = 0
        for r in range(world_size):
            s = sizes[r]
            if s > 0:
                padded[r * max_size : r * max_size + s] = input_tensor[
                    offset : offset + s
                ]
            offset += s
        out = torch.empty(
            (max_size,) + rest, dtype=input_tensor.dtype, device=input_tensor.device
        )
        if comm.use_vllm_comm:
            ixfd.reduce_scatter_tensor(
                out, padded, group=comm.ixfd_group, async_op=True
            )
        else:
            torch.distributed.reduce_scatter_tensor(
                out, padded, group=comm.device_group
            )
        out = out[: sizes[comm.rank_in_group]]
        return out.movedim(0, dim).contiguous()

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size

        if self.use_vllm_comm:
            ixfd.send(tensor, self.ranks[dst], self.ixfd_group)
        else:
            torch.distributed.send(tensor, self.ranks[dst], self.device_group)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        tensor = torch.empty(size, dtype=dtype, device=self.device)
        if self.use_vllm_comm:
            ixfd.recv(tensor, self.ranks[src], self.ixfd_group)
        else:
            torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def batch_isend_irecv(self, p2p_ops: list) -> None:
        # Elastic EP scale-up transfers weights to standby workers via p2p.
        # The community CudaCommunicator path is pynccl-only and raises
        # "No PyNCCL communicator found" on Iluvatar (pynccl disabled). Mirror
        # the send/recv split: ixfd for normal groups, and the TCPStore-backed
        # StatelessProcessGroup for stateless standby groups (same approach the
        # plugin already uses for broadcast/broadcast_device_tensor).
        if self.is_stateless_group:
            assert self.tcp_store_group is not None
            for op in p2p_ops:
                peer = op.group_peer
                if op.op is torch.distributed.isend:
                    self.tcp_store_group.send(op.tensor, peer)
                elif op.op is torch.distributed.irecv:
                    self.tcp_store_group.recv(op.tensor, peer)
                else:
                    raise ValueError(f"Unsupported p2p op: {op.op}")
            return
        if self.use_vllm_comm and self.ixfd_group is not None:
            for op in p2p_ops:
                peer = op.group_peer
                if op.op is torch.distributed.isend:
                    ixfd.isend(op.tensor, self.ranks[peer], self.ixfd_group)
                elif op.op is torch.distributed.irecv:
                    ixfd.irecv(op.tensor, self.ranks[peer], self.ixfd_group)
                else:
                    raise ValueError(f"Unsupported p2p op: {op.op}")
            return
        raise ValueError("No ixfd communicator available for non-stateless group")

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        if self.is_stateless_group:
            assert self.tcp_store_group is not None
            tensor.copy_(self.tcp_store_group.broadcast(tensor, src))
            return tensor
        if self.use_vllm_comm:
            ixfd.broadcast(
                tensor,
                src=self.ranks[src],
                group=self.ixfd_group,
                async_op=True,
            )
        else:
            torch.distributed.broadcast(tensor, self.ranks[src], self.device_group)
        return tensor

    def broadcast_device_tensor(
        self,
        tensor: torch.Tensor,
        src_global_rank: int,
        group=None,
    ):
        """Async broadcast for device tensors, returning a handle.

        Used by GroupCoordinator.broadcast_tensor_dict() to delegate
        GPU tensor broadcast to the communicator.
        """
        if self.is_stateless_group:
            assert self.tcp_store_group is not None
            src = self.ranks.index(src_global_rank)
            tensor.copy_(self.tcp_store_group.broadcast(tensor, src))
            return None
        if self.use_vllm_comm:
            g = group if group is not None else self.ixfd_group
            return ixfd.broadcast(tensor, src=src_global_rank, group=g, async_op=True)
        g = group if group is not None else self.device_group
        return torch.distributed.broadcast(
            tensor, src=src_global_rank, group=g, async_op=True
        )

    def destroy(self):
        self._capture_ixfd_group = None
        if not self.is_stateless_group:
            self._destroy_throwaway_graph_comms()
            for g in self._graph_ixfd_groups:
                ixfd.destroy_process_group(g)
            self._graph_ixfd_groups.clear()
            if self._eager_ixfd_group is not None:
                ixfd.destroy_process_group(self._eager_ixfd_group)
                self._eager_ixfd_group = None
        super().destroy()


# ------------------------------------------------------------------
# Startup-time signature validation (编程规则 §3)
# ------------------------------------------------------------------

from vllm_iluvatar.ilu_util.signature import validate_patch_signatures  # noqa: E402

_ILU_OVERRIDES_FROM_CUDA = [
    "all_reduce",
    "reduce_scatter",
    "send",
    "recv",
    "broadcast",
    "batch_isend_irecv",
]
_ILU_OVERRIDES_FROM_BASE = ["all_gather", "gather"]

validate_patch_signatures(
    CudaCommunicator,
    IluCommunicator,
    _ILU_OVERRIDES_FROM_CUDA,
    strict=True,
)
validate_patch_signatures(
    DeviceCommunicatorBase,
    IluCommunicator,
    _ILU_OVERRIDES_FROM_BASE,
    strict=True,
)
