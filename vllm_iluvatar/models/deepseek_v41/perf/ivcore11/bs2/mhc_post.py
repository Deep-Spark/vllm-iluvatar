# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) TP2 CUDA-IPC Direct WOB Post and mHC collapse helpers."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from . import load_ivcore11_kernels


class _ByteView:
    def __init__(self, address: int, size: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "strides": None,
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


class DirectWobPost:
    """TP=2 CUDA-IPC WOB output arena for captured 12-row BS2 attention post.

    Owned by the model/BS2 runtime instance and explicitly freed on ``close()``.
    """

    def __init__(self, tp_group: Any) -> None:
        iv11 = load_ivcore11_kernels(strict=True)
        self._iv11 = iv11
        self._tp_group = tp_group
        cpu_group = getattr(tp_group, "cpu_group", tp_group)
        self._cpu_group = cpu_group
        self.rank = (
            int(tp_group.rank_in_group)
            if hasattr(tp_group, "rank_in_group")
            else dist.get_rank(cpu_group)
        )
        world_size = (
            int(tp_group.world_size)
            if hasattr(tp_group, "world_size")
            else dist.get_world_size(cpu_group)
        )
        if world_size != 2:
            raise RuntimeError("DirectWobPost requires TP=2")
        self.dev_idx = int(torch.cuda.current_device())
        device = torch.device("cuda", self.dev_idx)

        self.local_ptr: int = 0
        self.output_addr: int = 0
        self.peer_ptr: int = 0
        self._closed = False
        self._closing = False
        self._gpu_synced = False

        # Stage 1: Locally allocate IPC arena and exchange (ok, handle) across
        # both TP ranks over the CPU group before either rank opens peer handles.
        alloc_err: str | None = None
        local_handle: bytes = b""
        try:
            self.local_ptr, self.output_addr, handle = iv11.ep_comm.direct_wob_alloc(
                self.dev_idx
            )
            local_handle = bytes(handle.tolist())
        except Exception as exc:
            alloc_err = str(exc)

        alloc_results: list[Any] = [None, None]
        dist.all_gather_object(
            alloc_results, (alloc_err is None, local_handle), group=cpu_group
        )
        if not all(r[0] for r in alloc_results):
            # Neither rank opened a peer mapping yet; local cleanup needs no barrier.
            self.close(collective=False)
            raise RuntimeError(
                "DirectWobPost allocation failed across TP group: "
                f"{alloc_err or 'peer rank failed'}"
            )

        # Stage 2: Open peer handle, reset local state, build arena view, and
        # negotiate completion across both TP ranks before any barrier.
        open_err: str | None = None
        try:
            peer_bytes = torch.tensor(
                list(alloc_results[1 - self.rank][1]), dtype=torch.uint8, device="cpu"
            )
            self.peer_ptr = iv11.ep_comm.direct_wob_open_peer(peer_bytes, self.dev_idx)
            iv11.ep_comm.direct_wob_reset(self.local_ptr, 0, self.dev_idx)
            torch.cuda.synchronize(device)
            self._backing = _ByteView(self.output_addr, 12 * 5120 * 2)
            self.arena = (
                torch.as_tensor(self._backing, device=device)
                .view(torch.bfloat16)
                .view(12, 5120)
            )
            if self.arena.data_ptr() != self.output_addr:
                raise RuntimeError("DirectWobPost arena pointer mismatch")
        except Exception as exc:
            open_err = str(exc)

        open_results: list[Any] = [None, None]
        dist.all_gather_object(open_results, open_err is None, group=cpu_group)
        if not all(open_results):
            # One rank may have mapped the peer's local_ptr while the other
            # failed to open; close_peer + TP barrier MUST precede free(local_ptr).
            self.close(collective=True)
            raise RuntimeError(
                "DirectWobPost peer open/reset failed across TP group: "
                f"{open_err or 'peer rank failed'}"
            )

        dist.barrier(group=cpu_group)
        self.enabled_layer: int | None = None
        self.pending_layer: int | None = None

    def close(self, *, collective: bool = True, abort: bool = False) -> None:
        if getattr(self, "_closed", False):
            return
        # Stop admitting any new layer work immediately before synchronizing.
        self._closing = True
        self.enabled_layer = None
        self.pending_layer = None

        # Aborted session path (e.g. peer stuck in a partial NVSHMEM collective
        # barrier on the same device): skip unsafe device synchronization,
        # collective votes, peer unmap, and local free; let process exit reclaim.
        if abort:
            self._closed = True
            return

        # Stage 1 alloc-failure path: handles were never exchanged with peer,
        # so only local cleanup is needed (no peer unmap or collective vote).
        if not collective:
            if self.local_ptr:
                self._iv11.ep_comm.direct_wob_free(self.local_ptr, self.dev_idx)
                self.local_ptr = 0
            if not self.peer_ptr and not self.local_ptr:
                self._closed = True
            return

        use_group = self._cpu_group is not None and dist.is_initialized()

        # Stage A: Synchronize local GPU work and confirm across both TP ranks
        # before either rank unmaps peer memory or frees local IPC memory.
        sync_err: Exception | None = None
        if not getattr(self, "_gpu_synced", False):
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize(torch.device("cuda", self.dev_idx))
                    self._gpu_synced = True
                except Exception as exc:
                    sync_err = exc
            else:
                self._gpu_synced = True

        if use_group:
            sync_votes: list[Any] = [None, None]
            dist.all_gather_object(sync_votes, sync_err is None, group=self._cpu_group)
            if not all(sync_votes):
                raise RuntimeError(
                    "DirectWobPost.close GPU synchronize failed across TP group: "
                    f"{sync_err or 'peer rank failed'}"
                ) from sync_err
        elif sync_err is not None:
            raise RuntimeError(
                f"DirectWobPost.close GPU synchronize failed: {sync_err}"
            ) from sync_err

        # Stage B: Close any imported peer mapping (clearing peer_ptr only on
        # success) and confirm both TP ranks finished unmapping BEFORE either
        # rank calls direct_wob_free on its local IPC allocation.
        close_peer_err: Exception | None = None
        if self.peer_ptr:
            try:
                self._iv11.ep_comm.direct_wob_close_peer(self.peer_ptr, self.dev_idx)
            except Exception as exc:
                close_peer_err = exc
            else:
                self.peer_ptr = 0

        if use_group:
            close_votes: list[Any] = [None, None]
            dist.all_gather_object(
                close_votes, close_peer_err is None, group=self._cpu_group
            )
            if not all(close_votes):
                raise RuntimeError(
                    "DirectWobPost.close peer unmap failed across TP group: "
                    f"{close_peer_err or 'peer rank failed'}"
                ) from close_peer_err
        elif close_peer_err is not None:
            raise RuntimeError(
                f"DirectWobPost.close peer unmap failed: {close_peer_err}"
            ) from close_peer_err

        # Stage C: Both ranks confirmed GPU sync and peer unmap; safe to free
        # local IPC memory.
        if self.local_ptr:
            self._iv11.ep_comm.direct_wob_free(self.local_ptr, self.dev_idx)
            self.local_ptr = 0
        self._closed = True

    def reset_layer(self) -> None:
        """Clear both enabled and pending layer markers (always call in finally)."""
        self.enabled_layer = None
        self.pending_layer = None

    def begin(
        self,
        layer: int,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        *,
        wo_b_linear: Any = None,
    ) -> None:
        self.enabled_layer = None
        self.pending_layer = None
        if getattr(self, "_closed", False) or getattr(self, "_closing", False):
            return
        if wo_b_linear is not None:
            scheme = getattr(wo_b_linear, "scheme", None)
            if scheme is None:
                scheme = getattr(
                    getattr(wo_b_linear, "quant_method", None), "scheme", None
                )
            gemm_info = getattr(scheme, "gemm_info", None)
            if gemm_info is not None and (
                gemm_info.get_n() != 5120 or gemm_info.get_pad_n() != 5120
            ):
                return
        if (
            residual.shape == (12, 4, 5120)
            and post.numel() == 48
            and comb.shape == (12, 4, 4)
            and residual.dtype == torch.bfloat16
            and post.dtype == comb.dtype == torch.float32
            and residual.device == post.device == comb.device == self.arena.device
            and residual.is_contiguous()
            and post.is_contiguous()
            and comb.is_contiguous()
            and torch.cuda.is_current_stream_capturing()
        ):
            self.enabled_layer = layer

    def output_for(
        self, layer: int, x: torch.Tensor, dtype: torch.dtype, width: int
    ) -> torch.Tensor | None:
        if (
            getattr(self, "_closed", False)
            or getattr(self, "_closing", False)
            or self.enabled_layer != layer
            or x.shape != (12, 4096)
            or dtype != torch.bfloat16
            or width != 5120
            or x.device != self.arena.device
        ):
            return None
        self.pending_layer = layer
        return self.arena

    def consume(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        layer: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if (
            getattr(self, "_closed", False)
            or getattr(self, "_closing", False)
            or self.pending_layer != layer
        ):
            return None
        if x.data_ptr() != self.output_addr:
            self.pending_layer = None
            return None
        out = torch.empty_like(residual)
        squares = torch.empty((12,), dtype=torch.float32, device=x.device)
        try:
            self._iv11.ep_comm.direct_wob_post(
                self.local_ptr, self.peer_ptr, residual, post, comb, out, squares
            )
        finally:
            self.pending_layer = None
        return out, squares


_MHC_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}


def preallocate_mhc_side_stream(device: torch.device | int) -> torch.cuda.Stream:
    dev = torch.device("cuda", device) if isinstance(device, int) else device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    stream = _MHC_SIDE_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=dev)
        _MHC_SIDE_STREAMS[idx] = stream
    return stream


def release_mhc_side_streams() -> None:
    _MHC_SIDE_STREAMS.clear()


class MhcCollapseBoundary:
    """Overlap mHC Sinkhorn coefficient GEMM+kernel on a sibling stream with Attn/FFN.

    Uses ``dsv41_kernels.ivcore11.mhc.mhc_collapse_bf16`` on the main stream
    while ``project_fn`` computes the Sinkhorn coefficients (without norm
    folding) on the sibling stream.
    """

    def __init__(self) -> None:
        self._done: torch.cuda.Event | None = None
        self._parent: torch.cuda.Stream | None = None
        self._side: torch.cuda.Stream | None = None

    def start(
        self,
        project_fn: Any,
        x: torch.Tensor,
        pre_mix_in: torch.Tensor,
        sqrsum: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if (
            not torch.cuda.is_current_stream_capturing()
            or x.shape != (12, 4, 5120)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or sqrsum is None
            or pre_mix_in.numel() != 48
            or pre_mix_in.dtype != torch.float32
            or not pre_mix_in.is_contiguous()
            or pre_mix_in.data_ptr() % 16 != 0
            or norm_weight.numel() != 5120
            or norm_weight.dtype != torch.bfloat16
            or not norm_weight.is_contiguous()
        ):
            return None
        iv11 = load_ivcore11_kernels()
        if iv11 is None:
            return None
        dev = x.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        side = _MHC_SIDE_STREAMS.get(dev_idx)
        if side is None:
            # Never construct a new CUDA Stream during graph capture.
            return None
        parent = torch.cuda.current_stream(dev)

        fork = parent.record_event()
        side.wait_event(fork)

        # Main stream: collapse + RMSNorm immediately so Attn/FFN starts now.
        h = torch.empty((12, 5120), device=dev, dtype=torch.bfloat16)
        iv11.mhc.mhc_collapse_bf16(x, pre_mix_in, norm_weight, h, float(rms_eps))

        # Sibling stream: stock ixformer split-K GEMM + Sinkhorn (no norm fold).
        x.record_stream(side)
        pre_mix_in.record_stream(side)
        if isinstance(sqrsum, torch.Tensor):
            sqrsum.record_stream(side)
        try:
            with torch.cuda.stream(side):
                values = project_fn()
        except Exception:
            done_event = side.record_event()
            parent.wait_event(done_event)
            self._done = self._parent = self._side = None
            raise

        done_event = side.record_event()
        self._done = done_event
        self._parent = parent
        self._side = side

        for val in (values[0], values[1], values[3]):
            if isinstance(val, torch.Tensor):
                val.record_stream(parent)
        return values[0], values[1], h, values[3]

    def join(self) -> None:
        if self._done is not None and self._parent is not None:
            self._parent.wait_event(self._done)
            self._done = self._parent = self._side = None


from ..mhc import refresh_mhc_fn_io_caches as refresh_mhc_fn_io_caches  # noqa: E402
