# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) TP2 CUDA-IPC Direct WOB Post + mHC collapse helpers."""

from __future__ import annotations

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


_DIRECT_POST_INSTANCES: dict[int, DirectWobPost] = {}


class DirectWobPost:
    """TP=2 CUDA-IPC WOB output arena for captured 12-row BS2 attention post."""

    def __init__(self, tp_group) -> None:
        iv11 = load_ivcore11_kernels()
        if iv11 is None:
            raise RuntimeError("DirectWobPost requires dsv41_kernels.ivcore11")
        self._iv11 = iv11
        self.rank = dist.get_rank(tp_group)
        if dist.get_world_size(tp_group) != 2:
            raise RuntimeError("DirectWobPost requires TP=2")
        self.dev_idx = int(torch.cuda.current_device())
        device = torch.device("cuda", self.dev_idx)

        self.local_ptr, self.output_addr, handle = iv11.mhc.direct_wob_alloc(
            self.dev_idx
        )
        handles: list[bytes] = [b""] * 2
        dist.all_gather_object(handles, bytes(handle.tolist()), group=tp_group)
        peer_bytes = torch.tensor(
            list(handles[1 - self.rank]), dtype=torch.uint8, device="cpu"
        )
        self.peer_ptr = iv11.mhc.direct_wob_open_peer(peer_bytes, self.dev_idx)
        iv11.mhc.direct_wob_reset(self.local_ptr, 0, self.dev_idx)
        torch.cuda.synchronize()
        dist.barrier(group=tp_group)

        self._backing = _ByteView(self.output_addr, 12 * 5120 * 2)
        self.arena = (
            torch.as_tensor(self._backing, device=device)
            .view(torch.bfloat16)
            .view(12, 5120)
        )
        assert self.arena.data_ptr() == self.output_addr
        self.enabled_layer: int | None = None
        self.pending_layer: int | None = None

    def begin(
        self,
        layer: int,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> None:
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
            self.enabled_layer != layer
            or x.shape != (12, 4096)
            or dtype != torch.bfloat16
            or width != 5120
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.pending_layer == layer and x.data_ptr() == self.output_addr
        out = torch.empty_like(residual)
        squares = torch.empty((12,), dtype=torch.float32, device=x.device)
        self._iv11.mhc.direct_wob_post(
            self.local_ptr, self.peer_ptr, residual, post, comb, out, squares
        )
        self.pending_layer = None
        return out, squares


def prepare_direct_wob_post(tp_group) -> DirectWobPost | None:
    if load_ivcore11_kernels() is None:
        return None
    key = id(tp_group)
    inst = _DIRECT_POST_INSTANCES.get(key)
    if inst is None:
        inst = DirectWobPost(tp_group)
        _DIRECT_POST_INSTANCES[key] = inst
    return inst


_MHC_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}


class MhcCollapseBoundary:
    """Overlap mHC Sinkhorn coefficient GEMM+kernel on a sibling stream with Attn/FFN.

    Uses ``dsv41_kernels.ivcore11.mhc.{mhc_collapse_bf16, mhc_pre_coeff_bf16}``
    directly with zero ``LD_PRELOAD`` interposition.
    """

    def __init__(self) -> None:
        self._done: torch.cuda.Event | None = None
        self._parent: torch.cuda.Stream | None = None
        self._side: torch.cuda.Stream | None = None

    def start(
        self,
        x: torch.Tensor,
        hc_fn_io: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_mix_in: torch.Tensor,
        sqrsum: torch.Tensor,
        norm_weight: torch.Tensor,
        *,
        rms_eps: float,
        hc_eps: float,
        post_mult: float,
        sinkhorn_iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if (
            not torch.cuda.is_current_stream_capturing()
            or x.shape != (12, 4, 5120)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or sqrsum.numel() != 12
            or not sqrsum.is_contiguous()
            or pre_mix_in.numel() != 48
            or not pre_mix_in.is_contiguous()
            or norm_weight.numel() != 5120
            or norm_weight.dtype != torch.bfloat16
            or not norm_weight.is_contiguous()
        ):
            return None
        iv11 = load_ivcore11_kernels()
        if iv11 is None:
            return None
        dev = x.device
        parent = torch.cuda.current_stream(dev)
        side = _MHC_SIDE_STREAMS.get(dev.index)
        if side is None:
            side = torch.cuda.Stream(device=dev)
            _MHC_SIDE_STREAMS[dev.index] = side

        fork = parent.record_event()
        side.wait_event(fork)

        # Main stream: collapse + RMSNorm immediately so Attention/FFN starts right away!
        h = torch.empty((12, 5120), device=dev, dtype=torch.bfloat16)
        iv11.mhc.mhc_collapse_bf16(x, pre_mix_in, norm_weight, h, float(rms_eps))

        # Sibling stream: compute next-subblock Sinkhorn coefficients in parallel!
        with torch.cuda.stream(side):
            w_mat = hc_fn_io if hc_fn_io.shape[0] == 20480 else hc_fn_io.t()
            mixes = torch.mm(x.view(12, 20480), w_mat)
            pre_out = torch.empty((12, 4), device=dev, dtype=torch.float32)
            post_out = torch.empty((12, 4), device=dev, dtype=torch.float32)
            comb_out = torch.empty((12, 4, 4), device=dev, dtype=torch.float32)
            iv11.mhc.mhc_pre_coeff_bf16(
                mixes,
                sqrsum.reshape(12),
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                5120,
                float(rms_eps),
                0.0,
                float(hc_eps),
                float(post_mult),
                int(sinkhorn_iters),
            )
            self._done = side.record_event()
        self._parent = parent
        self._side = side
        return post_out, comb_out, h, pre_out

    def join(self) -> None:
        if self._done is not None and self._parent is not None:
            self._parent.wait_event(self._done)
            self._done = self._parent = self._side = None
