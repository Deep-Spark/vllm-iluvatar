"""Native TP1/TP2 EP16 expert transport for CoreX 5.0.1 using AOT dsv41_kernels.

Communicator and symmetric buffer ownership remain with ``ixformer.distributed.nvsm_ep``
(via ``IluFusedMoEEP`` in vLLM or explicit initialization in standalone harnesses).
Segment-address calculation lives in ``dsv41_kernels.ivcore11.decode_expert`` and
AOT direct-W2 combine/publish kernels live in ``dsv41_kernels.ivcore11.ep_comm``
(``libdsv41_ivcore11_nvsm.so``, zero runtime JIT compilation).
"""

from __future__ import annotations

import torch
from dsv41_kernels.ivcore11 import decode_expert, ep_comm
from ixformer.distributed import nvsm_ep

_SEGMENTS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


class NvsmTransport:
    def __init__(self, comm, *, expected_rank: int | None = None):
        self.comm = comm
        state = nvsm_ep._state_for_comm(comm)
        self.max_num_tokens, self.tp_size = ep_comm._validate_comm_config(state.config)
        # Bind and verify ixformer NVSM ABI hash eagerly at transport creation.
        ep_comm._load_nvsm_ext(verify_ixformer_hash=True)
        sm_tensor, _data_st, data_st_ptrs, _ = state.allocation
        self._sym_ptr = int(sm_tensor.data_ptr())
        if expected_rank is None:
            expected_rank = data_st_ptrs.index(self._sym_ptr)
        self.rank = int(expected_rank)
        self.check_descriptors = False
        self._published_counts: torch.Tensor | None = None

    def dispatch(self, x: torch.Tensor, selected: torch.Tensor, scores: torch.Tensor):
        if self._published_counts is not None:
            raise RuntimeError("Previous direct W2 publish was not consumed by combine")
        q, counts, scales, *_ = nvsm_ep.nvsm_low_latency_dispatch_begin(
            self.comm, x, selected, scores
        )
        return q, counts, scales

    def finish_dispatch(self, ticket):
        q, counts, scales = ticket
        nvsm_ep.nvsm_low_latency_dispatch_finish(self.comm, q, scales)
        return ticket

    @staticmethod
    def segment_buffers(device: torch.device, rows: int):
        key = (device, rows)
        if key not in _SEGMENTS:
            _SEGMENTS[key] = (
                torch.empty(rows, dtype=torch.int64, device=device),
                torch.empty(rows, dtype=torch.int32, device=device),
            )
        return _SEGMENTS[key]

    def destinations(self, counts: torch.Tensor, groups: torch.Tensor, rows: int):
        indices, peers, offset, slots, stride = ep_comm.w2_direct_descriptor(
            self.comm,
            self.rank,
            self._sym_ptr,
            counts,
            self.max_num_tokens,
            self.tp_size,
        )
        assert 0 < slots <= 144 and slots % 6 == 0 and rows == 24 * 16 * (slots // 6)
        assert stride == 16 * 24 * slots
        bases, initial = self.segment_buffers(counts.device, rows)
        status = counts.new_zeros(()) if self.check_descriptors else None
        decode_expert.prepare_w2_segments(
            indices.view(-1),
            peers,
            counts,
            groups,
            bases,
            initial,
            offset,
            slots,
            stride,
            status,
        )
        if status is not None and status.item():
            raise RuntimeError(
                f"Invalid direct W2 route or count: status={status.item()}"
            )
        return bases, initial, 3840, 4096

    def publish(self, counts: torch.Tensor) -> None:
        state = nvsm_ep._state_for_comm(self.comm)
        if state.pending is not None:
            raise RuntimeError(
                "Cannot publish direct W2 while NVSM dispatch is pending"
            )
        self._published_counts = counts

    def combine(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        del q, ids
        counts = self._published_counts
        if counts is None:
            raise RuntimeError(
                "Direct W2 combine called without matching publish(counts)"
            )
        self._published_counts = None
        state = nvsm_ep._state_for_comm(self.comm)
        if state.pending is not None:
            raise RuntimeError("Finish pending NVSM dispatch before combine")
        output = torch.empty_like(x)
        ep_comm.combine_after_direct_w2(
            self.comm,
            self.rank,
            self._sym_ptr,
            counts,
            output,
            weights,
            self.max_num_tokens,
            self.tp_size,
        )
        return output

    def combine_tp2(
        self,
        shared_x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        tp_rank: int,
        tp_chunks: list[int],
        *,
        shared_scale: float = 1.0,
        router_scale: float = 1.0,
    ) -> torch.Tensor:
        counts = self._published_counts
        if counts is None:
            raise RuntimeError(
                "Direct W2 TP2 combine called without matching publish(counts)"
            )
        self._published_counts = None
        state = nvsm_ep._state_for_comm(self.comm)
        if state.pending is not None:
            raise RuntimeError("Finish pending NVSM dispatch before TP2 combine")
        output = torch.empty_like(shared_x)
        ep_comm.combine_after_direct_w2_ag_ar(
            self.comm,
            self.rank,
            self._sym_ptr,
            counts,
            output,
            ids,
            weights,
            shared_x,
            2,
            tp_rank,
            tp_chunks,
            shared_scale,
            router_scale,
            self.max_num_tokens,
        )
        return output
