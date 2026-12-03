# SPDX-License-Identifier: Apache-2.0
"""Single-node EP8 owner-reduced W2 for V4.1 CQ target decode graphs."""

from __future__ import annotations

import torch
import torch.distributed as dist

from dsv41_kernels.ivcore30 import ep_comm, routed_expert

ROWS = (6, 12, 18, 24, 36, 42, 48)
_RANKS = 8
_WIDTH = 5120
_TOPK = 6
_INBOX = max(ROWS) * _TOPK * _WIDTH * 2  # BF16 values
_STATE = 9 * 256  # OwnerState: one aligned header and eight peer epochs
_BYTES = 2 * _INBOX + 2 * len(ROWS) * _STATE


class OwnerMailbox:
    """One target model owns two alternating mailboxes and one epoch pair per shape."""

    @classmethod
    def try_create(cls, group, device, ep_rank):
        """All eight ranks must enter outside graph capture using their CPU process group."""
        if dist.get_world_size(group) != _RANKS:
            return None, "requires EP8"
        rank = dist.get_rank(group)
        error = None
        try:
            from torch.distributed import _symmetric_memory as symm

            if rank != ep_rank or symm.get_backend(device) != "CUDA":
                raise ValueError(
                    "requires matching DP/EP ranks and CUDA symmetric memory"
                )
            local = symm.empty(_BYTES, dtype=torch.uint8, device=device).zero_()
            torch.cuda.current_stream(device).synchronize()
        except (ImportError, AttributeError, RuntimeError, ValueError) as exc:
            error = str(exc)
        errors = [None] * _RANKS
        dist.all_gather_object(errors, error, group=group)
        if any(errors):
            return None, f"symmetric allocation failed: {errors}"

        try:
            handle = symm.rendezvous(local, group)
            buffers = [
                handle.get_buffer(peer, (_BYTES,), torch.uint8)
                for peer in range(_RANKS)
            ]
        except RuntimeError as exc:
            error = str(exc)
        dist.all_gather_object(errors, error, group=group)
        if any(errors):
            return None, f"symmetric rendezvous failed: {errors}"
        return cls(local, handle, buffers, rank), None

    def __init__(self, local, handle, buffers, rank):
        self.local, self.handle, self.buffers = local, handle, buffers
        self.rank, self.device = rank, local.device
        addresses = [t.data_ptr() for t in buffers]
        if any(p % 256 for p in addresses):
            raise ValueError("unaligned EP8 owner mailbox")
        self.mailboxes = []
        self.inboxes = []
        self.notify_states: dict[tuple[int, int], list[int]] = {}
        for bank in range(2):
            boxes = [p + bank * _INBOX for p in addresses]
            self.mailboxes.append(
                torch.tensor(boxes, dtype=torch.int64, device=self.device)
            )
            self.inboxes.append(boxes[rank])
            for slot, rows in enumerate(ROWS):
                offset = 2 * _INBOX + (2 * slot + bank) * _STATE
                self.notify_states[rows, bank] = [p + offset for p in addresses]
        hops = [(rank + i + 1) % _RANKS for i in range(_RANKS)]
        self.hops = torch.tensor(hops, dtype=torch.uint8, device=self.device)
        self.ends = torch.tensor(
            [max(ROWS) * _WIDTH], dtype=torch.int32, device=self.device
        )
        self.dest = torch.empty(
            max(ROWS) * _RANKS * _TOPK, dtype=torch.int64, device=self.device
        )
        self.masks = local.new_empty((max(ROWS), _RANKS))
        self.gates = torch.empty(
            (max(ROWS), _TOPK), dtype=torch.float32, device=self.device
        )
        self.errors = (
            local[2 * _INBOX :]
            .view(torch.int32)
            .view(len(ROWS), 2, _STATE // 4)[:, :, 2]
        )
        torch.cuda.current_stream(self.device).synchronize()

    def check_errors(self, rows):
        # Check both banks after the last target layer without synchronizing the host.
        torch._assert_async(
            (self.errors[ROWS.index(rows)] == 0).all(), "EP8 owner wait timed out"
        )

    def routed(self, packet, w13, scales13, w2, scales2, factor, bank):
        tokens = packet.shape[0]
        rows = tokens // _RANKS
        if (
            rows not in ROWS
            or bank not in (0, 1)
            or packet.shape != (rows * _RANKS, 5184)
            or packet.dtype != torch.int8
            or packet.device != self.device
            or not packet.is_contiguous()
            or packet.data_ptr() % 64
        ):
            raise ValueError("invalid EP8 target packet or mailbox bank")
        if (
            w2.shape != (48, 10, 2304, 256)
            or w2.dtype != torch.int8
            or w2.device != self.device
            or not w2.is_contiguous()
            or w2.data_ptr() % 64
            or scales2.device != self.device
            or scales2.dtype != torch.float32
            or scales2.numel() != 48 * _WIDTH
            or not scales2.is_contiguous()
        ):
            raise ValueError("invalid W2 panels or channel scales")

        expanded, scales, layout, _offsets, _mapping, _packed_weights, valid = (
            ep_comm.w2_owner_expand(
                packet,
                self.mailboxes[bank],
                self.hops,
                1,
                rows,
                self.rank,
                self.dest,
                self.masks,
                self.gates,
            )
        )
        projected = routed_expert.moe_grouped_w13(
            expanded, scales, layout, w13, scales13.view(48, 4608)
        )
        act, row_scales = routed_expert.routed_swiglu_quant(projected, valid)
        state_ptrs = self.notify_states[rows, bank]
        ep_comm.w2_owner_publish(
            act,
            w2,
            row_scales,
            scales2,
            layout,
            self.dest,
            state_ptrs,
            self.rank,
        )
        return ep_comm.w2_owner_wait_finish(
            self.inboxes[bank],
            self.gates,
            self.masks,
            self.ends,
            1,
            rows,
            factor,
            state_ptrs[self.rank],
        )
