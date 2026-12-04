# SPDX-License-Identifier: Apache-2.0
"""Refresh independent causal SWA groups from one decode frame."""

import torch
import triton
import triton.language as tl


@triton.jit
def _load_ptr(desc, field: tl.constexpr, dtype: tl.constexpr):
    return tl.load(desc + field).to(tl.pointer_type(dtype))


@triton.jit
def _refresh(desc, qsl, seq, nreqs, ntokens, TILE: tl.constexpr):
    token = tl.program_id(0)
    desc = desc + 13 * tl.program_id(1)
    offsets = tl.arange(0, TILE)
    lens = _load_ptr(desc, 5, tl.int32)
    capacity = tl.load(desc + 12).to(tl.int32)
    for base in range(ntokens + token * TILE, capacity, ntokens * TILE):
        tl.store(lens + base + offsets, 0, mask=base + offsets < capacity)

    shift = tl.load(desc + 9).to(tl.int32)
    size = 1 << shift
    raw = tl.load(_load_ptr(desc, 0, tl.int64) + token)
    valid = raw >= size
    tl.store(_load_ptr(desc, 1, tl.int64) + token, tl.where(valid, raw, -1))
    tl.store(_load_ptr(desc, 2, tl.int8) + token, valid.to(tl.int8))
    rank = tl.load(_load_ptr(desc, 6, tl.int32) + token, mask=valid, other=0)
    live = valid & (rank >= 0) & (rank < nreqs)
    end = tl.load(seq + rank, mask=live, other=0).to(tl.int64)
    end = end - tl.load(qsl + rank + 1, mask=live, other=0) + token + 1
    width = tl.load(desc + 10).to(tl.int32)
    replay = tl.load(_load_ptr(desc, 7, tl.int32) + rank, mask=live, other=0)
    first = tl.maximum(tl.maximum(0, end - width), replay)
    pos = first + offsets
    page = pos >> shift
    stride = tl.load(desc + 8).to(tl.int32)
    block = tl.load(
        _load_ptr(desc, 3, tl.int32) + rank.to(tl.int64) * stride + page,
        mask=live & (offsets < width) & (pos < end) & (page < stride),
        other=0,
    )
    slot = block.to(tl.int64) * size + (pos & (size - 1))
    keep = (block > 0) & (slot <= 2147483647)
    count = tl.sum(keep.to(tl.int32), 0)
    row = _load_ptr(desc, 4, tl.int32) + token * tl.load(desc + 11)
    order = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(row + order, slot.to(tl.int32), mask=keep)
    tl.store(row + offsets, -1, mask=live & (offsets >= count) & (offsets < width))
    tl.store(lens + token, count)


class UnsupportedLayout(ValueError):
    pass


class NativeRefresh:
    def __init__(self, rows, t):
        if not rows or not 0 < t < 2**31 // 64 or len(rows) > 65535:
            raise UnsupportedLayout("unsupported launch geometry")
        self.rows = tuple(rows)
        self.device = rows[0][0].device
        common = rows[0][2]
        qsl, seq = common.query_start_loc, common.seq_lens
        self.tokens = t
        self.common = (qsl.data_ptr(), seq.data_ptr())

        def pointer(tensor, dtype):
            if (
                tensor.dtype != dtype
                or not tensor.is_cuda
                or tensor.device != self.device
                or not tensor.is_contiguous()
                or tensor.numel() >= 2**31
            ):
                raise UnsupportedLayout("metadata tensor type, device or stride")
            return tensor.data_ptr()

        def region(tensor):
            return (
                tensor.data_ptr(),
                tensor.data_ptr() + tensor.numel() * tensor.element_size(),
            )

        inputs = [region(qsl), region(seq)]
        outputs = []
        pointer(qsl, torch.int32)
        pointer(seq, torch.int32)
        desc = []
        widths = set()
        for source, b, m in rows:
            indices, lens = b.decode_swa_indices, b.decode_swa_lens
            req, replay = m.token_to_req_indices, m.replay_start
            block = m.block_table
            size, width = b.block_size, b.window_size
            n = seq.numel()
            if (
                m.causal is not True
                or m.num_prefills != 0
                or m.num_decode_tokens != t
                or m.query_start_loc.data_ptr() != self.common[0]
                or m.seq_lens.data_ptr() != self.common[1]
                or size <= 0
                or size >= 2**31
                or size & (size - 1)
                or not 0 < width <= 512
                or indices.ndim < 2
                or indices.stride(0) < width
                or indices.shape[0] < t
                or lens.ndim != 1
                or lens.numel() < t
                or lens.numel() + t * 64 >= 2**31
                or source.shape != (t,)
                or m.slot_mapping.shape != (t,)
                or m.is_valid_token.shape != (t,)
                or req.ndim != 1
                or req.numel() < t
                or replay.ndim != 1
                or replay.numel() < n
                or block.ndim != 2
                or block.shape[0] < n
                or block.stride(0) != block.shape[1]
                or qsl.ndim != 1
                or qsl.numel() < n + 1
                or seq.ndim != 1
            ):
                raise UnsupportedLayout("incompatible SWA decode geometry")
            desc.append(
                [
                    pointer(source, torch.int64),
                    pointer(m.slot_mapping, torch.int64),
                    pointer(m.is_valid_token, torch.bool),
                    pointer(block, torch.int32),
                    pointer(indices, torch.int32),
                    pointer(lens, torch.int32),
                    pointer(req, torch.int32),
                    pointer(replay, torch.int32),
                    block.stride(0),
                    int(size).bit_length() - 1,
                    width,
                    indices.stride(0),
                    lens.numel(),
                ]
            )
            inputs.extend(region(x) for x in (source, block, req, replay))
            outputs.extend(
                region(x) for x in (m.slot_mapping, m.is_valid_token, indices, lens)
            )
            widths.add(width)
        outputs.sort()
        if any(a[1] > b[0] for a, b in zip(outputs, outputs[1:])) or any(
            a < d and c < b for a, b in inputs for c, d in outputs
        ):
            raise UnsupportedLayout("SWA outputs overlap another input or output")
        self.desc = torch.tensor(desc, dtype=torch.int64, device=self.device)
        self.tile = triton.next_power_of_2(max(widths))
        self.qsl, self.seq = qsl, seq

    def replay(self):
        _refresh[(self.tokens, len(self.rows))](
            self.desc,
            self.qsl,
            self.seq,
            self.seq.numel(),
            self.tokens,
            TILE=self.tile,
            num_warps=1,
        )
