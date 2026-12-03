# SPDX-License-Identifier: Apache-2.0
"""Batched refresh for stable, distinct V4.1 causal SWA decode groups on CQ."""

from __future__ import annotations

import torch

from dsv41_kernels.ivcore30 import attention_writer


class UnsupportedLayout(ValueError):
    pass


class NativeRefresh:
    def __init__(self, rows, t: int):
        if not rows or not 0 < t < 2**31 // 64 or len(rows) > 65535:
            raise UnsupportedLayout("unsupported launch geometry")
        self.rows = tuple(rows)
        self.device = rows[0][0].device
        common = rows[0][2]
        qsl, seq = common.query_start_loc, common.seq_lens
        self.tokens = t
        self.qsl = qsl
        self.seq = seq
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
                or not 0 < width < 2**31 - 64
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
                    n,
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
        self.width = next(iter(widths)) if len(widths) == 1 else 0

    def replay(self) -> None:
        attention_writer.swa_refresh(
            self.desc, self.qsl, self.seq, self.tokens, self.width
        )
