# SPDX-License-Identifier: Apache-2.0
"""Double-buffered TP1 pipeline transport for DeepSeek V4.1 on TG300."""

import math
from contextlib import nullcontext
from functools import lru_cache, partial

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from vllm_iluvatar import envs
from vllm_iluvatar.v1.worker.pp_exchange import (
    Schema,
    schema_pp_exchange,
    validate_tensors,
)

from . import _prefill_pp_codec as codec

logger = init_logger(__name__)


def int8_prefill_schema(schema: Schema | None, pp, senders: str) -> Schema | None:
    """Keep every non-hidden field unchanged, including any auxiliary tensors."""
    if not schema or not codec.sender_enabled(senders, pp.rank_in_group):
        return None
    fields = {name: (shape, dtype) for name, shape, dtype in schema}
    if "hidden_states" not in fields or "prefill_pp_scale" in fields:
        return None
    shape, dtype = fields["hidden_states"]
    width = codec.scale_width(shape)
    if dtype != torch.bfloat16 or not width or not codec.codec_available():
        return None
    fields["hidden_states"] = (shape, torch.int8)
    fields["prefill_pp_scale"] = ((width,), torch.float32)
    return tuple((name, *spec) for name, spec in fields.items())


def _align256(n: int) -> int:
    return (n + 255) & ~255


@lru_cache(maxsize=32)
def pack_layout(schema: Schema, rows: int):
    """Byte offsets and size shared by send/recv. Cache metadata only."""
    layout = []
    off = 0
    for key, tail_shape, dtype in schema:
        shape = (rows, *tail_shape)
        nbytes = rows * math.prod(tail_shape) * dtype.itemsize
        layout.append((key, shape, dtype, off, nbytes))
        off = _align256(off + nbytes)
    return tuple(layout), off


class PackedPPExchange:
    """Single-buffer packed async PP exchange with double-buffered deferred send."""

    def __init__(
        self, device, rank: int, hops: list[Schema], quantized: list[Schema | None]
    ):
        self.device = device

        # The entire pipeline must take the same fallback, including ranks
        # with no INT8 neighbour. Rank-local checks can deadlock mixed batches.
        def local_schemas(wire):
            send = wire[rank] if rank < len(wire) else None
            recv = wire[rank - 1] if rank > 0 else None
            return send, recv

        self.has_int8 = any(quantized)
        self._int8_send = quantized[rank] if rank < len(quantized) else None
        self.base = local_schemas(hops)
        self.prefill = local_schemas(
            [q or base for q, base in zip(quantized, hops, strict=True)]
        )

        self._send_bufs: list[torch.Tensor | None] = [None, None]
        self._send_works: list = [None, None]
        self._send_slot: int = 0

        self._recv_bufs: list[torch.Tensor | None] = [None, None]
        self._recv_slot: int = 0

        self.stats = {"sends": 0, "recvs": 0, "fallbacks": 0}

    @staticmethod
    def local_capabilities(send_schema: Schema | None, pp) -> dict:
        return {
            "can_decode_int8": codec.codec_available(),
            "int8_send_schema": int8_prefill_schema(
                send_schema, pp, envs.VLLM_ILU_V41_PREFILL_PP_QUANT_SENDERS
            ),
        }

    def close(self) -> None:
        self.drain_sends()
        logger.info("ILU packed PP exchange stats: %s", self.stats)

    @classmethod
    def negotiate(cls, device, pp, gathered, max_tokens):
        hops = [info["send_schema"] for info in gathered[:-1]]
        # A receiver without the native decoder must keep the BF16 wire format.
        quantized = [
            info["int8_send_schema"] if gathered[i + 1]["can_decode_int8"] else None
            for i, info in enumerate(gathered[:-1])
        ]
        # Both send and receive have two slots. Include alignment and the
        # uncompressed payload even when the prefill wire format is smaller.
        max_bytes = max(pack_layout(s, max_tokens)[1] for s in hops + quantized if s)
        required = max(512 << 20, 4 * max_bytes + (256 << 20))
        free = min(info["free_bytes"] for info in gathered)
        if free < required:
            if pp.is_first_rank:
                logger.warning(
                    "Packed PP skipped: %d MiB free, %d MiB required",
                    free >> 20,
                    required >> 20,
                )
            return None
        if pp.is_first_rank:
            logger.info(
                "ILU ivcore30 packed async PP exchange active (int8=%s, max_hop_mib=%.1f)",
                any(quantized),
                max_bytes / 2**20,
            )
        return cls(device, pp.rank_in_group, hops, quantized)

    def for_step(self, pp, output):
        rows = output.total_num_scheduled_tokens
        send, recv = self.base
        if self.has_int8 and rows >= codec.MIN_QUANT_ROWS:
            counts = getattr(output, "num_scheduled_tokens", None)
            # Speculative decoding is excluded at setup. One-token requests
            # may be decode or a prefill tail, so use ordinary async PP.
            if not counts or min(counts.values()) <= 1 or sum(counts.values()) != rows:
                self.drain_sends()
                self.stats["fallbacks"] += 1
                return nullcontext()
            send, recv = self.prefill
        return schema_pp_exchange(
            pp, rows, self.device, send_schema=send, recv_schema=recv, packed=self
        )

    def _ensure_buf(
        self, bufs: list[torch.Tensor | None], slot: int, nbytes: int
    ) -> torch.Tensor:
        buf = bufs[slot]
        if buf is None or buf.numel() < nbytes:
            buf = torch.empty(nbytes, dtype=torch.uint8, device=self.device)
            bufs[slot] = buf
        return buf[:nbytes]

    def drain_sends(self) -> None:
        for i in range(2):
            work = self._send_works[i]
            if work is not None:
                work.wait()
                self._send_works[i] = None

    def send(
        self,
        pp,
        tensors: dict[str, torch.Tensor],
        rows: int,
        schema: Schema,
        dst: int | None = None,
    ) -> list:
        if dst is None:
            dst = (pp.rank_in_group + 1) % pp.world_size
        # Async PP uses the wire format agreed by both ranks for this step.
        # Ordinary async sends and mixed batches stay uncompressed.
        validate_tensors(tensors, rows, self.base[0])
        if schema == self._int8_send:
            tensors = tensors.copy()
            codec.encode_payload(tensors)
        layout, total_bytes = pack_layout(schema, rows)
        slot = self._send_slot
        prev_work = self._send_works[slot]
        if prev_work is not None:
            prev_work.wait()
            self._send_works[slot] = None

        buf = self._ensure_buf(self._send_bufs, slot, total_bytes)
        for key, _, _, off, nb in layout:
            if nb > 0:
                buf[off : off + nb].copy_(tensors[key].reshape(-1).view(torch.uint8))

        work = dist.isend(buf, dst=pp.ranks[dst], group=pp.device_group)
        self._send_works[slot] = work
        self._send_slot = 1 - slot
        self.stats["sends"] += 1
        # Worker skips the metadata slot. The two send slots own their work.
        return [None]

    def recv(
        self,
        pp,
        rows: int,
        schema: Schema,
        src: int | None = None,
    ):
        if src is None:
            src = (pp.rank_in_group - 1) % pp.world_size
        slot = self._recv_slot
        self._recv_slot = 1 - slot
        layout, total_bytes = pack_layout(schema, rows)
        buf = self._ensure_buf(self._recv_bufs, slot, total_bytes)
        work = dist.irecv(buf, src=pp.ranks[src], group=pp.device_group)

        self.stats["recvs"] += 1
        tensors = {
            key: buf[off : off + nb].view(dtype).view(shape)
            for key, shape, dtype, off, nb in layout
        }
        postprocess = []
        if "prefill_pp_scale" in tensors:
            postprocess.append(partial(codec.decode_payload, tensors))
        return tensors, [work], postprocess
