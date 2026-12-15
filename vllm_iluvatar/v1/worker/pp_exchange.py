# SPDX-License-Identifier: Apache-2.0
"""Schema-driven eager pipeline exchange with optional 1-step send deferral."""

from __future__ import annotations

import math
from collections import deque
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial

import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)

Schema = tuple[tuple[str, tuple[int, ...], torch.dtype], ...]


class RetainedSend:
    """Keep a send tensor alive until its async P2P request completes."""

    def __init__(self, work, tensor):
        self.work = work
        self.tensor = tensor

    def wait(self):
        self.work.wait()

    def is_completed(self):
        return self.work.is_completed()


def schema_bytes(schema: Schema, rows: int) -> int:
    return sum(rows * math.prod(shape) * dtype.itemsize for _, shape, dtype in schema)


def _validate_tensors(tensors, rows: int, schema: Schema) -> None:
    expected_keys = {key for key, _, _ in schema}
    if set(tensors) != expected_keys:
        raise ValueError(
            f"Unexpected PP intermediate keys: got {sorted(tensors)}, expected {sorted(expected_keys)}"
        )
    for key, shape, dtype in schema:
        tensor = tensors[key]
        if (
            tensor.shape != (rows, *shape)
            or tensor.dtype != dtype
            or not tensor.is_cuda
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"Invalid PP state {key}: shape={tensor.shape}, dtype={tensor.dtype}"
            )


def send_schema_tensors(
    pp,
    tensors: dict[str, torch.Tensor],
    rows: int,
    schema: Schema,
    dst: int | None = None,
    *,
    retain_send: bool = True,
):
    if dst is None:
        dst = (pp.rank_in_group + 1) % pp.world_size
    _validate_tensors(tensors, rows, schema)
    # Worker.execute_model reserves index 0 for metadata; device handles follow.
    handles: list = [None]
    for key, _, _ in schema:
        tensor = tensors[key]
        if not retain_send:
            tensor.record_stream(torch.cuda.current_stream(tensor.device))
        work = dist.isend(tensor, dst=pp.ranks[dst], group=pp.device_group)
        handles.append(RetainedSend(work, tensor) if retain_send else work)
    return handles


def recv_schema_tensors(
    pp,
    rows: int,
    schema: Schema,
    device: torch.device,
    src: int | None = None,
):
    if src is None:
        src = (pp.rank_in_group - 1) % pp.world_size
    tensors = {
        key: torch.empty((rows, *shape), dtype=dtype, device=device)
        for key, shape, dtype in schema
    }
    handles = [
        dist.irecv(tensor, src=pp.ranks[src], group=pp.device_group)
        for tensor in tensors.values()
    ]
    return tensors, handles, []


@contextmanager
def schema_pp_exchange(
    pp,
    rows: int,
    device: torch.device,
    *,
    send_schema: Schema | None = None,
    recv_schema: Schema | None = None,
    packed: PackedPPExchange | None = None,
    pending=(),
    retain_send: bool = True,
):
    previous_send = pp.isend_tensor_dict
    previous_recv = pp.irecv_tensor_dict

    def send(tensors, dst=None, all_gather_group=None, all_gather_tensors=None):
        assert send_schema is not None
        assert not all_gather_tensors
        assert all_gather_group is None or all_gather_group.world_size == 1
        if packed is not None:
            return packed.send(pp, tensors, rows, send_schema, dst)
        if pending:
            old_storage = {
                handle.tensor.untyped_storage().data_ptr()
                for handles in pending
                for handle in handles
            }
            if any(
                tensor.untyped_storage().data_ptr() in old_storage
                for tensor in tensors.values()
            ):
                raise ValueError("PP forward reused a still-pending output buffer")
        return send_schema_tensors(
            pp, tensors, rows, send_schema, dst, retain_send=retain_send
        )

    def recv(src=None, all_gather_group=None, all_gather_tensors=None):
        assert recv_schema is not None
        assert not all_gather_tensors
        assert all_gather_group is None or all_gather_group.world_size == 1
        if packed is not None:
            return packed.recv(pp, rows, recv_schema, src)
        return recv_schema_tensors(pp, rows, recv_schema, device, src)

    if send_schema is not None:
        pp.isend_tensor_dict = send
    if recv_schema is not None:
        pp.irecv_tensor_dict = recv
    try:
        yield
    finally:
        pp.isend_tensor_dict = previous_send
        pp.irecv_tensor_dict = previous_recv


def defer_pp_send_wait(worker):
    """Retain one older send while the next step starts computing."""
    pending = getattr(worker, "_pp_deferred_sends", None)
    if pending is None:
        worker._pp_deferred_sends = pending = deque()
    while pending and all(handle.is_completed() for handle in pending[0]):
        pending.popleft()
    pp_work = getattr(worker, "_pp_send_work", None)
    if pp_work:
        if not all(isinstance(handle, RetainedSend) for handle in pp_work):
            return pending
        pending.append(pp_work)
        worker._pp_send_work = []
    if len(pending) > 1:
        for handle in pending.popleft():
            handle.wait()
    return pending


def drain_pp_send_wait(worker):
    """Wait and clear any deferred PP send handles and retained tensors."""
    pending = getattr(worker, "_pp_deferred_sends", None)
    if pending:
        while pending:
            for handle in pending.popleft():
                handle.wait()
    pp_work = getattr(worker, "_pp_send_work", None)
    if pp_work and all(isinstance(handle, RetainedSend) for handle in pp_work):
        for handle in pp_work:
            handle.wait()
        worker._pp_send_work = []


def tensor_schema(tensors: dict[str, torch.Tensor]) -> Schema:
    """Give both ends the same layout regardless of dictionary insertion order."""
    keys = sorted(tensors, key=lambda key: (key != "hidden_states", key))
    return tuple(
        (key, tuple(tensors[key].shape[1:]), tensors[key].dtype) for key in keys
    )


def int8_prefill_schema(schema: Schema | None, pp, senders: str) -> Schema | None:
    """Match the model codec, keeping all non-hidden payloads unchanged."""
    from vllm_iluvatar.models.deepseek_v41 import _prefill_pp_codec as codec

    if not schema or not codec.sender_enabled(senders, pp.rank_in_group):
        return None
    key, shape, dtype = schema[0]
    width = codec.scale_width(shape)
    if (
        key != "hidden_states"
        or dtype != torch.bfloat16
        or not width
        or not codec.codec_available()
    ):
        return None
    # Both peers use this sender's exact schema from the startup all-gather.
    return (
        (key, shape, torch.int8),
        *schema[1:],
        ("prefill_pp_scale", (width,), torch.float32),
    )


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

    @classmethod
    def negotiate(cls, device, pp, gathered, max_tokens):
        hops = [info["send_schema"] for info in gathered[:-1]]
        quantized = [info["int8_send_schema"] for info in gathered[:-1]]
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
        from vllm_iluvatar.models.deepseek_v41._prefill_pp_codec import MIN_QUANT_ROWS

        rows = output.total_num_scheduled_tokens
        send, recv = self.base
        if self.has_int8 and rows >= MIN_QUANT_ROWS:
            counts = getattr(output, "num_scheduled_tokens", None)
            # Speculative decoding is excluded at setup. One-token requests
            # may be decode or a prefill tail, so let the model decide.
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
        _validate_tensors(tensors, rows, schema)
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
            from vllm_iluvatar.models.deepseek_v41._prefill_pp_codec import (
                decode_payload,
            )

            postprocess.append(partial(decode_payload, tensors))
        return tensors, [work], postprocess


def exchange_for_step(worker, output):
    """Select one transport for this step and retire outstanding sends when idle."""
    rows = output.total_num_scheduled_tokens
    packed = getattr(worker, "_pp_packed_exchange", None)
    if rows <= 0:
        if packed is not None:
            packed.drain_sends()
        drain_pp_send_wait(worker)
        return nullcontext()

    send = getattr(worker, "_pp_send_schema", None)
    recv = getattr(worker, "_pp_recv_schema", None)
    if packed is None and send is None and recv is None:
        return nullcontext()
    from vllm.distributed import get_pp_group

    pp = get_pp_group()
    if packed is not None:
        return packed.for_step(pp, output)
    defer = getattr(worker, "_pp_defer_send_wait", False)
    return schema_pp_exchange(
        pp,
        rows,
        worker.device,
        send_schema=send,
        recv_schema=recv,
        pending=defer_pp_send_wait(worker) if defer else (),
        retain_send=defer,
    )
