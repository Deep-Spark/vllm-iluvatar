"""DeepSeek V4.1 target TP1/TP2 EP16 decode. Inputs and weights are post-loader views."""

from dataclasses import dataclass

import torch
from dsv41_kernels.ivcore11 import decode_expert, routed_expert, router, shared_expert


@dataclass(frozen=True)
class Weights:
    gate: torch.Tensor
    bias: torch.Tensor
    vision_bias: torch.Tensor | None
    sentinel: int
    normalize: bool
    route_scale: float
    reduce_scale: float
    w13: torch.Tensor
    w2: torch.Tensor
    s13: torch.Tensor
    s2: torch.Tensor
    shared_up: tuple
    shared_down: tuple
    fuse_activation_quant: bool


def route(x, ids, mask, w):
    logits = router.gemm_bf16_bf16_fp32(x, w.gate, format="TN")
    shape = (x.shape[0], 6)
    scores = torch.empty(shape, device=x.device, dtype=torch.float32)
    selected = torch.empty(shape, device=x.device, dtype=torch.int32)
    router.topk_hash_softplus_sqrt(
        scores,
        selected,
        torch.empty_like(selected),
        logits,
        w.normalize,
        w.route_scale,
        w.bias,
        ids.int() if ids is not None else None,
        None,
        w.vision_bias,
        w.sentinel if w.vision_bias is not None else 0,
    )
    if mask is not None:
        assert mask.shape[0] >= x.shape[0], (mask.shape, x.shape)
        padded = mask[: x.shape[0]].view(-1, 1).bool()
        scores.masked_fill_(padded, 0.0)
        selected.masked_fill_(padded, -1)
    return scores, selected


def shared_buffers(x, k):
    rows = x.shape[0]
    # IxFormer GEMM may read the final physical row tile. Keep logical M unchanged.
    capacity = ((rows + 63) // 64) * 64
    q = x.new_empty((capacity, k), dtype=torch.int8)[:rows]
    scale = x.new_empty((capacity, 1), dtype=torch.float32)[:rows]
    return q, scale


def quantize_shared(x):
    q, scale = shared_buffers(x, x.shape[-1])
    return shared_expert.dynamic_scaled_int8_quant(q, x.contiguous(), scale)


def project(q, scale, projection, dtype):
    weight, weight_scale, layout, n = projection
    out = q.new_empty((q.shape[0], n), dtype=dtype)
    shared_expert.w8a8_gemm(
        q, weight, scale, weight_scale, output=out, format=layout, out_dtype=dtype
    )
    return out


def shared(x, w):
    q, scale = quantize_shared(x)
    gate_up = project(q, scale, w.shared_up, x.dtype)
    if w.fuse_activation_quant:
        q, scale = shared_buffers(gate_up, gate_up.shape[-1] // 2)
        routed_expert.swiglu_limit_dynamic_scaled_int8(gate_up, 10.0, q, scale.view(-1))
    else:
        activation = shared_expert.silu_and_mul_with_clamp(gate_up, limit=10.0)
        q, scale = quantize_shared(activation)
    return project(q, scale, w.shared_down, x.dtype)


def _batches(counts):
    start = base = 0
    groups = []
    for expert, remaining in enumerate(counts):
        while remaining:
            n = min(remaining, 1023)
            if len(groups) == 24 or start + n - base > 16384:
                yield base, start, groups
                base, groups = start, []
            groups.append((start - base, start + n - base, expert))
            start += n
            remaining -= n
    if groups:
        yield base, start, groups


def mixed_experts(x, scores, selected, w, backend):
    from .config import dsv41_moe_compact_reduce_enabled

    first = getattr(backend, "ep_rank", backend.rank) * 24
    src, dst, gpu, cpu, rows = router.moe_compute_token_index_ep(
        selected, 384, first, first + 24
    )
    if not rows:
        return torch.zeros_like(x)
    compact_reduce = dsv41_moe_compact_reduce_enabled()
    q, qs = routed_expert.moe_expand_input_dynamic_scaled_int8(x, dst, rows, 6, src)
    if compact_reduce:
        del dst
    y = x.new_empty((rows, x.shape[1]))
    counts = cpu.tolist()
    operands = (w.w13, w.w2)
    scales = (w.s13, w.s2)
    if rows <= 16384 and max(counts) <= 1023:
        ws, groups = backend.workspace(rows)
        if rows < 512:
            decode_expert.replay_host_counts_into(
                q, *operands, qs.reshape(-1), *scales, groups, ws, y, counts
            )
        else:
            decode_expert.replay_into(
                q, *operands, qs.reshape(-1), *scales, groups, ws, y, gpu
            )
        if compact_reduce:
            del ws, groups
    else:
        for lo, hi, batch in _batches(counts):
            ws, _ = backend.workspace(hi - lo)
            ordered = sorted(batch, key=lambda g: g[0] - g[1])
            ordered.extend([(0, 0, 0)] * (24 - len(ordered)))
            groups = torch.tensor(ordered, device=x.device, dtype=torch.int32)
            decode_expert.replay_into(
                q[lo:hi],
                *operands,
                qs.reshape(-1)[lo:hi],
                *scales,
                groups,
                ws,
                y[lo:hi],
            )
            if compact_reduce:
                del ws, groups
    if compact_reduce:
        del q, qs, gpu
        return routed_expert.moe_output_reduce_sum(
            y,
            scores,
            scaling_factor=w.reduce_scale,
            compact_src=src.view_as(selected),
        )
    scattered = x.new_empty((selected.numel(), x.shape[-1]))
    scattered.index_copy_(0, dst[:rows].long(), y)
    return routed_expert.moe_output_reduce_sum(
        scattered.view(*selected.shape, -1),
        scores,
        mask=src == -1,
        scaling_factor=w.reduce_scale,
    )


def forward_dp_ep(x, ids, w, backend, pure_decode):
    tp_size = getattr(backend, "tp_size", 1)
    if pure_decode:
        if tp_size == 1:
            scores, selected = route(x, ids, backend.padding(), w)
            transport = backend.transport
            ticket = transport.dispatch(x, selected, scores)
            shared_output = shared(x, w)
            q, counts, scales = transport.finish_dispatch(ticket)
            flat = q.view(-1, 5120)
            ws, groups = backend.workspace(flat.shape[0], fixed=True)
            bases, offsets, payload, pitch = transport.destinations(
                counts, groups, flat.shape[0]
            )
            decode_expert.replay_segmented_into(
                flat,
                w.w13,
                w.w2,
                scales.reshape(-1),
                w.s13,
                w.s2,
                groups,
                ws,
                bases,
                offsets,
                payload,
                pitch,
            )
            transport.publish(counts)
            output = transport.combine(x, q, selected, scores)
            return shared_output + output

        orig_n = int(x.shape[0])
        c0 = (orig_n + 1) // 2
        tp_chunks = [c0, orig_n - c0]
        s0 = 0 if backend.tp_rank == 0 else c0
        s1 = s0 + tp_chunks[backend.tp_rank]
        x_sh = x[s0:s1]
        ids_sh = ids[s0:s1] if ids is not None else None
        pad = backend.padding()
        pad_sh = pad[s0:s1] if pad is not None else None
        if x_sh.shape[0] > 0:
            scores_sh, sel_sh = route(x_sh, ids_sh, pad_sh, w)
        else:
            scores_sh = x.new_empty((0, 6), dtype=torch.float32)
            sel_sh = x.new_empty((0, 6), dtype=torch.int32)
        transport = backend.transport
        ticket = transport.dispatch(x_sh, sel_sh, scores_sh)
        shared_output = shared(x, w) if orig_n > 0 else x
        q, counts, scales = transport.finish_dispatch(ticket)
        flat = q.view(-1, 5120)
        ws, groups = backend.workspace(flat.shape[0], fixed=True)
        bases, offsets, payload, pitch = transport.destinations(
            counts, groups, flat.shape[0]
        )
        decode_expert.replay_segmented_into(
            flat,
            w.w13,
            w.w2,
            scales.reshape(-1),
            w.s13,
            w.s2,
            groups,
            ws,
            bases,
            offsets,
            payload,
            pitch,
        )
        transport.publish(counts)
        return transport.combine_tp2(
            shared_output,
            sel_sh,
            scores_sh,
            backend.tp_rank,
            tp_chunks,
            shared_scale=1.0,
            router_scale=w.reduce_scale,
        )

    sizes = backend.sizes()
    entire, token_ids = backend.gather(x, ids, sizes)
    with backend.gathered_padding(sizes):
        scores, selected = route(entire, token_ids, backend.padding(), w)
    partial = mixed_experts(entire, scores, selected, w, backend)
    from .config import dsv41_moe_compact_reduce_enabled

    if dsv41_moe_compact_reduce_enabled():
        del entire, token_ids, scores, selected
    dp_rank = getattr(backend, "dp_rank", backend.rank)
    start = sum(sizes[:dp_rank])
    local_n = sizes[dp_rank]
    local = slice(start, start + local_n)
    if local_n > 0:
        partial[local] += shared(x, w)
    if hasattr(backend, "combine_mixed"):
        return backend.combine_mixed(partial, sizes, local)
    return backend.reduce(partial)[local]
