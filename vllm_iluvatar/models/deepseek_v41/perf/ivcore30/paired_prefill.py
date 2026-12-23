"""Run two 8K expert pipelines inside one uniform 16K scheduler step."""

import torch
from ixformer.inference import functions as ops

from vllm_iluvatar.models.deepseek_v41.perf.ivcore30 import dp8_fast_ops
from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.prefetch_layout import (
    prepare_chunk,
)


def paired_prefill(
    hs,
    weights,
    ids,
    strips,
    compute,
    runtime_weights,
    expert_map,
    group,
    comm,
    comm_ctx,
    shared_fn,
    prequant,
    register,
    unregister,
    deferred,
    org_shape,
):
    tokens, hidden = hs.shape
    assert (tokens, hidden) == (16384, 5120)
    stream = torch.cuda.current_stream(hs.device)

    def scratch(name, shape, dtype):
        return dp8_fast_ops.get_scratch(hs.device, name, shape, dtype)

    stripes = [
        scratch(f"t3_chunk_rs_{i}", (tokens, w), hs.dtype)
        for i, (_, _, _, w) in enumerate(strips)
    ]
    shared = (
        scratch("pair_shared_out", (tokens, hidden), hs.dtype)
        if shared_fn is not None
        else None
    )
    if prequant:
        q = scratch("t3_q_sh", (8192, hidden), torch.float8_e4m3fn)
        scale = scratch("t3_s_sh", (8192,), torch.float32)
    wf = weights.float().contiguous()
    ei = ids.int().contiguous()
    for offset in (0, 8192):

        def pack(lo, hi, _offset=offset):
            view = comm.prepare_next_ag_input(
                (hi - lo, 5184), torch.int8, stream=stream
            )
            section = slice(_offset + lo, _offset + hi)
            ops.moe_ep_pack_fp8_routed(
                hs[section],
                wf[section],
                ei[section],
                pack_out=view,
                emit_shared_prequant=prequant,
                q_shared_out=q[lo:hi] if prequant else None,
                s_shared_out=scale[lo:hi] if prequant else None,
            )
            return view

        h0 = comm.launch_ag_zero_copy(
            pack(0, 3584), stream=stream, input_is_staged=True
        )
        layout0 = prepare_chunk(
            comm,
            h0,
            0,
            expert_map,
            compute.local_num_experts,
            ops.moe_ep_unpack_fp8_routed_meta,
        )
        p1 = pack(3584, 8192)
        x = hs[offset : offset + 8192]
        if shared_fn is not None:
            if prequant:
                register(x, q, scale)
            try:
                shared[offset : offset + 8192].copy_(shared_fn(x))
            finally:
                if prequant:
                    unregister(x)
        g0 = comm.wait_ag_zero_copy(h0, stream=stream)
        h1 = comm.launch_ag_zero_copy(p1, stream=stream, input_is_staged=True)
        layout1 = prepare_chunk(
            comm,
            h1,
            1,
            expert_map,
            compute.local_num_experts,
            ops.moe_ep_unpack_fp8_routed_meta,
        )
        from vllm_iluvatar.models.deepseek_v41.perf.ivcore30.dp8_moe_backend import (
            DP8MoEExtension,
        )

        out, _ = DP8MoEExtension.run_t3_ce_2half_rs(
            compute,
            g0_int8=g0,
            ag1_handle=h1,
            early_layouts=[layout0, layout1],
            ce_comm=comm,
            t0=3584,
            t1=4608,
            topk=6,
            weights=runtime_weights,
            expert_map=expert_map,
            comm_ctx=comm_ctx,
            ixfd_group=group,
            t_local=8192,
            deferred_cb=deferred if offset else None,
            output_dtype=hs.dtype,
        )
        # run_t3_ce_2half_rs joins all ixCCL strips to this stream. Preserve
        # their output before the next pair reuses its small local RS arena.
        if len(out) == 1 and out[0].shape[-1] == hidden and len(stripes) > 1:
            part_full = out[0]
            for target, (_, _, off, w) in zip(stripes, strips, strict=True):
                target[offset : offset + 8192].copy_(part_full[:, off : off + w])
        else:
            for target, part in zip(stripes, out, strict=True):
                target[offset : offset + 8192].copy_(part)
    return dp8_fast_ops.FfnStripOutput(
        rs_strips=stripes,
        shared0=shared,
        shared1=None,
        t_split=tokens,
        t_local=tokens,
        hidden=hidden,
        org_shape=org_shape,
        dtype=hs.dtype,
        device=hs.device,
    )
