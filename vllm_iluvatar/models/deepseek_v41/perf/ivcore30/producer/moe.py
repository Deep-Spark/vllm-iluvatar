# SPDX-License-Identifier: Apache-2.0
"""Producer-only IxMM standard expert expansion. Keep other layouts untouched."""

from functools import partial

import ixformer.inference.functions as ops
import torch

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_fp4fp8 import (
    IxMMFP4FP8Backend,
)


def bind_moe(experts, kernels):
    quant = experts._quant_method
    quant = getattr(quant, "old_quant_method", quant)
    bind = getattr(quant, "_bind_compute", None)
    if bind is None:
        return

    def bind_expansion(*args, **kwargs):
        result = bind(*args, **kwargs)
        compute = quant._compute
        if type(compute) is IxMMFP4FP8Backend:
            compute.run_standard = partial(_run, compute, kernels, compute.run_standard)
        return result

    # Weight finalization binds compute before communication captures it.
    quant._bind_compute = bind_expansion


def _run(
    compute,
    kernels,
    original,
    x,
    weights,
    topk_weights,
    topk_ids,
    expert_map,
    *,
    workspace,
    output=None,
    residual=None,
    w13_gemm_mode=None,
    quantized_input=None,
):
    if (
        quantized_input is not None
        or expert_map is not None
        or x.shape[0] < 512
        or x.shape[1] != 5120
        or topk_ids.shape[-1] != 6
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or compute.config.activation not in ("silu", "swiglu")
    ):
        return original(
            x,
            weights,
            topk_weights,
            topk_ids,
            expert_map,
            workspace=workspace,
            output=output,
            residual=residual,
            w13_gemm_mode=w13_gemm_mode,
            quantized_input=quantized_input,
        )
    inverse, order, layout = ops.moe_compute_token_index_ep_group_layout(
        topk_ids,
        0,
        compute.local_num_experts,
        expert_map=None,
        group_layout=workspace.get("layout"),
    )
    expanded = kernels.maybe_prefill_moe_expand_fp8(x, inverse, order, 6, None)
    if expanded is None:
        expanded = ops.moe_expand_input_dynamic_scaled_fp8(x, order, 6)
    q, scale = expanded
    del expanded
    mode = compute._decode_mode(topk_ids.numel(), compute.hidden, 6)
    intermediate = workspace.get("gemm1")
    compute.gemm(
        weights,
        q,
        scale,
        "w13",
        layout,
        intermediate,
        mode=w13_gemm_mode if w13_gemm_mode is not None else mode,
    )
    del q, scale
    workspace.release("input", "input_scale")
    padded_k = weights.w2_weight.shape[1] * 2
    fp8_output = None
    if padded_k > compute.intermediate and compute.limit is not None:
        fp8_output = torch.empty(
            (intermediate.shape[0], padded_k),
            dtype=compute.activation_dtype,
            device=intermediate.device,
        )
    q, scale = compute._activation_quant(intermediate, order, fp8_output)
    del intermediate
    workspace.release("gemm1")
    if q.shape[-1] < padded_k:
        q = torch.nn.functional.pad(q, (0, padded_k - q.shape[-1]))
    out = workspace.get("gemm2")
    compute.gemm(weights, q, scale, "w2", layout, out, mode=mode)
    del q, scale
    workspace.release("input", "input_scale")
    return ops.moe_gather_output_reduce_sum(
        out,
        topk_weights.float().contiguous(),
        inverse,
        output=output,
        extra_residual=residual,
        scaling_factor=compute.output_scale,
    )
