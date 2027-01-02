# SPDX-License-Identifier: Apache-2.0
"""Producer-only IxMM standard expert expansion. Keep other layouts untouched."""

from functools import partial

import ixformer.inference.functions as ops
import torch

from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_fp4fp8 import (
    IxMMFP4FP8Backend,
)


def _w2_kernel():
    try:
        from ixmm.gemm.i4_i8_fp16 import gemm_i4_i8_fp16_graph_group_v2 as kernel
    except (ImportError, OSError):
        return None
    return kernel if callable(kernel) else None


def _use_v2(prefix, rows, weight, adaptive):
    """Select by expanded rows. No expert counts or device reads on this path."""
    if adaptive and rows % 6 == 0:
        # Only tune the measured full-expert NN shapes. Do not reinterpret
        # panel-packed, sharded, or alternate model weights as NN/v1.
        if prefix == "w13" and weight.shape == (384, 5120, 2304):
            if not 10496 * 6 <= rows <= 10752 * 6:
                return False
            from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
                is_v4_weight,
            )

            # V4 can be packed in-place without changing the tensor shape.
            return not is_v4_weight(weight)
        if prefix == "w2" and weight.shape == (384, 2304, 2560):
            # The crossover is non-monotonic for balanced expert loads.
            return rows not in (2048 * 6, 4096 * 6)
    return prefix == "w2"


def _bind_w2(compute, *, adaptive=False):
    from vllm_iluvatar.model_executor.layers.fused_moe.experts.ilu_ixmm_w4a8 import (
        IxMMW4A8Backend,
    )

    if type(compute) is not IxMMW4A8Backend or compute.selection.layout != "NN":
        return
    kernel = _w2_kernel()
    if kernel is not None:
        compute.gemm = partial(_producer_gemm, kernel, compute.gemm, adaptive)


def _supports_v2(x, dtype):
    return (
        x.ndim == 2
        and x.shape[0] >= 4096
        and x.dtype == torch.int8
        and x.is_cuda
        and x.is_contiguous()
        and dtype == torch.bfloat16
    )


def _run_v2(kernel, x, weight, scale, weight_scale, layout, output):
    kernel(
        x,
        weight,
        scale.reshape(-1).contiguous(),
        weight_scale.flatten(1),
        layout,
        output,
    )
    return output


def _producer_gemm(
    kernel,
    original,
    adaptive,
    weights,
    x,
    scale,
    prefix,
    layout,
    output=None,
    mode=None,
):
    if (
        (prefix == "w2" or (adaptive and prefix == "w13"))
        and output is not None
        and _supports_v2(x, output.dtype)
        and output.is_contiguous()
        and output.device == x.device
    ):
        weight = getattr(weights, prefix + "_weight")
        if _use_v2(prefix, x.shape[0], weight, adaptive):
            return _run_v2(
                kernel,
                x,
                weight,
                scale,
                getattr(weights, prefix + "_weight_scale"),
                layout,
                output,
            )
    return original(weights, x, scale, prefix, layout, output, mode=mode)


def _bind_nn_w2(quant, *, adaptive=False):
    # Online MXFP4 conversion calls the NN method directly, without _bind_compute.
    kernel = _w2_kernel()
    if kernel is None:
        return
    original = quant._group_gemm

    def group_gemm(
        gemm_info,
        act,
        a_scale,
        weight,
        w_scales,
        group_layout,
        rows,
        dtype,
        output=None,
    ):
        is_w2 = gemm_info is quant.gemm2_info
        if (
            not (is_w2 or (adaptive and gemm_info is quant.gemm1_info))
            or output is not None
            or rows != act.shape[0]
            or not _supports_v2(act, dtype)
            or (adaptive and (gemm_info.format_str != "NN" or quant.group_size != -1))
            or not _use_v2("w2" if is_w2 else "w13", rows, weight, adaptive)
        ):
            return original(
                gemm_info,
                act,
                a_scale,
                weight,
                w_scales,
                group_layout,
                rows,
                dtype,
                output,
            )
        out = torch.empty((rows, gemm_info.get_pad_n()), device=act.device, dtype=dtype)
        return _run_v2(kernel, act, weight, a_scale, w_scales, group_layout, out)

    quant._group_gemm = group_gemm


def bind_moe(experts, kernels, *, w2_v2=False, adaptive=False):
    quant = experts._quant_method
    quant = getattr(quant, "old_quant_method", quant)
    if w2_v2:
        from vllm_iluvatar.model_executor.layers.quantization.backends.w4a8.nn_moe import (
            IluW4A8NNMoEMethod,
        )

        if isinstance(quant, IluW4A8NNMoEMethod):
            _bind_nn_w2(quant, adaptive=adaptive)
            return
    bind = getattr(quant, "_bind_compute", None)
    if bind is None:
        return

    def bind_expansion(*args, **kwargs):
        result = bind(*args, **kwargs)
        compute = quant._compute
        if kernels is not None and type(compute) is IxMMFP4FP8Backend:
            compute.run_standard = partial(_run, compute, kernels, compute.run_standard)
        elif w2_v2:
            _bind_w2(compute, adaptive=adaptive)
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
