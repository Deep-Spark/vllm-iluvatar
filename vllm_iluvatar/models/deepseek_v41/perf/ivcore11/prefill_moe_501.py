# SPDX-License-Identifier: Apache-2.0
"""Bind CoreX 5.0.1 target Prefill MoE GPU-counts TN v2 execution on kv_producer."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import MethodType

import ixformer.inference.functions as ops
import torch
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger

from vllm_iluvatar.model_executor.layers.fused_moe.ilu_decode_metadata import (
    _ensure_cuda_graph_safe_dispatch,
    _is_only_decode,
)
from vllm_iluvatar.model_executor.layers.fused_moe.ilu_int8_packed_prefill_dispatch import (
    expand_packed_routed_rows,
)

logger = init_logger(__name__)

# Reusable per-device (2 * max_rows,) int32 index scratch for (src_to_dst, dst_to_src).
# Default reserve covers max_num_batched_tokens=4096 * topk=6 = 24,576 routed rows (192 KiB).
_DEFAULT_RESERVE_ROWS = 24576
_MAP_SCRATCH: dict[torch.device, torch.Tensor] = {}


def _get_map_scratch(device: torch.device, m_tot: int) -> torch.Tensor:
    need = 2 * max(m_tot, _DEFAULT_RESERVE_ROWS)
    buf = _MAP_SCRATCH.get(device)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.int32, device=device)
        _MAP_SCRATCH[device] = buf
    return buf


def _supported_tn_v2_contract(compute, weights) -> str | None:
    selection = getattr(compute, "selection", None)
    if selection is None:
        return "missing compute selection"
    if selection.name != "ixinfer_w4a8" or selection.layout != "TN":
        return f"expected ixinfer_w4a8/TN, got {selection.name}/{selection.layout}"
    if getattr(compute, "pack_version", None) != 2:
        return f"expected pack_version=2, got {getattr(compute, 'pack_version', None)}"
    spec = getattr(weights, "spec", None)
    if getattr(spec, "format_id", None) != "ixinfer_w4a8_tn_v2":
        return f"expected ixinfer_w4a8_tn_v2 weights, got {getattr(spec, 'format_id', None)}"
    if compute.local_num_experts != 384 or compute.global_num_experts != 384:
        return (
            f"expected 384 local/global experts, got "
            f"{compute.local_num_experts}/{compute.global_num_experts}"
        )
    cfg = compute.config
    if cfg.apply_router_weight_on_input:
        return "apply_router_weight_on_input is unsupported"
    if cfg.activation not in ("silu", "swiglu"):
        return f"unsupported activation {cfg.activation!r}"
    for proj, n, k in (
        ("w13", 2 * compute.intermediate, cfg.w13_k),
        ("w2", cfg.w2_n, cfg.w2_k),
    ):
        if n <= 0 or n % 256 != 0 or k < 256 or k % 128 != 0:
            return f"{proj} shape N={n}, K={k} violates grouped TN v2 alignment"
    return None


def _install_prefill_run_standard(compute, weights, *, layer_id: int) -> bool:
    if getattr(compute, "_ilu_prefill_moe_501_installed", False):
        return True
    err = _supported_tn_v2_contract(compute, weights)
    if err is not None:
        logger.warning_once(
            "Skipping prefill_moe_501 on layer %d (%s); keeping stock run_standard.",
            layer_id,
            err,
        )
        return False

    orig_run_standard = compute.run_standard
    from dsv41_kernels.ivcore11 import prefill_expert

    clamp_limit = float("inf") if compute.limit is None else float(compute.limit)
    w13_pad = compute.config.w13_k - compute.hidden
    w13_pad_args = {"output_padding": w13_pad} if w13_pad else {}
    w2_pad = compute.config.w2_k - compute.intermediate
    w2_pad_args = {"output_padding": w2_pad} if w2_pad else {}
    needs_w2_crop = compute.config.w2_n != compute.hidden

    attest_env = os.environ.get("VLLM_ILU_DSV41_PREFILL_ATTEST_DIR", "").strip()
    attest_dir = Path(attest_env) if attest_env else None
    attested_once = False

    def run_standard_prefill_501(
        x: torch.Tensor,
        rt_weights,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        *,
        workspace,
        output: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        w13_gemm_mode=None,
        quantized_input=None,
    ) -> torch.Tensor:
        nonlocal attested_once
        packed_q = False
        if quantized_input is not None:
            if w13_pad:
                return orig_run_standard(
                    x,
                    rt_weights,
                    topk_weights,
                    topk_ids,
                    expert_map,
                    workspace=workspace,
                    output=output,
                    residual=residual,
                    w13_gemm_mode=w13_gemm_mode,
                    quantized_input=quantized_input,
                )
            if not (isinstance(quantized_input, tuple) and len(quantized_input) == 2):
                raise ValueError(
                    "quantized_input must be a (q_or_packet, scale_or_offset) tuple"
                )
            source, source_scale = quantized_input
            packed_q = type(source_scale) is int
            if (
                not isinstance(source, torch.Tensor)
                or source.dtype != torch.int8
                or source.ndim != 2
                or not source.is_contiguous()
            ):
                raise ValueError("Invalid INT8 quantized_input tensor")
            if packed_q:
                if (
                    source_scale != compute.hidden
                    or source.shape[1] < compute.hidden + 4
                    or source.shape[1] % 16 != 0
                ):
                    raise ValueError("Invalid packed INT8 quantized_input")
            elif (
                source.shape[1] != compute.hidden
                or not isinstance(source_scale, torch.Tensor)
                or source_scale.dtype != torch.float32
                or source_scale.device != source.device
                or source_scale.numel() != source.shape[0]
            ):
                raise ValueError("Invalid unpacked INT8 quantized_input")
            if x.shape[0] != source.shape[0]:
                raise ValueError("quantized_input row count must match x")
            if output is None:
                raise ValueError(
                    "Packed INT8 quantized_input requires an explicit output tensor"
                )
            if (
                output.ndim != 2
                or output.shape != (source.shape[0], compute.hidden)
                or output.device != source.device
                or output.dtype not in (torch.bfloat16, torch.float16)
                or not output.is_contiguous()
            ):
                raise ValueError(
                    "Packed INT8 quantized_input requires a contiguous [N, hidden] "
                    "BF16/FP16 output"
                )
            output_dtype = output.dtype
        else:
            output_dtype = x.dtype if output is None else output.dtype

        num_tokens = x.shape[0]
        if num_tokens == 0:
            if output is None:
                output = torch.empty_like(x)
            if residual is None:
                return output.zero_()
            if output is not residual:
                output.copy_(residual)
            return output

        try:
            ctx = get_forward_context()
        except AssertionError:
            ctx = None
        attn_meta = getattr(ctx, "attn_metadata", None) if ctx is not None else None
        dp_meta = getattr(ctx, "dp_metadata", None) if ctx is not None else None
        decode = _is_only_decode(attn_meta)
        if dp_meta is not None and not torch.cuda.is_current_stream_capturing():
            decode = bool(dp_meta.all_ranks_decode_only)
        _ensure_cuda_graph_safe_dispatch(decode, attn_meta)
        if decode:
            return orig_run_standard(
                x,
                rt_weights,
                topk_weights,
                topk_ids,
                expert_map,
                workspace=workspace,
                output=output,
                residual=residual,
                w13_gemm_mode=w13_gemm_mode,
                quantized_input=quantized_input,
            )

        m_tot = topk_ids.numel()
        topk = topk_ids.shape[-1]
        start, end = compute.local_range(expert_map)
        map_buf = _get_map_scratch(x.device, m_tot)
        map_slice = map_buf[: 2 * m_tot]
        map_slice.fill_(-1)
        src_map = map_slice[:m_tot]
        dst_map = map_slice[m_tot:]

        res = ops.moe_compute_token_index_ep(
            topk_ids=topk_ids,
            num_experts=compute.global_num_experts,
            start_expert_id=start,
            end_expert_id=end,
            src_to_dst=src_map,
            dst_to_src=dst_map,
            graph_safe=True,
            return_dense_expert_sizes=False,
        )
        inverse, order, counts_gpu = res[0], res[1], res[2]

        if quantized_input is None:
            q1, scale1 = ops.moe_expand_input_dynamic_scaled_int8(
                hidden_states=x,
                dst_to_src=order,
                dst_tokens=m_tot,
                topk=topk,
                src_to_dst=inverse,
                output_format=0,
                check_valid=True,
                **w13_pad_args,
            )
        else:
            source, source_scale = quantized_input
            if packed_q:
                q1, scale1 = expand_packed_routed_rows(
                    source, source_scale, inverse, m_tot, topk
                )
            else:
                q1 = source.new_empty((m_tot, compute.hidden), dtype=torch.int8)
                scale1 = source.new_empty((m_tot,), dtype=torch.float32)
                ops.moe_expand_input_ep(
                    hidden_states=source,
                    src_to_expert_row=inverse,
                    expand_tokens=m_tot,
                    topk=topk,
                    output=q1,
                    input_scale=source_scale.reshape(-1),
                    output_scale=scale1,
                )
        s13 = rt_weights.w13_weight_scale
        w13_scales_1d = (
            s13.view(-1) if s13.is_contiguous() else s13.reshape(-1).contiguous()
        )
        inter = workspace.get("gemm1", m_tot)
        prefill_expert.moe_w4a8_group_gemm_tn(
            q1,
            rt_weights.w13_weight,
            scale1.view(-1)
            if scale1.is_contiguous()
            else scale1.reshape(-1).contiguous(),
            w13_scales_1d,
            output_dtype,
            counts_gpu,
            output=inter,
        )
        del q1, scale1
        workspace.release("input", "input_scale")

        q2, scale2 = ops.swiglu_limit_dynamic_scaled_int8(
            input=inter,
            limit=clamp_limit,
            output_format=0,
            dst_to_src=order,
            check_valid=True,
            **w2_pad_args,
        )
        del inter
        workspace.release("gemm1")

        s2 = rt_weights.w2_weight_scale
        w2_scales_1d = (
            s2.view(-1) if s2.is_contiguous() else s2.reshape(-1).contiguous()
        )
        out_w2 = workspace.get("gemm2", m_tot)
        prefill_expert.moe_w4a8_group_gemm_tn(
            q2,
            rt_weights.w2_weight,
            scale2.view(-1)
            if scale2.is_contiguous()
            else scale2.reshape(-1).contiguous(),
            w2_scales_1d,
            output_dtype,
            counts_gpu,
            dst_to_src=order,
            output=out_w2,
        )
        del q2, scale2
        workspace.release("input", "input_scale")

        if needs_w2_crop:
            out_w2 = out_w2[:, : compute.hidden].contiguous()

        if attest_dir is not None and not attested_once:
            attested_once = True
            attest_dir.mkdir(parents=True, exist_ok=True)
            info = {
                "pid": os.getpid(),
                "layer_id": layer_id,
                "device": str(x.device),
                "weight_format": rt_weights.spec.format_id,
                "w13_shape": list(rt_weights.w13_weight.shape),
                "w2_shape": list(rt_weights.w2_weight.shape),
                "first_call_tokens": int(num_tokens),
                "first_call_m_tot": int(m_tot),
                "counts_device": str(counts_gpu.device),
                "kernel_op": "dsv41_kernels.ivcore11.prefill_expert.moe_w4a8_group_gemm_tn",
            }
            (
                attest_dir / f"prefill-moe-pid{os.getpid()}-layer{layer_id:02d}.json"
            ).write_text(json.dumps(info, indent=2) + "\n")

        return ops.moe_output_reduce_sum(
            input=out_w2.view(num_tokens, topk, compute.hidden),
            topk_weight=topk_weights,
            mask=(inverse == -1).view(num_tokens, topk),
            scaling_factor=compute.output_scale,
            output=output,
            extra_residual=residual,
        )

    compute.run_standard = run_standard_prefill_501
    compute._ilu_prefill_moe_501_installed = True
    logger.info_once(
        "Bound CoreX 5.0.1 Prefill MoE GPU-counts TN v2 path "
        "(format=%s, experts=%d, hidden=%d, inter=%d).",
        weights.spec.format_id,
        compute.local_num_experts,
        compute.hidden,
        compute.intermediate,
    )
    return True


def bind_prefill_moe_501(ffn, vllm_config, *, layer_id: int) -> None:
    """Attach GPU-counts TN v2 Prefill MoE execution once TN v2 weights finalize."""
    del vllm_config
    runner = ffn.experts
    routed = getattr(runner, "routed_experts", None)
    if routed is None:
        return
    quant_method = getattr(
        routed, "quant_method", getattr(runner, "_quant_method", None)
    )
    base_method = getattr(quant_method, "old_quant_method", quant_method)
    if base_method is None:
        return

    compute = getattr(base_method, "_compute", None)
    weights = getattr(base_method, "_runtime_weights", None)
    if compute is not None and weights is not None:
        _install_prefill_run_standard(compute, weights, layer_id=layer_id)
        return

    orig_bind_compute = getattr(base_method, "_bind_compute", None)
    if orig_bind_compute is None or getattr(
        base_method, "_ilu_prefill_moe_501_hooked", False
    ):
        return

    def _bind_compute_and_install(method_self, layer, bind_weights=None):
        result = orig_bind_compute(layer, bind_weights)
        if (
            method_self._compute is not None
            and method_self._runtime_weights is not None
        ):
            _install_prefill_run_standard(
                method_self._compute,
                method_self._runtime_weights,
                layer_id=layer_id,
            )
        return result

    base_method._bind_compute = MethodType(_bind_compute_and_install, base_method)
    base_method._ilu_prefill_moe_501_hooked = True
