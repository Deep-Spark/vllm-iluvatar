# SPDX-License-Identifier: Apache-2.0
"""TG300 producer-only grouped FP8 output projection."""

from functools import partial

import ixformer.inference.functions as ixfshared
import torch
from vllm.distributed import get_tensor_model_parallel_world_size


def bind_wo(attn, ops):
    # Older prefill wheels lack these Tensor APIs. Never load the CQ reader here.
    inverse = getattr(ops, "maybe_prefill_inv_rope_grouped_fp8_quant", None)
    transpose = getattr(ops, "maybe_prefill_woa_transpose_fp8_quant", None)
    if callable(inverse) and callable(transpose):
        attn._project_attention_output = partial(
            _project, attn, inverse, transpose, attn._project_attention_output
        )


def _project(attn, inverse, transpose, original, attn_out, positions):
    # The base path owns mixed batches, including any already rotated decode rows.
    tokens = attn_out.shape[0]
    if (
        attn._uses_fused_inverse_rope()
        or not attn._uses_prefill_fp8_o_proj(tokens)
        or attn._num_decode_tokens(tokens)
        or attn.n_local_groups != 8
        or attn.cos_sin is None
        or not attn_out.is_cuda
    ):
        return original(attn_out, positions)

    wb = getattr(attn.wo_b, "weight", None)
    scale = getattr(attn.wo_b, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(attn.wo_b, "weight_scale", None)
    if (
        wb is None
        or wb.dtype != torch.float8_e4m3fn
        or wb.device != attn_out.device
        or wb.shape != (attn.hidden_size, 8192)
        or not wb.is_contiguous()
        or scale is None
        or scale.dtype != torch.float32
        or scale.device != wb.device
        or scale.shape != (attn.hidden_size,)
        or not scale.is_contiguous()
        or getattr(attn.wo_b, "bias", None) is not None
        or (
            getattr(attn.wo_b, "reduce_results", True)
            and get_tensor_model_parallel_world_size() != 1
        )
        or attn.wo_a.prefill_bmm_b_fp8.shape != (8, 1024, 4096)
    ):
        return original(attn_out, positions)

    cached_fp8 = getattr(attn, "_prefill_fp8_o_proj_cache", None)
    attn._prefill_fp8_o_proj_cache = None
    if cached_fp8 is not None and cached_fp8[0].shape[1] == tokens:
        grouped, scales = cached_fp8
    else:
        quantized = inverse(attn_out, positions, attn.cos_sin, 8)
        if quantized is None:
            return original(attn_out, positions)
        grouped, scales = quantized
    projected = attn_out.new_empty((8, tokens, 1024))
    ixfshared.fp8_per_channel_mm(
        grouped,
        attn.wo_a.prefill_bmm_b_fp8,
        scales,
        attn.wo_a.prefill_bmm_bs.contiguous(),
        output=projected,
    )
    packed = transpose(projected)
    if packed is None:
        # WO-A is complete. Only the transpose and WO-B remain.
        return attn.wo_b(projected.transpose(0, 1).reshape(tokens, -1))
    values, row_scales = packed
    return ixfshared.fp8_per_channel_mm(values, wb, row_scales, scale)
