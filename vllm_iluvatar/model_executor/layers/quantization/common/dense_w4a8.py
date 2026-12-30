# SPDX-License-Identifier: Apache-2.0
"""Opt-in online FP8 to W4A8 dense linear conversion and execution."""

from __future__ import annotations

import ixformer.inference.functions as ixf_ops
import torch
from vllm.logger import init_logger
from vllm.model_executor.utils import replace_parameter

import vllm_iluvatar.envs as ilu_envs

logger = init_logger(__name__)

__all__ = [
    "W4A8_VALID_GROUP_SIZES",
    "apply_dense_w4a8",
    "finalize_fp8_to_dense_w4a8",
    "quantize_w4a8_mse_chunk",
    "should_convert_dense_w4a8",
]

W4A8_VALID_GROUP_SIZES = (0, 128, 256, 320, 512)
_MSE_CLIP_RATIOS = (0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00)
_MAX_CACHED_M = 4096
_SHARED_LAYOUT_TABLES: dict[torch.device, torch.Tensor] = {}


def quantize_w4a8_mse_chunk(
    chunk: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE-clipped symmetric INT4 quantization of a float32 ``[C, K]`` block.

    Returns ``(q_int8, scale)`` where ``q_int8`` has shape ``[C, K]`` (signed
    4-bit values in ``[-8, 7]`` stored as ``int8``) and ``scale`` has shape
    ``[C, K // group_size]`` for grouped quantization or ``[C]`` for
    per-channel (``group_size == 0``).
    """
    if chunk.ndim != 2:
        raise ValueError(f"Expected 2-D chunk, got shape {tuple(chunk.shape)}")
    c, k = chunk.shape
    effective_gs = group_size if group_size > 0 else k
    if effective_gs <= 0 or k % effective_gs != 0:
        raise ValueError(f"W4A8 group_size {group_size} does not divide K={k}")
    num_groups = k // effective_gs
    chunk_g = chunk.view(c, num_groups, effective_gs)
    amax = chunk_g.abs().amax(dim=2, keepdim=True)
    best_err = torch.full((c, num_groups), float("inf"), device=chunk.device)
    best_scale = (amax / 7.0).clamp(min=1e-8).squeeze(-1)
    for ratio in _MSE_CLIP_RATIOS:
        s = (amax * ratio / 7.0).clamp(min=1e-8)
        q = torch.round(chunk_g / s).clamp(-8, 7)
        err = ((q * s - chunk_g) ** 2).mean(dim=2)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, s.squeeze(-1), best_scale)
    q_chunk = (
        torch.round(chunk_g / best_scale.unsqueeze(-1))
        .clamp(-8, 7)
        .to(torch.int8)
        .view(c, k)
    )
    scale_out = best_scale if group_size > 0 else best_scale.squeeze(-1)
    return q_chunk, scale_out


def should_convert_dense_w4a8(layer: torch.nn.Module, gs: int) -> bool:
    """Validate a model-selected linear before replacing any weights."""
    w = getattr(layer, "weight", None)
    if w is None or w.ndim != 2 or not w.is_cuda:
        return False
    n, k = w.shape
    if n <= 0 or k <= 0 or n % 128 != 0 or k % 64 != 0:
        return False
    if gs not in W4A8_VALID_GROUP_SIZES:
        raise ValueError(f"Unsupported dense W4A8 group size: {gs}")
    if gs > 0 and k % gs != 0:
        return False
    block = getattr(layer, "weight_block_size", None)
    if block is not None:
        if len(block) != 2:
            return False
        bn, bk = int(block[0]), int(block[1])
        bscale = getattr(layer, "weight_scale_inv", None)
        if bn <= 0 or bk <= 0 or bscale is None or bscale.ndim != 2:
            return False
        expected_shape = ((n + bn - 1) // bn, (k + bk - 1) // bk)
        return tuple(bscale.shape) == expected_shape
    cscale = getattr(layer, "weight_scale", None)
    if cscale is None:
        return False
    numel = cscale.numel()
    if numel in (1, n):
        return True
    logical_widths = getattr(layer, "logical_widths", None)
    return (
        logical_widths is not None
        and numel == len(logical_widths)
        and sum(int(width) for width in logical_widths) == n
    )


def finalize_fp8_to_dense_w4a8(layer: torch.nn.Module, gs: int, want_p4d: bool) -> None:
    """Convert FP8 block-scaled or channel-scaled linear layer weight to ixmm W4A8."""
    from ixmm.gemm.i4_i8_fp16 import (
        gemm_i4_i8_fp16_graph_group_v1,
        preswizzle_w4a8_weight,
    )

    w = layer.weight.data
    n, k = w.shape
    device = w.device
    use_p4d = want_p4d and (n % 512 == 0) and (n >= 2048) and (k >= 256)
    panel_n = 512 if use_p4d else 0

    block = getattr(layer, "weight_block_size", None)
    if block is not None:
        bn, bk = int(block[0]), int(block[1])
        bscale = layer.weight_scale_inv.data.float()
    else:
        bn, bk = None, None
        cscale = layer.weight_scale.data.float().reshape(-1)
        logical_widths = getattr(layer, "logical_widths", None)
        if (
            cscale.numel() not in (1, n)
            and logical_widths is not None
            and cscale.numel() == len(logical_widths)
        ):
            cscale = torch.repeat_interleave(
                cscale, torch.tensor(logical_widths, device=device)
            )
        if cscale.numel() not in (1, n):
            raise ValueError(
                f"Unexpected dense W4A8 weight_scale size {cscale.numel()} for N={n}"
            )

    if use_p4d:
        packed = torch.empty((1, n // 512, k, 256), dtype=torch.int8, device=device)
    else:
        packed = torch.empty((1, k, n // 2), dtype=torch.int8, device=device)

    effective_gs = gs if gs > 0 else k
    num_groups = k // effective_gs
    if gs > 0:
        scales = torch.empty((n, num_groups), dtype=torch.float32, device=device)
    else:
        scales = torch.empty((n,), dtype=torch.float32, device=device)

    chunk_rows = 1024  # multiple of 512 and 128
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        c = end - start
        if block is not None:
            band = bscale[start // bn : (end + bn - 1) // bn]
            offset = start % bn
            rscale = band.repeat_interleave(bn, dim=0)[offset : offset + c]
            rscale = rscale.repeat_interleave(bk, dim=1)[:, :k]
            chunk = w[start:end].float() * rscale
            del rscale
        else:
            cs = cscale if cscale.numel() == 1 else cscale[start:end].unsqueeze(1)
            chunk = w[start:end].float() * cs

        q_chunk, scale_chunk = quantize_w4a8_mse_chunk(chunk, gs)
        scales[start:end] = scale_chunk
        q_kn = q_chunk.transpose(0, 1).unsqueeze(0).contiguous()
        del chunk, q_chunk, scale_chunk
        p_slice = preswizzle_w4a8_weight(q_kn, panel_n=panel_n)
        del q_kn
        if use_p4d:
            packed[:, start // 512 : end // 512, :, :] = p_slice
        else:
            packed[:, :, start // 2 : end // 2] = p_slice
        del p_slice

    if gs > 0:
        w_scale = scales.transpose(0, 1).unsqueeze(0).contiguous()
    else:
        w_scale = scales.unsqueeze(0).contiguous()
    del scales

    if hasattr(layer, "weight_scale_inv"):
        del layer.weight_scale_inv
    if hasattr(layer, "weight_scale"):
        del layer.weight_scale

    del w
    replace_parameter(layer, "weight", packed)
    torch.cuda.empty_cache()
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(w_scale, requires_grad=False)
    )
    layer.input_scale = None
    layer.input_zero_point = None
    layer.azp_adj = None
    layer._dense_w4a8_gs = gs
    layer._dense_w4a8_n = n
    layer._dense_w4a8_k = k
    layer._dense_w4a8_gemm = gemm_i4_i8_fp16_graph_group_v1
    tbl = _SHARED_LAYOUT_TABLES.get(device)
    if tbl is None:
        starts = torch.zeros(_MAX_CACHED_M + 1, dtype=torch.int32, device=device)
        ends = torch.arange(_MAX_CACHED_M + 1, dtype=torch.int32, device=device)
        tbl = torch.stack((starts, ends), dim=1).contiguous()
        _SHARED_LAYOUT_TABLES[device] = tbl
    layer._dense_w4a8_layout_table = tbl
    if not ilu_envs.VLLM_ILU_SUPPRESS_W4A8_QUANT_LOG:
        logger.info_once(
            "Dense W4A8: converted %s (%d x %d) gs=%d panel4d=%s -> %s",
            getattr(layer, "prefix", "?"),
            n,
            k,
            gs,
            use_p4d,
            tuple(packed.shape),
        )


def apply_dense_w4a8(
    layer: torch.nn.Module,
    x: torch.Tensor | tuple,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    n = layer._dense_w4a8_n
    expected_k = layer._dense_w4a8_k
    if isinstance(x, tuple):
        x_q, x_s, out_dtype = x[0], x[1], x[2]
        orig_shape = x_q.shape[:-1]
        k = x_q.shape[-1]
        if k != expected_k:
            raise ValueError(
                f"Dense W4A8 input K={k} does not match weight K={expected_k}"
            )
        x_q = x_q.reshape(-1, k).contiguous()
        x_s = x_s.reshape(-1).contiguous()
        m = x_q.shape[0]
        if x_s.numel() != m:
            raise ValueError(
                f"Dense W4A8 activation scale length {x_s.numel()} does not match M={m}"
            )
        if m == 0:
            return torch.empty((*orig_shape, n), dtype=out_dtype, device=x_q.device)
    else:
        orig_shape = x.shape[:-1]
        k = x.shape[-1]
        if k != expected_k:
            raise ValueError(
                f"Dense W4A8 input K={k} does not match weight K={expected_k}"
            )
        out_dtype = x.dtype
        x_2d = x.reshape(-1, k).contiguous()
        m = x_2d.shape[0]
        if m == 0:
            return torch.empty((*orig_shape, n), dtype=out_dtype, device=x.device)
        prequant = None
        if x_2d.is_cuda and x_2d.dtype == torch.bfloat16:
            from vllm_iluvatar.model_executor.kernels.linear.scaled_mm.ilu_fp8_block_scaled_mm import (
                _lookup_activation_prequant,
            )

            prequant = _lookup_activation_prequant(x_2d)
        if (
            prequant is not None
            and prequant[0].dtype == torch.int8
            and prequant[0].shape == x_2d.shape
        ):
            x_q, x_s = prequant[0], prequant[1].reshape(-1)
        else:
            x_q, x_s = ixf_ops.scaled_int8_quant(x_2d)
            x_s = x_s.reshape(-1)

    if m < layer._dense_w4a8_layout_table.shape[0]:
        group_layout = layer._dense_w4a8_layout_table[m : m + 1]
    else:
        group_layout = torch.tensor([[0, m]], dtype=torch.int32, device=x_q.device)

    out = torch.empty((m, n), dtype=out_dtype, device=x_q.device)
    bias_2d = bias.unsqueeze(0) if (bias is not None and bias.ndim == 1) else bias
    layer._dense_w4a8_gemm(
        x_q,
        layer.weight,
        x_s,
        layer.weight_scale,
        group_layout,
        out,
        bias=bias_2d,
        group_size=layer._dense_w4a8_gs,
    )
    return out.reshape(*orig_shape, n)
