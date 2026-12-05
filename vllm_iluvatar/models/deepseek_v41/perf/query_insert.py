# SPDX-License-Identifier: Apache-2.0
"""Small decode WQ-B projection, rotary embedding and SWA cache insertion."""

import math

import torch
from dsv41_kernels.ivcore30 import attention_writer
from vllm import envs

from .shared_expert import _nn_params, ensure_n32_swizzled


def is_deferred_query(layer, q):
    source = getattr(layer, "_cq_deferred_query", None)
    if source is None or q.ndim != 3 or not q.shape[0] or not q.is_contiguous():
        return False
    start, count, row_bytes = source
    offset = q.data_ptr() - start
    return (
        q.shape[1:] == (64, 512)
        and q.dtype == torch.bfloat16
        and q.stride(0) * q.element_size() == row_bytes
        and offset >= 0
        and offset % row_bytes == 0
        and offset // row_bytes + q.shape[0] <= count
    )


def project_and_insert(layer, qr, kv, positions, metadata):
    layer._cq_deferred_query = None
    if not (
        envs.VLLM_ILU_V41_FUSED_Q_QUANT
        and isinstance(qr, tuple)
        and len(qr) == 3
        and qr[2] == torch.bfloat16
        and isinstance(metadata, dict)
        and layer.kv_cache_dtype == "fp8_e4m3"
        and (layer.n_local_heads, layer.head_dim) == (64, 512)
        and hasattr(layer, "_q_fp8_pt")
        and hasattr(layer, "_q_scale_pt")
    ):
        return None
    x, sx, _ = qr
    if not x.is_cuda or x.ndim != 2 or x.shape[1] != 1280 or not 1 <= x.shape[0] <= 256:
        return None
    rows = x.shape[0]
    swa = metadata.get(layer.swa_cache_layer.prefix)
    if swa is None or swa.num_prefill_tokens != 0:
        return None
    deferred = (
        layer._fmha_woa
        and swa.num_prefills == 0
        and (
            (layer.compress_ratio in (1, 2) and rows <= 32)
            or (layer.compress_ratio == 0 and rows <= 80)
        )
    )
    angles, cache = layer.cos_sin, layer.swa_cache_layer.kv_cache
    fp8, scale = layer._q_fp8_pt[:rows], layer._q_scale_pt[:rows]
    if not (
        kv.shape == (rows, 512)
        and sx.numel() == rows
        and positions.ndim == 1
        and positions.numel() >= rows
        and swa.slot_mapping.ndim == 1
        and fp8.shape == (rows, 64, 512)
        and scale.numel() == rows
        and angles is not None
        and angles.ndim == 2
        and angles.shape[1] == 64
        and 0 < angles.shape[0] <= 2**24
        and cache is not None
        and cache.ndim == 3
        and cache.shape[0] > 0
        and cache.shape[2] == 512
        and 64 <= cache.shape[1] <= 32768
        and (cache.shape[1] & (cache.shape[1] - 1)) == 0
        and cache.stride()[1:] == (512, 1)
        and cache.stride(0) >= cache.shape[1] * 512
        and cache.stride(0) % 8 == 0
        and cache.data_ptr() % 8 == 0
        and cache.device == x.device
        and cache.dtype == torch.float8_e4m3fn
        and math.isfinite(layer.kv_scale)
        and layer.kv_scale > 0
    ):
        return None
    operands = (
        (x, torch.int8, 64),
        (sx, torch.float32, 4),
        (kv, torch.bfloat16, 16),
        (positions, torch.int64, 8),
        (swa.slot_mapping, torch.int64, 8),
        (angles, torch.float32, 16),
        (fp8, torch.float8_e4m3fn, 8),
        (scale, torch.float32, 4),
    )
    if any(
        t.device != x.device
        or t.dtype != dtype
        or not t.is_contiguous()
        or t.data_ptr() % alignment
        for t, dtype, alignment in operands
    ):
        return None
    params = _nn_params(layer.wq_b, x.device, 1280, 32768)
    if params is None:
        return None
    weight, channels = params
    if not ensure_n32_swizzled(layer.wq_b, weight, channels):
        return None
    slots = layer._padded_insert_slots(swa.slot_mapping, rows)
    args = (x, sx, weight, channels, kv, cache, slots, positions, angles)
    if deferred:
        q = attention_writer.wqb_project(*args, layer.kv_scale)
        # A consumer which cannot take BF16 will quantize this slice on demand.
        layer._prefill_q_source = None
        layer._cq_deferred_query = (q.data_ptr(), rows, q.stride(0) * q.element_size())
    else:
        q = attention_writer.wqb_insert(*args, fp8, scale, layer.kv_scale)
        layer._prefill_q_source = (q.data_ptr(), rows, q.stride(0) * q.element_size())
    return q
