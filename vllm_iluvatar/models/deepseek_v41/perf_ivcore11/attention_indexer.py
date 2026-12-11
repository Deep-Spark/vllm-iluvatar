# SPDX-License-Identifier: Apache-2.0
"""BI-V150S (ivcore11) Attention, Sparse Indexer, Context-KV, and mHC-final fastpaths.

All kernels are imported cleanly from ``dsv41_kernels.ivcore11`` (zero ``ctypes.CDLL``,
zero ``LD_PRELOAD``, zero disk receipt side effects) and gated strictly on
``VLLM_ILU_DSV41_IVCORE11_BS2=1`` + ``is_ivcore11()``.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm import _custom_ops as vllm_ops

from . import ivcore11_bs2_enabled, load_ivcore11_kernels


def _get_nn_int8_params(
    linear: Any, expected_k: int, expected_n: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    from vllm_iluvatar.model_executor.layers.quantization.compressed_tensors.schemes.ilu_compressed_tensors_w8a8_int8 import (  # noqa: E501
        IluCompressedTensorsW8A8Int8,
    )

    scheme = getattr(linear, "scheme", None)
    if (
        type(scheme) is not IluCompressedTensorsW8A8Int8
        or scheme.is_static_input_scheme
        or not scheme.input_symmetric
        or getattr(linear, "bias", None) is not None
    ):
        return None
    w, sw, xs, zp, azp = scheme._get_layer_params(linear)
    if (
        xs is not None
        or zp is not None
        or azp is not None
        or w.dtype != torch.int8
        or sw.dtype != torch.float32
        or not sw.is_contiguous()
        or sw.numel() != expected_n
        or sw.data_ptr() % 8 != 0
    ):
        return None
    fmt = getattr(scheme, "format", "")
    if fmt == "NN" and tuple(w.shape) == (expected_k, expected_n):
        w_nn = w
    elif fmt == "TN" and tuple(w.shape) == (expected_n, expected_k):
        w_nn = getattr(linear, "_iv11_w_nn", None)
        if w_nn is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            w_nn = w.t().contiguous()
            linear._iv11_w_nn = w_nn
    else:
        return None
    if not w_nn.is_contiguous() or w_nn.data_ptr() % 64 != 0:
        return None
    return w_nn, sw


def try_query_project_norm(
    attn: Any, x: torch.Tensor
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor] | None:
    if not ivcore11_bs2_enabled():
        return None
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None
    t = x.shape[0] if (isinstance(x, torch.Tensor) and x.ndim == 2) else 0
    if not (
        1 <= t <= 96
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.shape[1] == 5120
        and attn.q_lora_rank == 1280
        and attn.head_dim == 512
        and getattr(attn, "_fuse_query_quant", False)
    ):
        return None
    params = _get_nn_int8_params(attn.fused_wqa_wkv, 5120, 1792)
    if params is None:
        return None
    w, ws = params
    qn, kn = attn.q_norm.weight, attn.kv_norm.weight
    if (
        qn.dtype != torch.bfloat16
        or kn.dtype != torch.bfloat16
        or tuple(qn.shape) != (1280,)
        or tuple(kn.shape) != (512,)
        or not qn.is_contiguous()
        or not kn.is_contiguous()
        or qn.data_ptr() % 4 != 0
        or kn.data_ptr() % 4 != 0
    ):
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    a, scale, _ = vllm_ops.scaled_int8_quant(xc, None, None, symmetric=True)
    if a.data_ptr() % 64 != 0 or scale.data_ptr() % 4 != 0:
        return None
    qr_q, qr_s, kv = iv11.attention_writer.query_project_norm(
        a, w, scale, ws, qn, kn, float(attn.eps)
    )
    return (qr_q, qr_s, x.dtype), kv


def try_wqb_insert_bf16(
    attn: Any,
    qr: Any,
    kv: torch.Tensor,
    positions: torch.Tensor,
    attn_metadata: Any,
) -> torch.Tensor | None:
    if not ivcore11_bs2_enabled():
        return None
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None
    if not (
        isinstance(qr, tuple)
        and len(qr) == 3
        and qr[2] == torch.bfloat16
        and isinstance(attn_metadata, dict)
        and attn.kv_cache_dtype not in ("fp8_ds_mla", "fp8_e4m3")
        and attn.n_local_heads in (32, 64)
        and attn.head_dim == 512
    ):
        return None
    x, sx, _ = qr
    if not (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.ndim == 2
        and x.shape[1] == 1280
        and x.dtype == torch.int8
        and x.is_contiguous()
        and x.data_ptr() % 64 == 0
    ):
        return None
    tokens = x.shape[0]
    if not (1 <= tokens <= 32):
        return None
    swa = attn_metadata.get(attn.swa_cache_layer.prefix)
    if swa is None or getattr(swa, "num_prefill_tokens", 0) != 0:
        return None
    raw_slots = getattr(swa, "slot_mapping", None)
    if raw_slots is None or raw_slots.ndim != 1 or not raw_slots.is_contiguous():
        return None
    slots = raw_slots[:tokens] if raw_slots.numel() > tokens else raw_slots
    if (
        slots.dtype not in (torch.int32, torch.int64)
        or slots.numel() == 0
        or slots.numel() > tokens
        or positions.ndim != 1
        or not positions.is_contiguous()
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.numel() < slots.numel()
    ):
        return None
    params = _get_nn_int8_params(attn.wq_b, 1280, attn.n_local_heads * 512)
    if params is None:
        return None
    w, sw = params
    cache = attn.swa_cache_layer.kv_cache
    angles = attn.cos_sin
    if (
        angles is None
        or sx.dtype != torch.float32
        or not sx.is_contiguous()
        or sx.numel() != tokens
        or kv.dtype != torch.bfloat16
        or kv.ndim != 2
        or tuple(kv.shape) != (tokens, 512)
        or kv.stride(1) != 1
        or kv.stride(0) % 2 != 0
        or cache.dtype != torch.bfloat16
        or cache.ndim != 3
        or cache.shape[0] <= 0
        or cache.shape[1] <= 0
        or cache.shape[2] != 512
        or cache.stride(2) != 1
        or cache.stride(1) % 2 != 0
        or cache.stride(0) % 2 != 0
        or angles.dtype != torch.float32
        or angles.ndim != 2
        or angles.shape[1] < 64
        or angles.stride(1) != 1
        or angles.stride(0) < 64
        or angles.shape[0] * angles.stride(0) > (1 << 28)
    ):
        return None
    if attn.n_local_heads == 32 and (tokens > 16 or slots.numel() != tokens):
        return None
    attn._prefill_q_source = None
    return iv11.attention_writer.wqb_insert_bf16(
        x, sx, w, sw, kv, cache, slots, positions, angles
    )


def try_candidate_mqa_split_topk(
    q: torch.Tensor,
    cq: torch.Tensor,
    ck: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor | None,
    table: torch.Tensor,
    weights: torch.Tensor,
    visible: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    candidates: torch.Tensor | None,
    output: torch.Tensor,
    *,
    max_q_len: int,
    max_kv_len: int,
    group: int,
    topk: int,
) -> bool:
    if not ivcore11_bs2_enabled() or scales is None or candidates is None:
        return False
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return False
    if q.ndim != 3 or candidates.ndim != 2:
        return False
    rows = q.shape[0]
    if not (1 <= max_q_len <= 6 and 1 <= rows <= 128 and rows % max_q_len == 0):
        return False
    requests = rows // max_q_len
    if not (
        q.shape == (rows, 32, 128)
        and q.dtype == torch.int8
        and q.is_contiguous()
        and q.data_ptr() % 16 == 0
        and values.dtype in (torch.uint8, torch.int8)
        and values.ndim == 3
        and values.shape[1] in (64, 128, 256)
        and values.shape[2] == 128
        and values.stride(1) == 128
        and values.stride(2) == 1
        and values.stride(0) >= values.shape[1] * 128
        and values.stride(0) % 64 == 0
        and values.data_ptr() % 64 == 0
        and scales.dtype == torch.float32
        and scales.shape == values.shape[:2]
        and scales.stride(1) == 1
        and scales.stride(0) >= values.shape[1]
        and weights.dtype == torch.float32
        and weights.shape == (rows, 32)
        and weights.is_contiguous()
        and group == 8
        and topk == 512
        and candidates.shape == (rows, 2048)
        and candidates.dtype == torch.int32
        and candidates.stride(1) == 1
        and output.shape == (rows, 512)
        and output.dtype == torch.int32
        and output.is_contiguous()
        and table.ndim == 2
        and table.shape[0] == requests
        and table.shape[1] > 0
        and table.dtype == torch.int32
        and table.stride(1) == 1
        and cq.ndim == ck.ndim == visible.ndim == starts.ndim == ends.ndim == 1
        and cq.numel() == requests + 1
        and ck.numel() == requests + 1
        and visible.numel() == rows
        and starts.numel() == rows
        and ends.numel() == rows
        and cq.dtype
        == ck.dtype
        == visible.dtype
        == starts.dtype
        == ends.dtype
        == torch.int32
        and cq.is_contiguous()
        and ck.is_contiguous()
        and visible.is_contiguous()
        and starts.is_contiguous()
        and ends.is_contiguous()
        and 8 <= max_kv_len <= 1048576
        and max_kv_len % 8 == 0
    ):
        return False
    tensors = (
        q,
        cq,
        ck,
        values,
        scales,
        table,
        weights,
        visible,
        starts,
        ends,
        candidates,
        output,
    )
    if not all(t.is_cuda and t.device == q.device for t in tensors):
        return False
    iv11.sparse_indexer.candidate_mqa_split_topk_out(
        q,
        values,
        scales,
        weights,
        table,
        ck,
        visible,
        starts,
        ends,
        candidates,
        output,
        max_q_len,
        max_kv_len,
        False,
    )
    return True


def try_dspark_context_kv(
    dspark_model: Any,
    main_x: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mappings: Any,
) -> bool:
    if not ivcore11_bs2_enabled() or context_slot_mappings is None:
        return False
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return False
    layers = getattr(dspark_model, "layers", None)
    if layers is None or not (1 <= len(layers) <= 8):
        return False
    num_layers = len(layers)
    if not (
        isinstance(main_x, torch.Tensor)
        and main_x.is_cuda
        and main_x.ndim == 2
        and 1 <= main_x.shape[0] <= 64
        and main_x.shape[1] == 5120
        and main_x.dtype == torch.bfloat16
        and context_positions.is_cuda
        and context_positions.ndim == 1
        and context_positions.numel() >= main_x.shape[0]
    ):
        return False
    t = main_x.shape[0]
    if isinstance(context_slot_mappings, list):
        if len(context_slot_mappings) != num_layers or any(
            s is None for s in context_slot_mappings
        ):
            return False
        slots_list = [
            s if s.is_contiguous() else s.contiguous() for s in context_slot_mappings
        ]
    else:
        sm = (
            context_slot_mappings
            if context_slot_mappings.is_contiguous()
            else context_slot_mappings.contiguous()
        )
        slots_list = [sm] * num_layers
    if any(
        not s.is_cuda or s.ndim != 1 or s.dtype not in (torch.int32, torch.int64)
        for s in slots_list
    ):
        return False

    pack = getattr(dspark_model, "_iv11_ctx_kv_pack", None)
    if pack is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        wkv_ws, wkv_ss, norm_ws = [], [], []
        for layer in layers:
            attn = layer.attn
            if (
                attn.kv_cache_dtype in ("fp8_ds_mla", "fp8_e4m3")
                or attn.hidden_size != 5120
                or attn.q_lora_rank != 1280
                or attn.head_dim != 512
                or getattr(attn.fused_wqa_wkv, "input_scale", None) is not None
                or getattr(attn.fused_wqa_wkv, "bias", None) is not None
            ):
                return False
            wq = getattr(attn.fused_wqa_wkv, "weight", None)
            ws = getattr(attn.fused_wqa_wkv, "weight_scale", None)
            nw = attn.kv_norm.weight
            if (
                wq is None
                or ws is None
                or wq.dtype != torch.int8
                or ws.dtype != torch.float32
                or ws.numel() != 1792
                or nw.dtype != torch.bfloat16
                or nw.numel() != 512
            ):
                return False
            if tuple(wq.shape) == (5120, 1792):
                wkv_ws.append(wq[:, 1280:])
            elif tuple(wq.shape) == (1792, 5120):
                wkv_ws.append(wq[1280:, :].t())
            else:
                return False
            wkv_ss.append(ws.reshape(-1)[1280:])
            norm_ws.append(nw.reshape(512))
        pack = (
            torch.cat(wkv_ws, dim=1).contiguous(),
            torch.cat(wkv_ss, dim=0).contiguous(),
            torch.stack(norm_ws, dim=0).contiguous(),
        )
        dspark_model._iv11_ctx_kv_pack = pack

    caches = []
    for layer in layers:
        c = layer.attn.swa_cache_layer.kv_cache
        if (
            c.dtype != torch.bfloat16
            or c.ndim != 3
            or c.shape[0] <= 0
            or c.shape[1] <= 0
            or c.shape[2] != 512
            or c.stride(2) != 1
            or c.stride(1) % 2 != 0
            or c.stride(0) % 2 != 0
            or c.data_ptr() % 4 != 0
        ):
            return False
        caches.append(c)

    cos_sin = layers[0].attn.cos_sin
    if (
        cos_sin is None
        or cos_sin.dtype != torch.float32
        or cos_sin.ndim != 2
        or cos_sin.shape[1] < 64
        or cos_sin.stride(1) != 1
    ):
        return False

    import ixformer.inference.functions as ixfops

    wkv_joined, ws_joined, norm_joined = pack
    xc = main_x if main_x.is_contiguous() else main_x.contiguous()
    pos_c = (
        context_positions
        if (
            context_positions.is_contiguous()
            and context_positions.dtype in (torch.int32, torch.int64)
        )
        else context_positions.to(torch.int32).contiguous()
    )
    x_q, x_s, _ = vllm_ops.scaled_int8_quant(xc, None, None, symmetric=True)
    proj_out = torch.empty(
        (t, 512 * num_layers), dtype=torch.bfloat16, device=xc.device
    )
    ixfops.w8a8(
        x_q,
        wkv_joined,
        x_s,
        ws_joined,
        None,
        format="NN",
        output=proj_out,
        out_dtype=torch.bfloat16,
    )
    iv11.attention_writer.context_kv_bf16(
        proj_out,
        norm_joined,
        pos_c,
        cos_sin,
        caches,
        slots_list,
        float(layers[0].attn.eps),
    )
    return True


def try_hc_post_mean(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    post: torch.Tensor | None,
    comb: torch.Tensor | None,
) -> torch.Tensor | None:
    if not ivcore11_bs2_enabled() or residual is None or post is None or comb is None:
        return None
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None
    if not (
        x.is_cuda
        and x.ndim == 2
        and 1 <= x.shape[0] <= 128
        and x.shape[1] == 5120
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and residual.shape == (x.shape[0], 4, 5120)
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and post.shape == (x.shape[0], 4)
        and post.dtype == torch.float32
        and post.is_contiguous()
        and comb.shape == (x.shape[0], 4, 4)
        and comb.dtype == torch.float32
        and comb.is_contiguous()
    ):
        return None
    return iv11.mhc.hc_post_mean(x, residual, post, comb)


def try_mhc_final_collapse(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    post: torch.Tensor | None,
    comb: torch.Tensor | None,
    pre: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    rms_eps: float,
    *,
    want_aux: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    if (
        not ivcore11_bs2_enabled()
        or residual is None
        or post is None
        or comb is None
        or pre is None
    ):
        return None
    iv11 = load_ivcore11_kernels()
    if iv11 is None:
        return None
    t = x.shape[0] if (isinstance(x, torch.Tensor) and x.ndim == 2) else 0
    if not (
        1 <= t <= 128
        and x.is_cuda
        and x.shape[1] == 5120
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and residual.shape == (t, 4, 5120)
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and post.shape == (t, 4)
        and post.dtype == torch.float32
        and post.is_contiguous()
        and pre.shape == (t, 4)
        and pre.dtype == torch.float32
        and pre.is_contiguous()
        and comb.shape == (t, 4, 4)
        and comb.dtype == torch.float32
        and comb.is_contiguous()
    ):
        return None
    if norm_weight is not None and (
        norm_weight.dtype != torch.bfloat16
        or tuple(norm_weight.shape) != (5120,)
        or not norm_weight.is_contiguous()
    ):
        return None
    aux_out = torch.empty_like(x) if want_aux else None
    out = iv11.mhc.mhc_final_collapse_norm(
        x, residual, post, comb, pre, norm_weight, float(rms_eps), aux_out
    )
    return out, aux_out
