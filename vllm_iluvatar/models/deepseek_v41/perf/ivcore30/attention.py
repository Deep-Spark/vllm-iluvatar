# SPDX-License-Identifier: Apache-2.0
"""Fused physical-page FP8 decode and grouped INT8 WO-A input for CQ."""

from typing import ClassVar, NamedTuple

import torch
from dsv41_kernels.ivcore30 import attention_reader, attention_writer, shared_expert
from ixformer.inference.functions.models import deepseek_v41 as ixfops
from ixformer.inference.functions.models.deepseek_v41.mla_sparse.float.quantized_sparse_mla import (
    GroupedInt8AttentionOutput,
)
from vllm import _custom_ops as vllm_ops
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.v1.attention.backend import AttentionBackend

from vllm_iluvatar.model_executor.layers.quantization.ilu_runtime.linear.fp8_to_w8a8 import (
    IluFp8ToW8A8Int8OnlineLinearMethod,
)

from .attention_forward import CQAttentionForward, _quantized_fp8_query
from .decode_meta import CQFlashMLABackend, bind_cq_indexer_backend
from .query_insert import is_deferred_query, project_and_insert
from .shared_expert import _nn_params, has_n32_weights, prepare_n32_weights


class _DsaWorkspace(NamedTuple):
    key: tuple
    layer_id: int
    kv: torch.Tensor
    lengths: torch.Tensor


def _index_rows(indices, rows, device, *, local_width=None):
    if indices is None or indices.ndim < 2 or indices.shape[0] != rows:
        return None
    # The metadata may represent tiles with an extra singleton dimension.
    # view() keeps graph inputs on their original storage and rejects copies.
    try:
        indices = indices.view(rows, -1)
    except RuntimeError:
        return None
    width = indices.shape[1]
    if (
        indices.device == device
        and indices.dtype == torch.int32
        and 0 < width < 2**31
        and width % 64 == 0
        and indices.stride(1) == 1
        and width <= indices.stride(0) <= (2**32 - 1)
    ):
        if local_width is not None:
            if width == local_width and indices.stride(0) <= (2**31 - 1) // (4 * rows):
                return indices
        elif indices.stride(0) % 16 == 0 and indices.data_ptr() % 64 == 0:
            return indices
    return None


def _paged_fp8(cache, device):
    return (
        cache is not None
        and cache.device == device
        and cache.dtype == torch.float8_e4m3fn
        and cache.ndim == 3
        and cache.shape[2] == 512
        and 0 < cache.numel() // 512 < 2**31
        and cache.is_contiguous()
        and cache.data_ptr() % 4 == 0
    )


def _dense(tensor, shape, dtype, device):
    return (
        tensor is not None
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.device == device
        and tensor.is_contiguous()
    )


def _window_rows(attn, q, swa_indices, swa_lens, positions, *, local_width=None):
    rows, device = q.shape[0], q.device
    if not (
        q.is_cuda
        and 0 < rows <= attn._q_fp8_pt.shape[0]
        and _dense(q, (rows, 64, 512), torch.bfloat16, device)
    ):
        return None
    cache = attn.swa_cache_layer.kv_cache
    idx = _index_rows(swa_indices, rows, device, local_width=local_width)
    rope = attn.cos_sin
    if (
        idx is None
        or not _paged_fp8(cache, device)
        or not _dense(swa_lens, (rows,), torch.int32, device)
        or not _dense(positions, (rows,), torch.int64, device)
        or not _dense(attn.attn_sink, (64,), torch.float32, device)
        or not _dense(attn._fmha_kv_scale, (1,), torch.float32, device)
        or rope is None
        or rope.ndim != 2
        or not rope.shape[0]
        or not _dense(rope, (rope.shape[0], 64), torch.float32, device)
    ):
        return None
    return idx


def _cq_qkv_insert(
    q, cache, kv, slots, positions, cs, *, kv_scale, q_fp8, q_scale, backend
):
    device = q.device
    if q.is_cuda and q.ndim == 3 and 0 < q.shape[0] <= 256:
        rows, heads, dim = q.shape
        if (
            heads in (8, 16, 32, 64)
            and dim == 512
            and _dense(q, q.shape, torch.bfloat16, device)
            and q.data_ptr() % 16 == 0
            and _dense(kv, (rows, 512), torch.bfloat16, device)
            and kv.data_ptr() % 16 == 0
            and _dense(q_fp8, q.shape, torch.float8_e4m3fn, device)
            and q_fp8.data_ptr() % 8 == 0
            and _dense(q_scale, (rows,), torch.float32, device)
            and all(
                t.ndim == 1
                and t.numel() >= rows
                and _dense(t, t.shape, torch.int64, device)
                for t in (slots, positions)
            )
            and cs.ndim == 2
            and cs.shape[0] > 0
            and _dense(cs, (cs.shape[0], 64), torch.float32, device)
            and cs.stride(0) == 64
            and cache.device == device
            and cache.dtype == torch.float8_e4m3fn
            and cache.ndim == 3
            and cache.shape[0] > 0
            and 0 < cache.shape[1] < 2**31
            and cache.shape[2] == 512
            and cache.stride()[1:] == (512, 1)
            and cache.stride(0) >= cache.shape[1] * 512
            and cache.stride(0) % 8 == 0
            and cache.data_ptr() % 8 == 0
        ):
            attention_writer.qkv_decode_insert(
                q, cache, kv, slots, positions, cs, kv_scale, q_fp8, q_scale
            )
            return
    ixfops.qkv_rope_fp8_pt_insert(
        q,
        cache,
        kv,
        slots,
        positions,
        cs,
        kv_scale=kv_scale,
        q_fp8=q_fp8,
        q_scale=q_scale,
        backend=backend,
    )


class CQAttention(CQAttentionForward):
    backend_cls: ClassVar[type[AttentionBackend]] = CQFlashMLABackend
    _cq_qkv_insert = staticmethod(_cq_qkv_insert)
    _cq_project_q_and_insert = project_and_insert

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.indexer is not None:
            bind_cq_indexer_backend(self.indexer.k_cache)
        self._fmha_woa = (
            self._grouped_int8_o_proj
            and self.kv_cache_dtype == "fp8_e4m3"
            and self.compressed_kv_format is None
            and (self.n_local_heads, self.n_local_groups, self.head_dim) == (64, 8, 512)
            and self.rope_head_dim == 64
            and self.scale == 512**-0.5
        )
        if self._fmha_woa:
            self.register_buffer(
                "_fmha_kv_scale",
                self._q_scale_pt.new_full((1,), self.kv_scale),
                persistent=False,
            )

    def prepare_cq_weights(self) -> None:
        wqb_weight = getattr(self.wq_b, "weight", None)
        if isinstance(wqb_weight, torch.Tensor) and wqb_weight.is_cuda:
            params = _nn_params(self.wq_b, wqb_weight.device, 1280, 32768)
            if params is not None:
                prepare_n32_weights(self.wq_b, "weight", "weight_scale")
        if getattr(self.wo_a.quant_method, "gemm_format", None) == "NN":
            w_a = getattr(self.wo_a, "W_int8_grouped", None)
            s_a = getattr(self.wo_a, "W_int8_scales", None)
            if (
                isinstance(w_a, torch.Tensor)
                and w_a.is_cuda
                and w_a.shape == (8, 4096, 1024)
                and isinstance(s_a, torch.Tensor)
                and s_a.shape in ((8, 1024), (8, 1, 1024))
            ):
                prepare_n32_weights(
                    self.wo_a, "W_int8_grouped", "W_int8_scales", grouped=True
                )
        wob_weight = getattr(self.wo_b, "weight", None)
        if isinstance(wob_weight, torch.Tensor) and wob_weight.is_cuda:
            params = _nn_params(self.wo_b, wob_weight.device, 8192, 5120)
            if params is not None:
                prepare_n32_weights(self.wo_b, "weight", "weight_scale")

    def _wq_b_proj(self, qr):
        prequantized = isinstance(qr, tuple)
        if prequantized:
            if len(qr) != 3:
                return super()._wq_b_proj(qr)
            x, sx, dtype = qr
        else:
            x, sx, dtype = qr, None, qr.dtype
        if (
            dtype == torch.bfloat16
            and x.is_cuda
            and x.ndim == 2
            and x.shape[1] == 1280
            and x.shape[0] > 0
            and (self.n_local_heads, self.head_dim) == (64, 512)
        ):
            params = _nn_params(self.wq_b, x.device, 1280, 32768)
            if params is not None:
                weight, channels = params
                if has_n32_weights(self.wq_b, weight, channels):
                    if not prequantized:
                        x, sx, _ = vllm_ops.scaled_int8_quant(
                            x.contiguous(), None, None, symmetric=True
                        )
                    elif (
                        x.is_contiguous()
                        and x.data_ptr() % 64 != 0
                        and not torch.cuda.is_current_stream_capturing()
                    ):
                        x = x.clone()
                    rows = x.shape[0]
                    if (
                        x.dtype == torch.int8
                        and x.is_contiguous()
                        and x.data_ptr() % 64 == 0
                        and sx is not None
                        and sx.dtype == torch.float32
                        and sx.numel() == rows
                        and sx.is_contiguous()
                    ):
                        output = x.new_empty((rows, 32768), dtype=dtype)
                        if rows <= 65536:
                            attention_writer.wqb_gemm(
                                x, weight, sx.view(-1), channels, output
                            )
                        else:
                            for start in range(0, rows, 65536):
                                end = min(start + 65536, rows)
                                attention_writer.wqb_gemm(
                                    x[start:end],
                                    weight,
                                    sx.view(-1)[start:end],
                                    channels,
                                    output[start:end],
                                )
                        return output.view(rows, 64, 512)
        return super()._wq_b_proj(qr)

    def _project_with_rope_wo_a(self, attn_out, positions):
        if attn_out.shape[0] == 0:
            return attn_out.new_empty((0, self.n_local_groups, 1024))
        if getattr(self.wo_a.quant_method, "gemm_format", None) == "NN":
            from ixformer.inference.functions.models.deepseek_v4.mla_sparse.int8.ds4_inv_rope_int8_quant import (
                ds4_inv_rope_int8_quant,
            )

            activations, scales = ds4_inv_rope_int8_quant(
                attn_out, positions, self.cos_sin, self.n_local_groups
            )
            return self._project_quantized_wo_a(activations, scales, attn_out.dtype)
        return super()._project_with_rope_wo_a(attn_out, positions)

    def _project_quantized_wo_a(self, values, scales, dtype):
        layer = self.wo_a
        if (
            dtype == torch.bfloat16
            and values.is_cuda
            and values.ndim == 3
            and values.shape[1] > 0
            and getattr(layer.quant_method, "gemm_format", None) == "NN"
        ):
            rows, device = values.shape[1], values.device
            weight, channels = layer.W_int8_grouped, layer.W_int8_scales
            if (
                values.is_contiguous()
                and values.data_ptr() % 64 != 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                values = values.clone()
            if (
                _dense(values, (8, rows, 4096), torch.int8, device)
                and values.data_ptr() % 64 == 0
                and _dense(weight, (8, 4096, 1024), torch.int8, device)
                and weight.data_ptr() % 64 == 0
                and _dense(scales, (8, rows), torch.float32, device)
                and channels.shape in ((8, 1024), (8, 1, 1024))
                and _dense(channels, channels.shape, torch.float32, device)
                and has_n32_weights(layer, weight, channels)
            ):
                output = values.new_empty((rows, 8, 1024), dtype=dtype)
                if rows <= 65536:
                    attention_reader.wo_a(values, weight, scales, channels, output)
                else:
                    for start in range(0, rows, 65536):
                        end = min(start + 65536, rows)
                        attention_reader.wo_a(
                            values[:, start:end, :].contiguous(),
                            weight,
                            scales[:, start:end].contiguous(),
                            channels,
                            output[start:end],
                        )
                return output
        result = super()._project_quantized_wo_a(values, scales, dtype)
        if result.numel() and hasattr(layer, "_cq_swizzled_n32"):
            return shared_expert.unswizzle_n32(result)
        return result

    def _project_grouped_wo_b(self, values):
        layer = self.wo_b
        if (
            layer.tp_size != 1
            or not layer.input_is_parallel
            or layer.return_bias
            or not values.is_cuda
            or values.dtype != torch.bfloat16
            or values.ndim != 2
            or values.shape[1] != 8192
            or values.shape[0] <= 0
        ):
            return super()._project_grouped_wo_b(values)
        params = _nn_params(layer, values.device, 8192, 5120)
        if params is None:
            return super()._project_grouped_wo_b(values)
        weight, channels = params
        if not has_n32_weights(layer, weight, channels):
            return super()._project_grouped_wo_b(values)
        values = values.contiguous()
        rows = values.shape[0]
        if rows <= 256 and values.data_ptr() % 16 == 0:
            q, scale = attention_reader.wo_quant_8192(values)
        else:
            q, scale, _ = vllm_ops.scaled_int8_quant(values, None, None, symmetric=True)
            if (
                q.is_contiguous()
                and q.data_ptr() % 64 != 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                q = q.clone()
            if q.data_ptr() % 64 != 0:
                return super()._project_grouped_wo_b(values)
        output = values.new_empty((rows, 5120))
        if rows <= 65536:
            attention_reader.wo_b(q, weight, scale, channels, output)
        else:
            for start in range(0, rows, 65536):
                end = min(start + 65536, rows)
                attention_reader.wo_b(
                    q[start:end], weight, scale[start:end], channels, output[start:end]
                )
        return output

    def _accepts_query_i8(self, device):
        return _nn_params(self.fused_wqa_wkv, device, 5120, 1792) is not None

    def _normalized_input_projections(self, hidden_states, query_i8=None):
        weights = self._query_projection_weights(hidden_states)
        if weights is None:
            return super()._normalized_input_projections(hidden_states, query_i8)
        kv_score, indexer_weights = self._aux_input_projections(hidden_states)
        if query_i8 is None:
            inputs, scales, _ = vllm_ops.scaled_int8_quant(
                hidden_states.contiguous(), None, None, symmetric=True
            )
        else:
            inputs, scales, _ = query_i8
        weight, weight_scale = weights
        query, query_scale, kv = attention_writer.query_project_norm(
            inputs,
            weight,
            scales,
            weight_scale,
            self.q_norm.weight,
            self.kv_norm.weight,
            self.eps,
        )
        return (
            ((query, query_scale, hidden_states.dtype), kv),
            kv_score,
            indexer_weights,
        )

    def _query_projection_weights(self, x):
        if not (
            self._fuse_query_quant
            and x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and 0 < x.shape[0] <= 256
            and (x.shape[1], self.q_lora_rank, self.head_dim) == (5120, 1280, 512)
        ):
            return None
        linear = self.fused_wqa_wkv
        method = linear.quant_method
        if (
            not isinstance(method, IluFp8ToW8A8Int8OnlineLinearMethod)
            or linear.bias is not None
        ):
            return None
        scheme = method.scheme
        if (
            scheme.gemm_info.format_str != "NN"
            or scheme.is_static_input_scheme
            or not scheme.input_symmetric
        ):
            return None
        weight, ws, static_scale, zero, adjustment = scheme._get_layer_params(linear)
        if (
            static_scale is not None
            or zero is not None
            or adjustment is not None
            or not _dense(weight, (5120, 1792), torch.int8, x.device)
            or weight.data_ptr() % 64
            or ws.shape not in ((1792,), (1792, 1), (1, 1792))
            or not _dense(ws, ws.shape, torch.float32, x.device)
            or ws.data_ptr() % 8
            or not _dense(self.q_norm.weight, (1280,), x.dtype, x.device)
            or self.q_norm.weight.data_ptr() % 4
            or not _dense(self.kv_norm.weight, (512,), x.dtype, x.device)
            or self.kv_norm.weight.data_ptr() % 4
        ):
            return None
        method.context.assert_validation_complete()
        return weight, ws.view(-1)

    def _forward_decode(
        self,
        q,
        kv_cache,
        positions,
        swa_metadata,
        attn_metadata,
        swa_only=False,
        output=None,
        selection=None,
        quantize_output=False,
    ):
        if (
            quantize_output
            and self._fmha_woa
            and not swa_only
            and selection is None
            and 0 < q.shape[0] <= 256
            and attn_metadata is not None
            and swa_metadata.num_decode_tokens == q.shape[0]
            and not swa_metadata.num_prefills
            # Non-causal draft uses a 256-entry window. The local reader uses 128.
            and getattr(swa_metadata, "causal", True)
        ):
            grouped = self._local_topk_decode(
                q, kv_cache, positions, swa_metadata, attn_metadata
            )
            if grouped is not None:
                return grouped
        return super()._forward_decode(
            q,
            kv_cache,
            positions,
            swa_metadata,
            attn_metadata,
            swa_only,
            output,
            selection,
            quantize_output,
        )

    def _dsa_workspace(
        self, extra, local, req, table, valid, lengths, positions, page, swa_width
    ):
        # The causal 128-row decode uses the same token order, validity and
        # window lengths across layers, even with layer-local metadata buffers.
        # Only the selected compressed KV is reusable. SWA stays layer-local.
        ctx = get_forward_context()
        rows = local.size(0)
        key = (
            rows,
            swa_width,
            self.kv_source_layer_id,
            self.index_source_layer_id,
            self.compress_ratio,
            extra.data_ptr(),
            local.data_ptr(),
            local.stride(0),
            table.data_ptr(),
            table.shape,
            positions.data_ptr(),
        )
        prev = getattr(ctx, "_cq_dsa_workspace", None)
        if prev is None or prev.kv.size(0) != rows or prev.kv.device != extra.device:
            prev = None
            kv = extra.new_empty((rows, 512, 512))
            kv_lens = lengths.new_empty((rows,))
        else:
            kv, kv_lens = prev.kv, prev.lengths
        if (
            prev is None
            or prev.key != key
            or self.layer_id != prev.layer_id + 1
            or self.is_index_source
            or self.is_kv_source
        ):
            attention_reader.gather_dsa_topk_workspace_out(
                lengths,
                extra,
                local,
                req,
                table,
                valid,
                page,
                self.compress_ratio,
                positions,
                kv,
                kv_lens,
            )
        ws = _DsaWorkspace(key, self.layer_id, kv, kv_lens)
        ctx._cq_dsa_workspace = ws
        return ws

    def _local_topk_decode(self, q, extra, positions, swa, main):
        rows, device = q.shape[0], q.device
        if (main.block_size, self.compress_ratio) not in ((128, 2), (128, 1)):
            return None
        idx = _window_rows(
            self,
            q,
            swa.decode_swa_indices,
            swa.decode_swa_lens,
            positions,
            local_width=128,
        )
        if (
            idx is None
            or not _paged_fp8(extra, device)
            or self.topk_indices_buffer is None
            or swa.token_to_req_indices is None
            or swa.is_valid_token is None
        ):
            return None
        local = _index_rows(
            self.topk_indices_buffer[:rows], rows, device, local_width=512
        )
        req = swa.token_to_req_indices[:rows]
        valid = swa.is_valid_token[:rows]
        table = main.block_table[: swa.num_decodes]
        if (
            local is None
            or not _dense(req, (rows,), torch.int32, device)
            or not _dense(valid, (rows,), torch.bool, device)
            or table.ndim != 2
            or not 0 < table.numel() <= (2**31 - 1) // 4
            or not _dense(table, table.shape, torch.int32, device)
        ):
            return None

        values = torch.empty((8, rows, 4096), device=device, dtype=torch.int8)
        scales = torch.empty((8, rows), device=device, dtype=torch.float32)
        cache = self.swa_cache_layer.kv_cache
        lengths = swa.decode_swa_lens
        page = main.block_size // self.compress_ratio
        deferred = is_deferred_query(self, q)
        if deferred:
            query, query_scale = q, None
        else:
            query, query_scale = _quantized_fp8_query(self, q)

        if (
            hasattr(attention_reader, "h64_smex_paged_int8_out")
            and cache.shape[1] == 128
            and cache.data_ptr() % 64 == query.data_ptr() % 64 == 0
            and (not deferred or rows <= 32)
            and is_forward_context_available()
        ):
            ws = self._dsa_workspace(
                extra, local, req, table, valid, lengths, positions, page, idx.shape[1]
            )
            attention_reader.h64_smex_paged_int8_out(
                query,
                query_scale,
                cache,
                idx,
                lengths,
                ws.kv,
                ws.lengths,
                self.attn_sink,
                self._fmha_kv_scale,
                positions,
                self.cos_sin,
                values,
                scales,
            )
        else:
            args = (
                cache,
                idx,
                lengths,
                extra,
                local,
                req,
                table,
                valid,
                page,
                self.compress_ratio,
                self.attn_sink,
                self._fmha_kv_scale,
                positions,
                self.cos_sin,
                values,
                scales,
            )
            if deferred:
                attention_reader.h64_from_bf16_out(q, *args)
            else:
                attention_reader.h64_local_topk_int8_out(query, query_scale, *args)
        return GroupedInt8AttentionOutput(values, scales, True)

    def _grouped_fp8_decode(
        self,
        q,
        swa_indices,
        swa_lens,
        extra_cache,
        extra_indices,
        extra_lens,
        positions,
    ):
        rows, device = q.shape[0], q.device
        idx = _window_rows(self, q, swa_indices, swa_lens, positions)
        if idx is None:
            return None
        cache, rope = self.swa_cache_layer.kv_cache, self.cos_sin
        if extra_cache is None:
            if (
                extra_indices is not None
                or extra_lens is not None
                or rows > 256
                or idx.shape[1] not in (128, 256)
                or idx.stride(0) > 16383
            ):
                return None
        else:
            extra_indices = _index_rows(extra_indices, rows, device)
            if (
                extra_indices is None
                or not _paged_fp8(extra_cache, device)
                or not _dense(extra_lens, (rows,), torch.int32, device)
            ):
                return None

        deferred = extra_cache is None and is_deferred_query(self, q)
        query, query_scale = (q, None) if deferred else _quantized_fp8_query(self, q)
        values = torch.empty((8, rows, 4096), device=device, dtype=torch.int8)
        scales = torch.empty((8, rows), device=device, dtype=torch.float32)
        if extra_cache is None:
            attention_reader.draft_fmha_swa(
                query,
                cache,
                idx,
                swa_lens,
                self.attn_sink,
                self._fmha_kv_scale,
                query_scale,
                positions,
                rope,
                values,
                scales,
                idx.shape[1],
                deferred,
                -1,
            )
        else:
            attention_reader.fmha_decode_int8(
                query,
                query_scale,
                cache,
                idx,
                swa_lens,
                extra_cache,
                extra_indices,
                extra_lens,
                self.attn_sink,
                self._fmha_kv_scale,
                positions,
                rope,
                values,
                scales,
            )
        return GroupedInt8AttentionOutput(values, scales, True)
